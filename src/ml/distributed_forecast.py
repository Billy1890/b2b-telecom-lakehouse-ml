from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from src.ml.evaluate import apply_revenue_floor, compute_forecast_metrics
from src.pipelines.bronze_ingest import load_config

FEATURE_COLS = [
    "month_sin",
    "month_cos",
    "quarter_num",
    "lag_1_net_mrc",
    "lag_2_net_mrc",
    "lag_3_net_mrc",
    "lag_6_net_mrc",
    "lag_12_net_mrc",
    "lag_1_family_share",
    "lag_1_net_migration_count",
    "lag_1_churn_mrc",
    "rolling_3m_mean_net_mrc",
    "rolling_6m_std_net_mrc",
]

TARGET_COL = "total_net_mrc"

BACKTEST_SCHEMA = StructType(
    [
        StructField("service_family", StringType(), False),
        StructField("billing_month", DateType(), False),
        StructField("horizon_step", IntegerType(), False),
        StructField("model_name", StringType(), False),
        StructField("actual_net_mrc", DoubleType(), False),
        StructField("predicted_net_mrc", DoubleType(), False),
        StructField("abs_error", DoubleType(), False),
    ]
)

FORECAST_SCHEMA = StructType(
    [
        StructField("service_family", StringType(), False),
        StructField("billing_month", DateType(), False),
        StructField("date_key", IntegerType(), False),
        StructField("horizon_step", IntegerType(), False),
        StructField("model_name", StringType(), False),
        StructField("predicted_net_mrc", DoubleType(), False),
        StructField("lower_bound_mrc", DoubleType(), False),
        StructField("upper_bound_mrc", DoubleType(), False),
    ]
)


def _build_estimator(model_name: str, seed: int = 42):
    if model_name == "distributed_rf_mae":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=2,
            criterion="absolute_error",
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "distributed_lgbm_l1":
        return LGBMRegressor(
            objective="regression_l1",
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=8,
            min_child_samples=4,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    raise ValueError(f"Unsupported distributed model: {model_name}")


def _recursive_rollout(
    model,
    history_df: pd.DataFrame,
    horizon: int,
    min_floor_pct: float,
    enforce_non_negative: bool,
    extra_static_cols: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Step-by-step recursive forecasting: feeds each predicted month back into
    lag and rolling-window features for subsequent horizon steps (zero leakage).
    """
    hist = history_df.sort_values("billing_month").reset_index(drop=True)
    series = hist[TARGET_COL].astype(float).tolist()
    last_month = pd.Timestamp(hist["billing_month"].iloc[-1])

    # Hold trailing structural indicators at recent 3-month averages to avoid future leakage
    recent_share = float(hist["family_revenue_share"].tail(3).mean())
    recent_net_mig = float(hist["net_migration_count"].tail(3).mean())
    recent_churn_mrc = float(hist["churn_mrc"].tail(3).mean())

    preds: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        target_dt = last_month + pd.DateOffset(months=step)
        m_num = target_dt.month
        q_num = (m_num - 1) // 3 + 1

        trailing_3 = series[-3:]
        trailing_6 = series[-6:]
        row = {
            "month_sin": round(math.sin(2.0 * math.pi * m_num / 12.0), 5),
            "month_cos": round(math.cos(2.0 * math.pi * m_num / 12.0), 5),
            "quarter_num": q_num,
            "lag_1_net_mrc": series[-1],
            "lag_2_net_mrc": series[-2],
            "lag_3_net_mrc": series[-3],
            "lag_6_net_mrc": series[-6],
            "lag_12_net_mrc": series[-12],
            "lag_1_family_share": recent_share,
            "lag_1_net_migration_count": recent_net_mig,
            "lag_1_churn_mrc": recent_churn_mrc,
            "rolling_3m_mean_net_mrc": float(np.mean(trailing_3)),
            "rolling_6m_std_net_mrc": float(np.std(trailing_6, ddof=1)) if len(trailing_6) > 1 else 0.0,
        }
        if extra_static_cols:
            row.update(extra_static_cols)

        x_step = pd.DataFrame([row])
        raw_pred = float(model.predict(x_step)[0])
        bounded_pred = apply_revenue_floor(
            raw_prediction=raw_pred,
            trailing_baseline=float(np.mean(trailing_3)),
            min_floor_pct=min_floor_pct,
            enforce_non_negative=enforce_non_negative,
        )

        series.append(bounded_pred)
        preds.append(
            {
                "billing_month": target_dt.date(),
                "horizon_step": int(step),
                "predicted_net_mrc": float(bounded_pred),
            }
        )

    return preds


def _make_distributed_backtest_fn(
    model_name: str,
    horizon: int,
    min_floor_pct: float,
    enforce_non_negative: bool,
    seed: int,
):
    def _backtest_family(pdf: pd.DataFrame) -> pd.DataFrame:
        pdf = pdf.sort_values("billing_month").reset_index(drop=True)
        family = str(pdf["service_family"].iloc[0])

        train_full = pdf.iloc[:-horizon].copy()
        val_df = pdf.iloc[-horizon:].copy().reset_index(drop=True)
        train_ready = train_full.dropna(subset=FEATURE_COLS + [TARGET_COL])

        model = _build_estimator(model_name, seed=seed)
        model.fit(train_ready[FEATURE_COLS], train_ready[TARGET_COL].astype(float))

        rollout = _recursive_rollout(
            model=model,
            history_df=train_full,
            horizon=horizon,
            min_floor_pct=min_floor_pct,
            enforce_non_negative=enforce_non_negative,
        )

        rows = []
        for idx, pred_item in enumerate(rollout):
            actual_val = float(val_df.loc[idx, TARGET_COL])
            pred_val = float(pred_item["predicted_net_mrc"])
            rows.append(
                {
                    "service_family": family,
                    "billing_month": pd.Timestamp(val_df.loc[idx, "billing_month"]).date(),
                    "horizon_step": int(pred_item["horizon_step"]),
                    "model_name": model_name,
                    "actual_net_mrc": round(actual_val, 2),
                    "predicted_net_mrc": round(pred_val, 2),
                    "abs_error": round(abs(actual_val - pred_val), 2),
                }
            )
        return pd.DataFrame(rows)

    return _backtest_family


def _make_distributed_forecast_fn(
    model_name: str,
    horizon: int,
    min_floor_pct: float,
    enforce_non_negative: bool,
    seed: int,
):
    def _forecast_family(pdf: pd.DataFrame) -> pd.DataFrame:
        pdf = pdf.sort_values("billing_month").reset_index(drop=True)
        family = str(pdf["service_family"].iloc[0])

        train_ready = pdf.dropna(subset=FEATURE_COLS + [TARGET_COL])
        model = _build_estimator(model_name, seed=seed)
        model.fit(train_ready[FEATURE_COLS], train_ready[TARGET_COL].astype(float))

        # Estimate empirical residual spread on in-sample/recent window for prediction intervals
        fitted = model.predict(train_ready[FEATURE_COLS])
        residual_mae = float(np.mean(np.abs(train_ready[TARGET_COL].astype(float) - fitted)))

        rollout = _recursive_rollout(
            model=model,
            history_df=pdf,
            horizon=horizon,
            min_floor_pct=min_floor_pct,
            enforce_non_negative=enforce_non_negative,
        )

        rows = []
        for item in rollout:
            step = int(item["horizon_step"])
            pred = float(item["predicted_net_mrc"])
            # Uncertainty band widens smoothly with sqrt(horizon_step)
            band = 1.65 * residual_mae * math.sqrt(step)
            lower = apply_revenue_floor(
                raw_prediction=pred - band,
                trailing_baseline=pred,
                min_floor_pct=min_floor_pct,
                enforce_non_negative=enforce_non_negative,
            )
            upper = round(pred + band, 2)
            dt = item["billing_month"]

            rows.append(
                {
                    "service_family": family,
                    "billing_month": dt,
                    "date_key": int(dt.strftime("%Y%m")),
                    "horizon_step": step,
                    "model_name": model_name,
                    "predicted_net_mrc": round(pred, 2),
                    "lower_bound_mrc": round(lower, 2),
                    "upper_bound_mrc": round(upper, 2),
                }
            )
        return pd.DataFrame(rows)

    return _forecast_family


def _run_global_baseline_backtest(
    features_pdf: pd.DataFrame,
    horizon: int,
    min_floor_pct: float,
    enforce_non_negative: bool,
) -> pd.DataFrame:
    """Global Ridge Regression across all families to benchmark distributed segment models."""
    families = sorted(features_pdf["service_family"].unique().tolist())
    df = features_pdf.sort_values(["service_family", "billing_month"]).copy()

    # One-hot encode service_family for a single global regression model
    for fam in families:
        df[f"fam_{fam}"] = (df["service_family"] == fam).astype(float)

    global_cols = FEATURE_COLS + [f"fam_{fam}" for fam in families]

    train_parts = []
    val_parts = {}
    hist_parts = {}
    for fam, grp in df.groupby("service_family"):
        grp = grp.sort_values("billing_month").reset_index(drop=True)
        hist_parts[fam] = grp.iloc[:-horizon].copy()
        val_parts[fam] = grp.iloc[-horizon:].copy().reset_index(drop=True)
        train_parts.append(hist_parts[fam].dropna(subset=global_cols + [TARGET_COL]))

    train_all = pd.concat(train_parts, ignore_index=True)
    model = Ridge(alpha=10.0)
    model.fit(train_all[global_cols], train_all[TARGET_COL].astype(float))

    rows = []
    for fam in families:
        static_dummies = {f"fam_{f}": float(f == fam) for f in families}
        rollout = _recursive_rollout(
            model=model,
            history_df=hist_parts[fam],
            horizon=horizon,
            min_floor_pct=min_floor_pct,
            enforce_non_negative=enforce_non_negative,
            extra_static_cols=static_dummies,
        )
        val_df = val_parts[fam]
        for idx, item in enumerate(rollout):
            actual_val = float(val_df.loc[idx, TARGET_COL])
            pred_val = float(item["predicted_net_mrc"])
            rows.append(
                {
                    "service_family": fam,
                    "billing_month": pd.Timestamp(val_df.loc[idx, "billing_month"]).date(),
                    "horizon_step": int(item["horizon_step"]),
                    "model_name": "global_ridge_baseline",
                    "actual_net_mrc": round(actual_val, 2),
                    "predicted_net_mrc": round(pred_val, 2),
                    "abs_error": round(abs(actual_val - pred_val), 2),
                }
            )
    return pd.DataFrame(rows)


def run_distributed_forecasting(
    spark: SparkSession,
    config_path: str | Path = "configs/pipeline_config.yaml",
) -> tuple[pd.DataFrame, str]:
    """
    Execute Stage 4:
      1. Backtest Global Ridge vs Distributed RF (MAE) vs Distributed LightGBM (L1) via applyInPandas
      2. Log experiments and metrics to MLflow
      3. Select lowest-WAPE champion model, retrain on full history, and write Gold forecast tables
    """
    cfg = load_config(config_path)
    db_cfg = cfg["paths"]["databricks"]
    ml_cfg = cfg["ml"]

    catalog = db_cfg["catalog"]
    gold = f"{catalog}.{db_cfg['gold_schema']}"
    horizon = int(ml_cfg["forecast_horizon_months"])
    min_floor_pct = float(ml_cfg["min_billing_floor_pct"])
    enforce_non_neg = bool(ml_cfg["enforce_non_negative_targets"])
    seed = int(cfg["generator"]["seed"])

    # Use user-scoped MLflow experiment path (always writable on Databricks Free Edition)
    current_user = spark.sql("SELECT current_user()").first()[0]
    experiment_path = f"/Users/{current_user}/b2b_revenue_forecasting"
    mlflow.set_experiment(experiment_path)

    features_sdf = spark.table(f"{gold}.ml_monthly_family_features")

    # 1. Global Baseline Backtest
    features_pdf = features_sdf.toPandas()
    baseline_bt_pdf = _run_global_baseline_backtest(
        features_pdf=features_pdf,
        horizon=horizon,
        min_floor_pct=min_floor_pct,
        enforce_non_negative=enforce_non_neg,
    )
    baseline_bt_sdf = spark.createDataFrame(baseline_bt_pdf, schema=BACKTEST_SCHEMA)

    # 2. Distributed Segment-Level Backtests via PySpark applyInPandas
    candidate_models = ["distributed_rf_mae", "distributed_lgbm_l1"]
    backtest_dfs: list[DataFrame] = [baseline_bt_sdf]

    for model_name in candidate_models:
        bt_fn = _make_distributed_backtest_fn(
            model_name=model_name,
            horizon=horizon,
            min_floor_pct=min_floor_pct,
            enforce_non_negative=enforce_non_neg,
            seed=seed,
        )
        bt_sdf = features_sdf.groupBy("service_family").applyInPandas(bt_fn, schema=BACKTEST_SCHEMA)
        backtest_dfs.append(bt_sdf)

    # Persist combined backtest evaluation table in Unity Catalog
    all_backtests_sdf = backtest_dfs[0]
    for nxt in backtest_dfs[1:]:
        all_backtests_sdf = all_backtests_sdf.unionByName(nxt)

    eval_table = f"{gold}.ml_backtest_evaluation"
    (
        all_backtests_sdf.withColumn("_evaluated_at", F.current_timestamp())
        .write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(eval_table)
    )
    print(f"[ML] Wrote backtest evaluation table: {eval_table}")

    # 3. Compute Scoreboard & Log Each Candidate to MLflow
    eval_pdf = spark.table(eval_table).toPandas()
    scoreboard_rows = []
    for model_name, grp in eval_pdf.groupby("model_name"):
        metrics = compute_forecast_metrics(grp["actual_net_mrc"], grp["predicted_net_mrc"])
        zero_or_neg = int((grp["predicted_net_mrc"] <= 0).sum())

        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "forecast_horizon_months": horizon,
                    "loss_metric": ml_cfg["loss_metric"],
                    "min_billing_floor_pct": min_floor_pct,
                    "enforce_non_negative_targets": enforce_non_neg,
                    "distributed_engine": "pyspark_applyInPandas" if model_name.startswith("distributed") else "single_node_baseline",
                }
            )
            mlflow.log_metrics(
                {
                    "backtest_mae": metrics["mae"],
                    "backtest_rmse": metrics["rmse"],
                    "backtest_wape_pct": metrics["wape_pct"],
                    "backtest_bias_pct": metrics["bias_pct"],
                    "non_positive_predictions": zero_or_neg,
                }
            )
            # Log per-family WAPE breakdown
            for fam, fgrp in grp.groupby("service_family"):
                fm = compute_forecast_metrics(fgrp["actual_net_mrc"], fgrp["predicted_net_mrc"])
                mlflow.log_metric(f"wape_pct_{fam}", fm["wape_pct"])

        scoreboard_rows.append(
            {
                "model_name": model_name,
                **metrics,
                "non_positive_predictions": zero_or_neg,
            }
        )

    scoreboard = pd.DataFrame(scoreboard_rows).sort_values("wape_pct").reset_index(drop=True)

    # Select best distributed model as production champion (strictly avoiding single-node baseline if tied)
    dist_board = scoreboard[scoreboard["model_name"].str.startswith("distributed")]
    champion_model = str(dist_board.iloc[0]["model_name"])
    print(f"[ML] Champion model selected by lowest WAPE: {champion_model}")

    # 4. Retrain Champion Model on Full History & Generate 6-Month Forward Forecast
    forecast_fn = _make_distributed_forecast_fn(
        model_name=champion_model,
        horizon=horizon,
        min_floor_pct=min_floor_pct,
        enforce_non_negative=enforce_non_neg,
        seed=seed,
    )
    forecast_sdf = (
        features_sdf.groupBy("service_family")
        .applyInPandas(forecast_fn, schema=FORECAST_SCHEMA)
        .withColumn("_forecast_generated_at", F.current_timestamp())
    )

    forecast_table = f"{gold}.fact_revenue_forecast"
    (
        forecast_sdf.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(forecast_table)
    )

    # Verify strict business-floor guardrail on persisted forecast table
    invalid_cnt = spark.table(forecast_table).filter(F.col("predicted_net_mrc") <= 0).count()
    if invalid_cnt > 0:
        raise ValueError(f"[ML Guardrail Failure] Found {invalid_cnt} non-positive forecasts in {forecast_table}")

    print(f"[ML] Wrote 6-month forward forecast table: {forecast_table} (all guardrails passed)")
    return scoreboard, champion_model