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

STATIONARY_FEATURE_COLS = [
    "month_num",
    "month_sin",
    "month_cos",
    "quarter_num",
    "mom_growth_lag_1",
    "mom_growth_lag_2",
    "mom_growth_lag_3",
    "mom_growth_lag_12",
    "yoy_growth_lag_1",
    "rolling_3m_mean_growth",
    "rolling_6m_mean_growth",
    "ratio_lag1_to_rolling3",
    "lag_1_family_share",
    "lag_1_churn_rate",
    "lag_1_gross_add_rate",
    "lag_1_net_mig_rate",
]

TARGET_MRC_COL = "total_net_mrc"
TARGET_GROWTH_COL = "target_mom_growth"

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


def _add_stationary_features(pdf: pd.DataFrame) -> pd.DataFrame:
    """Derive leak-free stationary growth, seasonality, and mean-reversion features."""
    df = pdf.sort_values("billing_month").reset_index(drop=True).copy()
    y = df[TARGET_MRC_COL].astype(float)
    safe_y = y.replace(0.0, np.nan)
    safe_accts = df["active_accounts"].astype(float).replace(0.0, np.nan)

    mom_growth = y.pct_change()
    df[TARGET_GROWTH_COL] = mom_growth

    df["mom_growth_lag_1"] = mom_growth.shift(1)
    df["mom_growth_lag_2"] = mom_growth.shift(2)
    df["mom_growth_lag_3"] = mom_growth.shift(3)
    df["mom_growth_lag_12"] = mom_growth.shift(12)
    df["yoy_growth_lag_1"] = (y.shift(1) / y.shift(13)) - 1.0
    df["rolling_3m_mean_growth"] = mom_growth.shift(1).rolling(3).mean()
    df["rolling_6m_mean_growth"] = mom_growth.shift(1).rolling(6).mean()
    df["ratio_lag1_to_rolling3"] = y.shift(1) / y.shift(1).rolling(3).mean()

    df["lag_1_family_share"] = df["family_revenue_share"].astype(float).shift(1)
    df["lag_1_churn_rate"] = (df["churn_mrc"].astype(float) / safe_y).shift(1).fillna(0.0)
    df["lag_1_gross_add_rate"] = (df["gross_add_mrc"].astype(float) / safe_y).shift(1).fillna(0.0)
    df["lag_1_net_mig_rate"] = (df["net_migration_count"].astype(float) / safe_accts).shift(1).fillna(0.0)
    return df


def _build_estimator(model_name: str, seed: int = 42):
    if model_name == "distributed_rf_mae":
        return RandomForestRegressor(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=2,
            criterion="absolute_error",
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "distributed_lgbm_l1":
        return LGBMRegressor(
            objective="regression_l1",
            n_estimators=90,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=6,
            min_child_samples=4,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    if model_name == "distributed_ridge":
        return Ridge(alpha=1.0)
    raise ValueError(f"Unsupported model: {model_name}")


def _recursive_growth_rollout(
    model,
    history_df: pd.DataFrame,
    horizon: int,
    min_floor_pct: float,
    enforce_non_negative: bool,
) -> list[dict[str, Any]]:
    """
    Recursive multi-horizon rollout on stationary MoM growth rates:
    predicts r_t, reconstructs y_t = y_{t-1} * (1 + r_t), and feeds back
    into lags and mean-reversion ratios with zero future leakage.
    """
    hist = _add_stationary_features(history_df)
    series = hist[TARGET_MRC_COL].astype(float).tolist()
    growth_series = hist[TARGET_GROWTH_COL].astype(float).tolist()
    last_month = pd.Timestamp(hist["billing_month"].iloc[-1])

    # Hold structural portfolio ratios at trailing 3-month means
    recent_share = float(hist["family_revenue_share"].tail(3).mean())
    recent_churn_rate = float(hist["lag_1_churn_rate"].tail(3).mean())
    recent_add_rate = float(hist["lag_1_gross_add_rate"].tail(3).mean())
    recent_mig_rate = float(hist["lag_1_net_mig_rate"].tail(3).mean())

    preds: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        target_dt = last_month + pd.DateOffset(months=step)
        m_num = target_dt.month
        q_num = (m_num - 1) // 3 + 1

        trailing_3_mrc = series[-3:]
        row = {
            "month_num": m_num,
            "month_sin": round(math.sin(2.0 * math.pi * m_num / 12.0), 5),
            "month_cos": round(math.cos(2.0 * math.pi * m_num / 12.0), 5),
            "quarter_num": q_num,
            "mom_growth_lag_1": growth_series[-1],
            "mom_growth_lag_2": growth_series[-2],
            "mom_growth_lag_3": growth_series[-3],
            "mom_growth_lag_12": growth_series[-12],
            "yoy_growth_lag_1": (series[-1] / series[-13]) - 1.0,
            "rolling_3m_mean_growth": float(np.mean(growth_series[-3:])),
            "rolling_6m_mean_growth": float(np.mean(growth_series[-6:])),
            "ratio_lag1_to_rolling3": series[-1] / float(np.mean(trailing_3_mrc)),
            "lag_1_family_share": recent_share,
            "lag_1_churn_rate": recent_churn_rate,
            "lag_1_gross_add_rate": recent_add_rate,
            "lag_1_net_mig_rate": recent_mig_rate,
        }

        x_step = pd.DataFrame([row])[STATIONARY_FEATURE_COLS]
        pred_growth = float(np.clip(model.predict(x_step)[0], -0.35, 0.35))
        raw_mrc = series[-1] * (1.0 + pred_growth)

        bounded_mrc = apply_revenue_floor(
            raw_prediction=raw_mrc,
            trailing_baseline=float(np.mean(trailing_3_mrc)),
            min_floor_pct=min_floor_pct,
            enforce_non_negative=enforce_non_negative,
        )
        effective_growth = (bounded_mrc - series[-1]) / series[-1]

        series.append(bounded_mrc)
        growth_series.append(effective_growth)

        preds.append(
            {
                "billing_month": target_dt.date(),
                "horizon_step": int(step),
                "predicted_net_mrc": float(bounded_mrc),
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

        train_feat = _add_stationary_features(train_full).dropna(
            subset=STATIONARY_FEATURE_COLS + [TARGET_GROWTH_COL]
        )

        model = _build_estimator(model_name, seed=seed)
        model.fit(train_feat[STATIONARY_FEATURE_COLS], train_feat[TARGET_GROWTH_COL].astype(float))

        rollout = _recursive_growth_rollout(
            model=model,
            history_df=train_full,
            horizon=horizon,
            min_floor_pct=min_floor_pct,
            enforce_non_negative=enforce_non_negative,
        )

        rows = []
        for idx, pred_item in enumerate(rollout):
            actual_val = float(val_df.loc[idx, TARGET_MRC_COL])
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

        train_feat = _add_stationary_features(pdf).dropna(
            subset=STATIONARY_FEATURE_COLS + [TARGET_GROWTH_COL]
        )
        model = _build_estimator(model_name, seed=seed)
        model.fit(train_feat[STATIONARY_FEATURE_COLS], train_feat[TARGET_GROWTH_COL].astype(float))

        # Reconstruct 1-step fitted MRC residuals for calibrated uncertainty bands
        fitted_growth = np.clip(model.predict(train_feat[STATIONARY_FEATURE_COLS]), -0.35, 0.35)
        prev_mrc = train_feat["lag_1_net_mrc"].astype(float).to_numpy()
        fitted_mrc = prev_mrc * (1.0 + fitted_growth)
        residual_mae = float(np.mean(np.abs(train_feat[TARGET_MRC_COL].astype(float).to_numpy() - fitted_mrc)))

        rollout = _recursive_growth_rollout(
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


def run_distributed_forecasting(
    spark: SparkSession,
    config_path: str | Path = "configs/pipeline_config.yaml",
) -> tuple[pd.DataFrame, str]:
    """
    Execute Stage 4 (Stationary MoM Growth Architecture):
      1. Backtest Distributed Ridge vs Distributed RF (MAE) vs Distributed LightGBM (L1) via applyInPandas
      2. Log experiments and metrics to MLflow
      3. Select true lowest-WAPE champion model, retrain on full history, and write Gold forecast tables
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

    current_user = spark.sql("SELECT current_user()").first()[0]
    experiment_path = f"/Users/{current_user}/b2b_revenue_forecasting"
    mlflow.set_experiment(experiment_path)

    features_sdf = spark.table(f"{gold}.ml_monthly_family_features")

    # 1. Distributed Segment-Level Backtests via PySpark applyInPandas
    candidate_models = ["distributed_ridge", "distributed_rf_mae", "distributed_lgbm_l1"]
    backtest_dfs: list[DataFrame] = []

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

    # 2. Compute Scoreboard & Log Each Candidate to MLflow
    eval_pdf = spark.table(eval_table).toPandas()
    scoreboard_rows = []
    for model_name, grp in eval_pdf.groupby("model_name"):
        metrics = compute_forecast_metrics(grp["actual_net_mrc"], grp["predicted_net_mrc"])
        zero_or_neg = int((grp["predicted_net_mrc"] <= 0).sum())

        with mlflow.start_run(run_name=f"{model_name}_stationary_growth"):
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "target_transform": "mom_growth_rate",
                    "forecast_horizon_months": horizon,
                    "loss_metric": ml_cfg["loss_metric"],
                    "min_billing_floor_pct": min_floor_pct,
                    "enforce_non_negative_targets": enforce_non_neg,
                    "distributed_engine": "pyspark_applyInPandas",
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

    # Select the true overall lowest-WAPE champion across all evaluated candidates
    champion_model = str(scoreboard.iloc[0]["model_name"])
    print(f"[ML] Champion model selected by lowest WAPE: {champion_model}")

    # 3. Retrain Champion Model on Full History & Generate 6-Month Forward Forecast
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

    invalid_cnt = spark.table(forecast_table).filter(F.col("predicted_net_mrc") <= 0).count()
    if invalid_cnt > 0:
        raise ValueError(f"[ML Guardrail Failure] Found {invalid_cnt} non-positive forecasts in {forecast_table}")

    print(f"[ML] Wrote 6-month forward forecast table: {forecast_table} (all guardrails passed)")
    return scoreboard, champion_model