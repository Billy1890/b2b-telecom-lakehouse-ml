from __future__ import annotations

import math
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window, functions as F

from src.pipelines.bronze_ingest import load_config


def build_dim_date(spark: SparkSession, start_date: str = "2023-01-01", end_date: str = "2027-06-30") -> DataFrame:
    """Contiguous daily calendar dimension required for Power BI time intelligence."""
    return (
        spark.sql(
            f"SELECT explode(sequence(to_date('{start_date}'), to_date('{end_date}'), interval 1 day)) AS full_date"
        )
        .withColumn("date_key", F.date_format(F.col("full_date"), "yyyyMMdd").cast("int"))
        .withColumn("month_date", F.trunc(F.col("full_date"), "MM"))
        .withColumn("month_key", F.date_format(F.col("full_date"), "yyyyMM").cast("int"))
        .withColumn("year", F.year(F.col("full_date")))
        .withColumn("quarter_num", F.quarter(F.col("full_date")))
        .withColumn("quarter_label", F.concat(F.lit("Q"), F.col("quarter_num"), F.lit(" "), F.col("year")))
        .withColumn("month_num", F.month(F.col("full_date")))
        .withColumn("month_name", F.date_format(F.col("full_date"), "MMM"))
        .withColumn("year_month", F.date_format(F.col("full_date"), "yyyy-MM"))
    )


def build_dim_account(silver_accounts: DataFrame) -> DataFrame:
    return silver_accounts.select(
        "account_id",
        "customer_segment",
        "industry_vertical",
        "region",
        "account_manager_id",
        "contract_start_month",
        "contract_term_months",
        "base_discount_pct",
        "initial_service_family",
    )


def build_dim_service(silver_billing: DataFrame) -> DataFrame:
    return (
        silver_billing.select("product_code", "service_family", "bandwidth_mbps")
        .dropDuplicates(["product_code"])
        .withColumn(
            "bandwidth_tier",
            F.when(F.col("bandwidth_mbps") < 100, F.lit("Sub-100M"))
            .when(F.col("bandwidth_mbps") < 500, F.lit("100M-499M"))
            .when(F.col("bandwidth_mbps") < 1000, F.lit("500M-999M"))
            .otherwise(F.lit("1G+")),
        )
    )


def build_fact_monthly_billing(silver_billing: DataFrame) -> DataFrame:
    """Account-month-product grain separating recurring run-rate from accounting adjustments."""
    return (
        silver_billing.groupBy("billing_month", "account_id", "service_family", "product_code")
        .agg(
            F.max("bandwidth_mbps").alias("bandwidth_mbps"),
            F.round(F.sum("gross_mrc"), 2).alias("total_gross_mrc"),
            F.round(F.sum("net_mrc"), 2).alias("total_net_mrc"),
            F.round(F.sum("recurring_net_mrc"), 2).alias("recurring_net_mrc"),
            F.round(F.sum("adjustment_net_mrc"), 2).alias("adjustment_net_mrc"),
            F.round(F.sum(F.when(F.col("is_credit_adjustment"), F.col("net_mrc")).otherwise(0.0)), 2).alias("credit_adjustment_mrc"),
            F.round(F.sum(F.when(F.col("is_retro_debit"), F.col("net_mrc")).otherwise(0.0)), 2).alias("retro_debit_mrc"),
            F.round(F.sum("voa"), 2).alias("total_voa"),
            F.round(F.avg(F.when(F.col("is_standard_billing"), F.col("discount_pct"))), 4).alias("effective_discount_pct"),
            F.max(F.when(F.col("is_standard_billing"), F.lit(1)).otherwise(F.lit(0))).alias("is_active_billing_flag"),
        )
        .withColumn("date_key", F.date_format(F.col("billing_month"), "yyyyMM").cast("int"))
    )


def build_fact_lifecycle_events(silver_sr: DataFrame) -> DataFrame:
    """Validated, completed lifecycle events (Gross Adds, Migrations, Churn)."""
    return (
        silver_sr.filter(F.col("is_valid_lifecycle_event"))
        .select(
            "sr_id",
            "account_id",
            "event_month",
            "created_date",
            "completed_date",
            "cycle_time_days",
            "sr_type",
            "lifecycle_category",
            "from_service_family",
            "to_service_family",
            "from_product_code",
            "to_product_code",
            "mrc_delta",
        )
        .withColumn("date_key", F.date_format(F.col("event_month"), "yyyyMM").cast("int"))
    )


def build_ml_monthly_family_features(
    fact_billing: DataFrame,
    fact_lifecycle: DataFrame,
) -> DataFrame:
    """
    Service-family x month feature table for distributed ML forecasting:
      - Recurring & total net MRC, active accounts, ARPU, adjustment ratio
      - Lifecycle inflow/outflow counts and MRC deltas (Gross Adds, Migrations, Churn)
      - Migration-aware family-share features across the portfolio
      - Autoregressive seasonal lags (t-1, t-2, t-3, t-6, t-12) and rolling statistics
    """
    # 1. Monthly billing KPIs per service family
    billing_agg = (
        fact_billing.groupBy("service_family", "billing_month")
        .agg(
            F.round(F.sum("total_net_mrc"), 2).alias("total_net_mrc"),
            F.round(F.sum("recurring_net_mrc"), 2).alias("recurring_net_mrc"),
            F.round(F.sum("adjustment_net_mrc"), 2).alias("adjustment_net_mrc"),
            F.round(F.sum("total_voa"), 2).alias("total_voa"),
            F.countDistinct(F.when(F.col("is_active_billing_flag") == 1, F.col("account_id"))).alias("active_accounts"),
            F.round(F.avg("effective_discount_pct"), 4).alias("avg_discount_pct"),
        )
        .withColumn(
            "arpu",
            F.when(F.col("active_accounts") > 0, F.round(F.col("recurring_net_mrc") / F.col("active_accounts"), 2)).otherwise(0.0),
        )
    )

    # 2. Lifecycle flows mapped accurately to destination (inflow) and source (outflow) families
    gross_adds = (
        fact_lifecycle.filter(F.col("lifecycle_category") == "GROSS_ADD")
        .groupBy(F.col("to_service_family").alias("service_family"), F.col("event_month").alias("billing_month"))
        .agg(
            F.count("*").alias("gross_add_count"),
            F.round(F.sum("mrc_delta"), 2).alias("gross_add_mrc"),
        )
    )

    churns = (
        fact_lifecycle.filter(F.col("lifecycle_category") == "CHURN")
        .groupBy(F.col("from_service_family").alias("service_family"), F.col("event_month").alias("billing_month"))
        .agg(
            F.count("*").alias("churn_count"),
            F.round(F.sum(F.abs(F.col("mrc_delta"))), 2).alias("churn_mrc"),
        )
    )

    mig_in = (
        fact_lifecycle.filter(F.col("lifecycle_category") == "MIGRATION")
        .groupBy(F.col("to_service_family").alias("service_family"), F.col("event_month").alias("billing_month"))
        .agg(
            F.count("*").alias("migration_in_count"),
            F.round(F.sum("mrc_delta"), 2).alias("migration_in_mrc_delta"),
        )
    )

    mig_out = (
        fact_lifecycle.filter(F.col("lifecycle_category") == "MIGRATION")
        .groupBy(F.col("from_service_family").alias("service_family"), F.col("event_month").alias("billing_month"))
        .agg(F.count("*").alias("migration_out_count"))
    )

    panel = (
        billing_agg.join(gross_adds, ["service_family", "billing_month"], "left")
        .join(churns, ["service_family", "billing_month"], "left")
        .join(mig_in, ["service_family", "billing_month"], "left")
        .join(mig_out, ["service_family", "billing_month"], "left")
        .fillna(
            {
                "gross_add_count": 0,
                "gross_add_mrc": 0.0,
                "churn_count": 0,
                "churn_mrc": 0.0,
                "migration_in_count": 0,
                "migration_in_mrc_delta": 0.0,
                "migration_out_count": 0,
            }
        )
        .withColumn("net_migration_count", F.col("migration_in_count") - F.col("migration_out_count"))
    )

    # 3. Migration-aware portfolio "family share" features
    month_win = Window.partitionBy("billing_month")
    panel = (
        panel.withColumn("portfolio_total_net_mrc", F.sum("total_net_mrc").over(month_win))
        .withColumn("portfolio_total_migrations", F.sum("migration_in_count").over(month_win))
        .withColumn(
            "family_revenue_share",
            F.round(F.col("total_net_mrc") / F.when(F.col("portfolio_total_net_mrc") > 0, F.col("portfolio_total_net_mrc")), 5),
        )
        .withColumn(
            "family_migration_in_share",
            F.coalesce(
                F.round(F.col("migration_in_count") / F.when(F.col("portfolio_total_migrations") > 0, F.col("portfolio_total_migrations")), 5),
                F.lit(0.0),
            ),
        )
        .withColumn(
            "family_migration_out_share",
            F.coalesce(
                F.round(F.col("migration_out_count") / F.when(F.col("portfolio_total_migrations") > 0, F.col("portfolio_total_migrations")), 5),
                F.lit(0.0),
            ),
        )
        .drop("portfolio_total_net_mrc", "portfolio_total_migrations")
    )

    # 4. Autoregressive seasonal lags, rolling windows, and calendar encodings
    fam_win = Window.partitionBy("service_family").orderBy("billing_month")
    roll_3m = fam_win.rowsBetween(-3, -1)
    roll_6m = fam_win.rowsBetween(-6, -1)

    features = (
        panel.withColumn("month_num", F.month("billing_month"))
        .withColumn("quarter_num", F.quarter("billing_month"))
        .withColumn("month_sin", F.round(F.sin(F.lit(2.0 * math.pi) * F.col("month_num") / F.lit(12.0)), 5))
        .withColumn("month_cos", F.round(F.cos(F.lit(2.0 * math.pi) * F.col("month_num") / F.lit(12.0)), 5))
        .withColumn("lag_1_net_mrc", F.lag("total_net_mrc", 1).over(fam_win))
        .withColumn("lag_2_net_mrc", F.lag("total_net_mrc", 2).over(fam_win))
        .withColumn("lag_3_net_mrc", F.lag("total_net_mrc", 3).over(fam_win))
        .withColumn("lag_6_net_mrc", F.lag("total_net_mrc", 6).over(fam_win))
        .withColumn("lag_12_net_mrc", F.lag("total_net_mrc", 12).over(fam_win))
        .withColumn("lag_1_family_share", F.lag("family_revenue_share", 1).over(fam_win))
        .withColumn("lag_1_net_migration_count", F.lag("net_migration_count", 1).over(fam_win))
        .withColumn("lag_1_churn_mrc", F.lag("churn_mrc", 1).over(fam_win))
        .withColumn("rolling_3m_mean_net_mrc", F.round(F.avg("total_net_mrc").over(roll_3m), 2))
        .withColumn("rolling_6m_std_net_mrc", F.round(F.stddev("total_net_mrc").over(roll_6m), 2))
        .withColumn("_gold_processed_at", F.current_timestamp())
    )

    return features


def run_gold_features(
    spark: SparkSession,
    config_path: str | Path = "configs/pipeline_config.yaml",
) -> dict[str, int]:
    """Build Gold Star Schema (Power BI) and ML Feature Store tables."""
    cfg = load_config(config_path)
    db_cfg = cfg["paths"]["databricks"]
    catalog = db_cfg["catalog"]
    silver = f"{catalog}.{db_cfg['silver_schema']}"
    gold = f"{catalog}.{db_cfg['gold_schema']}"

    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {gold}")

    s_accounts = spark.table(f"{silver}.accounts")
    s_billing = spark.table(f"{silver}.monthly_billing")
    s_sr = spark.table(f"{silver}.service_requests")

    dim_date = build_dim_date(spark)
    dim_account = build_dim_account(s_accounts)
    dim_service = build_dim_service(s_billing)
    fact_billing = build_fact_monthly_billing(s_billing)
    fact_lifecycle = build_fact_lifecycle_events(s_sr)
    ml_features = build_ml_monthly_family_features(fact_billing, fact_lifecycle)

    tables = {
        f"{gold}.dim_date": dim_date,
        f"{gold}.dim_account": dim_account,
        f"{gold}.dim_service": dim_service,
        f"{gold}.fact_monthly_billing": fact_billing,
        f"{gold}.fact_lifecycle_events": fact_lifecycle,
        f"{gold}.ml_monthly_family_features": ml_features,
    }

    row_counts: dict[str, int] = {}
    for target_table, df in tables.items():
        (
            df.write.format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(target_table)
        )
        cnt = spark.table(target_table).count()
        row_counts[target_table] = cnt
        print(f"[Gold] Wrote {target_table}: {cnt:,} rows")

    return row_counts