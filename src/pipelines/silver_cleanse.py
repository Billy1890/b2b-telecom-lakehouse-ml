from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F

from src.pipelines.bronze_ingest import load_config


def _assert_dq(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[Silver DQ Failure] {message}")


def cleanse_accounts(df: DataFrame) -> DataFrame:
    cleaned = (
        df.dropDuplicates(["account_id"])
        .withColumn("account_id", F.trim(F.col("account_id")))
        .withColumn("customer_segment", F.trim(F.col("customer_segment")))
        .withColumn("industry_vertical", F.trim(F.col("industry_vertical")))
        .withColumn("region", F.trim(F.col("region")))
        .withColumn("account_manager_id", F.trim(F.col("account_manager_id")))
        .withColumn("contract_start_month", F.to_date(F.col("contract_start_month")))
        .withColumn("contract_term_months", F.col("contract_term_months").cast("int"))
        .withColumn("base_discount_pct", F.col("base_discount_pct").cast("double"))
        .withColumn("_silver_processed_at", F.current_timestamp())
    )
    return cleaned


def cleanse_monthly_billing(df: DataFrame) -> DataFrame:
    cleaned = (
        df.withColumn("billing_month", F.trunc(F.to_date(F.col("billing_month")), "MM"))
        .withColumn("account_id", F.trim(F.col("account_id")))
        .withColumn("service_family", F.trim(F.col("service_family")))
        .withColumn("product_code", F.trim(F.col("product_code")))
        .withColumn("bandwidth_mbps", F.col("bandwidth_mbps").cast("int"))
        .withColumn("gross_mrc", F.round(F.col("gross_mrc").cast("double"), 2))
        .withColumn("discount_pct", F.round(F.col("discount_pct").cast("double"), 4))
        .withColumn("net_mrc", F.round(F.col("net_mrc").cast("double"), 2))
        .withColumn("voa", F.round(F.col("voa").cast("double"), 2))
        .withColumn("billing_record_type", F.upper(F.trim(F.col("billing_record_type"))))
        .withColumn("is_standard_billing", F.col("billing_record_type") == F.lit("STANDARD_BILLING"))
        .withColumn("is_credit_adjustment", F.col("billing_record_type") == F.lit("CREDIT_ADJUSTMENT"))
        .withColumn("is_retro_debit", F.col("billing_record_type") == F.lit("RETRO_DEBIT"))
        .withColumn(
            "recurring_net_mrc",
            F.when(F.col("is_standard_billing"), F.col("net_mrc")).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "adjustment_net_mrc",
            F.when(~F.col("is_standard_billing"), F.col("net_mrc")).otherwise(F.lit(0.0)),
        )
        .withColumn("_silver_processed_at", F.current_timestamp())
    )
    return cleaned


def cleanse_service_requests(df: DataFrame) -> DataFrame:
    status_norm = F.upper(F.trim(F.col("sr_status")))

    cleaned = (
        df.dropDuplicates(["sr_id"])
        .withColumn("sr_id", F.trim(F.col("sr_id")))
        .withColumn("account_id", F.trim(F.col("account_id")))
        .withColumn("created_date", F.to_date(F.col("created_date")))
        .withColumn("completed_date", F.to_date(F.col("completed_date")))
        .withColumn("event_month", F.trunc(F.col("created_date"), "MM"))
        .withColumn("sr_type", F.upper(F.trim(F.col("sr_type"))))
        .withColumn("mrc_delta", F.round(F.col("mrc_delta").cast("double"), 2))
        .withColumn(
            "sr_status_clean",
            F.when(status_norm.isin("COMPLETED", "COMPLETE"), F.lit("COMPLETED"))
            .when(status_norm == "CANCELLED", F.lit("CANCELLED"))
            .when(status_norm == "PENDING", F.lit("PENDING"))
            .when(status_norm == "REJECTED", F.lit("REJECTED"))
            .otherwise(F.lit("OTHER")),
        )
        .withColumn(
            "lifecycle_category",
            F.when(F.col("sr_type") == "NEW_INSTALL", F.lit("GROSS_ADD"))
            .when(F.col("sr_type").isin("UPGRADE_MIGRATION", "DOWNGRADE_MIGRATION"), F.lit("MIGRATION"))
            .when(F.col("sr_type") == "CANCELLATION", F.lit("CHURN"))
            .otherwise(F.lit("OTHER")),
        )
        .withColumn(
            "cycle_time_days",
            F.when(
                F.col("completed_date").isNotNull(),
                F.datediff(F.col("completed_date"), F.col("created_date")),
            ).otherwise(F.lit(None).cast("int")),
        )
        # Apply admin product-code exclusion strictly to migration classifications
        .withColumn(
            "is_excluded_admin_migration",
            (F.col("lifecycle_category") == F.lit("MIGRATION"))
            & (F.col("to_product_code") == F.lit("SVC_ADMIN_00")),
        )
        .withColumn(
            "is_valid_lifecycle_event",
            (F.col("sr_status_clean") == F.lit("COMPLETED"))
            & (~F.coalesce(F.col("is_excluded_admin_migration"), F.lit(False))),
        )
        .withColumn("_silver_processed_at", F.current_timestamp())
    )
    return cleaned


def run_silver_cleanse(
    spark: SparkSession,
    config_path: str | Path = "configs/pipeline_config.yaml",
) -> dict[str, int]:
    """Transform Bronze Delta tables into validated, standardized Silver Delta tables."""
    cfg = load_config(config_path)
    db_cfg = cfg["paths"]["databricks"]
    catalog = db_cfg["catalog"]
    bronze = f"{catalog}.{db_cfg['bronze_schema']}"
    silver = f"{catalog}.{db_cfg['silver_schema']}"

    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {silver}")

    accounts_df = cleanse_accounts(spark.table(f"{bronze}.accounts"))
    billing_df = cleanse_monthly_billing(spark.table(f"{bronze}.monthly_billing"))
    sr_df = cleanse_service_requests(spark.table(f"{bronze}.service_requests"))

    # Write Silver Delta tables
    outputs = {
        f"{silver}.accounts": accounts_df,
        f"{silver}.monthly_billing": billing_df,
        f"{silver}.service_requests": sr_df,
    }
    row_counts: dict[str, int] = {}
    for target_table, df in outputs.items():
        (
            df.write.format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(target_table)
        )
        cnt = spark.table(target_table).count()
        row_counts[target_table] = cnt
        print(f"[Silver] Wrote {target_table}: {cnt:,} rows")

    # Fail-fast Data Quality assertions
    s_acc = spark.table(f"{silver}.accounts")
    s_bill = spark.table(f"{silver}.monthly_billing")
    s_sr = spark.table(f"{silver}.service_requests")

    _assert_dq(s_acc.filter(F.col("account_id").isNull()).count() == 0, "Null account_id in silver.accounts")
    _assert_dq(s_bill.filter(F.col("billing_month").isNull()).count() == 0, "Null billing_month in silver.monthly_billing")
    _assert_dq(
        s_sr.count() == s_sr.select("sr_id").distinct().count(),
        "Duplicate sr_id remained in silver.service_requests",
    )
    _assert_dq(
        s_sr.filter((F.col("lifecycle_category") == "MIGRATION") & (F.col("to_product_code") == "SVC_ADMIN_00") & F.col("is_valid_lifecycle_event")).count() == 0,
        "Admin migration code SVC_ADMIN_00 leaked into valid migration events",
    )
    print("[Silver] All data quality assertions passed.")
    return row_counts