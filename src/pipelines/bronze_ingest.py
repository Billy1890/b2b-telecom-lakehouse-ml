from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pyspark.sql import SparkSession, functions as F


def load_config(config_path: str | Path = "configs/pipeline_config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_bronze_ingest(
    spark: SparkSession,
    config_path: str | Path = "configs/pipeline_config.yaml",
) -> dict[str, int]:
    """Ingest raw Parquet files from Unity Catalog Volume into Bronze Delta tables."""
    cfg = load_config(config_path)
    db_cfg = cfg["paths"]["databricks"]
    catalog = db_cfg["catalog"]
    raw_volume = db_cfg["raw_volume"]
    bronze_schema = db_cfg["bronze_schema"]

    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{bronze_schema}")

    sources = {
        "accounts": f"{raw_volume}/raw_accounts.parquet",
        "monthly_billing": f"{raw_volume}/raw_monthly_billing.parquet",
        "service_requests": f"{raw_volume}/raw_service_requests.parquet",
    }

    row_counts: dict[str, int] = {}
    for table_name, file_path in sources.items():
        target_table = f"{catalog}.{bronze_schema}.{table_name}"
        df = (
            spark.read.parquet(file_path)
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.lit(file_path))
        )

        (
            df.write.format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(target_table)
        )

        cnt = spark.table(target_table).count()
        row_counts[target_table] = cnt
        print(f"[Bronze] Wrote {target_table}: {cnt:,} rows")

    return row_counts