# Databricks notebook source
import sys
from pathlib import Path

repo_root = str(Path.cwd().parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

config_path = f"{repo_root}/configs/pipeline_config.yaml"

from src.pipelines.bronze_ingest import run_bronze_ingest
from src.pipelines.silver_cleanse import run_silver_cleanse
from src.pipelines.gold_features import run_gold_features

# COMMAND ----------

# 1. Bronze Ingestion (Unity Catalog Volume -> Delta)
bronze_counts = run_bronze_ingest(spark, config_path)

# COMMAND ----------

# 2. Silver Cleansing, Deduplication & Data Quality Assertions
silver_counts = run_silver_cleanse(spark, config_path)

# COMMAND ----------

# 3. Gold Star Schema (Power BI) & ML Feature Store
gold_counts = run_gold_features(spark, config_path)

# COMMAND ----------

# 4. Verification Preview: Gold ML Feature Table (latest 15 rows)
display(
    spark.table("workspace.b2b_gold.ml_monthly_family_features")
    .orderBy("billing_month", "service_family", ascending=[False, True])
    .limit(15)
)