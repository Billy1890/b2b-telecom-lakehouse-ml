# Databricks notebook source
%pip install -q lightgbm

# COMMAND ----------

import sys
from pathlib import Path

repo_root = str(Path.cwd().parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

config_path = f"{repo_root}/configs/pipeline_config.yaml"

from src.ml.distributed_forecast import run_distributed_forecasting

scoreboard, champion_model = run_distributed_forecasting(spark, config_path)
print(f"\nChampion Model: {champion_model}")
display(scoreboard)

# COMMAND ----------

# Inspect 6-Month Forward Revenue Forecast (Nov 2026 - Apr 2027)
display(
    spark.table("workspace.b2b_gold.fact_revenue_forecast")
    .orderBy("service_family", "billing_month")
)

# COMMAND ----------

# Inspect Backtest Accuracy by Service Family & Model
display(
    spark.sql("""
        SELECT
            model_name,
            service_family,
            ROUND(AVG(abs_error), 2) AS mae,
            ROUND(SUM(abs_error) / SUM(actual_net_mrc) * 100, 2) AS wape_pct
        FROM workspace.b2b_gold.ml_backtest_evaluation
        GROUP BY model_name, service_family
        ORDER BY service_family, wape_pct ASC
    """)
)