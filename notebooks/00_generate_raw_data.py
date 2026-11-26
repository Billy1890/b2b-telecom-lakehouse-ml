# Databricks notebook source
import sys
from pathlib import Path

repo_root = str(Path.cwd().parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.generator.generate_b2b_data import run_generator

out_dir = run_generator(
    env="databricks",
    config_path=f"{repo_root}/configs/pipeline_config.yaml",
)

# Verify files landed in the Unity Catalog Volume
display(dbutils.fs.ls(str(out_dir)))