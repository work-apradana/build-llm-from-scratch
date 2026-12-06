# Databricks notebook source
# MAGIC %md
# MAGIC # Part 1: Download TinyStories
# MAGIC Thin driver. The logic is in `download_data.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC Downloads the train and validation files into `DATA_DIR`.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions huggingface_hub python-dotenv

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings
import os

from dotenv import dotenv_values

# The settings file is config.databricks.env, one folder above this notebook's folder. Change the widget to use another.
notebook_path = (
    dbutils.notebook.entry_point.getDbutils()
    .notebook()
    .getContext()
    .notebookPath()
    .get()
)
default_config_path = (
    f"/Workspace{os.path.dirname(os.path.dirname(notebook_path))}/config.databricks.env"
)
dbutils.widgets.text("config_path", default_config_path)
config_path = dbutils.widgets.get("config_path")
assert os.path.exists(config_path), f"Settings file not found: {config_path}"
settings = dotenv_values(config_path)

from download_data import download_data

# COMMAND ----------

# DBTITLE 1,Download
download_data(settings)
