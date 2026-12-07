# Databricks notebook source
# MAGIC %md
# MAGIC # Part 4: Score the answers
# MAGIC Thin driver. The logic is in `score.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC A reply that is the same as the reference answer is good. Anything else goes to a judge model.
# MAGIC
# MAGIC The `limit` widget defaults to 20: only the first 20 replies are scored, to test the pipeline. Set it to 0 for all replies.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions databricks-sdk python-dotenv

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings and inputs
import os

from dotenv import dotenv_values

from score import (
    load_inputs,
    make_ask_judge,
    print_results,
    score_all,
    show_failures,
)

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
dbutils.widgets.text(
    "limit", "20"
)  # 20 = score the first 20 replies (default). 0 = all replies.
limit = int(dbutils.widgets.get("limit")) or None

config_path = dbutils.widgets.get("config_path")
assert os.path.exists(config_path), f"Settings file not found: {config_path}"
settings = dotenv_values(config_path)
test_examples, answer_rows, generation_summary = load_inputs(settings)
print(f"{len(test_examples)} test examples, judge: {settings['EVAL_JUDGE_ENDPOINT']}")

# COMMAND ----------

# DBTITLE 1,Score the replies
rows = score_all(settings, test_examples, answer_rows, make_ask_judge(settings), limit)

# COMMAND ----------

# DBTITLE 1,Results
print_results(rows, generation_summary)

# COMMAND ----------

# DBTITLE 1,Failures
show_failures(rows)
