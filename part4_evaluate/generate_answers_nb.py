# Databricks notebook source
# MAGIC %md
# MAGIC # Part 4: Generate answers for the test set
# MAGIC Thin driver. The logic is in `generate_answers.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC Answers every test question with the final model, measures the test loss and saves the replies. `score_nb` reads them.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions tokenizers transformers python-dotenv

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings
import json
import os

import torch
from dotenv import dotenv_values
from tokenizers import Tokenizer

from generate_answers import (
    answer_with_model,
    final_model_dir,
    load_test_examples,
    save_results,
    show_sample_results,
)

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

assert torch.cuda.is_available(), "No GPU found. Run this notebook on Serverless GPU."
device = "cuda"
os.makedirs(settings["EVAL_DIR"], exist_ok=True)

tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
test_examples = load_test_examples(settings)
print(f"{len(test_examples)} test examples")

# COMMAND ----------

# DBTITLE 1,Answer every test question
results, summary = answer_with_model(
    final_model_dir(settings), test_examples, tokenizer, device
)
print(json.dumps(summary, indent=2))
save_results(settings, test_examples, results, summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ### How to read the summary above
# MAGIC - **stopped**: share of replies where the model wrote the end token by itself. 0.999 means almost every reply ended on its own. The rest ran until the length limit.
# MAGIC - **test_loss_***: average loss per answer token on the test stories (lower is better), split by question kind. `all` is the average over every answer token.
# MAGIC   - `answerable` is highest (0.53): the model has to pick the right words from the story.
# MAGIC   - `unanswerable` (0.23) and `off_topic` (0.14) are lower because refusals use a fixed sentence that is easy to predict.
# MAGIC - A low loss does not mean the reply is right. Whether the replies are correct is decided in `score_nb`.

# COMMAND ----------

# DBTITLE 1,Sample results
show_sample_results(settings, test_examples)
