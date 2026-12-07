# Databricks notebook source
# MAGIC %md
# MAGIC # Part 2: Turn the stories into token ids
# MAGIC Thin driver. The logic is in `prepare_data.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC Tokenizes TinyStories with the Part 1 tokenizer and writes two flat files of token ids: `train.bin` and `val.bin`. Stories are separated by the end-of-text token.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions tokenizers python-dotenv

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings
import os

from dotenv import dotenv_values
from prepare_data import show_start_of_train, tokenize_to_file
from tokenizers import Tokenizer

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

tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
os.makedirs(settings["PRETRAIN_TOKEN_DIR"], exist_ok=True)

# COMMAND ----------

# DBTITLE 1,Tokenize the stories
max_tokens = int(settings["PRETRAIN_TOKENS"])  # 0 means all of the file
for name, text_path, limit in [
    ("val", settings["EVAL_TEXT"], 0),
    ("train", settings["PRETRAIN_TEXT"], max_tokens),
]:
    out_path = os.path.join(settings["PRETRAIN_TOKEN_DIR"], f"{name}.bin")
    stories, tokens = tokenize_to_file(tokenizer, text_path, out_path, limit)
    print(f"{name}: {stories:,} stories, {tokens:,} tokens -> {out_path}")

# COMMAND ----------

# DBTITLE 1,Look at the start of the training file
show_start_of_train(tokenizer, settings["PRETRAIN_TOKEN_DIR"])
