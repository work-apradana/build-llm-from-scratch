# Databricks notebook source
# MAGIC %md
# MAGIC # Part 1: Train the tokenizer
# MAGIC Thin driver. The logic is in `train_tokenizer.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC Trains a byte-level BPE tokenizer with the Hugging Face `tokenizers` library and saves it to `TOKENIZER_PATH`.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions tokenizers python-dotenv

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings
import os
import time

from dotenv import dotenv_values

from train_tokenizer import read_stories, save_tokenizer, show_example, train_bpe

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

# COMMAND ----------

# DBTITLE 1,Read the stories
stories = read_stories(
    settings["TOKENIZER_TRAIN_TEXT"], int(settings["TOKENIZER_TRAIN_CHARS"])
)
print(f"Training stories: {len(stories):,}")

# COMMAND ----------

# DBTITLE 1,Train the tokenizer
start = time.time()
tokenizer = train_bpe(stories, vocab_size=int(settings["VOCAB_SIZE"]))
print(f"Trained in {time.time() - start:.1f}s, vocab size {tokenizer.get_vocab_size()}")

# COMMAND ----------

# DBTITLE 1,Save the tokenizer
save_tokenizer(tokenizer, settings["TOKENIZER_PATH"])

# COMMAND ----------

# DBTITLE 1,Example
show_example(tokenizer)
