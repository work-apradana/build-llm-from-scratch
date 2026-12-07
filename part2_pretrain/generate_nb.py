# Databricks notebook source
# MAGIC %md
# MAGIC # Part 2: Generate stories
# MAGIC Thin driver. The logic is in `generate.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC Loads the model in `final/` and continues a few story openings. Change `prompts`, `temperature` and `top_k` and run the last cell again.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions tokenizers transformers python-dotenv

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings and model
import os

import torch
from dotenv import dotenv_values
from generate import final_model_dir, generate_stories
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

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

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
model = GPT2LMHeadModel.from_pretrained(final_model_dir(settings)).to(device).eval()

# COMMAND ----------

# DBTITLE 1,Generate
prompts = [
    "Once upon a time",
    "One day, a little girl named Mia",
    "Tom had a red ball. He",
]
temperature, top_k = 0.8, 40

for story in generate_stories(model, tokenizer, prompts, device, temperature, top_k):
    print(story, "\n" + "-" * 60)
