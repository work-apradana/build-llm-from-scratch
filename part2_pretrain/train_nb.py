# Databricks notebook source
# MAGIC %md
# MAGIC # Part 2: Pretrain the model
# MAGIC Thin driver. The logic is in `train.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC A bare-minimum training loop. It reads `train.bin` once, from start to end. Run it on Serverless GPU.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions tokenizers transformers python-dotenv

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings
import os

import torch
from dotenv import dotenv_values
from tokenizers import Tokenizer
from train import (
    build_model,
    count_steps,
    load_rows,
    make_optimizer,
    save_model,
    train,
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

# COMMAND ----------

# DBTITLE 1,Model
# Tokenizer from Part 1. We only need its vocabulary size and the end-of-text id.
tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
model = build_model(settings, tokenizer, device)

# COMMAND ----------

# DBTITLE 1,Data
# train.bin is one long list of token ids, cut into rows of CONTEXT_LENGTH tokens and used once, in file order.
# val.bin holds stories the model never trains on.
context_length = int(settings["CONTEXT_LENGTH"])
rows = load_rows(
    os.path.join(settings["PRETRAIN_TOKEN_DIR"], "train.bin"), context_length
)
val_rows = load_rows(
    os.path.join(settings["PRETRAIN_TOKEN_DIR"], "val.bin"), context_length
)
steps = count_steps(settings, rows)
print(f"{steps:,} steps for one epoch")

# COMMAND ----------

# DBTITLE 1,Optimizer
optimizer, scheduler = make_optimizer(model, settings, steps)

# COMMAND ----------

# DBTITLE 1,Training loop
train(model, tokenizer, rows, val_rows, optimizer, scheduler, steps, settings, device)

# COMMAND ----------

# DBTITLE 1,Save model
save_model(model, settings)
