# Databricks notebook source
# MAGIC %md
# MAGIC # Part 3: Finetune the model
# MAGIC Thin driver. The logic is in `train.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC Trains the base model from Part 2 on story questions and answers. The loss counts only the answer tokens.
# MAGIC Needs `sft_train.jsonl` from `build_dataset_nb`. Run it on Serverless GPU.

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
    load_base_model,
    load_data,
    make_autocast,
    make_optimizer,
    save_model,
    show_loss_mask,
    show_samples,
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
autocast = make_autocast(device)

# COMMAND ----------

# DBTITLE 1,Load the base model
tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
model = load_base_model(settings, device)

# COMMAND ----------

# DBTITLE 1,Data
train_examples, val_examples, refusals = load_data(settings)

# COMMAND ----------

# DBTITLE 1,The loss mask
show_loss_mask(tokenizer, val_examples[0])

# COMMAND ----------

# DBTITLE 1,Before finetuning
show_samples(
    model,
    tokenizer,
    val_examples,
    "Before finetuning (the base model)",
    device,
    autocast,
)

# COMMAND ----------

# DBTITLE 1,Optimizer
steps_per_epoch = len(train_examples) // int(settings["SFT_BATCH_SIZE"])
optimizer, scheduler = make_optimizer(model, settings, steps_per_epoch)

# COMMAND ----------

# DBTITLE 1,Training loop
train(
    model,
    tokenizer,
    train_examples,
    val_examples,
    refusals,
    optimizer,
    scheduler,
    settings,
    device,
)

# COMMAND ----------

# DBTITLE 1,After finetuning
show_samples(
    model, tokenizer, val_examples, "After finetuning", device, autocast, per_kind=5
)

# COMMAND ----------

# DBTITLE 1,Save model
save_model(model, settings)
