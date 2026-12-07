# Databricks notebook source
# MAGIC %md
# MAGIC # Part 3: Build the finetuning data
# MAGIC Thin driver. The logic is in `build_dataset.py` next to this notebook (the same code runs on a laptop or VM).
# MAGIC Haiku writes questions about each story. Rules write the refusal answers and the off-topic questions.
# MAGIC Output: `sft_train.jsonl` (for `train_nb`) and `eval.jsonl` (the test set, stories the model never saw).
# MAGIC
# MAGIC The `smoke` widget defaults to 1: a small batch (about 300 stories) to test the whole pipeline first. Set it to 0 for the full build.

# COMMAND ----------

# DBTITLE 1,Install packages
# MAGIC %pip install -q -U typing_extensions tokenizers python-dotenv databricks-sdk

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()  # load the upgraded packages

# COMMAND ----------

# DBTITLE 1,Settings
import os

from build_dataset import (
    build_examples,
    generate_replies,
    make_ask_model,
    output_dir_for,
    pick_stories,
    save_datasets,
    show_examples,
    story_counts,
)
from dotenv import dotenv_values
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

dbutils.widgets.dropdown(
    "smoke", "1", ["0", "1"]
)  # 1 = small batch for a quick test (default). 0 = the full build.
smoke = dbutils.widgets.get("smoke") == "1"

counts = story_counts(settings, smoke)
output_dir = output_dir_for(settings, smoke)
os.makedirs(output_dir, exist_ok=True)
tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
print("Output:", output_dir, "| stories:", counts)

# COMMAND ----------

# DBTITLE 1,Pick the stories
stories = pick_stories(settings, tokenizer, counts)
print({name: len(items) for name, items in stories.items()})
print("Example story:", stories["eval"][0][:300])

# COMMAND ----------

# DBTITLE 1,Ask Haiku for questions
ask_model = make_ask_model(settings)
workers = int(settings["SFT_WORKERS"])
replies = {
    split: generate_replies(split, stories[split], output_dir, ask_model, workers)
    for split in ["eval", "train"]  # test set first
}

# COMMAND ----------

# DBTITLE 1,Filter and build examples
from collections import Counter

datasets = {}
for split in ["train", "eval"]:
    examples, dropped = build_examples(
        split, stories[split], replies[split], tokenizer, settings
    )
    datasets[split] = examples
    print(
        f"\n{split}: {len(examples)} examples {dict(Counter(e['kind'] for e in examples))}"
    )
    print("removed by each check:", dict(dropped))

# COMMAND ----------

# DBTITLE 1,Save
save_datasets(datasets, output_dir)

# COMMAND ----------

# DBTITLE 1,Read some examples
show_examples(datasets)
