# Build your own small LLM

Code for the blog series "Build Your Own Small LLM". The series builds, pretrains and finetunes a small language model (under 30 million parameters) on TinyStories, then tests it. The core is plain PyTorch and Hugging Face libraries. The same code runs on a laptop or VM, and on Databricks.

The model is small and its answers are imperfect. The posts say so and show the failures.

## The series

| Part | Topic | Folder | In this repo |
|---|---|---|---|
| 0 | Overview | none | no code |
| 1 | Tokenizer | `part1_tokenizer` | yes |
| 2 | Pretraining | `part2_pretrain` | coming |
| 3 | Finetuning | `part3_finetune` | coming |
| 4 | Evaluation | `part4_evaluate` | coming |

Each part runs on its own and uses the output of the part before it. Each folder has its own README with the run order and settings.

## How the code is organised

- Logic is in plain Python scripts that run anywhere.
- Where a step needs Databricks-specific setup, a thin notebook next to it (the file ending in `_nb`) calls the same functions, one cell per step.
- All paths and settings are in one config file: `config.local.env` on a laptop or VM, `config.databricks.env` on Databricks. Both are made from `config.example.env`.

## Run on a laptop or VM

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. Run from the repo root.

1. Install the dependencies: `uv sync`.
2. Copy the settings: `cp config.example.env config.local.env`. Change the paths if you want.
3. Run the steps of a part in the order given in its README:

```
uv run python <part folder>/<step>.py
```

To use another settings file, add `--config <file>`.

## Run on Databricks

1. Create a Unity Catalog volume for the data.
2. Copy `config.example.env` to `config.databricks.env` and change every path to a `/Volumes/<catalog>/<schema>/<volume>/...` path.
3. Copy the part folders into your workspace. Put `config.databricks.env` in the workspace folder above them.
4. Open the `_nb` notebooks of a part and run them in the order given in its README. Use serverless compute, or Serverless GPU for training steps.

The notebooks read `config.databricks.env` from the folder above them. To use another file, set the `config_path` widget.

## Data

TinyStories is downloaded from Hugging Face (`roneneldan/TinyStories`) and is not stored in this repo. Its license is CDLA-Sharing-1.0. If you redistribute the data, or data derived from it, the license requires sharing it under the same terms.
