# Part 3: Finetuning

Code for part 3 of the blog series "Build Your Own Small LLM". It builds a question and answer dataset from TinyStories, then finetunes the Part 2 base model to answer questions about a story, and to refuse questions the story does not answer or that are not about the story.

The logic is in plain scripts that run on a laptop or VM. Each script has a thin Databricks notebook (`_nb`) that calls its functions, one cell per step.

## Run order

| Step | Script | Databricks notebook | What it does | Output |
|---|---|---|---|---|
| 1 | `build_dataset.py` | `build_dataset_nb.py` | Picks stories, asks a model for questions, adds refusals and off-topic questions, filters | `sft_train.jsonl` and `eval.jsonl` in `SFT_DIR/full` |
| 2 | `train.py` | `train_nb.py` | Finetunes the base model on `sft_train.jsonl`, with the loss on answer tokens only | `final` model and one `epoch_N` copy per epoch in `CHECKPOINT_DIR/<SFT_RUN_NAME>/`, plus an MLflow run if `USE_MLFLOW` is true |

`template.py` holds the chat template, the refusal wording and the off-topic questions. Both steps use it. Training and testing must use the same format.

`build_dataset` first builds a small batch (300 training stories, 100 test stories) into `SFT_DIR/smoke`, to test the pipeline cheaply. Add `--full` (or set the `smoke` widget to 0) for the full build into `SFT_DIR/full`, which `train` reads.

`build_dataset` saves each reply as it arrives, in a new file for every run. If it stops, run it again and it asks only for the stories it has not done. Do not append to a file on a volume: it fails with `Errno 29 Illegal seek`.

Parts 1 and 2 must be done first: `build_dataset` uses the tokenizer, and `train` loads the base model from `SFT_BASE_MODEL_DIR`.

## Run on a laptop or VM

Needs [uv](https://docs.astral.sh/uv/). Run from the repo root (one level up). First copy `config.example.env` to `config.env`, which the scripts read by default. To use another file, add `--config <file>`.

```
uv sync
uv run python part3_finetune/build_dataset.py            # small batch first
uv run python part3_finetune/build_dataset.py --full
uv run python part3_finetune/train.py
```

- `build_dataset` asks a model on the Foundation Model API, so it needs a Databricks workspace and `databricks-sdk` installed. Set `DATABRICKS_PROFILE` in the settings file to the CLI profile to use.
- `train` uses a GPU if there is one (CUDA, then Apple MPS) and runs in bfloat16 only on CUDA. Without a GPU it only checks the code, with a tiny base model and few examples.
- Leave `USE_MLFLOW=false` locally.

## Run on Databricks

1. Copy this folder into your workspace. The `_nb` files open as notebooks. The other `.py` files stay plain files that the notebooks import.
2. Put `config.databricks.env` in the folder above this one.
3. Run `build_dataset_nb` on serverless compute. Run `train_nb` on Serverless GPU (one A10).

On Databricks the notebooks read `config.databricks.env` from the folder above the notebook. To use another file, set the `config_path` widget.

## Settings

| Setting | Meaning |
|---|---|
| `SFT_DIR` | Where the data goes (`full/` and `smoke/` inside) |
| `SFT_MODEL_ENDPOINT` | Foundation Model API endpoint that writes the questions |
| `SFT_TRAIN_STORIES`, `SFT_EVAL_STORIES` | Number of stories for training and for the test set |
| `SFT_ANSWERABLE_PER_STORY` | Answerable questions per story (each story also gets 1 unanswerable and 1 off-topic) |
| `SFT_WORKERS` | Parallel calls to the endpoint |
| `SFT_SEED` | Random seed for picking stories and refusal wording |
| `SFT_TRAIN_START_FRACTION` | Where in the training file to read stories (0.75 = the unread end) |
| `PRETRAIN_TEXT`, `EVAL_TEXT` | Text files the stories are picked from (training stories, test stories). They must be different files, or test stories leak into training |
| `DATABRICKS_PROFILE` | Laptop or VM only: the Databricks CLI profile used to reach the endpoint |
| `SFT_BASE_MODEL_DIR` | The Part 2 model that is finetuned |
| `SFT_EPOCHS`, `SFT_BATCH_SIZE` | Passes over the training examples, and examples per step |
| `SFT_LEARNING_RATE`, `SFT_WARMUP_STEPS` | Learning rate (lower than in pretraining) and the steps it takes to rise from 0 to that value |
| `SFT_VALIDATION_STORIES` | Training stories kept aside to watch the loss. The test set is not touched until Part 4 |
| `SFT_RUN_NAME` | Names the MLflow run and the output folder |
| `CHECKPOINT_DIR` | Where the finetuned model is saved |
| `USE_MLFLOW` | `true` logs the run to MLflow (Databricks). `false` only prints |
