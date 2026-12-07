# Part 2: Pretraining

Code for part 2 of the blog series "Build Your Own Small LLM". It turns TinyStories into token ids with the Part 1 tokenizer, then trains a small GPT-2 style model from scratch to predict the next token.

The model is an existing architecture from the Hugging Face `transformers` library (`GPT2LMHeadModel`) with random starting weights. Only its size is chosen here. The training loop is written out in `train.py`: a bare-minimum loop that goes through the token file once.

The logic is in plain scripts that run on a laptop or VM. Each script has a thin Databricks notebook (`_nb`) that calls its functions, one cell per step.

## Run order

| Step | Script | Databricks notebook | What it does | Output |
|---|---|---|---|---|
| 1 | `prepare_data.py` | `prepare_data_nb.py` | Tokenizes the stories and writes flat files of token ids | `train.bin` and `val.bin` in `PRETRAIN_TOKEN_DIR` |
| 2 | `train.py` | `train_nb.py` | Trains for one epoch, logs to MLflow if `USE_MLFLOW` is true, prints sample stories, saves the model | `final/` in `CHECKPOINT_DIR/<PRETRAIN_RUN_NAME>` |
| 3 | `generate.py` | `generate_nb.py` | Continues a few story openings with the trained model | Generated stories |

Part 1 must be done first: these steps read the tokenizer from `TOKENIZER_PATH`. Use the same tokenizer file in every step. A different file gives gibberish with a normal-looking loss.

In `train.py`, `main()` holds the flow: build the model, load the token rows, make the optimizer, train, save. The notebook runs the same calls, one per cell.

There is no resume. If a run is interrupted, start it again.

## Run on a laptop or VM

Needs [uv](https://docs.astral.sh/uv/). Run from the repo root (one level up). First copy `config.example.env` to `config.env`, which the scripts read by default. To use another file, add `--config <file>`.

```
uv sync
uv run python part2_pretrain/prepare_data.py
uv run python part2_pretrain/train.py
uv run python part2_pretrain/generate.py
```

`train.py` uses a GPU if there is one (CUDA, then Apple MPS) and runs in bfloat16 only on CUDA. Without a GPU it only checks the code: set a tiny model (`PRETRAIN_N_LAYER`, `PRETRAIN_D_MODEL`, `PRETRAIN_BATCH_SIZE`) and `PRETRAIN_STOP_AT_STEP` to stop after a few steps. The full 280-million-token run needs a GPU.

For a quick check of the code, set `PRETRAIN_TEXT` to the validation file (`TinyStoriesV2-GPT4-valid.txt`, 21 MB). MLflow is not installed by default: leave `USE_MLFLOW=false` locally.

## Run on Databricks

1. Copy this folder into your workspace. The `_nb` files open as notebooks. The other `.py` files stay plain files that the notebooks import.
2. Put `config.databricks.env` in the folder above this one (if you haven't done it in step 1), with paths pointing to your volume.
3. Run `prepare_data_nb` on serverless compute. Run `train_nb` on Serverless GPU (one A10). Run `generate_nb` on either.

On Databricks the notebooks read `config.databricks.env` from the folder above the notebook. To use another file, set the `config_path` widget.

## Settings

| Setting | Meaning |
|---|---|
| `TOKENIZER_PATH` | The Part 1 tokenizer file |
| `PRETRAIN_TEXT`, `PRETRAIN_TOKENS` | Text file to tokenize, and where to stop (0 means all of it) |
| `EVAL_TEXT` | Text file for `val.bin`, stories the model never trains on |
| `PRETRAIN_TOKEN_DIR` | Where `train.bin` and `val.bin` go |
| `CONTEXT_LENGTH`, `PRETRAIN_N_LAYER`, `PRETRAIN_N_HEAD`, `PRETRAIN_D_MODEL` | Model size |
| `PRETRAIN_BATCH_SIZE` | Rows per training step |
| `PRETRAIN_LEARNING_RATE`, `PRETRAIN_WARMUP_STEPS` | Learning rate and the steps it takes to rise from 0 to that value |
| `PRETRAIN_EVAL_EVERY`, `PRETRAIN_EVAL_BATCHES` | Validation loss and a sample story every this many steps, averaged over this many batches |
| `PRETRAIN_STOP_AT_STEP` | Stop after this many steps (0 means one full epoch). For a quick check of the code |
| `USE_MLFLOW` | `true` logs the run to MLflow (Databricks). `false` only prints |
| `PRETRAIN_RUN_NAME` | Names the MLflow run and the output folder |
| `CHECKPOINT_DIR` | Where the finished model is saved |

Settings that start with `PRETRAIN_` belong to this part only. `TOKENIZER_PATH`, `EVAL_TEXT`, `CONTEXT_LENGTH`, `CHECKPOINT_DIR` and `USE_MLFLOW` are shared with the other parts, so they have no prefix.
