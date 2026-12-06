# Part 1: Tokenizer

Code for part 1 of the blog series "Build Your Own Small LLM". It trains a byte-level BPE tokenizer on TinyStories with the Hugging Face `tokenizers` library.

The logic is in plain scripts that run on a laptop or VM. Each script has a thin Databricks notebook (`_nb`) that calls its functions, one cell per step.

## Run order

| Step | Script | Databricks notebook | What it does | Output |
|---|---|---|---|---|
| 1 | `download_data.py` | `download_data_nb.py` | Downloads TinyStories (train and validation) | Two `.txt` files in `DATA_DIR` |
| 2 | `train_tokenizer.py` | `train_tokenizer_nb.py` | Reads stories, trains the tokenizer, saves it, shows one example | `tokenizer.json` at `TOKENIZER_PATH` |
| 3 | `test_tokenizer.py` | `test_tokenizer_nb.py` | Encodes sample texts to tokens and ids, then decodes them back | Tokens, ids and decoded text per sample |

Step 1 downloads about 2.3 GB. Steps 2 and 3 take seconds.

`play_with_tokenizer_nb.py` is an optional explainer notebook. It builds a word-level tokenizer by hand, then loads the pretrained `gpt2` tokenizer to show tokens, ids and vocabulary size. It reads no settings, so it has no script version. It runs as a plain script too (it needs network access to download `gpt2`).

In `train_tokenizer.py`, `main()` holds the flow (read stories, train, save, show an example). The functions it calls are `read_stories`, `train_bpe`, `save_tokenizer` and `show_example`. The notebook runs the same calls, one per cell.

## Run on a laptop or VM

Needs [uv](https://docs.astral.sh/uv/). Run from the repo root (one level up). First copy `config.example.env` to `config.local.env`, which the scripts read by default. To use another file, add `--config <file>`.

```
uv sync
uv run python part1_tokenizer/download_data.py
uv run python part1_tokenizer/train_tokenizer.py
uv run python part1_tokenizer/test_tokenizer.py
```

For a quick check of the code, set `TOKENIZER_TRAIN_TEXT` to the validation file (`TinyStoriesV2-GPT4-valid.txt`, 21 MB). Training overwrites the file at `TOKENIZER_PATH`, so point it somewhere else if you already have a tokenizer you want to keep.

## Run on Databricks

1. Copy this folder into your workspace. The `_nb` files open as notebooks. The other `.py` files stay plain files that the notebooks import.
2. Create a Unity Catalog volume for the data.
3. Copy `config.example.env` (repo root) to `config.databricks.env`, change its paths to your volume, and put it in the folder above this one.
4. Open each notebook, attach serverless compute, and run them in the order above.

On Databricks the notebooks read `config.databricks.env` from the folder above the notebook. To use another file, set the `config_path` widget.

## Settings

| Setting | Meaning |
|---|---|
| `DATA_DIR` | Where the downloaded text goes |
| `TOKENIZER_PATH` | Where the trained tokenizer is saved |
| `VOCAB_SIZE` | Vocabulary size for the saved tokenizer |
| `TOKENIZER_TRAIN_TEXT` | File used to train the tokenizer |
| `TOKENIZER_TRAIN_CHARS` | How many characters of it to use |

## Data

TinyStories is downloaded from Hugging Face (`roneneldan/TinyStories`) and is not stored in this repo. Its license is CDLA-Sharing-1.0. If you redistribute the data, or data derived from it, the license requires sharing it under the same terms.
