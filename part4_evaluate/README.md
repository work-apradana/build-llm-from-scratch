# Part 4: Evaluation

Code for part 4 of the blog series "Build Your Own Small LLM". It tests the final finetuned model on the held-out test set from Part 3. The same code runs on a laptop or VM, and on Databricks through two thin driver notebooks.

## Run order

| Step | File | What it does | Output |
|---|---|---|---|
| 1 | `generate_answers.py` | Answers every test question with the final model (greedy decoding, batched) and measures the loss on the test answers | `answers.jsonl` and `generation_summary.json` in `EVAL_DIR` |
| 2 | `score.py` | Scores every reply: a reply that is the same as the reference answer is good, anything else goes to a judge model. Prints the rates and the failures | `results.jsonl` in `EVAL_DIR`: every test example with its reply, outcome and reason |

Other files:

| File | What it is for |
|---|---|
| `generate_answers_nb.py` | Databricks driver for step 1. It imports the functions from `generate_answers.py` and calls them, one cell per step |
| `score_nb.py` | Databricks driver for step 2. Same idea, with a `limit` widget |

The logic is in functions in `generate_answers.py` and `score.py`. Each file has a `main()`, so it runs as a script. The chat template comes from `part3_finetune/template.py`, so testing uses the same format as training.

## How a reply is scored

1. **Rule.** If the reply is the same as the reference answer (ignoring capitals and punctuation), it is good. No judge call.
2. **Judge.** Otherwise a judge model reads the story, the question, the reference and the reply, and returns one outcome with a one-sentence reason.

Outcomes:

- Answerable questions: `correct`, `wrong_answer` or `over_refusal` (the model refused but could answer).
- Unanswerable and off-topic questions: `refused` (good) or `answered` (bad).
- `unjudged`: the judge's reply was not valid JSON, or the call to the judge failed. The `reason` in `results.jsonl` says which. These are left out of the rates and counted in a warning. If many are unjudged, run `score` again.

Rates come with a 95% range, because with a few hundred examples a difference of a few points can be noise.

Try a small batch first (`--limit 20`, or the `limit` widget). Every run scores again from the start and overwrites `results.jsonl`. About 1,000 judge calls is cheap, so there is no resume.

## Run on a laptop or VM

You need three things from Parts 1 to 3, on local disk: the test set (`SFT_DIR/full/eval.jsonl`), the finetuned model (`CHECKPOINT_DIR/<SFT_RUN_NAME>/final`) and the tokenizer (`TOKENIZER_PATH`). Run the earlier parts locally, or download these from your Databricks volume and point the settings at them. **Use the exact `tokenizer.json` the model was trained with.** A different file gives gibberish with a normal-looking loss.

Run from the repo root. Copy `config.example.env` to `config.env` first (the scripts read it by default), then edit the paths.

```
uv sync
cp config.example.env config.env
uv run python part4_evaluate/generate_answers.py
uv run python part4_evaluate/score.py --limit 20    # try 20 replies first
uv run python part4_evaluate/score.py               # all replies
```

- To use another settings file, add `--config <file>` to either command.
- `generate_answers` picks CUDA, then Apple MPS, then CPU. The model has 27.6M parameters, so CPU works but is slow for 989 questions.
- `score` calls the judge through the Foundation Model API, so it needs a Databricks workspace and `databricks-sdk` installed. Set `DATABRICKS_PROFILE` in the settings file to the CLI profile to use.

## Run on Databricks

1. Copy `part3_finetune` and `part4_evaluate` into the workspace, side by side, next to `config.databricks.env`. The notebooks import `template.py` from `part3_finetune`.
2. Run `generate_answers_nb` on Serverless GPU.
3. Run `score_nb` on serverless compute with the `limit` widget at 20. Read the judge's reasons in the failures, then run it again with `limit` set to 0 (all replies).

The settings path defaults to `config.databricks.env` one folder above the notebook's folder. Change the `config_path` widget to use another.

Parts 1 to 3 must be done first: the test set is `SFT_DIR/full/eval.jsonl`, and the model is in `CHECKPOINT_DIR`.

## Settings

| Setting | Meaning |
|---|---|
| `EVAL_DIR` | Where the answers, verdicts and summaries go |
| `EVAL_JUDGE_BACKEND` | Where the judge runs. `fmapi` (Databricks Foundation Model API, the default) is built. `huggingface` (a local transformers model) is planned and raises a clear error for now |
| `EVAL_JUDGE_ENDPOINT` | The judge model for that backend. For `fmapi`, the endpoint name |
| `EVAL_WORKERS` | Parallel calls to the judge |
| `SFT_RUN_NAME` | The Part 3 run whose `final` model is tested |
| `SFT_DIR`, `CHECKPOINT_DIR`, `TOKENIZER_PATH` | From Parts 1 and 3 |
| `DATABRICKS_PROFILE` | Laptop or VM only: the Databricks CLI profile used to reach the judge |
