"""Pretrain a small GPT-2 style model from scratch on the token files from prepare_data.py.

A bare-minimum loop: it reads train.bin once, from start to end (one epoch).

Local or VM:  python train.py                  (settings from config.env, or add --config <file>)
Databricks:   run train_nb.py on Serverless GPU, which calls the functions below.

On a laptop without a GPU this is only for checking the code: use a tiny model and PRETRAIN_STOP_AT_STEP.
"""

import argparse
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
from dotenv import dotenv_values
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel, get_linear_schedule_with_warmup


def _pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_autocast(device):
    """Do the math in bfloat16 on a GPU (faster, less memory). The weights themselves stay in 32-bit.
    On other devices this does nothing."""
    return torch.autocast(
        device_type="cuda" if device == "cuda" else "cpu",
        dtype=torch.bfloat16,
        enabled=device == "cuda",
    )


class _NoTracking:
    """Stands in for mlflow when USE_MLFLOW is false: every call does nothing."""

    def start_run(self, **kwargs):
        return nullcontext()

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def get_tracker(settings):
    """The mlflow module if USE_MLFLOW is true, otherwise an object that ignores every call."""
    if settings["USE_MLFLOW"].lower() == "true":
        import mlflow

        return mlflow
    return _NoTracking()


def build_model(settings, tokenizer, device):
    """An existing architecture from the transformers library (GPT-2), with random weights. We only choose its size."""
    end_id = tokenizer.token_to_id("<|endoftext|>")
    model_config = GPT2Config(
        vocab_size=tokenizer.get_vocab_size(),
        n_positions=int(settings["CONTEXT_LENGTH"]),
        n_layer=int(settings["PRETRAIN_N_LAYER"]),
        n_head=int(settings["PRETRAIN_N_HEAD"]),
        n_embd=int(settings["PRETRAIN_D_MODEL"]),
        resid_pdrop=0.0,  # no dropout: there is plenty of data for a model this small
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        bos_token_id=end_id,
        eos_token_id=end_id,
    )
    model = GPT2LMHeadModel(model_config).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


def load_rows(path, context_length):
    """A token file is one long list of token ids. Cut it into rows of context_length tokens
    (a leftover partial row is dropped). The file is read from disk as needed."""
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    row_count = len(tokens) // context_length
    print(f"{path}: {len(tokens):,} tokens, {row_count:,} rows")
    return tokens[: row_count * context_length].reshape(row_count, context_length)


def count_steps(settings, rows):
    """Steps for one epoch. PRETRAIN_STOP_AT_STEP above 0 stops earlier, for a quick check of the code."""
    steps = len(rows) // int(settings["PRETRAIN_BATCH_SIZE"])
    stop_at_step = int(settings["PRETRAIN_STOP_AT_STEP"])
    return min(steps, stop_at_step) if stop_at_step else steps


def make_optimizer(model, settings, steps):
    """AdamW decides how far to move each weight. The scheduler raises the learning rate during warmup,
    then lowers it linearly to 0."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(settings["PRETRAIN_LEARNING_RATE"])
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(settings["PRETRAIN_WARMUP_STEPS"]),
        num_training_steps=steps,
    )
    return optimizer, scheduler


@torch.no_grad()
def validation_loss(model, val_rows, settings, device, autocast):
    """Return the average loss on a fixed set of validation rows. Lower is better."""
    batch_size = int(settings["PRETRAIN_BATCH_SIZE"])
    eval_batches = int(settings["PRETRAIN_EVAL_BATCHES"])
    assert len(val_rows) >= eval_batches * batch_size, (
        "val.bin is too small for PRETRAIN_EVAL_BATCHES * PRETRAIN_BATCH_SIZE rows"
    )
    model.eval()
    losses = []
    for i in range(eval_batches):
        batch = torch.from_numpy(
            val_rows[i * batch_size : (i + 1) * batch_size].astype(np.int64)
        ).to(device)
        with autocast:
            losses.append(model(input_ids=batch, labels=batch).loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sample_story(
    model, tokenizer, device, autocast, prompt="Once upon a time", max_new_tokens=150
):
    """Let the model continue the prompt and return the text."""
    end_id = tokenizer.token_to_id("<|endoftext|>")
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)
    with autocast:
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_k=40,
            eos_token_id=end_id,
            pad_token_id=end_id,
        )
    model.train()
    return tokenizer.decode(out[0].tolist())


def train(
    model, tokenizer, rows, val_rows, optimizer, scheduler, steps, settings, device
):
    """The training loop. Logs to MLflow if USE_MLFLOW is true."""
    batch_size = int(settings["PRETRAIN_BATCH_SIZE"])
    eval_every = int(settings["PRETRAIN_EVAL_EVERY"])
    autocast = make_autocast(device)
    tracker = get_tracker(settings)

    with tracker.start_run(run_name=settings["PRETRAIN_RUN_NAME"]):
        tracker.log_params(
            {
                "n_layer": settings["PRETRAIN_N_LAYER"],
                "n_head": settings["PRETRAIN_N_HEAD"],
                "d_model": settings["PRETRAIN_D_MODEL"],
                "context_length": settings["CONTEXT_LENGTH"],
                "batch_size": batch_size,
                "steps": steps,
                "learning_rate": settings["PRETRAIN_LEARNING_RATE"],
                "warmup_steps": settings["PRETRAIN_WARMUP_STEPS"],
                "parameters": sum(p.numel() for p in model.parameters()),
            }
        )

        model.train()
        started = time.time()
        for step in range(steps):
            if step % eval_every == 0:
                val_loss = validation_loss(model, val_rows, settings, device, autocast)
                text = sample_story(model, tokenizer, device, autocast)
                print(f"step {step:>5} | validation loss {val_loss:.4f}")
                print("Sample:", text.replace("\n", " "), "\n")
                tracker.log_metric("val_loss", val_loss, step=step)
                tracker.log_text(text, f"samples/step_{step:05d}.txt")

            batch = torch.from_numpy(
                rows[step * batch_size : (step + 1) * batch_size].astype(np.int64)
            ).to(device)

            with autocast:
                loss = model(
                    input_ids=batch, labels=batch
                ).loss  # each token is scored on predicting the next one

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            if step % 100 == 0:
                print(f"step {step:>5} / {steps} | loss {loss.item():.4f}")
                tracker.log_metrics(
                    {
                        "train_loss": loss.item(),
                        "learning_rate": scheduler.get_last_lr()[0],
                    },
                    step=step,
                )

        # After the last step: one more validation loss and sample story.
        val_loss = validation_loss(model, val_rows, settings, device, autocast)
        text = sample_story(model, tokenizer, device, autocast)
        print(f"final validation loss {val_loss:.4f}")
        print("Sample:", text.replace("\n", " "))
        tracker.log_metric("val_loss", val_loss, step=steps)
        tracker.log_text(text, "samples/final.txt")

        seconds = time.time() - started
        print(
            f"{steps:,} steps in {seconds:.0f} s, {steps * batch_size * rows.shape[1] / seconds:,.0f} tokens per second (includes evaluation time)"
        )
        if device == "cuda":
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


def save_model(model, settings):
    """Save the finished model, for generating text and for finetuning in Part 3.
    This is not a checkpoint to resume training from."""
    save_dir = os.path.join(
        settings["CHECKPOINT_DIR"], settings["PRETRAIN_RUN_NAME"], "final"
    )
    model.save_pretrained(save_dir)  # reload later with GPT2LMHeadModel.from_pretrained
    print("Saved", save_dir)
    return save_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default="config.env",
        help="KEY=VALUE settings file (default: config.env in the current folder)",
    )
    args = parser.parse_args()
    assert os.path.exists(args.config), (
        f"Settings file not found: {args.config}. Run from the repo root, or pass --config."
    )
    settings = dotenv_values(args.config)

    device = _pick_device()
    print("Device:", device)
    tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
    model = build_model(settings, tokenizer, device)

    context_length = int(settings["CONTEXT_LENGTH"])
    rows = load_rows(
        os.path.join(settings["PRETRAIN_TOKEN_DIR"], "train.bin"), context_length
    )
    val_rows = load_rows(
        os.path.join(settings["PRETRAIN_TOKEN_DIR"], "val.bin"), context_length
    )
    steps = count_steps(settings, rows)
    print(f"{steps:,} steps")

    optimizer, scheduler = make_optimizer(model, settings, steps)
    train(
        model, tokenizer, rows, val_rows, optimizer, scheduler, steps, settings, device
    )
    save_model(model, settings)


if __name__ == "__main__":
    main()
