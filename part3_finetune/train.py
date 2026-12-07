"""Finetune the Part 2 base model on story questions and answers. The loss counts only the answer tokens.

Needs sft_train.jsonl from build_dataset.py (in SFT_DIR/full) and the base model at SFT_BASE_MODEL_DIR.

Local or VM:  python train.py                  (settings from config.env, or add --config <file>)
Databricks:   run train_nb.py on Serverless GPU, which calls the functions below.

On a laptop without a GPU this is only for checking the code: use a tiny base model and few examples.
"""

import argparse
import json
import os
import random
import time
from contextlib import nullcontext

import torch
from dotenv import dotenv_values
from template import encode_example, render
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup

KINDS = ["answerable", "unanswerable", "off_topic"]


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


def load_base_model(settings, device):
    model = GPT2LMHeadModel.from_pretrained(settings["SFT_BASE_MODEL_DIR"]).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Loaded {settings['SFT_BASE_MODEL_DIR']} ({parameter_count:,} parameters)")
    return model


def load_data(settings):
    """Return (train examples, validation examples, refusal sentences)."""
    path = os.path.join(settings["SFT_DIR"], "full", "sft_train.jsonl")
    all_examples = [json.loads(line) for line in open(path)]

    # Split by story, not by example: all questions about one story go to the same side.
    # story_id is the story's number in the file, so the first VALIDATION_STORIES stories become the validation set.
    validation_stories = int(settings["SFT_VALIDATION_STORIES"])
    val_examples = [e for e in all_examples if e["story_id"] < validation_stories]
    train_examples = [e for e in all_examples if e["story_id"] >= validation_stories]

    # Every refusal sentence in the data. Used to count how often the model refuses.
    refusals = {e["answer"] for e in all_examples if e["kind"] != "answerable"}
    batch_size = int(settings["SFT_BATCH_SIZE"])
    print(
        f"{len(train_examples):,} training examples, {len(val_examples):,} validation examples, "
        f"{len(train_examples) // batch_size} steps per epoch"
    )
    print(f"{len(refusals)} refusal sentences")
    return train_examples, val_examples, refusals


def make_batch(tokenizer, examples, device):
    """Turn examples into tensors. Every row is padded to the longest example in the batch.

    labels are the token ids the model is scored on. Prompt tokens and padding get -100, which the loss ignores,
    so only the answer (and the end-of-text token that follows it) is learned.
    """
    end_id = tokenizer.token_to_id("<|endoftext|>")
    encoded = [
        encode_example(tokenizer, e["story"], e["question"], e["answer"])
        for e in examples
    ]
    longest = max(len(ids) for ids, _ in encoded)
    input_ids = torch.full((len(encoded), longest), end_id)
    attention_mask = torch.zeros((len(encoded), longest), dtype=torch.long)
    labels = torch.full((len(encoded), longest), -100)
    for row, (ids, prompt_length) in enumerate(encoded):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        attention_mask[row, : len(ids)] = 1
        labels[row, prompt_length : len(ids)] = torch.tensor(ids[prompt_length:])
    return input_ids.to(device), attention_mask.to(device), labels.to(device)


def show_loss_mask(tokenizer, example):
    """Look at one example: the model is scored only on the tokens after the dashes."""
    ids, prompt_length = encode_example(
        tokenizer, example["story"], example["question"], example["answer"]
    )
    print(
        tokenizer.decode(ids[:prompt_length], skip_special_tokens=False),
        "\n--------- scored from here ---------\n",
        tokenizer.decode(ids[prompt_length:], skip_special_tokens=False),
    )


@torch.no_grad()
def validation_loss(model, tokenizer, val_examples, batch_size, device, autocast):
    """Average loss on the answer tokens of the validation examples. Lower is better."""
    model.eval()
    losses = []
    for start in range(0, len(val_examples), batch_size):
        input_ids, attention_mask, labels = make_batch(
            tokenizer, val_examples[start : start + batch_size], device
        )
        with autocast:
            losses.append(
                model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=labels
                ).loss.item()
            )
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def answer(model, tokenizer, example, device, autocast, max_new_tokens=40):
    """Return the model's answer to the example's question (greedy decoding)."""
    end_id = tokenizer.token_to_id("<|endoftext|>")
    model.eval()
    prompt_ids = tokenizer.encode(render(example["story"], example["question"])).ids
    ids = torch.tensor([prompt_ids], device=device)
    with autocast:
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=end_id,
            pad_token_id=end_id,
        )
    model.train()
    return tokenizer.decode(out[0][len(prompt_ids) :].tolist()).strip()


def refusal_rates(model, tokenizer, val_examples, refusals, device, autocast):
    """Share of validation questions, per kind, where the model answers with one of our refusal sentences."""
    rates = {}
    for kind in KINDS:
        replies = [
            answer(model, tokenizer, e, device, autocast)
            for e in val_examples
            if e["kind"] == kind
        ]
        rates[kind] = sum(reply in refusals for reply in replies) / len(replies)
    return rates


def show_samples(model, tokenizer, val_examples, title, device, autocast, per_kind=3):
    print(f"===== {title}")
    rng = random.Random(1)
    for kind in KINDS:
        for example in rng.sample(
            [e for e in val_examples if e["kind"] == kind], per_kind
        ):
            print(
                f"[{kind}] Q: {example['question']}\n   expected: {example['answer']}\n"
                f"   model:    {answer(model, tokenizer, example, device, autocast)}\n"
            )


def make_optimizer(model, settings, steps_per_epoch):
    """AdamW decides how far to move each weight. The scheduler raises the learning rate during warmup,
    then lowers it linearly to 0."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(settings["SFT_LEARNING_RATE"])
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(settings["SFT_WARMUP_STEPS"]),
        num_training_steps=steps_per_epoch * int(settings["SFT_EPOCHS"]),
    )
    return optimizer, scheduler


def train(
    model,
    tokenizer,
    train_examples,
    val_examples,
    refusals,
    optimizer,
    scheduler,
    settings,
    device,
):
    """The training loop. Logs to MLflow if USE_MLFLOW is true."""
    epochs = int(settings["SFT_EPOCHS"])
    batch_size = int(settings["SFT_BATCH_SIZE"])
    steps_per_epoch = len(train_examples) // batch_size
    run_name = settings["SFT_RUN_NAME"]
    autocast = make_autocast(device)
    tracker = get_tracker(settings)

    with tracker.start_run(run_name=run_name):
        tracker.log_params(
            {
                "base_model": settings["SFT_BASE_MODEL_DIR"],
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": settings["SFT_LEARNING_RATE"],
                "warmup_steps": settings["SFT_WARMUP_STEPS"],
                "train_examples": len(train_examples),
                "val_examples": len(val_examples),
            }
        )
        tracker.log_metric(
            "val_loss",
            validation_loss(
                model, tokenizer, val_examples, batch_size, device, autocast
            ),
            step=0,
        )  # the base model, before any finetuning

        model.train()
        started = time.time()
        for epoch in range(epochs):
            random.Random(epoch).shuffle(
                train_examples
            )  # a different order every epoch
            for step in range(steps_per_epoch):
                input_ids, attention_mask, labels = make_batch(
                    tokenizer,
                    train_examples[step * batch_size : (step + 1) * batch_size],
                    device,
                )

                with autocast:
                    loss = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    ).loss  # answer tokens only

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                global_step = epoch * steps_per_epoch + step + 1
                if global_step % 50 == 0:
                    print(
                        f"epoch {epoch + 1} step {step + 1:>4}/{steps_per_epoch} | loss {loss.item():.4f}"
                    )
                    tracker.log_metrics(
                        {
                            "train_loss": loss.item(),
                            "learning_rate": scheduler.get_last_lr()[0],
                        },
                        step=global_step,
                    )

            # End of each epoch: validation loss, how often the model refuses, and a saved copy of the model.
            val_loss = validation_loss(
                model, tokenizer, val_examples, batch_size, device, autocast
            )
            rates = refusal_rates(
                model, tokenizer, val_examples, refusals, device, autocast
            )
            print(
                f"--- epoch {epoch + 1} | validation loss {val_loss:.4f} | refused: "
                + ", ".join(f"{k} {v:.0%}" for k, v in rates.items())
            )
            tracker.log_metrics(
                {"val_loss": val_loss, **{f"refused_{k}": v for k, v in rates.items()}},
                step=global_step,
            )
            model.save_pretrained(
                os.path.join(settings["CHECKPOINT_DIR"], run_name, f"epoch_{epoch + 1}")
            )

        summary = f"Finetuned in {time.time() - started:.0f} s"
        if device == "cuda":
            summary += (
                f" | peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
            )
        print(summary)
    print(
        "Good looks like: answerable refused ~0%, unanswerable and off_topic refused ~100%."
    )


def save_model(model, settings):
    """Save the finished model, for Part 4 (evaluation). The epoch_N folders next to it are the copies saved during training."""
    save_dir = os.path.join(
        settings["CHECKPOINT_DIR"], settings["SFT_RUN_NAME"], "final"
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
    autocast = make_autocast(device)
    print("Device:", device)
    tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
    model = load_base_model(settings, device)

    train_examples, val_examples, refusals = load_data(settings)
    show_loss_mask(tokenizer, val_examples[0])
    show_samples(
        model,
        tokenizer,
        val_examples,
        "Before finetuning (the base model)",
        device,
        autocast,
    )

    steps_per_epoch = len(train_examples) // int(settings["SFT_BATCH_SIZE"])
    optimizer, scheduler = make_optimizer(model, settings, steps_per_epoch)
    train(
        model, tokenizer, train_examples, val_examples, refusals,
        optimizer, scheduler, settings, device,
    )  # fmt: skip

    show_samples(
        model, tokenizer, val_examples, "After finetuning", device, autocast, per_kind=5
    )
    save_model(model, settings)


if __name__ == "__main__":
    main()
