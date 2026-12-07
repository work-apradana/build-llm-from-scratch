"""Answer every test question with the finetuned model and save the replies.

Local or VM:  python generate_answers.py           (settings from config.env, or add --config <file>)
Databricks:   run generate_answers_nb.py, which calls the functions below.

Uses the chat template from part3_finetune/template.py, so testing matches training.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from dotenv import dotenv_values
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

sys.path.append(str(Path(__file__).resolve().parent.parent / "part3_finetune"))

from template import encode_example, render


@torch.no_grad()
def _generate_replies(
    model, tokenizer, examples, device, batch_size=32, max_new_tokens=40
):
    """Greedy answer for every example, in the same order as `examples`.

    Returns a list of {"reply", "stopped"}. `stopped` is True if the model wrote <|endoftext|>
    by itself. A model that never stops is a failure that the reply text alone can hide.
    Prompts are sorted by length and padded on the left, so a batch wastes little work.
    """
    end_id = tokenizer.token_to_id("<|endoftext|>")
    prompts = [
        tokenizer.encode(render(e["story"], e["question"])).ids for e in examples
    ]
    order = sorted(range(len(examples)), key=lambda i: len(prompts[i]))
    results = [None] * len(examples)
    model.eval()
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        longest = max(len(prompts[i]) for i in batch)
        room = (
            model.config.n_positions - longest
        )  # the model cannot go past its context window
        assert room > 0, f"prompt of {longest} tokens leaves no room to answer"
        input_ids = torch.full((len(batch), longest), end_id)
        attention_mask = torch.zeros((len(batch), longest), dtype=torch.long)
        for row, i in enumerate(batch):
            ids = prompts[i]
            input_ids[row, longest - len(ids) :] = torch.tensor(ids)
            attention_mask[row, longest - len(ids) :] = 1
        output = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            max_new_tokens=min(max_new_tokens, room),
            do_sample=False,
            eos_token_id=end_id,
            pad_token_id=end_id,
        )
        for row, i in enumerate(batch):
            new_ids = output[row, longest:].tolist()
            stopped = end_id in new_ids
            if stopped:
                new_ids = new_ids[: new_ids.index(end_id)]
            # Keep special tokens in the text, so a reply that starts a new "<|user|>" turn shows it.
            reply = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
            results[i] = {"reply": reply, "stopped": stopped}
    return results


@torch.no_grad()
def _answer_loss(model, tokenizer, examples, device, batch_size=32):
    """Loss on the answer tokens of every example (the same mask as training).

    Returns a list of {"loss_sum", "tokens"} per example, so the caller can average per kind.
    Averaging over tokens (not over examples) matches how the training loss is defined.
    """
    end_id = tokenizer.token_to_id("<|endoftext|>")
    model.eval()
    results = []
    for start in range(0, len(examples), batch_size):
        encoded = [
            encode_example(tokenizer, e["story"], e["question"], e["answer"])
            for e in examples[start : start + batch_size]
        ]
        longest = max(len(ids) for ids, _ in encoded)
        input_ids = torch.full((len(encoded), longest), end_id)
        attention_mask = torch.zeros((len(encoded), longest), dtype=torch.long)
        labels = torch.full((len(encoded), longest), -100)
        for row, (ids, prompt_length) in enumerate(encoded):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            attention_mask[row, : len(ids)] = 1
            labels[row, prompt_length : len(ids)] = torch.tensor(ids[prompt_length:])
        input_ids, attention_mask, labels = (
            t.to(device) for t in (input_ids, attention_mask, labels)
        )
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        # The logits at position t predict the token at position t + 1.
        token_loss = F.cross_entropy(
            logits[:, :-1].transpose(1, 2),
            labels[:, 1:],
            ignore_index=-100,
            reduction="none",
        )
        counted = labels[:, 1:] != -100
        for row in range(len(encoded)):
            results.append(
                {
                    "loss_sum": token_loss[row][counted[row]].sum().item(),
                    "tokens": int(counted[row].sum().item()),
                }
            )
    return results


KINDS = ["answerable", "unanswerable", "off_topic"]


def _pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def final_model_dir(settings):
    return os.path.join(settings["CHECKPOINT_DIR"], settings["SFT_RUN_NAME"], "final")


def load_test_examples(settings):
    test_path = os.path.join(settings["SFT_DIR"], "full", "eval.jsonl")
    return [json.loads(line) for line in open(test_path)]


def answer_with_model(model_dir, test_examples, tokenizer, device):
    """Return the replies and a summary: share that stopped by itself, and the test loss per kind."""
    model = GPT2LMHeadModel.from_pretrained(model_dir).to(device).eval()
    results = _generate_replies(model, tokenizer, test_examples, device)
    losses = _answer_loss(model, tokenizer, test_examples, device)
    summary = {"stopped": sum(r["stopped"] for r in results) / len(results)}
    for kind in KINDS + ["all"]:
        picked = [
            loss for loss, e in zip(losses, test_examples) if kind in (e["kind"], "all")
        ]
        summary[f"test_loss_{kind}"] = sum(l["loss_sum"] for l in picked) / sum(
            l["tokens"] for l in picked
        )
    if device == "cuda":
        torch.cuda.empty_cache()
    return results, summary


def save_results(settings, test_examples, results, summary):
    """Write the replies and the summary. Each file is written in one go: never append to a file on a volume."""
    with open(os.path.join(settings["EVAL_DIR"], "answers.jsonl"), "w") as out:
        for index, (example, result) in enumerate(zip(test_examples, results)):
            row = {
                "index": index,
                "story_id": example["story_id"],
                "kind": example["kind"],
                **result,
            }
            out.write(json.dumps(row) + "\n")
    with open(
        os.path.join(settings["EVAL_DIR"], "generation_summary.json"), "w"
    ) as out:
        json.dump(summary, out, indent=2)


def show_sample_results(settings, test_examples, step=150):
    """Read a few replies before scoring anything. The numbers mean little if the replies look broken."""
    replies = [
        json.loads(line)
        for line in open(os.path.join(settings["EVAL_DIR"], "answers.jsonl"))
    ]
    for index in range(0, len(test_examples), step):
        print(
            f"[{test_examples[index]['kind']}] Q: {test_examples[index]['question']}\n"
            f"   model: {replies[index]['reply']!r} (stopped: {replies[index]['stopped']})"
        )


def run(settings, device=None):
    """The whole step: answer, save, and show sample results. Returns the summary."""
    device = device or _pick_device()
    os.makedirs(settings["EVAL_DIR"], exist_ok=True)
    tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
    test_examples = load_test_examples(settings)
    print(f"{len(test_examples)} test examples, device: {device}")

    started = time.time()
    results, summary = answer_with_model(
        final_model_dir(settings), test_examples, tokenizer, device
    )
    print(f"answered in {time.time() - started:.0f} s")
    print(json.dumps(summary, indent=2))
    save_results(settings, test_examples, results, summary)
    show_sample_results(settings, test_examples)
    return summary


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
    run(dotenv_values(args.config))


if __name__ == "__main__":
    main()
