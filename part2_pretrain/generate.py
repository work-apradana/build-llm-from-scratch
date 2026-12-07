"""Continue a few story openings with the pretrained model.

Local or VM:  python generate.py               (settings from config.env, or add --config <file>)
Databricks:   run generate_nb.py, which calls the functions below.
"""

import argparse
import os

import torch
from dotenv import dotenv_values
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

PROMPTS = [
    "Once upon a time",
    "One day, a little girl named Mia",
    "Tom had a red ball. He",
]


def _pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def final_model_dir(settings):
    return os.path.join(
        settings["CHECKPOINT_DIR"], settings["PRETRAIN_RUN_NAME"], "final"
    )


def generate_stories(
    model, tokenizer, prompts, device, temperature=0.8, top_k=40, max_new_tokens=200
):
    """Return one continued story per prompt."""
    end_id = tokenizer.token_to_id("<|endoftext|>")
    stories = []
    for prompt in prompts:
        ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)
        output = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=min(max_new_tokens, model.config.n_positions - ids.shape[1]),
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=end_id,
            pad_token_id=end_id,
        )
        stories.append(tokenizer.decode(output[0].tolist()))
    return stories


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
    tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
    model = GPT2LMHeadModel.from_pretrained(final_model_dir(settings)).to(device).eval()

    for story in generate_stories(model, tokenizer, PROMPTS, device):
        print(story, "\n" + "-" * 60)


if __name__ == "__main__":
    main()
