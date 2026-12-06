"""Encode sample texts to tokens and ids, then decode them back.

Local or VM:  python test_tokenizer.py         (settings from config.local.env, or add --config <file>)
Databricks:   run test_tokenizer_nb.py, which calls the functions below.
"""

import argparse
import os

from dotenv import dotenv_values
from tokenizers import Tokenizer

SAMPLES = [
    "Once upon a time, there was a little girl named Lily.",
    "café, naïve, 日本語, and an emoji 🙂",
    "  leading spaces\nand a new line\n\n",
    "Hello<|endoftext|>Next story<|user|>Hi<|assistant|>Hello!",
    "",
]


def check_samples(tokenizer, samples=SAMPLES):
    """Print tokens, ids and the decoded text for each sample. Returns True if every sample decodes to itself."""
    all_same = True
    for text in samples:
        encoding = tokenizer.encode(text)
        decoded = tokenizer.decode(
            encoding.ids, skip_special_tokens=False
        )  # keep special tokens in the output
        same = decoded == text
        all_same = all_same and same
        print("Text:    ", repr(text))
        print("Tokens:  ", encoding.tokens)
        print("Ids:     ", encoding.ids)
        print("Decoded: ", repr(decoded))
        print("Same as the original:", same, "\n")
    return all_same


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default="config.local.env",
        help="KEY=VALUE settings file (default: config.local.env in the current folder)",
    )
    args = parser.parse_args()
    assert os.path.exists(args.config), (
        f"Settings file not found: {args.config}. Run from the repo root, or pass --config."
    )
    settings = dotenv_values(args.config)
    check_samples(Tokenizer.from_file(settings["TOKENIZER_PATH"]))


if __name__ == "__main__":
    main()
