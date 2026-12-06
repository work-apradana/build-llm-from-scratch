"""Train a byte-level BPE tokenizer and save it to TOKENIZER_PATH.

Local or VM:  python train_tokenizer.py        (settings from config.local.env, or add --config <file>)
Databricks:   run train_tokenizer_nb.py, which calls the functions below.
"""

import argparse
import os
import time

from dotenv import dotenv_values
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

END_OF_TEXT = "<|endoftext|>"
SPECIAL_TOKENS = [END_OF_TEXT, "<|user|>", "<|assistant|>"]


def read_stories(path, max_chars=None):
    """Read a TinyStories file and split it into stories."""
    with open(path, encoding="utf-8") as f:
        text = f.read(max_chars)
    return [story for story in text.split(END_OF_TEXT) if story.strip()]


def train_bpe(stories, vocab_size):
    """Train a byte-level BPE tokenizer on a list of story strings."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes, so nothing is ever unknown
    )
    tokenizer.train_from_iterator(stories, trainer)
    return tokenizer


def save_tokenizer(tokenizer, path):
    """Save the tokenizer to `path`, creating the folder if needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tokenizer.save(path)
    print("Saved to", path)


def show_example(tokenizer, text="Once upon a time, Lily saw a kangaroo."):
    encoding = tokenizer.encode(text)
    print(encoding.tokens)
    print(encoding.ids)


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

    stories = read_stories(
        settings["TOKENIZER_TRAIN_TEXT"], int(settings["TOKENIZER_TRAIN_CHARS"])
    )
    print(f"Training stories: {len(stories):,}")

    start = time.time()
    tokenizer = train_bpe(stories, vocab_size=int(settings["VOCAB_SIZE"]))
    print(
        f"Trained in {time.time() - start:.1f}s, vocab size {tokenizer.get_vocab_size()}"
    )

    save_tokenizer(tokenizer, settings["TOKENIZER_PATH"])
    show_example(tokenizer)


if __name__ == "__main__":
    main()
