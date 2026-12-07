"""Turn TinyStories into token ids: train.bin and val.bin in PRETRAIN_TOKEN_DIR.

Stories are separated by the end-of-text token. Needs the Part 1 tokenizer at TOKENIZER_PATH.

Local or VM:  python prepare_data.py           (settings from config.env, or add --config <file>)
Databricks:   run prepare_data_nb.py, which calls the functions below.
"""

import argparse
import os

import numpy as np
from dotenv import dotenv_values
from tokenizers import Tokenizer

END_OF_TEXT = "<|endoftext|>"
CHUNK_CHARS = 64_000_000  # read the file in pieces so a 2 GB file never sits in memory


def read_stories(path):
    """Yield lists of stories, reading the file one chunk at a time."""
    leftover = ""
    with open(path, encoding="utf-8") as f:
        while chunk := f.read(CHUNK_CHARS):
            *stories, leftover = (leftover + chunk).split(END_OF_TEXT)
            yield [story.strip() for story in stories if story.strip()]
    if leftover.strip():
        yield [leftover.strip()]


def tokenize_to_file(tokenizer, text_path, out_path, max_tokens=0):
    """Write token ids as 16-bit integers (the vocabulary is smaller than 65,536). Returns (stories, tokens)."""
    end_id = tokenizer.token_to_id(END_OF_TEXT)
    story_count = token_count = 0
    with open(out_path, "wb") as out:
        for stories in read_stories(text_path):
            for encoding in tokenizer.encode_batch(stories):
                ids = np.array(
                    encoding.ids + [end_id], dtype=np.uint16
                )  # the end token marks where a story stops
                out.write(ids.tobytes())
                story_count += 1
                token_count += len(ids)
                if max_tokens and token_count >= max_tokens:
                    return story_count, token_count
    return story_count, token_count


def show_start_of_train(tokenizer, token_dir):
    """Decode the start of train.bin to check that it reads as text."""
    train_ids = np.memmap(
        os.path.join(token_dir, "train.bin"), dtype=np.uint16, mode="r"
    )
    print(
        "Highest id:",
        int(train_ids[:10_000_000].max()),
        "| vocabulary size:",
        tokenizer.get_vocab_size(),
    )
    print(tokenizer.decode(train_ids[:120].tolist(), skip_special_tokens=False))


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

    tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
    os.makedirs(settings["PRETRAIN_TOKEN_DIR"], exist_ok=True)

    max_tokens = int(settings["PRETRAIN_TOKENS"])  # 0 means all of the file
    for name, text_path, limit in [
        ("val", settings["EVAL_TEXT"], 0),
        ("train", settings["PRETRAIN_TEXT"], max_tokens),
    ]:
        out_path = os.path.join(settings["PRETRAIN_TOKEN_DIR"], f"{name}.bin")
        stories, tokens = tokenize_to_file(tokenizer, text_path, out_path, limit)
        print(f"{name}: {stories:,} stories, {tokens:,} tokens -> {out_path}")

    show_start_of_train(tokenizer, settings["PRETRAIN_TOKEN_DIR"])


if __name__ == "__main__":
    main()
