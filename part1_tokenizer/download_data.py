"""Download TinyStories (train and validation) into DATA_DIR.

Local or VM:  python download_data.py           (settings from config.local.env, or add --config <file>)
Databricks:   run download_data_nb.py, which calls the functions below.
"""

import argparse
import os

from dotenv import dotenv_values
from huggingface_hub import hf_hub_download

FILES = ["TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"]


def download_data(settings, files=FILES):
    """Download the files into DATA_DIR. Returns their paths."""
    paths = []
    for name in files:
        path = hf_hub_download(
            "roneneldan/TinyStories",
            name,
            repo_type="dataset",
            local_dir=settings["DATA_DIR"],
        )
        print("Downloaded", path)
        paths.append(path)
    return paths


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
    download_data(dotenv_values(args.config))


if __name__ == "__main__":
    main()
