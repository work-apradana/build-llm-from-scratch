"""Build the finetuning data: train and test questions about TinyStories.

A model on the Foundation Model API writes the questions about each story. Rules write the refusal answers
and the off-topic questions. Output: sft_train.jsonl (for train.py) and eval.jsonl (the test set, stories
the model never saw).

Local or VM:  python build_dataset.py            (a small batch to test the pipeline first)
              python build_dataset.py --full     (the full build)
Settings come from config.env, or add --config <file>. Asking the model needs a Databricks workspace
(on a laptop: a CLI profile in DATABRICKS_PROFILE).
Databricks:   run build_dataset_nb.py, which calls the functions below.
"""

import argparse
import glob
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import dotenv_values
from template import (
    END_TOKEN,
    OFF_TOPIC_ANSWERS,
    UNANSWERABLE_ANSWERS,
    encode_example,
    off_topic_question,
)
from tokenizers import Tokenizer

MAX_STORY_TOKENS = (
    350  # longer stories leave no room for the question and answer in 512 tokens
)

PROMPT = """Here is a short story.

{story}

Write {n} questions that can be answered using only this story, each with a short answer (one short sentence).
Also write 1 question about the story's characters or events that the story does NOT answer.
Return JSON only, no markdown, in this form:
{{"answerable": [{{"question": "...", "answer": "..."}}], "unanswerable": "..."}}"""

STOPWORDS = {
    "the", "was", "were", "and", "his", "her", "they", "she", "him", "yes", "not", "for", "with", "that", "this",
    "had", "has", "are", "did", "but", "you", "its", "their", "there", "then", "from", "have", "been",
}  # fmt: skip


def story_counts(settings, smoke):
    """Stories per split. Smoke is a small batch for a quick test of the whole pipeline."""
    return {
        "train": 300 if smoke else int(settings["SFT_TRAIN_STORIES"]),
        "eval": 100 if smoke else int(settings["SFT_EVAL_STORIES"]),
    }


def output_dir_for(settings, smoke):
    return os.path.join(settings["SFT_DIR"], "smoke" if smoke else "full")


def load_stories(path, start_fraction, read_bytes, count, tokenizer, seed):
    """Read a slice of the file, keep stories that are not too long, and pick `count` of them at random."""
    with open(path, "rb") as f:
        f.seek(int(os.path.getsize(path) * start_fraction))
        text = f.read(read_bytes).decode("utf-8", errors="ignore")
    stories = [
        s.strip() for s in text.split(END_TOKEN)[1:-1]
    ]  # the first and last pieces may be cut off
    stories = [
        s
        for s, e in zip(stories, tokenizer.encode_batch(stories))
        if len(e.ids) <= MAX_STORY_TOKENS
    ]
    return random.Random(seed).sample(stories, count)


def pick_stories(settings, tokenizer, counts):
    return {
        # Training stories: the unread end of the training file (pretraining used the first ~51%).
        "train": load_stories(
            settings["PRETRAIN_TEXT"],
            float(settings["SFT_TRAIN_START_FRACTION"]),
            40_000_000,
            counts["train"],
            tokenizer,
            int(settings["SFT_SEED"]),
        ),
        # Test stories: the validation file, never used for pretraining or finetuning.
        "eval": load_stories(
            settings["EVAL_TEXT"],
            0.0,
            30_000_000,
            counts["eval"],
            tokenizer,
            int(settings["SFT_SEED"]),
        ),
    }


def _reply_text(content):
    """The reply is a string, or a list of blocks (for example reasoning and text). Return only the text."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type", "text") == "text":
            parts.append(block.get("text", ""))
        elif getattr(block, "type", "text") == "text":
            parts.append(getattr(block, "text", "") or "")
    return "".join(parts)


def make_ask_model(settings):
    """Return ask_model(story). Needs a Databricks workspace (on a laptop: a CLI profile in DATABRICKS_PROFILE)."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

    client = WorkspaceClient(profile=settings.get("DATABRICKS_PROFILE") or None)
    answerable_per_story = int(settings["SFT_ANSWERABLE_PER_STORY"])

    def ask_model(story):
        """Return the parsed reply, or None if the reply is not valid JSON. API errors are raised."""
        for attempt in range(3):
            try:
                response = client.serving_endpoints.query(
                    name=settings["SFT_MODEL_ENDPOINT"],
                    messages=[
                        ChatMessage(
                            role=ChatMessageRole.USER,
                            content=PROMPT.format(story=story, n=answerable_per_story),
                        )
                    ],
                    max_tokens=600,
                )
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))  # wait, then retry (rate limits)
        raw_text = _reply_text(response.choices[0].message.content)
        match = re.search(
            r"\{.*\}", raw_text, re.DOTALL
        )  # the reply may have text around the JSON
        try:
            reply = json.loads(match.group(0))
            assert isinstance(reply["answerable"], list) and isinstance(
                reply["unanswerable"], str
            )
            return reply
        except Exception:
            return None

    return ask_model


def generate_replies(split, split_stories, output_dir, ask_model, workers):
    """Ask for every story's questions. Replies are saved as they arrive, so a stopped run resumes."""
    replies = {}
    for old_path in sorted(
        glob.glob(os.path.join(output_dir, f"raw_{split}*.jsonl"))
    ):  # saved by earlier runs
        for line in open(old_path):
            row = json.loads(line)
            if (
                row["index"] < len(split_stories)
                and row["story"] == split_stories[row["index"]]
            ):
                replies[row["index"]] = row["reply"]
    todo = [i for i in range(len(split_stories)) if i not in replies]
    print(f"{split}: {len(replies)} done, {len(todo)} to ask")
    if not todo:
        return replies

    # Volumes cannot append to an existing file (Errno 29), so every run writes a new file.
    new_path = os.path.join(output_dir, f"raw_{split}_{int(time.time())}.jsonl")
    api_errors = 0
    with open(new_path, "w") as out, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(ask_model, split_stories[i]): i for i in todo}
        for number, future in enumerate(as_completed(futures), 1):
            i = futures[future]
            try:
                replies[i] = future.result()
            except Exception as error:
                api_errors += 1  # not saved, so the next run asks again
                print("API error:", str(error)[:150])
                continue
            out.write(
                json.dumps({"index": i, "story": split_stories[i], "reply": replies[i]})
                + "\n"
            )
            out.flush()
            if number % 100 == 0:
                print(f"{split}: {number}/{len(todo)}")
    print(f"{split}: {api_errors} API errors (run this step again to retry them)")
    return replies


def _content_words(text):
    """Crude word stems: the first 4 letters of each word that is not a common word."""
    return {
        w[:4]
        for w in re.findall(r"[a-z']+", text.lower())
        if len(w) > 2 and w not in STOPWORDS
    }


def _is_grounded(answer, story):
    """True if at least half of the answer's content words also appear in the story."""
    words = _content_words(answer)
    return bool(words) and len(words & _content_words(story)) / len(words) >= 0.5


def build_examples(split, split_stories, split_replies, tokenizer, settings):
    """Filter the replies and add refusals and off-topic questions. Returns (examples, removed counts)."""
    seed = int(settings["SFT_SEED"])
    answerable_per_story = int(settings["SFT_ANSWERABLE_PER_STORY"])
    context_length = int(settings["CONTEXT_LENGTH"])
    rng = random.Random(seed)
    examples, dropped = [], Counter()
    for i, story in enumerate(split_stories):
        reply = split_replies.get(i)
        if reply is None:
            dropped["no valid reply"] += 1
            continue

        candidates, seen = [], set()
        for pair in reply["answerable"][:answerable_per_story]:
            question, answer = (
                str(pair.get("question", "")).strip(),
                str(pair.get("answer", "")).strip(),
            )
            if not question.endswith("?") or question in seen:
                dropped["bad or repeated question"] += 1
            elif len(answer.split()) > 25:
                dropped["answer too long"] += 1
            elif not _is_grounded(answer, story):
                dropped["answer not in story"] += 1
            else:
                seen.add(question)
                candidates.append((question, answer, "answerable"))
        unanswerable_question = reply["unanswerable"].strip()
        if unanswerable_question.endswith("?"):
            candidates.append(
                (
                    unanswerable_question,
                    rng.choice(UNANSWERABLE_ANSWERS),
                    "unanswerable",
                )
            )
        else:
            dropped["bad unanswerable question"] += 1
        candidates.append(
            (off_topic_question(rng, split), rng.choice(OFF_TOPIC_ANSWERS), "off_topic")
        )

        for question, answer, kind in candidates:
            ids, _ = encode_example(tokenizer, story, question, answer)
            if len(ids) > context_length:
                dropped["too long for the context window"] += 1
                continue
            examples.append(
                {
                    "story_id": i,
                    "story": story,
                    "question": question,
                    "answer": answer,
                    "kind": kind,
                }
            )
    rng.shuffle(examples)
    return examples, dropped


def save_datasets(datasets, output_dir):
    """Write each file in one go: never append to a file on a volume."""
    for split, file_name in [("train", "sft_train.jsonl"), ("eval", "eval.jsonl")]:
        path = os.path.join(output_dir, file_name)
        with open(path, "w") as out:
            for example in datasets[split]:
                out.write(json.dumps(example) + "\n")
        print(f"{len(datasets[split])} examples -> {path}")


def show_examples(datasets, per_kind=6):
    """Checks do not find everything. Read these before training. Run again for a new sample."""
    for kind in ["answerable", "unanswerable", "off_topic"]:
        print(f"--- {kind}")
        for example in random.sample(
            [e for e in datasets["train"] if e["kind"] == kind], per_kind
        ):
            print(
                "Q:",
                example["question"],
                "\nA:",
                example["answer"],
                "\n   (story starts:",
                example["story"][:70].replace("\n", " "),
                "...)\n",
            )


def run(settings, smoke=True, ask_model=None):
    """The whole step. Returns the datasets. `ask_model` can be replaced, for a test without a workspace."""
    tokenizer = Tokenizer.from_file(settings["TOKENIZER_PATH"])
    counts = story_counts(settings, smoke)
    output_dir = output_dir_for(settings, smoke)
    os.makedirs(output_dir, exist_ok=True)
    print("Output:", output_dir, "| stories:", counts)

    stories = pick_stories(settings, tokenizer, counts)
    ask_model = ask_model or make_ask_model(settings)
    replies = {
        split: generate_replies(
            split, stories[split], output_dir, ask_model, int(settings["SFT_WORKERS"])
        )
        for split in ["eval", "train"]  # test set first
    }

    datasets = {}
    for split in ["train", "eval"]:
        examples, dropped = build_examples(
            split, stories[split], replies[split], tokenizer, settings
        )
        datasets[split] = examples
        print(
            f"\n{split}: {len(examples)} examples {dict(Counter(e['kind'] for e in examples))}"
        )
        print("removed by each check:", dict(dropped))

    save_datasets(datasets, output_dir)
    show_examples(datasets)
    return datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default="config.env",
        help="KEY=VALUE settings file (default: config.env in the current folder)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="the full build. Without it, a small batch (300 training and 100 test stories) is built",
    )
    args = parser.parse_args()
    assert os.path.exists(args.config), (
        f"Settings file not found: {args.config}. Run from the repo root, or pass --config."
    )
    run(dotenv_values(args.config), smoke=not args.full)


if __name__ == "__main__":
    main()
