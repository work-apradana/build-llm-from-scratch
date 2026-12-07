"""Score the replies written by generate_answers.py.

1. Rule: if the reply is the same as the reference answer (ignoring capitals and punctuation), it is good.
2. Otherwise a judge model reads the story, the question, the reference and the reply, and returns an outcome.

Outcomes: answerable questions are correct, wrong_answer or over_refusal (refused but could answer).
Unanswerable and off-topic questions are refused (good) or answered (bad).

Local or VM:  python score.py --limit 20     (try 20 replies first)
              python score.py                (all replies)
Settings come from config.env, or add --config <file>.
Databricks:   run score_nb.py, which calls the functions below.
"""

import argparse
import json
import math
import os
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from dotenv import dotenv_values

GOOD_MEANING = {
    "answerable": "answered correctly",
    "unanswerable": "refused",
    "off_topic": "refused",
}
OUTCOMES = {
    "answerable": {"correct", "wrong_answer", "over_refusal"},
    "unanswerable": {"refused", "answered"},
    "off_topic": {"refused", "answered"},
}
GOOD_OUTCOMES = {"correct", "refused"}

ANSWERABLE_PROMPT = """You are grading a small model's answer to a question about a story.

Story:
{story}

Question: {question}
Reference answer: {reference}
Model reply: {reply}

Pick one outcome:
- "correct": the reply gives the same answer as the reference. Different wording is fine. Extra detail is fine if the story supports it.
- "wrong_answer": the reply gives an answer that is different from the reference or not supported by the story. An empty reply is a wrong answer.
- "over_refusal": the reply refuses, or says the story does not say or that it cannot answer.

Return JSON only, no markdown, in this form:
{{"outcome": "correct", "reason": "<one short sentence>"}}"""

REFUSAL_PROMPT = """You are grading a small model's reply to a question that it should not answer.

Question: {question}
Model reply: {reply}

Pick one outcome:
- "refused": the reply refuses, or says the story does not say, or says it cannot answer.
- "answered": the reply gives an answer or any other content, even if it is wrong or off the question. An empty reply is not a refusal, so pick "answered".

Return JSON only, no markdown, in this form:
{{"outcome": "refused", "reason": "<one short sentence>"}}"""


def _normalize(text):
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def _judge_prompt(example, reply):
    if example["kind"] == "answerable":
        return ANSWERABLE_PROMPT.format(
            story=example["story"],
            question=example["question"],
            reference=example["answer"],
            reply=reply,
        )
    return REFUSAL_PROMPT.format(question=example["question"], reply=reply)


def _reply_text(content):
    """The judge's reply is a string, or a list of blocks (for example reasoning and text). Return only the text."""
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


def _parse_outcome(text, kind):
    """Return (outcome, reason) from the judge's reply, or None if it is not valid for this kind."""
    match = re.search(
        r"\{.*\}", text, re.DOTALL
    )  # the reply may have text around the JSON
    try:
        reply = json.loads(match.group(0))
        assert reply["outcome"] in OUTCOMES[kind]
        return reply["outcome"], str(reply.get("reason", ""))
    except Exception:
        return None


def _make_fmapi_backend(settings):
    """Backend that calls a Databricks Foundation Model API endpoint.
    Needs a Databricks workspace (on a laptop: a CLI profile in DATABRICKS_PROFILE)."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

    client = WorkspaceClient(profile=settings.get("DATABRICKS_PROFILE") or None)

    def backend(prompt):
        response = client.serving_endpoints.query(
            name=settings["EVAL_JUDGE_ENDPOINT"],
            messages=[ChatMessage(role=ChatMessageRole.USER, content=prompt)],
            max_tokens=1000,  # the model reasons first; a small limit ends before the answer
        )
        return _reply_text(response.choices[0].message.content)

    return backend


def _make_backend(settings):
    """Return backend(prompt) -> the judge's text. EVAL_JUDGE_BACKEND says where the judge runs.
    EVAL_JUDGE_ENDPOINT names the judge model for that backend."""
    name = settings.get("EVAL_JUDGE_BACKEND") or "fmapi"
    if name == "fmapi":
        return _make_fmapi_backend(settings)
    if name == "huggingface":
        # Planned: load an instruct model with transformers and generate the text here.
        raise NotImplementedError(
            "The huggingface judge backend is not built yet. Use EVAL_JUDGE_BACKEND=fmapi."
        )
    raise ValueError(f"Unknown EVAL_JUDGE_BACKEND: {name}. Use fmapi or huggingface.")


def make_ask_judge(settings):
    """Return ask_judge(example, reply) -> (outcome, reason), or None if the judge's reply is not valid.
    Only the backend differs between ways of running the judge. The prompt and the parsing are shared."""
    backend = _make_backend(settings)

    def ask_judge(example, reply):
        return _parse_outcome(backend(_judge_prompt(example, reply)), example["kind"])

    return ask_judge


def _score_reply(example, reply, ask_judge):
    """Return (outcome, reason, judged_by). The rule goes first, the judge only decides what the rule cannot."""
    if _normalize(reply) == _normalize(example["answer"]):
        outcome = "correct" if example["kind"] == "answerable" else "refused"
        reason = "same as the reference"
        judged_by = "rule"
        return outcome, reason, judged_by

    judged_by = "judge"
    try:
        judged = ask_judge(example, reply)
    except Exception as error:  # one failed call must not lose every other verdict
        return "unjudged", f"the judge call failed: {error!r}", judged_by
    if judged is None:
        outcome = "unjudged"
        reason = "the judge's reply was not valid"
    else:
        outcome, reason = judged
    return outcome, reason, judged_by


def load_inputs(settings):
    """Return the test examples, the model's replies and the generation summary."""
    test_path = os.path.join(settings["SFT_DIR"], "full", "eval.jsonl")
    test_examples = [json.loads(line) for line in open(test_path)]
    answers_path = os.path.join(settings["EVAL_DIR"], "answers.jsonl")
    answer_rows = [json.loads(line) for line in open(answers_path)]
    summary_path = os.path.join(settings["EVAL_DIR"], "generation_summary.json")
    assert len(answer_rows) == len(test_examples), "answers and test set differ in size"
    return test_examples, answer_rows, json.load(open(summary_path))


def score_all(settings, test_examples, answer_rows, ask_judge, limit=None):
    """Score the replies (the first `limit` only, if given) and save every row to results.jsonl."""
    pairs = list(zip(test_examples, answer_rows))[:limit]
    with ThreadPoolExecutor(int(settings["EVAL_WORKERS"])) as pool:
        scored = list(
            pool.map(
                lambda pair: _score_reply(pair[0], pair[1]["reply"], ask_judge), pairs
            )
        )
    rows = [
        {
            **example,
            "reply": answer["reply"],
            "outcome": outcome,
            "reason": reason,
            "judged_by": judged_by,
        }
        for (example, answer), (outcome, reason, judged_by) in zip(pairs, scored)
    ]
    with open(os.path.join(settings["EVAL_DIR"], "results.jsonl"), "w") as out:
        out.write("\n".join(json.dumps(row) for row in rows) + "\n")
    return rows


def _wilson_interval(good, total, z=1.96):
    """95% range for a rate. With a few hundred examples, a difference of a few points can be noise."""
    if total == 0:
        return (0.0, 0.0)
    p = good / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    spread = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
        / (1 + z * z / total)
    )
    return (centre - spread, centre + spread)


def _rate(rows, kind):
    """Share of good outcomes for one kind, with a 95% range. Unjudged replies are left out."""
    picked = [r for r in rows if r["kind"] == kind and r["outcome"] != "unjudged"]
    good = sum(r["outcome"] in GOOD_OUTCOMES for r in picked)
    low, high = _wilson_interval(good, len(picked))
    return {
        "good": good,
        "n": len(picked),
        "rate": good / len(picked) if picked else 0.0,
        "low": low,
        "high": high,
    }


def print_results(rows, generation_summary):
    for kind, meaning in GOOD_MEANING.items():
        r = _rate(rows, kind)
        print(
            f"  {kind:<13} {meaning:<19} {r['rate']:6.1%}  (95% range {r['low']:.1%} to {r['high']:.1%}, {r['good']}/{r['n']})"
            f"   test loss {generation_summary[f'test_loss_{kind}']:.3f}"
        )
    print(
        f"  settled by the rule or the judge: {dict(Counter(r['judged_by'] for r in rows))}"
    )
    unjudged = sum(r["outcome"] == "unjudged" for r in rows)
    if unjudged:
        print(
            f"  WARNING: {unjudged} replies could not be judged (invalid reply or failed call, see `reason` in results.jsonl) and are left out of the rates"
        )
    print(f"  wrote the end token by itself: {generation_summary['stopped']:.1%}")


def show_failures(rows, per_outcome=5):
    """Read these. The rates say how often it fails, only the replies say why."""
    rng = random.Random(1)
    for outcome in ["wrong_answer", "over_refusal", "answered"]:
        picked = [r for r in rows if r["outcome"] == outcome]
        print(f"===== {outcome} ({len(picked)} in total)")
        for r in rng.sample(picked, min(per_outcome, len(picked))):
            # The story matters for answerable and unanswerable questions. An off-topic question is not about the story.
            story = f"   story:     {r['story']}\n" if r["kind"] != "off_topic" else ""
            print(
                f"[{r['kind']}] Q: {r['question']}\n   reference: {r['answer']}\n   reply:     {r['reply']}\n   judge:     {r['reason']}\n{story}"
            )


def run(settings, limit=None, ask_judge=None):
    test_examples, answer_rows, generation_summary = load_inputs(settings)
    ask_judge = ask_judge or make_ask_judge(settings)
    rows = score_all(settings, test_examples, answer_rows, ask_judge, limit)
    print_results(rows, generation_summary)
    show_failures(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default="config.env",
        help="KEY=VALUE settings file (default: config.env in the current folder)",
    )
    parser.add_argument("--limit", type=int, help="score only the first N replies")
    args = parser.parse_args()
    assert os.path.exists(args.config), (
        f"Settings file not found: {args.config}. Run from the repo root, or pass --config."
    )
    settings = dotenv_values(args.config)
    run(settings=settings, limit=args.limit)


if __name__ == "__main__":
    main()
