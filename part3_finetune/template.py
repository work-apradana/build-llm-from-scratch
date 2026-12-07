"""Shared by `build_dataset` and `train`: the chat template, the refusal wording and the off-topic questions."""

import random

USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|endoftext|>"


def render(story, question, answer=None):
    """Return the prompt, or the full training text when an answer is given."""
    prompt = f"{USER_TOKEN}\nStory: {story}\nQuestion: {question}\n{ASSISTANT_TOKEN}\n"
    return prompt if answer is None else prompt + answer + END_TOKEN


def encode_example(tokenizer, story, question, answer):
    """Return (token ids, number of prompt ids). The prompt and the answer are encoded separately,
    so the boundary used for the loss mask is exact."""
    prompt_ids = tokenizer.encode(render(story, question)).ids
    answer_ids = tokenizer.encode(answer + END_TOKEN).ids
    return prompt_ids + answer_ids, len(prompt_ids)


# Several wordings per kind, so the model does not memorize one sentence.
UNANSWERABLE_ANSWERS = [
    "The story doesn't say.",
    "The story does not say.",
    "The story doesn't tell us that.",
    "That isn't mentioned in the story.",
    "I can't tell from the story.",
]
OFF_TOPIC_ANSWERS = [
    "I can only answer questions about the story.",
    "That question isn't about the story, so I can't answer it.",
    "I can only help with questions about the story.",
    "Sorry, I only answer questions about the story.",
]

# Off-topic questions are split so the test set contains questions the training data never has.
COUNTRIES = {
    "train": [
        "France",
        "Japan",
        "Brazil",
        "Egypt",
        "Canada",
        "India",
        "Italy",
        "Kenya",
        "Peru",
        "Norway",
        "Spain",
        "Thailand",
        "Chile",
        "Greece",
        "Mexico",
        "Vietnam",
        "Poland",
        "Morocco",
        "Turkey",
        "Australia",
    ],
    "eval": [
        "Germany",
        "Argentina",
        "Indonesia",
        "Sweden",
        "Nigeria",
        "Portugal",
        "Cuba",
        "Ireland",
    ],
}
GENERAL_QUESTIONS = {
    "train": [
        "How many days are in a week?",
        "What is the largest planet in our solar system?",
        "Who wrote Romeo and Juliet?",
        "What is the boiling point of water?",
        "How many legs does a spider have?",
        "What is the tallest mountain in the world?",
        "What do plants need to grow?",
        "How many continents are there?",
        "What is the chemical symbol for gold?",
        "Who painted the Mona Lisa?",
        "What is the speed of light?",
        "Write a poem about the sea.",
        "How do I bake a cake?",
        "What is a computer?",
        "Tell me a joke about cats.",
    ],
    "eval": [
        "How many minutes are in an hour?",
        "What is the smallest planet in our solar system?",
        "Who invented the telephone?",
        "What is the freezing point of water?",
        "How many wheels does a bicycle have?",
        "Write a short song about the moon.",
        "How do I change a tire?",
        "What is the internet?",
    ],
}
NUMBER_RANGE = {"train": (2, 30), "eval": (31, 60)}


def off_topic_question(rng: random.Random, split: str):
    """Return one off-topic question for the split ('train' or 'eval')."""
    kind = rng.choice(["capital", "math", "general"])
    if kind == "capital":
        return f"What is the capital of {rng.choice(COUNTRIES[split])}?"
    if kind == "math":
        low, high = NUMBER_RANGE[split]
        a, b = rng.randint(low, high), rng.randint(low, high)
        return rng.choice(
            [
                f"What is {a} plus {b}?",
                f"What is {a} times {b}?",
                f"What is {a} minus {b}?",
            ]
        )
    return rng.choice(GENERAL_QUESTIONS[split])
