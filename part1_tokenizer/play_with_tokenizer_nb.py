# Databricks notebook source
# DBTITLE 1,Title
# MAGIC %md
# MAGIC # Playing with Hugging Face Tokenizers
# MAGIC
# MAGIC A beginner-friendly walkthrough of the Hugging Face `tokenizers` library: loading a pretrained tokenizer, encoding text into tokens and IDs, and decoding the IDs back into text.

# COMMAND ----------

# DBTITLE 1,Install tokenizers
# MAGIC %pip install -q tokenizers
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Explainer: A tokenizer can be word-level
# MAGIC %md
# MAGIC ## A tokenizer can be as simple as splitting on spaces
# MAGIC
# MAGIC A **tokenizer** turns text into a list of **tokens**, then maps each token to a number (an **ID**) using a **vocabulary**. Models only understand numbers, so this is the very first step.
# MAGIC
# MAGIC The simplest version is a **word-level tokenizer**: every word is one token.
# MAGIC
# MAGIC > **1. Text:** `"hello world"`
# MAGIC >
# MAGIC > **2. Split on spaces &rarr; tokens:** `hello` `world`
# MAGIC >
# MAGIC > **3. Look up each token in the vocabulary**
# MAGIC >
# MAGIC > | Token | ID |
# MAGIC > | --- | --- |
# MAGIC > | hello | 0 |
# MAGIC > | world | 1 |
# MAGIC >
# MAGIC > **4. Result &rarr; IDs:** `0` `1`
# MAGIC
# MAGIC **Decoding** is just the reverse: look up each ID, get the word back, and join with spaces.

# COMMAND ----------

# DBTITLE 1,Naive Tokenizer
text = "hello world"

vocab = {
    "hello": 0,
    "world": 1
}

tokens = text.split()
ids = [vocab[token] for token in tokens]

print("Tokens:", tokens)  # ['hello', 'world']
print("Token IDs:", ids)     # [0, 1]

# COMMAND ----------

# DBTITLE 1,Explainer: Using an existing trained tokenizer
# MAGIC %md
# MAGIC ## Using an existing trained tokenizer
# MAGIC
# MAGIC Building a vocabulary by hand doesn't scale. Instead, we can load a tokenizer that has already been **trained** on a large amount of text and shared on the Hugging Face Hub.
# MAGIC
# MAGIC With the `tokenizers` library, this takes one line: `Tokenizer.from_pretrained("gpt2")`. It downloads a `tokenizer.json` file that contains the vocabulary and the rules for splitting text.
# MAGIC
# MAGIC A few things to know:
# MAGIC
# MAGIC * **Sub-word tokens:** GPT-2 splits text into word pieces using **BPE**, so it can handle words it has never seen.
# MAGIC * **Spaces are part of tokens:** the `Ġ` symbol marks a token that starts with a space (e.g. `Ġworld` = " world").
# MAGIC * **Match the model:** always use the tokenizer that was trained with the model you plan to use, because each model only understands the IDs from its own vocabulary.

# COMMAND ----------

# DBTITLE 1,Load a pretrained tokenizer
from tokenizers import Tokenizer

# Use an existing `gpt2` tokenizer
model_name = "gpt2"
tokenizer = Tokenizer.from_pretrained(model_name)

text = "Tom has 3 red balls."

encoding = tokenizer.encode(text)
tokens = encoding.tokens
ids = encoding.ids

print("Original text:", text)
print("Tokens:", tokens)
print("IDs:", ids)
print("Decoded:", tokenizer.decode(ids))


# COMMAND ----------

# DBTITLE 1,Vocabulary Size
print("Vocab Size:", tokenizer.get_vocab_size())