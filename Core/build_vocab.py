"""Build a train-only token vocabulary and measure validation coverage."""

import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "paws-x-ko" / "processed"
SENTENCE_COLUMNS = ("sentence1", "sentence2")
MIN_FREQ = 2
PAD_ID = 0
UNK_ID = 1
SPECIAL_TOKENS = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}


def read_sentences(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if not set(SENTENCE_COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} must contain sentence1 and sentence2.")
        for row in reader:
            for column in SENTENCE_COLUMNS:
                yield row[column]


def tokenize(sentence):
    return unicodedata.normalize("NFC", sentence).split()


def build_vocabulary(token_counts):
    kept_tokens = [
        token
        for token, count in token_counts.items()
        if count >= MIN_FREQ and token not in SPECIAL_TOKENS
    ]
    kept_tokens.sort(key=lambda token: (-token_counts[token], token))
    vocab = SPECIAL_TOKENS.copy()
    for token_id, token in enumerate(kept_tokens, start=len(vocab)):
        vocab[token] = token_id
    return vocab


def encode_tokens(tokens, vocab):
    return [
        UNK_ID if token in SPECIAL_TOKENS else vocab.get(token, UNK_ID)
        for token in tokens
    ]


def check_validation(path, vocab):
    total_tokens = 0
    unknown_tokens = 0
    examples = []

    for sentence in read_sentences(path):
        tokens = tokenize(sentence)
        token_ids = encode_tokens(tokens, vocab)
        total_tokens += len(token_ids)
        unknown_tokens += token_ids.count(UNK_ID)
        if len(examples) < 3 and tokens:
            examples.append({"sentence": sentence, "tokens": tokens, "ids": token_ids})

    if total_tokens == 0:
        raise ValueError(f"No tokens found in {path.name}.")

    return {
        "file": path.name,
        "total_tokens": total_tokens,
        "unknown_tokens": unknown_tokens,
        "unknown_rate_percent": 100 * unknown_tokens / total_tokens,
        "examples": examples,
    }


def main():
    train_path = DATA_DIR / "train.tsv"
    token_counts = Counter()
    for sentence in read_sentences(train_path):
        token_counts.update(tokenize(sentence))
    if not token_counts:
        raise ValueError(f"No tokens found in {train_path.name}.")

    vocab = build_vocabulary(token_counts)
    validation = check_validation(DATA_DIR / "validation.tsv", vocab)
    report = {
        "tokenization": "Unicode NFC, then split on whitespace",
        "minimum_frequency": MIN_FREQ,
        "special_tokens": SPECIAL_TOKENS,
        "unknown_token_rule": "Map tokens absent from the training vocabulary to <UNK>.",
        "vocabulary_size": len(vocab),
        "training": {
            "file": train_path.name,
            "total_tokens": sum(token_counts.values()),
            "unique_tokens_before_filtering": len(token_counts),
        },
        "validation": validation,
    }

    with TemporaryDirectory(dir=PROJECT_DIR, prefix="building-vocab-") as directory:
        staging = Path(directory)
        for filename, data in (("vocab.json", vocab), ("vocab_report.json", report)):
            (staging / filename).write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        for filename in ("vocab.json", "vocab_report.json"):
            (staging / filename).replace(PROJECT_DIR / filename)

    print(f"Vocabulary size: {len(vocab):,} (including <PAD> and <UNK>)")
    print(
        f"Validation <UNK>: {validation['unknown_tokens']:,} / "
        f"{validation['total_tokens']:,} ({validation['unknown_rate_percent']:.2f}%)"
    )
    for index, example in enumerate(validation["examples"], start=1):
        print(f"\nExample {index}")
        print(f"  Sentence: {example['sentence']}")
        print(f"  Tokens:   {example['tokens']}")
        print(f"  IDs:      {example['ids']}")


if __name__ == "__main__":
    main()
