"""Clean the PAWS-X Korean splits while preserving their official assignments."""

import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq


DATA_DIR = Path(__file__).resolve().parent / "paws-x-ko"
OUTPUT_DIR = DATA_DIR / "processed"
DATASET_URL = "https://huggingface.co/datasets/google-research-datasets/paws-x/tree/main/ko"
COLUMNS = ["id", "sentence1", "sentence2", "label"]
SPLITS = ("test", "validation", "train")
DATA_FILES = {split: DATA_DIR / f"{split}-00000-of-00001.parquet" for split in SPLITS}


def normalize_sentence(sentence):
    return " ".join(unicodedata.normalize("NFC", sentence or "").split())


def load_split(source):
    rows = pq.read_table(source, columns=COLUMNS).to_pylist()
    for row in rows:
        row["sentence1"] = normalize_sentence(row["sentence1"])
        row["sentence2"] = normalize_sentence(row["sentence2"])
    return rows


def row_issue(row):
    first, second = row["sentence1"], row["sentence2"]
    if not first or not second:
        return "empty_sentence"
    if first == "NS" or second == "NS":
        return "ns_placeholder"
    if row["label"] not in (0, 1):
        return "invalid_label"
    return None


def pair_key(row):
    """Treat reversed pairs as duplicates without changing either sentence's word order."""
    return tuple(sorted((row["sentence1"], row["sentence2"])))


def clean_split(rows, reserved_sentences):
    groups = defaultdict(list)
    removed = Counter(
        empty_sentence=0,
        ns_placeholder=0,
        invalid_label=0,
        conflicting_labels=0,
        duplicate_pair=0,
        shared_sentence_with_higher_priority_split=0,
    )

    for row in rows:
        issue = row_issue(row)
        if issue:
            removed[issue] += 1
        else:
            groups[pair_key(row)].append(row)

    cleaned = []
    for (first, second), matching_rows in groups.items():
        if len({row["label"] for row in matching_rows}) > 1:
            removed["conflicting_labels"] += len(matching_rows)
            continue
        removed["duplicate_pair"] += len(matching_rows) - 1
        if first in reserved_sentences or second in reserved_sentences:
            removed["shared_sentence_with_higher_priority_split"] += 1
            continue
        cleaned.append(matching_rows[0])

    labels = Counter(row["label"] for row in cleaned)
    summary = {
        "input_rows": len(rows),
        "output_rows": len(cleaned),
        "removed": dict(removed),
        "label_counts": {label: labels[label] for label in (0, 1)},
    }
    return cleaned, summary


def main():
    summary = {
        "source": DATASET_URL,
        "normalization": "Unicode NFC and collapsed whitespace",
        "split_priority": list(SPLITS),
        "splits": {},
    }
    reserved_sentences = set()
    with TemporaryDirectory(dir=DATA_DIR, prefix="processing-") as staging:
        staging = Path(staging)
        # Give test priority so shared sentences are removed from lower-priority splits.
        for split in SPLITS:
            source = DATA_FILES[split]
            rows, counts = clean_split(load_split(source), reserved_sentences)
            if not rows:
                raise ValueError(f"No usable examples in {source.name}")
            summary["splits"][split] = {"source_file": source.name, **counts}
            for row in rows:
                reserved_sentences.update((row["sentence1"], row["sentence2"]))
            with (staging / f"{split}.tsv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=COLUMNS, delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)

        (staging / "preparation_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        OUTPUT_DIR.mkdir(exist_ok=True)
        for file in staging.iterdir():
            file.replace(OUTPUT_DIR / file.name)

    for split in reversed(SPLITS):
        counts = summary["splits"][split]
        print(f"{split}: {counts['input_rows']:,} -> {counts['output_rows']:,}")


if __name__ == "__main__":
    main()
