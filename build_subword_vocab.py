"""Train and evaluate a BPE subword tokenizer for Korean PAWS-X."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

from build_vocab import (
    DATA_DIR,
    PAD_ID,
    PROJECT_DIR,
    SPECIAL_TOKENS,
    UNK_ID,
    check_validation,
    read_sentences,
    tokenize,
)


VOCAB_SIZE = 16_000
MIN_MERGE_FREQUENCY = 2
TOKENIZER_FILENAME = "subword_tokenizer.json"
REPORT_FILENAME = "subword_report.json"


def train_tokenizer(train_path):
    tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_MERGE_FREQUENCY,
        special_tokens=list(SPECIAL_TOKENS),
        show_progress=False,
    )
    tokenizer.train_from_iterator(read_sentences(train_path), trainer=trainer)
    if any(tokenizer.token_to_id(token) != token_id for token, token_id in SPECIAL_TOKENS.items()):
        raise ValueError("The trained tokenizer assigned unexpected special token IDs.")
    return tokenizer


def encode_word_groups(tokenizer, words):
    """Encode each whitespace-delimited word and keep its pieces grouped."""
    encoded = tokenizer.encode(words, is_pretokenized=True, add_special_tokens=False)
    groups = [[] for _ in words]
    for token_id, word_index in zip(encoded.ids, encoded.word_ids):
        if word_index is None or token_id == PAD_ID:
            raise ValueError("Unexpected special token while encoding text.")
        groups[word_index].append(token_id)
    if any(not group for group in groups):
        raise ValueError("An input word did not produce any subword tokens.")
    return encoded, groups


def evaluate_subwords(path, tokenizer):
    total_words = 0
    words_with_unknown = 0
    total_pieces = 0
    unknown_pieces = 0
    examples = []

    for sentence in read_sentences(path):
        words = tokenize(sentence)
        encoded, groups = encode_word_groups(tokenizer, words)
        total_words += len(words)
        words_with_unknown += sum(UNK_ID in group for group in groups)
        total_pieces += len(encoded.ids)
        unknown_pieces += encoded.ids.count(UNK_ID)
        if len(examples) < 3 and words:
            examples.append(
                {
                    "sentence": sentence,
                    "words": words,
                    "tokens": encoded.tokens,
                    "ids": encoded.ids,
                    "ids_by_word": groups,
                }
            )

    if not total_words:
        raise ValueError(f"No words found in {path.name}.")
    return {
        "whitespace_words": total_words,
        "whitespace_words_with_unknown_piece": words_with_unknown,
        "word_unknown_rate_percent": 100 * words_with_unknown / total_words,
        "subword_tokens": total_pieces,
        "unknown_subword_tokens": unknown_pieces,
        "subword_unknown_rate_percent": 100 * unknown_pieces / total_pieces,
        "examples": examples,
    }


def main():
    train_path = DATA_DIR / "train.tsv"
    validation_path = DATA_DIR / "validation.tsv"
    word_vocab = json.loads((PROJECT_DIR / "vocab.json").read_text(encoding="utf-8"))
    baseline = check_validation(validation_path, word_vocab)
    tokenizer = train_tokenizer(train_path)
    subwords = evaluate_subwords(validation_path, tokenizer)
    if subwords["whitespace_words"] != baseline["total_tokens"]:
        raise ValueError("The two methods were evaluated on different word counts.")
    report = {
        "method": "BPE on NFC-normalized text, with merges restricted to whitespace-delimited words",
        "implementation": f"tokenizers {tokenizers.__version__}",
        "training_file": train_path.name,
        "validation_file": validation_path.name,
        "target_vocabulary_size": VOCAB_SIZE,
        "minimum_merge_frequency": MIN_MERGE_FREQUENCY,
        "vocabulary_size": tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
        "whitespace_baseline": {
            "vocabulary_size": len(word_vocab),
            "whitespace_words": baseline["total_tokens"],
            "unknown_words": baseline["unknown_tokens"],
            "word_unknown_rate_percent": baseline["unknown_rate_percent"],
        },
        "subword_validation": subwords,
    }

    with TemporaryDirectory(dir=PROJECT_DIR, prefix="building-subwords-") as directory:
        staging = Path(directory)
        tokenizer.save(str(staging / TOKENIZER_FILENAME))
        (staging / REPORT_FILENAME).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for filename in (TOKENIZER_FILENAME, REPORT_FILENAME):
            (staging / filename).replace(PROJECT_DIR / filename)

    print(f"BPE vocabulary: {tokenizer.get_vocab_size():,}")
    print(f"Whitespace words with <UNK>: {baseline['unknown_rate_percent']:.2f}%")
    print(f"Words with at least one unknown BPE piece: {subwords['word_unknown_rate_percent']:.2f}%")
    print(f"Unknown BPE pieces: {subwords['subword_unknown_rate_percent']:.2f}%")


if __name__ == "__main__":
    main()
