"""Train and run Baseline A, GRU-B and GRU-C on Korean PAWS-X."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from torch import nn
from torch.utils.data import DataLoader

from build_vocab import DATA_DIR, PROJECT_DIR, tokenize
from pair_models import (
    AlignedSentencePairGRU,
    HIGH_OVERLAP,
    classification_metrics,
    collate_pairs,
    encode_pair_orders,
    load_gru,
    load_tokenizer,
    read_pairs,
    tokenize_pairs,
    tokenizer_digest,
    word_overlap,
)


OUTPUT_DIR = PROJECT_DIR / "model_results"
BASELINE_FILE = "baseline_a.json"
VALIDATION_REPORT = "gru_validation.json"
ORDERS = {"B": "original", "C": "sorted"}
CHECKPOINT_FILES = {"B": "gru_b.pt", "C": "gru_c.pt"}
MODEL_LABELS = {"A": "Baseline A", "B": "GRU-B", "C": "GRU-C"}
SEED = 42
EPOCHS = 6
BATCH_SIZE = 128
LEARNING_RATE = 0.001
THREADS = 4
DECISION_THRESHOLD = 0.5
MODEL_DIMENSIONS = {"embedding_dim": 64, "hidden_dim": 64, "dropout": 0.2}


def fit_baseline(validation_pairs):
    scores = [word_overlap(pair.left, pair.right) for pair in validation_pairs]
    labels = [pair.label for pair in validation_pairs]
    best = None
    for threshold in sorted(set(scores) | {math.nextafter(1.0, math.inf)}):
        metrics = classification_metrics(labels, [int(score >= threshold) for score in scores])
        if best is None or (metrics["macro_f1"], metrics["accuracy"]) > (
            best["validation"]["macro_f1"],
            best["validation"]["accuracy"],
        ):
            best = {"method": "Jaccard overlap of whitespace words", "threshold": threshold, "validation": metrics}
    return best


@torch.inference_mode()
def gru_predictions(model, examples):
    model.eval()
    predictions = []
    for padded, lengths, _ in DataLoader(examples, batch_size=BATCH_SIZE, collate_fn=collate_pairs):
        predictions.extend((model(padded, lengths) >= 0).long().tolist())
    return predictions


def train_gru(name, train_samples, validation_samples, config, digest, output_path):
    torch.manual_seed(SEED)
    model = AlignedSentencePairGRU(**config)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.BCEWithLogitsLoss()
    validation_labels = [label for _, _, label in validation_samples]
    generator = torch.Generator().manual_seed(SEED)
    train_batches = DataLoader(
        train_samples, batch_size=BATCH_SIZE, shuffle=True, generator=generator, collate_fn=collate_pairs
    )
    history = []
    best = None
    for epoch in range(1, EPOCHS + 1):
        started = monotonic()
        model.train()
        loss_sum = 0.0
        for padded, lengths, labels in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(padded, lengths), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        metrics = classification_metrics(validation_labels, gru_predictions(model, validation_samples))
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_samples), **metrics})
        if best is None or metrics["macro_f1"] > best["validation"]["macro_f1"]:
            best = {
                "state_dict": {key: value.detach().clone() for key, value in model.state_dict().items()},
                "model_config": config,
                "tokenizer_sha256": digest,
                "word_order": ORDERS[name],
                "best_epoch": epoch,
                "validation": metrics,
            }
        print(
            f"{MODEL_LABELS[name]} epoch {epoch}/{EPOCHS} | loss {history[-1]['train_loss']:.4f} | "
            f"validation accuracy {metrics['accuracy']:.4f} | "
            f"macro-F1 {metrics['macro_f1']:.4f} | {monotonic() - started:.1f}s",
            flush=True,
        )
    best["history"] = history
    torch.save(best, output_path)


def evaluate_predictions(labels, overlaps, outputs):
    metrics = classification_metrics(labels, outputs)
    negatives = [
        index for index, (label, overlap) in enumerate(zip(labels, overlaps))
        if label == 0 and overlap >= HIGH_OVERLAP
    ]
    correct = sum(outputs[index] == 0 for index in negatives)
    metrics["high_overlap_negative_pairs"] = {
        "count": len(negatives),
        "correct": correct,
        "accuracy": correct / len(negatives) if negatives else None,
    }
    return metrics


def run_experiments():
    tokenizer = load_tokenizer()
    digest = tokenizer_digest()
    train_pairs = read_pairs(DATA_DIR / "train.tsv")
    validation_pairs = read_pairs(DATA_DIR / "validation.tsv")
    baseline = fit_baseline(validation_pairs)
    print(f"Baseline A validation-selected Jaccard threshold: {baseline['threshold']:.4f}", flush=True)
    train = tokenize_pairs(tokenizer, train_pairs)
    validation = tokenize_pairs(tokenizer, validation_pairs)
    config = {"vocab_size": tokenizer.get_vocab_size(), **MODEL_DIMENSIONS}
    print(f"Prepared {len(train_pairs):,} training and {len(validation_pairs):,} validation pairs.", flush=True)

    with TemporaryDirectory(dir=PROJECT_DIR, prefix="training-pairs-") as directory:
        staging = Path(directory)
        (staging / BASELINE_FILE).write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        for name, order in ORDERS.items():
            train_gru(name, train[order], validation[order], config, digest, staging / CHECKPOINT_FILES[name])
        report = {
            "training": {
                "train_pairs": len(train_pairs),
                "seed": SEED,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "optimizer": "Adam",
                "learning_rate": LEARNING_RATE,
                "decision_threshold": DECISION_THRESHOLD,
                "model": config,
                "tokenizer_sha256": digest,
            }
        }
        (staging / VALIDATION_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        OUTPUT_DIR.mkdir(exist_ok=True)
        for path in staging.iterdir():
            path.replace(OUTPUT_DIR / path.name)


@torch.inference_mode()
def predict_pair(left, right, names):
    if not tokenize(left) or not tokenize(right):
        raise ValueError("Enter two nonempty sentences.")
    result = {}
    if "A" in names:
        baseline = json.loads((OUTPUT_DIR / BASELINE_FILE).read_text(encoding="utf-8"))
        score = word_overlap(left, right)
        result["A"] = {"prediction": int(score >= baseline["threshold"]), "jaccard_score": score}
    if any(name in ORDERS for name in names):
        tokenizer = load_tokenizer()
        digest = tokenizer_digest()
        original, reordered = encode_pair_orders(tokenizer, left, right)
        inputs = {"original": original, "sorted": reordered}
        for name in names:
            if name in ORDERS:
                model, saved = load_gru(OUTPUT_DIR / CHECKPOINT_FILES[name], digest)
                padded, lengths, _ = collate_pairs([(*inputs[saved["word_order"]], 0)])
                probability = model(padded, lengths).sigmoid().item()
                result[name] = {"prediction": int(probability >= DECISION_THRESHOLD), "same_probability": probability}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("train", help="Fit Baseline A and train GRU-B and GRU-C.")
    commands.add_parser("evaluate", help="Evaluate Baseline A and the saved GRUs.")
    predict = commands.add_parser("predict", help="Classify a new sentence pair.")
    predict.add_argument("left")
    predict.add_argument("right")
    predict.add_argument("--model", choices=("A", "B", "C", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    if args.command == "predict":
        names = ("A", "B", "C") if args.model == "all" else (args.model,)
        scores = predict_pair(args.left, args.right, names)
        print(json.dumps({MODEL_LABELS[name]: score for name, score in scores.items()}, ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        from evaluate_final_gru import main as evaluate_main

        evaluate_main()
    else:
        run_experiments()


if __name__ == "__main__":
    main()
