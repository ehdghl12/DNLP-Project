"""Print predictions for the five demonstration pairs as TSV."""

import argparse
import csv
from pathlib import Path
import sys

import torch

from build_vocab import DATA_DIR
from pair_models import read_pairs
from run_experiments import THREADS, predict_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default=DATA_DIR.parent / "new_input_pairs.tsv")
    args = parser.parse_args()

    torch.set_num_threads(THREADS)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow((
        "id", "sentence1", "sentence2", "label", "baseline_a", "a_jaccard",
        "gru_b", "b_same_probability", "gru_c", "c_same_probability",
    ))
    for pair in read_pairs(Path(args.input)):
        scores = predict_pair(pair.left, pair.right, ("A", "B", "C"))
        baseline, b, c = scores["A"], scores["B"], scores["C"]
        writer.writerow((
            pair.sample_id, pair.left, pair.right, pair.label,
            baseline["prediction"], f"{baseline['jaccard_score']:.6f}",
            b["prediction"], f"{b['same_probability']:.6f}",
            c["prediction"], f"{c['same_probability']:.6f}",
        ))


if __name__ == "__main__":
    main()
