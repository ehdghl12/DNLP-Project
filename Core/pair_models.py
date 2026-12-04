"""Input encoding and models for Korean PAWS-X sentence pairs."""

import csv
import hashlib
from dataclasses import dataclass
from itertools import chain

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from build_subword_vocab import TOKENIZER_FILENAME, encode_word_groups
from build_vocab import PAD_ID, PROJECT_DIR, UNK_ID, tokenize


TOKENIZER_PATH = PROJECT_DIR / TOKENIZER_FILENAME
HIGH_OVERLAP = 0.80


@dataclass(frozen=True)
class SentencePair:
    sample_id: str
    left: str
    right: str
    label: int


def read_pairs(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        return [
            SentencePair(row["id"], row["sentence1"], row["sentence2"], int(row["label"]))
            for row in reader
        ]


def word_overlap(left, right):
    left_words, right_words = set(tokenize(left)), set(tokenize(right))
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def encode_pair_orders(tokenizer, left, right):
    original = []
    ordered_by_word = []
    for sentence in (left, right):
        words = tokenize(sentence)
        if not words:
            raise ValueError("Enter two nonempty sentences.")
        encoded, groups = encode_word_groups(tokenizer, words)
        sorted_groups = [group for _, group in sorted(zip(words, groups), key=lambda item: item[0])]
        original.append(encoded.ids)
        ordered_by_word.append(list(chain.from_iterable(sorted_groups)))
    return original, ordered_by_word


def tokenize_pairs(tokenizer, pairs):
    samples = {"original": [], "sorted": []}
    for pair in pairs:
        original, reordered = encode_pair_orders(tokenizer, pair.left, pair.right)
        samples["original"].append((*original, pair.label))
        samples["sorted"].append((*reordered, pair.label))
    return samples


def collate_pairs(samples):
    left, right, labels = zip(*samples)
    sentences = [torch.tensor(ids, dtype=torch.long) for ids in (*left, *right)]
    lengths = torch.tensor([len(sentence) for sentence in sentences], dtype=torch.long)
    padded = pad_sequence(sentences, batch_first=True, padding_value=PAD_ID)
    return padded, lengths, torch.tensor(labels, dtype=torch.float32)


class AlignedSentencePairGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.encoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(18 * hidden_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def summarize(states, aligned, mask):
        compared = torch.cat((states, (states - aligned).abs(), states * aligned), dim=-1)
        valid = mask.unsqueeze(-1)
        means = compared.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1)
        maxima = compared.masked_fill(~valid, float("-inf")).amax(dim=1)
        return torch.cat((means, maxima), dim=1)

    @staticmethod
    def token_coverage(left, right, left_mask, right_mask):
        left_known = left_mask & left.ne(UNK_ID)
        right_known = right_mask & right.ne(UNK_ID)
        matches = left.unsqueeze(2).eq(right.unsqueeze(1))
        matches = matches & left_known.unsqueeze(2) & right_known.unsqueeze(1)
        left_fraction = matches.any(dim=2).sum(dim=1) / left_mask.sum(dim=1)
        right_fraction = matches.any(dim=1).sum(dim=1) / right_mask.sum(dim=1)
        return torch.stack(
            ((left_fraction + right_fraction) / 2, (left_fraction - right_fraction).abs()), dim=1
        )

    def forward(self, padded, lengths):
        output, _ = self.encoder(self.embedding(padded))
        left, right = output.chunk(2, dim=0)
        left_ids, right_ids = padded.chunk(2, dim=0)
        mask = torch.arange(padded.size(1), device=padded.device) < lengths.unsqueeze(1)
        left_mask, right_mask = mask.chunk(2, dim=0)

        similarity = 6.0 * torch.bmm(F.normalize(left, dim=-1), F.normalize(right, dim=-1).transpose(1, 2))
        left_weights = similarity.masked_fill(~right_mask.unsqueeze(1), float("-inf")).softmax(dim=2)
        right_weights = similarity.transpose(1, 2).masked_fill(~left_mask.unsqueeze(1), float("-inf")).softmax(dim=2)
        left_summary = self.summarize(left, left_weights.bmm(right), left_mask)
        right_summary = self.summarize(right, right_weights.bmm(left), right_mask)
        features = torch.cat(
            (
                (left_summary - right_summary).abs(),
                left_summary * right_summary,
                (left_summary + right_summary) / 2,
                self.token_coverage(left_ids, right_ids, left_mask, right_mask),
            ),
            dim=1,
        )
        return self.classifier(features).squeeze(1)


def load_tokenizer():
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def tokenizer_digest(path=TOKENIZER_PATH):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gru(path, tokenizer_sha256):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("The checkpoint and tokenizer vocabulary do not match.")
    model = AlignedSentencePairGRU(**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


def classification_metrics(labels, predictions):
    if len(labels) != len(predictions):
        raise ValueError("The label and prediction counts differ.")
    confusion = [[0, 0], [0, 0]]
    for label, prediction in zip(labels, predictions):
        confusion[label][prediction] += 1
    (tn, fp), (fn, tp) = confusion
    count = len(labels)
    f1_zero_denominator = 2 * tn + fp + fn
    f1_one_denominator = 2 * tp + fp + fn
    f1_zero = 2 * tn / f1_zero_denominator if f1_zero_denominator else 0.0
    f1_one = 2 * tp / f1_one_denominator if f1_one_denominator else 0.0
    return {
        "count": count,
        "accuracy": (tn + tp) / count if count else None,
        "macro_f1": (f1_zero + f1_one) / 2 if count else None,
        "confusion_matrix": confusion,
    }
