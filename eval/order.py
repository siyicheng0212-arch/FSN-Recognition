"""Reproduce the FSN rows of Table 7 using reference labels after prediction."""

from collections import Counter, defaultdict

import numpy as np
import torch

from data.feature_bank import FeatureBank
from model.checkpoint import WEIGHTS, WINDOWS
from .predict import predict, temporal


def triples(bank):
    for seq in bank.sequences:
        for i, j, k in zip(seq, seq[1:], seq[2:]):
            yield (bank.labels[i], bank.labels[k]), j


def groups(fit, test):
    """Assign interior targets using the unique development mode for each neighbor pair."""
    if (fit.role, test.role) != ("fit", "evaluation") or fit.encoder != test.encoder:
        raise ValueError("Use development and hospital scores from the same encoder.")
    for key in ("source_group", "sample_id"):
        if {r[key] for r in fit.rows} & {r[key] for r in test.rows}:
            raise ValueError(f"Overlapping {key} across partitions.")

    counts = defaultdict(Counter)
    for pair, j in triples(fit):
        counts[pair][fit.labels[j]] += 1
    modes = {}
    for pair, labels in counts.items():
        top = labels.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            modes[pair] = top[0][0]

    result = {"Match": [], "Mismatch": []}
    for pair, j in triples(test):
        if pair in modes:
            group = "Match" if test.labels[j] == modes[pair] else "Mismatch"
            result[group].append(j)
    return result


def main():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    print("Encoder,Order,Clips,3,5,9,Full")
    for encoder, prefix in (("plain", "plain_"), ("lrm", "")):
        fit = FeatureBank(WEIGHTS / f"{prefix}fit.npz")
        test = FeatureBank(WEIGHTS / f"{prefix}hospital.npz")
        if test.encoder != encoder:
            raise ValueError(f"Expected {encoder} hospital scores.")
        correct = {}
        for window in WINDOWS:
            model, size = temporal(None, None, device, encoder, window)
            logits = predict(model, test, device, size)
            correct[window] = logits.argmax(axis=1) == np.asarray(test.labels)
        for name, ids in groups(fit, test).items():
            if not ids:
                raise ValueError(f"No {name} clips in the test set.")
            baseline = correct["1"][ids].sum()
            changes = [100 * (correct[w][ids].sum() - baseline) / len(ids)
                       for w in WINDOWS if w != "1"]
            print(encoder, name, len(ids), *(f"{value:.2f}" for value in changes), sep=",")


if __name__ == "__main__":
    main()
