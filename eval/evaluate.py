"""Evaluate visual or temporal predictions on labeled clips."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data.dataset import CachedVideoDataset, read_manifest
from data.extract import classify, visual
from data.feature_bank import FeatureBank
from model.checkpoint import ENCODERS, WEIGHTS, WINDOWS, atomic_json, released_models
from model.train_visual import configuration
from model.training import strict_runtime
from .predict import LABELS, predict, save_predictions, temporal


def evaluate(labels, logits):
    counts = np.zeros((7, 7), dtype=np.int64)
    np.add.at(counts, (labels, logits.argmax(1)), 1)
    correct = counts.diagonal()
    support, predicted = counts.sum(1), counts.sum(0)
    result = {"n": len(labels), "accuracy": float(correct.sum() / len(labels)),
              "confusion": counts.tolist()}
    result["per_class"] = [
        {"label_id": i, "label": label, "support": int(support[i])}
        for i, label in enumerate(LABELS)
    ]
    for name, numerator, denominator in (
        ("P", correct, predicted), ("R", correct, support),
        ("F1", 2 * correct, support + predicted),
    ):
        rates = numerator / np.maximum(denominator, 1)
        result["Macro" + name] = float(rates.mean())
        result["Weighted" + name] = float(np.average(rates, weights=support))
        for row, rate in zip(result["per_class"], rates):
            row[name] = float(rate)
    return result


def saved_visual(encoder):
    """Load the hospital logits from the single-clip BF16 evaluation."""
    prefix = "plain_" if encoder == "plain" else ""
    data = FeatureBank(WEIGHTS / f"{prefix}hospital.npz")
    model = released_models()[f"{ENCODERS[encoder]}.safetensors"]
    with np.load(WEIGHTS / "visual_hospital.npz", allow_pickle=False) as scores:
        if (data.role != "evaluation" or data.encoder != encoder
                or scores["sample_id"].tolist() != [r["sample_id"] for r in data.rows]
                or scores["label_id"].tolist() != data.labels
                or scores[encoder + "_sha256"].item() != model["training_checkpoint_sha256"]):
            raise ValueError("The saved visual scores do not match the hospital set or encoder.")
        return data, scores[encoder]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--saved-visual", choices=ENCODERS, help="Single-clip predictions from VideoMAEv2 (plain) or FSN-VideoMAEv2 (lrm)")
    source.add_argument("--manifest", type=Path, help="Visual evaluation on cached clips")
    source.add_argument("--bank", type=Path, help="ASFormer-C evaluation on frozen scores")
    parser.add_argument("--context", choices=WINDOWS)
    parser.add_argument("--encoder", choices=ENCODERS)
    parser.add_argument("--config")
    parser.add_argument("--weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = strict_runtime(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    if args.saved_visual:
        if args.context or args.encoder or args.config or args.weights:
            parser.error("--saved-visual uses the original encoder and has no context or weights option.")
        data, logits = saved_visual(args.saved_visual)
    elif args.manifest:
        manifest = read_manifest(args.manifest, role="evaluation")
        data = CachedVideoDataset(manifest, args.manifest.parent)
        if args.context:
            parser.error("--context requires --bank.")
        name = ENCODERS[args.encoder or "lrm"]
        cfg, _ = configuration(args.config or f"model/{name}.json")
        encoder = "plain" if cfg["model"]["arch"] == "videomaev2" else "lrm"
        if args.encoder and args.encoder != encoder:
            parser.error("--encoder conflicts with the visual configuration.")
        model, _ = visual(cfg, args.weights or WEIGHTS / f"{ENCODERS[encoder]}.safetensors", device)
        logits = classify(model, data, device, bf16=device.type == "cuda")
    else:
        data = FeatureBank(args.bank)
        if data.role != "evaluation":
            parser.error("Evaluation requires held-out recordings. Use eval.predict on training clips.")
        if args.encoder and args.encoder != data.encoder:
            parser.error("--encoder conflicts with the score file.")
        model, size = temporal(args.config, args.weights, device, data.encoder, args.context)
        logits = predict(model, data, device, size)
    save_predictions(args.output, data.rows, logits)
    result = evaluate(data.labels, logits)
    if args.saved_visual:
        # Row i counts clips of class i where its score exceeds each alternative.
        labels = np.asarray(data.labels)
        result["pairwise_wins"] = [
            (logits[labels == i, i, None] > logits[labels == i]).sum(axis=0).tolist()
            for i in range(len(LABELS))
        ]
    atomic_json(args.output / "metrics.json", result)
    print(f"Macro-F1 {result['MacroF1']:.2%}  Weighted F1 {result['WeightedF1']:.2%}")


if __name__ == "__main__":
    main()
