"""Extract seven raw class logits per clip with the frozen visual model."""

import argparse
from pathlib import Path

import numpy as np
import torch

from model.checkpoint import load_selected
from model.factory import build_model
from model.train_visual import configuration
from model.training import strict_runtime
from .dataset import CachedVideoDataset, read_manifest
from .feature_bank import save_bank


def visual(config, weights, device):
    model = build_model(config["model"], load_pretrained=False)
    entry = load_selected(model, weights, config)
    return model.eval().to(device), entry


@torch.inference_mode()
def classify(model, clips, device, batch_size=2, *, bf16=False):
    if batch_size < 1 or not len(clips):
        raise ValueError("Supply clips and a positive batch size.")
    outputs = []
    for i in range(0, len(clips), batch_size):
        batch = torch.stack([clips[j]["video"] for j in range(i, min(i + batch_size, len(clips)))])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            outputs.append(model(batch.to(device)).float().cpu().numpy())
    scores = np.concatenate(outputs)
    if scores.shape != (len(clips), 7) or not np.isfinite(scores).all():
        raise ValueError("Expected seven finite class scores per clip.")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="model/fsn_videomaev2.json")
    parser.add_argument("--weights", default="weights_and_features/fsn_videomaev2.safetensors")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    device = strict_runtime(args.device)
    config, _ = configuration(args.config)
    manifest = read_manifest(args.manifest)
    data = CachedVideoDataset(manifest, args.manifest.parent)
    model, entry = visual(config, args.weights, device)
    logits = classify(model, data, device, args.batch_size)
    save_bank(args.output, manifest, logits, entry)
    print(f"{len(data)} clips saved to {args.output}")


if __name__ == "__main__":
    main()
