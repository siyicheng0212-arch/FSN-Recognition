"""Classify clips from stored logits or a single recording."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.dataset import CACHE_SHAPE, normalize_rgb
from data.extract import classify, visual
from data.feature_bank import FeatureBank
from model.checkpoint import ENCODERS, WEIGHTS, WINDOWS, atomic_file, atomic_json, load_selected, released_head
from model.temporal import ContextModel
from model.train_temporal import _config
from model.training import strict_runtime


LABELS = ("Disinfection", "Needle insertion", "Needle manipulation", "Sweeping movement",
          "Reperfusion approach", "Needle removal", "Fixation")


def temporal(config, weights, device, encoder, context=None):
    cfg, train, settings = _config(config or "model/asformer_9.json")
    if context is not None:
        if config and context != settings["context"]:
            raise ValueError("Use the context from the provided configuration.")
        settings["context"] = context
    if cfg.setdefault("encoder", encoder) != encoder:
        raise ValueError("The visual encoder differs from the ASFormer-C training configuration.")
    model = ContextModel(**settings)
    load_selected(model, weights or released_head(encoder, settings["context"]), cfg)
    return model.eval().to(device), train.batch_sequences


def save_predictions(output, rows, logits):
    if logits.shape != (len(rows), 7) or not np.isfinite(logits).all():
        raise ValueError("Expected seven finite scores per clip.")
    atomic_file(output / "logits.npy", lambda f: np.save(f, logits, allow_pickle=False))
    predictions = [{"sample_id": r["sample_id"], "prediction": int(y)}
                   for r, y in zip(rows, logits.argmax(1))]
    atomic_json(output / "predictions.json", predictions)


@torch.inference_mode()
def predict(model, bank, device, batch_size):
    """Return predictions in input row order, regardless of sequence ordering."""
    out = np.empty((len(bank), 7), dtype=np.float32)
    model.eval()
    for start in range(0, len(bank.sequences), batch_size):
        batch = list(range(start, min(start + batch_size, len(bank.sequences))))
        features, _, valid, sequences = bank.batch(batch, device)
        logits = model(features, valid).cpu().numpy()
        for i, rows in enumerate(sequences):
            out[rows] = logits[i, :len(rows)]
    return out


class RGBClips:
    def __init__(self, pixels):
        if pixels.ndim != 5 or pixels.shape[1:] != CACHE_SHAPE or pixels.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [N,16,224,224,3].")
        self.pixels = pixels

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, index):
        return {"video": normalize_rgb(self.pixels[index])}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="One nine-clip recording")
    source.add_argument("--bank", type=Path, help="A .npz file of visual logits and clip metadata")
    source.add_argument("--rgb", type=Path, help="Ordered RGB clips from one recording")
    source.add_argument("--scores", type=Path, help="Ordered visual logits from one recording")
    parser.add_argument("--config")
    parser.add_argument("--weights")
    parser.add_argument("--context", choices=WINDOWS)
    parser.add_argument("--encoder", choices=ENCODERS, help="Inferred from --bank, otherwise lrm")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output and not args.bank:
        parser.error("Use --output with --bank. Single recordings print to the terminal.")
    device = strict_runtime(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    bank = FeatureBank(args.bank) if args.bank else None
    if bank and args.encoder and args.encoder != bank.encoder:
        parser.error("--encoder conflicts with the score file.")
    encoder = bank.encoder if bank else args.encoder or "lrm"
    model, batch_size = temporal(args.config, args.weights, device, encoder, args.context)
    if args.bank:
        if not args.output:
            parser.error("--bank requires --output")
        save_predictions(args.output, bank.rows, predict(model, bank, device, batch_size))
        print(f"{len(bank)} clips from {len(bank.sequences)} recordings")
        return
    if args.example:
        bank = FeatureBank(WEIGHTS / ("plain_fit.npz" if encoder == "plain" else "fit.npz"))
        scores = bank.array[next(seq for seq in bank.sequences if len(seq) == 9)]
    elif args.scores:
        scores = np.load(args.scores, allow_pickle=False)
    else:
        clips = RGBClips(np.load(args.rgb, mmap_mode="r", allow_pickle=False))
        name = ENCODERS[encoder]
        cfg = json.loads(Path(f"model/{name}.json").read_text())
        backbone, _ = visual(cfg, WEIGHTS / f"{name}.safetensors", device)
        scores = classify(backbone, clips, device)
    if (scores.ndim != 2 or scores.shape[1] != 7 or not len(scores)
            or scores.dtype != np.float32 or not np.isfinite(scores).all()):
        raise ValueError("Expected finite FP32 logits with shape [N,7].")
    x = torch.from_numpy(scores).unsqueeze(0).to(device)
    valid = torch.ones((1, len(scores)), device=device, dtype=torch.bool)
    labels = model(x, valid)[0].argmax(-1).tolist()
    print("clip\tclass_id\tprediction")
    for i, label in enumerate(labels, 1):
        print(f"{i}\t{label}\t{LABELS[label]}")


if __name__ == "__main__":
    main()
