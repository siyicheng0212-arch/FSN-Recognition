"""Train VideoMAEv2 with or without LRM on cached RGB clips."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from data.dataset import CACHE_SHAPE, PREPROCESSING, CachedVideoDataset, read_manifest
from .training import Config, Engine, seed_all, strict_runtime, train_until_stop


def configuration(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    params = config.get("training", {})
    if "epochs" in params:
        if "max_epochs" in params:
            raise ValueError("Use max_epochs alone for the total number of epochs.")
        params["max_epochs"] = params.pop("epochs") + params.get("warmup_epochs", Config.warmup_epochs)
    training = Config(**params)
    if config["model"].setdefault("seed", training.seed) != training.seed:
        raise ValueError("Model and training seeds must agree.")
    fixed = {
        "normalization": "imagenet",
        "frames": CACHE_SHAPE[0],
        "resize_short_side": PREPROCESSING["resize_short_side"],
        "center_crop": PREPROCESSING["center_crop"],
    }
    if any(fixed.get(k) != v for k, v in config.get("input", {}).items()):
        raise ValueError("Expected ImageNet-normalized RGB16, short side 256, center crop 224.")
    return {"model": config["model"], "training": asdict(training)}, training


def train(args):
    from .factory import build_model

    config, training = configuration(args.config)
    manifest = read_manifest(args.fit_manifest, role="fit")
    fit = CachedVideoDataset(manifest, args.data_root or Path(args.fit_manifest).parent)
    device = strict_runtime(args.device)
    seed_all(training.seed)
    model = build_model(config["model"], num_classes=7)
    engine = Engine(model, fit, training, device)
    selection = train_until_stop(engine, Path(args.output), config)
    print(json.dumps(selection))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="model/fsn_videomaev2.json")
    parser.add_argument("--fit-manifest", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args(argv))


if __name__ == "__main__":
    main()
