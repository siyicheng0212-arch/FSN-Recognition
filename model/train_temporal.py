"""Train ASFormer-C on frozen clip scores."""
import argparse
import dataclasses
import json
import math
import random
from pathlib import Path

import torch

from .checkpoint import save_best
from data.feature_bank import FeatureBank
from data.sequences import require
from .temporal import ContextModel, temporal_objective
from .training import initial_selection, seed_all, select, strict_runtime


@dataclasses.dataclass(frozen=True)
class TemporalConfig:
    seed: int = 22
    max_epochs: int = 100
    patience: int = 5
    batch_sequences: int = 16
    lr: float = 0.001
    weight_decay: float = 0.01
    grad_clip: float = 5.0

    def __post_init__(self):
        require(
            type(self.seed) is int
            and self.seed >= 0
            and type(self.max_epochs) is int
            and self.max_epochs > 0
            and type(self.patience) is int
            and self.patience > 0
            and type(self.batch_sequences) is int
            and self.batch_sequences > 0,
            "invalid temporal integer configuration",
        )
        require(
            math.isfinite(self.lr)
            and self.lr > 0
            and math.isfinite(self.weight_decay)
            and self.weight_decay >= 0
            and math.isfinite(self.grad_clip)
            and self.grad_clip > 0,
            "invalid AdamW or gradient-clipping configuration",
        )


def _config(path):
    obj = json.loads(Path(path).read_text())
    config = TemporalConfig(**obj.get("training", {}))
    settings = obj["temporal"]
    require(settings.setdefault("seed", config.seed) == config.seed, "Head/training seed mismatch.")
    cfg = {"temporal": settings, "training": dataclasses.asdict(config)}
    if "encoder" in obj:
        cfg["encoder"] = obj["encoder"]
    return cfg, config, settings


def train(config_path, bank, output, device, context=None):
    cfg, c, settings = _config(config_path)
    require(bank.role == "fit", "Train on a fit bank.")
    require(cfg.setdefault("encoder", bank.encoder) == bank.encoder, "Incompatible visual encoder.")
    if context is not None:
        settings["context"] = context
    seed_all(c.seed)
    model = ContextModel(**settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    selection = initial_selection("FIT_temporal_objective")
    for epoch in range(1, c.max_epochs + 1):
        model.train()
        order = list(range(len(bank.sequences)))
        random.Random((c.seed << 32) + epoch).shuffle(order)
        total = 0.0
        for start in range(0, len(order), c.batch_sequences):
            x, y, valid, seq = bank.batch(order[start:start + c.batch_sequences], device)
            optimizer.zero_grad(set_to_none=True)
            stages = model(x, valid, all_stages=True)
            loss, _, _ = temporal_objective(stages, y, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item() * sum(map(len, seq))
        score = total / len(bank)
        selection, improved = select(selection, score, epoch)
        if improved:
            save_best(output, model, cfg, selection, len(bank))
        print(f"epoch {epoch}/{c.max_epochs}  temporal loss {score:.6f}  "
              f"best epoch {selection['best_epoch']}", flush=True)
        if selection["bad_epochs"] >= c.patience:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="model/asformer_9.json")
    parser.add_argument("--context", choices=("1", "3", "5", "9", "full"),
                        help="Maximum clips per target, including the target (default: from config).")
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = strict_runtime(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    train(args.config, FeatureBank(args.bank), args.output, device, args.context)


if __name__ == "__main__":
    main()
