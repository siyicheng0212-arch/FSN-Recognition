"""Train the visual classifier and select checkpoints by full-epoch training loss."""

from __future__ import annotations
import dataclasses
import math
import os
import random
from collections import Counter
from typing import Sequence
import numpy as np
import torch
from torch.nn import functional as F
from .checkpoint import save_best


@dataclasses.dataclass(frozen=True)
class Config:
    seed: int = 22
    batch_size: int = 2
    accumulation_steps: int = 16
    warmup_epochs: int = 2
    max_epochs: int = 100
    patience: int = 5
    base_lr: float = 0.000175
    head_warmup_lr: float = 0.001
    weight_decay: float = 0.05
    layer_decay: float = 0.75
    clip_grad: float = 20.0
    horizontal_flip_probability: float = 0.5
    selection_metric: str = "FIT_weighted_CE"

    def __post_init__(self):
        counts = (self.batch_size, self.accumulation_steps, self.max_epochs, self.patience)
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("Batch size, accumulation, epochs and patience must be positive integers.")
        if type(self.warmup_epochs) is not int or not 0 <= self.warmup_epochs < self.max_epochs:
            raise ValueError("Warmup is part of max_epochs. Allow at least one fine-tuning epoch.")
        if not 0 <= self.horizontal_flip_probability <= 1:
            raise ValueError("Invalid horizontal flip probability.")
        for value in (self.base_lr, self.head_warmup_lr, self.layer_decay, self.clip_grad):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Learning rates, layer decay and gradient limit must be positive.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be nonnegative.")
        if self.selection_metric != "FIT_weighted_CE":
            raise ValueError("Visual checkpoints use the complete-epoch FIT_weighted_CE.")

    @property
    def finetune_epochs(self):
        return self.max_epochs - self.warmup_epochs

    @property
    def effective_batch_size(self):
        return self.batch_size * self.accumulation_steps


def initial_selection(metric="FIT_weighted_CE"):
    """Track the minimum full-epoch loss for one stage."""
    if metric not in ("FIT_weighted_CE", "FIT_temporal_objective"):
        raise ValueError("Expected a training loss.")
    return dict(
        best_score=None,
        best_epoch=None,
        bad_epochs=0,
        metric=metric,
        direction="min",
    )


def select(old, score, epoch):
    result = dict(old)
    if not math.isfinite(score):
        raise ValueError("The complete-epoch selection metric must be finite.")
    best = result["best_score"]
    improved = best is None or score < best
    if improved:
        result.update(best_score=score, best_epoch=epoch, bad_epochs=0)
    else:
        result["bad_epochs"] += 1
    return result, improved


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def strict_runtime(device: str | torch.device) -> torch.device:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device)
    if device.type == "cuda":
        device = torch.device(
            "cuda",
            torch.cuda.current_device() if device.index is None else device.index,
        )
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return device


def class_weights(labels: Sequence[int], device: str | torch.device) -> torch.Tensor:
    counts = Counter(labels)
    if set(counts) != set(range(7)):
        raise ValueError("The training split must include all seven classes.")
    return torch.tensor(
        [math.sqrt(len(labels) / (7 * counts[k])) for k in range(7)],
        dtype=torch.float32,
        device=device,
    )


def make_optimizer(model: torch.nn.Module, config: Config):
    """Warm up the classifier and any LRM parameters before fine-tuning the backbone."""
    groups: dict[tuple, dict] = {}
    base_lr = config.base_lr
    for name, parameter in model.named_parameters():
        layer, head = model.parameter_layer(name)
        no_decay = parameter.ndim == 1 or name.endswith(".bias")
        key = (layer, no_decay, head)
        scale = model.optimizer_lr_scale(name, config.layer_decay)
        if key not in groups:
            decay = 0.0 if no_decay else config.weight_decay
            groups[key] = {
                "params": [],
                "lr": base_lr * scale,
                "weight_decay": decay,
                "finetune_weight_decay": decay,
                "lr_scale": scale,
                "head": head,
            }
        groups[key]["params"].append(parameter)
    optimizer = torch.optim.AdamW(
        [groups[key] for key in sorted(groups)], lr=base_lr, betas=(0.9, 0.999)
    )

    def rule(group):
        def schedule(epoch):
            if epoch < config.warmup_epochs:
                if not group["head"]:
                    return 0.0
                return config.head_warmup_lr / (base_lr * group["lr_scale"])
            step = min(epoch - config.warmup_epochs, config.finetune_epochs)
            return 0.5 * (1 + math.cos(math.pi * step / config.finetune_epochs))

        return schedule

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [rule(group) for group in optimizer.param_groups]
    )
    return optimizer, scheduler


def set_phase(model: torch.nn.Module, phase: str, optimizer) -> None:
    heads = {
        id(p)
        for group in optimizer.param_groups
        if group["head"]
        for p in group["params"]
    }
    for parameter in model.parameters():
        parameter.requires_grad_(phase == "finetune" or id(parameter) in heads)
    for group in optimizer.param_groups:
        group["weight_decay"] = (
            0.0 if phase == "head_warmup" else group["finetune_weight_decay"]
        )


class Engine:
    def __init__(self, model, dataset, config, device):
        self.c = config
        self.device = torch.device(device)
        self.dataset = dataset
        self.labels = dataset.labels
        self.weights = class_weights(self.labels, self.device)
        self.model = model.to(self.device)
        self.optimizer, self.scheduler = make_optimizer(self.model, config)
        self.sampler = torch.Generator().manual_seed(config.seed)
        self.augmentation = torch.Generator().manual_seed(1000000 + config.seed)

    def train_epoch(self, epoch):
        self.model.train()
        phase = "head_warmup" if epoch <= self.c.warmup_epochs else "finetune"
        set_phase(self.model, phase, self.optimizer)
        order = torch.randperm(len(self.dataset), generator=self.sampler).tolist()
        numerators, masses = [], []
        for start in range(0, len(order), self.c.effective_batch_size):
            effective = order[start : start + self.c.effective_batch_size]
            groups = [
                effective[i : i + self.c.batch_size]
                for i in range(0, len(effective), self.c.batch_size)
            ]
            targets = [
                torch.tensor([self.labels[i] for i in ids], device=self.device)
                for ids in groups
            ]
            mass = sum(float(self.weights[y].sum()) for y in targets)
            self.optimizer.zero_grad(set_to_none=True)
            update_numerator = 0.0
            for ids, y in zip(groups, targets):
                video = torch.stack([self.dataset[i]["video"] for i in ids])
                if (
                    torch.rand((), generator=self.augmentation)
                    < self.c.horizontal_flip_probability
                ):
                    video = video.flip(-1)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    logits = self.model(video.to(self.device))
                    loss_sum = F.cross_entropy(
                        logits.float(), y, weight=self.weights, reduction="sum"
                    )
                (loss_sum / mass).backward()
                update_numerator += float(loss_sum.detach())
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.c.clip_grad, error_if_nonfinite=True
            )
            self.optimizer.step()
            numerators.append(update_numerator)
            masses.append(mass)

        return sum(numerators) / sum(masses)


def train_until_stop(engine, output, config):
    """Save the earliest epoch with the lowest weighted cross-entropy."""
    c = engine.c
    selection = initial_selection(c.selection_metric)
    for epoch in range(1, c.max_epochs + 1):
        loss = engine.train_epoch(epoch)
        selection, improved = select(selection, loss, epoch)
        engine.scheduler.step()
        if improved:
            save_best(output, engine.model, config, selection, len(engine.dataset))
        phase = "warmup" if epoch <= c.warmup_epochs else "fine-tune"
        print(f"epoch {epoch}/{c.max_epochs}  {phase}  weighted CE {loss:.6f}  "
              f"best epoch {selection['best_epoch']}", flush=True)
        if selection["bad_epochs"] >= c.patience:
            break
    return selection
