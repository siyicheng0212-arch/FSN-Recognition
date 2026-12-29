"""Seven raw visual scores per clip, grouped by recording."""

import json

import numpy as np
import torch

from model.checkpoint import atomic_file, released_models
from .sequences import require, sequence_metadata


PROTOCOLS = {"lrm": "fsn_videomaev2_raw7_fp32", "plain": "videomaev2_raw7_fp32"}


def _check_scores(logits, n, visual, encoder):
    require(isinstance(logits, np.ndarray) and logits.dtype == np.float32
            and logits.shape == (n, 7) and np.isfinite(logits).all(),
            f"Expected finite FP32 logits of shape [{n}, 7].")
    digest = visual.get("sha256") if isinstance(visual, dict) else None
    require(isinstance(digest, str) and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            and type(visual.get("selected_epoch")) is int and visual["selected_epoch"] > 0,
            "Missing visual checkpoint or selected epoch.")
    for model in released_models().values():
        if digest in (model["sha256"], model.get("training_checkpoint_sha256")):
            require("context" not in model and model["encoder"] == encoder
                    and model["epoch"] == visual["selected_epoch"],
                    "Score provenance conflicts with the selected visual model.")


def save_bank(path, manifest, logits, checkpoint):
    data = sequence_metadata(manifest)
    data["visual_checkpoint"] = {"sha256": checkpoint["sha256"], "selected_epoch": checkpoint["epoch"]}
    data["feature_protocol"] = PROTOCOLS[checkpoint["encoder"]]
    ids = np.asarray([r["sample_id"] for r in data["samples"]])
    _check_scores(logits, len(ids), data["visual_checkpoint"], checkpoint["encoder"])
    atomic_file(path, lambda f: np.savez_compressed(
        f, logits=logits, sample_id=ids,
        metadata=json.dumps(data, allow_nan=False, separators=(",", ":")),
    ))


class FeatureBank:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as bank:
            require(sorted(bank.files) == ["logits", "metadata", "sample_id"],
                    "Expected logits, metadata and sample_id.")
            obj = json.loads(bank["metadata"].item())
            require(isinstance(obj, dict) and obj.get("feature_protocol") in PROTOCOLS.values(),
                    "Expected raw VideoMAEv2 or FSN-VideoMAEv2 logits.")
            self.encoder = next(k for k, v in PROTOCOLS.items() if obj["feature_protocol"] == v)
            metadata = sequence_metadata(obj)
            self.rows = metadata["samples"]
            require(bank["sample_id"].tolist() == [r["sample_id"] for r in self.rows],
                    "Score and annotation order differ.")
            self.array = bank["logits"]
            _check_scores(self.array, len(self.rows), obj.get("visual_checkpoint"), self.encoder)
        self.width = self.array.shape[1]
        self.sequences = metadata["sequences"]
        self.labels = [row["label_id"] for row in self.rows]
        self.role = metadata["role"]

    def __len__(self):
        return len(self.rows)

    def batch(self, indices, device="cpu"):
        require(
            indices
            and len(set(indices)) == len(indices)
            and all(0 <= i < len(self.sequences) for i in indices),
            "unique valid sequence indices required",
        )
        seq = [self.sequences[i] for i in indices]
        length = max(map(len, seq))
        x = torch.zeros(len(seq), length, self.width, dtype=torch.float32)
        y = torch.zeros(len(seq), length, dtype=torch.long)
        valid = torch.zeros(len(seq), length, dtype=torch.bool)
        for row, ids in enumerate(seq):
            x[row, : len(ids)] = torch.from_numpy(np.array(self.array[ids], copy=True))
            y[row, : len(ids)] = torch.tensor([self.labels[i] for i in ids])
            valid[row, : len(ids)] = True
        return x.to(device), y.to(device), valid.to(device), seq
