"""Read cached clips and normalize the 16 RGB frames."""

from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import torch

from .sequences import validate_samples

CACHE_SHAPE = (16, 224, 224, 3)
PREPROCESSING = {
    "cache_dtype": "uint8",
    "cache_shape": list(CACHE_SHAPE),
    "color": "RGB",
    "resize_short_side": 256,
    "center_crop": 224,
    "scale": "RGB/255",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "tensor_layout": "C,T,H,W",
}


def read_manifest(path, *, role=None):
    obj = json.loads(Path(path).read_text())
    rows, _ = validate_samples(obj, role)
    if obj.get("preprocessing", PREPROCESSING) != PREPROCESSING:
        raise ValueError("Expected 16 RGB frames resized to a short side of 256 and center-cropped to 224.")
    paths = set()
    for row in rows:
        cache = row.get("cache_path")
        if not isinstance(cache, str) or not cache.strip():
            raise ValueError(f"Missing cache_path for {row['sample_id']}.")
        path = Path(os.path.normpath(cache))
        if path.is_absolute() or ".." in path.parts or path in paths:
            raise ValueError(f"Expected a unique relative cache_path for {row['sample_id']}.")
        paths.add(path)
    return obj


def normalize_rgb(pixels):
    """Convert uint8 [16,224,224,3] RGB to float32 [3,16,224,224]."""
    if pixels.shape != CACHE_SHAPE or pixels.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB cache with shape [16,224,224,3].")
    mean, std = PREPROCESSING["mean"], PREPROCESSING["std"]
    video = (
        torch.from_numpy(np.array(pixels, copy=True))
        .permute(3, 0, 1, 2).float().div_(255)
    )
    video.sub_(video.new_tensor(mean).view(3, 1, 1, 1))
    video.div_(video.new_tensor(std).view(3, 1, 1, 1))
    return video


class CachedVideoDataset:
    def __init__(self, manifest, data_root):
        self.rows = manifest["samples"]
        self.labels = [row["label_id"] for row in self.rows]
        root = Path(data_root).resolve()
        self.paths = [(root / row["cache_path"]).resolve() for row in self.rows]
        if len(set(self.paths)) != len(self.paths) or any(not p.is_relative_to(root) for p in self.paths):
            raise ValueError("Expected distinct cache files under the data root.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        pixels = np.load(self.paths[index], allow_pickle=False, mmap_mode="r")
        video = normalize_rgb(pixels)
        return {
            "video": video,
            "label": row["label_id"],
            "sample_id": row["sample_id"],
            "frame_indices": row.get("frame_indices", []),
        }
