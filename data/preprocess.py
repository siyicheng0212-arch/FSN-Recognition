"""Sample 16 RGB frames by presentation time and center-crop to 224 × 224."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from model.checkpoint import atomic_file, atomic_json, file_sha256
from .dataset import PREPROCESSING
from .sequences import validate_samples


def select_indices(pts, start, end, count=16):
    pts = np.asarray(pts, np.float64)
    if (
        pts.ndim != 2
        or pts.shape[1] != 2
        or not np.isfinite(pts).all()
        or not np.all(pts[:, 1] > pts[:, 0])
        or not 0 <= start < end
    ):
        raise ValueError("valid source timestamps and a nonempty interval required")
    centres = pts.mean(1)
    if not np.all(np.diff(centres) >= 0):
        raise ValueError("source presentation times must be nondecreasing")
    ix = np.flatnonzero((centres >= start) & (centres < end))
    if not len(ix):
        raise ValueError("annotation contains no actual frame centre")
    targets = start + (np.arange(count) + 0.5) * (end - start) / count
    values = centres[ix]
    right = np.searchsorted(values, targets).clip(0, len(values) - 1)
    left = (right - 1).clip(0, len(values) - 1)
    return ix[
        np.where(
            abs(values[left] - targets) <= abs(values[right] - targets), left, right
        )
    ]


def crop_rgb(frames):
    import cv2

    x = np.asarray(frames)
    if x.dtype != np.uint8 or x.ndim != 4 or x.shape[0] != 16 or x.shape[-1] != 3:
        raise ValueError("sixteen uint8 RGB source frames required")
    h, w = x.shape[1:3]
    nh, nw = (int(256 * h / w), 256) if w < h else (256, int(256 * w / h))
    y, z = int(round((nh - 224) / 2)), int(round((nw - 224) / 2))
    return np.ascontiguousarray(
        np.stack(
            [
                cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)[
                    y : y + 224, z : z + 224
                ]
                for a in x
            ]
        )
    )


def build(source_manifest, data_root, output):
    source = json.loads(Path(source_manifest).read_text())
    rows, counts = validate_samples(source)
    if not all(isinstance(r.get("video_path"), str) and r["video_path"].strip() for r in rows):
        raise ValueError("Each clip requires a video_path.")
    root, out = Path(data_root).resolve(), Path(output)
    paths = [(root / row["video_path"]).resolve() for row in rows]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError("Video files must be under the data root.")
    if out.exists():
        raise ValueError(
            "Choose a new output directory to preserve the existing cache."
        )
    from decord import VideoReader, cpu

    out.mkdir(parents=True)
    (out / "rgb").mkdir()
    result = []
    reader = key = pts = None
    for row, path in zip(rows, paths):
        if key != path:
            reader = VideoReader(str(path), num_threads=1, ctx=cpu(0))
            pts = np.asarray(
                reader.get_frame_timestamp(np.arange(len(reader))), np.float64
            )
            key = path
        start, end = row["start_sec"], row["end_sec"]
        if end > pts[-1, 1] + 0.001:
            raise ValueError("annotation ends beyond the source video")
        indices = select_indices(pts, start, end)
        pixels = crop_rgb(reader.get_batch(indices.tolist()).asnumpy())
        name = hashlib.sha256(row["sample_id"].encode()).hexdigest() + ".npy"
        target = out / "rgb" / name
        atomic_file(target, lambda f: np.save(f, pixels, allow_pickle=False))
        item = {k: v for k, v in row.items() if k != "video_path"}
        item.update(
            cache_path="rgb/" + name,
            frame_indices=indices.tolist(),
            cache_sha256=file_sha256(target),
        )
        result.append(item)
    manifest = dict(
        schema="fsn-rgb16-manifest-v1",
        role=source["role"],
        cohort_version=source.get("cohort_version", "custom"),
        class_counts=counts,
        preprocessing=PREPROCESSING,
        samples=result,
    )
    for key in ("sequences", "max_gap_seconds", "sequence_mode"):
        if key in source:
            manifest[key] = source[key]
    atomic_json(out / "manifest.json", manifest)
    return dict(samples=len(result), manifest="manifest.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    print(json.dumps(build(a.source_manifest, a.data_root, a.output)))


if __name__ == "__main__":
    main()
