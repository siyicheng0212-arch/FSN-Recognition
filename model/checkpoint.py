"""Selected weights and prediction files."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path


def atomic_file(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        writer(stream)
    os.replace(temporary, path)


def atomic_json(path, value):
    raw = (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    atomic_file(path, lambda stream: stream.write(raw))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_best(output, model, config, selection, clips):
    """Store only tensors. Keep the selected configuration beside them."""
    from safetensors.torch import save_file

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    tmp, best = output / "best.safetensors.tmp", output / "best.safetensors"
    save_file(tensors, str(tmp))
    os.replace(tmp, best)
    atomic_json(output / "config.json", config)
    atomic_json(output / "selection.json", {
        "epoch": selection["best_epoch"],
        "metric": selection["metric"],
        "loss": selection["best_score"],
        "training_clips": clips,
        "sha256": file_sha256(best),
    })


ENCODERS = {"plain": "videomaev2", "lrm": "fsn_videomaev2"}
WINDOWS = ("1", "3", "5", "9", "full")
WEIGHTS = Path("weights_and_features")


def released_models():
    return json.loads(Path(__file__).with_name("checkpoints.json").read_text())


def released_head(encoder, context):
    prefix = "plain_" if encoder == "plain" else ""
    return WEIGHTS / f"{prefix}asformer_{context}.safetensors"


def load_selected(model, path, config):
    from safetensors.torch import load_file

    path = Path(path)
    key = "temporal" if "temporal" in config else "model"
    if path.name == "best.safetensors":
        entry = json.loads((path.parent / "selection.json").read_text())
        saved = json.loads((path.parent / "config.json").read_text())
        if key == "temporal" and saved.get("encoder", "lrm") != config.get("encoder", "lrm"):
            raise ValueError("The selected head was trained on a different visual encoder.")
    else:
        entry = released_models().get(path.name)
        if not entry or ("context" in entry) != (key == "temporal"):
            raise ValueError("Expected a release checkpoint or a saved best.safetensors file.")
        name = "asformer_9" if key == "temporal" else ENCODERS[entry["encoder"]]
        saved = json.loads(Path(__file__).with_name(name + ".json").read_text())
        if key == "temporal":
            if config.get("encoder") != entry["encoder"]:
                raise ValueError("Visual scores and ASFormer-C weights use different encoders.")
            saved[key]["context"] = entry["context"]
    if saved.get(key) != config[key]:
        raise ValueError("Use the model configuration saved with these weights.")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Download the corresponding release file.")
    if file_sha256(path) != entry["sha256"]:
        raise ValueError("Model file differs from the selected weights.")
    model.load_state_dict(load_file(str(path)), strict=True)
    if key == "model":
        entry["encoder"] = "plain" if config[key]["arch"] == "videomaev2" else "lrm"
    return entry
