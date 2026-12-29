"""Build the visual classifier with or without LRM."""

import importlib.util
from pathlib import Path
import sys

import torch

from .adapters import INSERTION_BLOCKS, SEED, LocalClassifier
from .checkpoint import file_sha256
from .local import LATENT, RADIUS, require

SOURCE_SHA256 = "d132c97369f25207e380e78c59294fd00b93d2f6aa0fb5c4ded19eff26a5a3cb"
K710_SHA256 = "8141a6955e0700d11bf15928fe6d61e5cfe482606fed8cfdddb1b922c0fd88ec"


def validate_model_config(config):
    """Check visual model settings before loading weights."""
    expected = {
        "arch": "videomaev2_local",
        "seed": SEED,
        "deterministic": True,
        "treatment": "delta_aligned_statistics",
        "insertion_layers": [i + 1 for i in INSERTION_BLOCKS],
        "relation_seed_offsets": list(INSERTION_BLOCKS),
        "radius": RADIUS,
        "latent": LATENT,
        "temporal_mode": "self_only",
    }
    if isinstance(config, dict) and config.get("arch") == "videomaev2":
        expected = {"arch": "videomaev2", "seed": SEED, "deterministic": True}
    paths = {"backbone_source", "pretrained"}
    require(
        isinstance(config, dict) and set(config) == set(expected) | paths,
        "Use a visual configuration from model/.",
    )
    for field, value in expected.items():
        actual = config[field]
        require(
            type(actual) is type(value) and actual == value
            and (not isinstance(value, list) or all(type(i) is int for i in actual)),
            f"Expected model.{field} = {value!r}.",
        )
    for field in paths:
        require(
            isinstance(config[field], str) and config[field].strip(),
            f"Expected a path in model.{field}.",
        )


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(
        spec is not None and spec.loader is not None, "cannot import official source"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _videomaev2(source, pretrained):
    path = source / "models/modeling_finetune.py"
    require(path.is_file() and file_sha256(path) == SOURCE_SHA256,
            "Set up the official VideoMAEv2 source as shown in README.md.")
    if pretrained is not None:
        require(pretrained.is_file() and file_sha256(pretrained) == K710_SHA256,
                "Expected the original K710 student weights.")
    module = _load_module("_fsn_official_videomaev2", path)
    torch.random.default_generator.manual_seed(SEED)
    core = module.vit_base_patch16_224(
        pretrained=False,
        img_size=224,
        num_classes=7,
        all_frames=16,
        tubelet_size=2,
        use_mean_pooling=True,
        init_scale=0.001,
        drop_path_rate=0.1,
        with_cp=False,
    )
    require(
        len(core.blocks) == 12
        and core.patch_embed.num_patches == 1568
        and (core.num_features == 768),
        "official VideoMAEv2 geometry differs",
    )
    if pretrained is None:
        return core
    payload = torch.load(pretrained, map_location="cpu", weights_only=True)
    require(
        isinstance(payload, dict) and set(payload) == {"module"},
        "expected the exact official K710 module checkpoint",
    )
    state, expected = (payload["module"], core.state_dict())
    require(
        isinstance(state, dict) and len(state) == 162 and (set(state) == set(expected)),
        "official VideoMAEv2 tensor keys differ",
    )
    require(
        tuple(state["head.weight"].shape) == (710, 768)
        and tuple(state["head.bias"].shape) == (710,),
        "expected K710 pretrained head",
    )
    heads = {"head.weight", "head.bias"}
    encoder = {k: v for k, v in state.items() if k not in heads}
    require(
        all((v.shape == expected[k].shape for k, v in encoder.items()))
        and sum((v.numel() for v in encoder.values())) == 86227200,
        "full official VideoMAEv2 encoder geometry differs",
    )
    result = core.load_state_dict(encoder, strict=False)
    require(
        set(result.missing_keys) == heads and (not result.unexpected_keys),
        "every official pretrained encoder tensor must load",
    )
    return core


def build_model(config, num_classes=7, *, load_pretrained=True):
    """Use K710 for training. Skip it when loading a complete FSN checkpoint."""
    require(type(num_classes) is int and num_classes == 7, "Expected seven classes.")
    validate_model_config(config)
    source = Path(config["backbone_source"]).expanduser()
    pretrained = Path(config["pretrained"]).expanduser() if load_pretrained else None
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        core = _videomaev2(source, pretrained)
    return LocalClassifier(core, use_lrm=config["arch"] == "videomaev2_local")
