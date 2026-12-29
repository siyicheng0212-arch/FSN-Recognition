"""Insert the two LRMs while preserving the native VideoMAEv2 readout."""

import torch
from torch import nn

from .local import LocalRelationModule, WIDTH, require


GRID = (8, 14, 14)
INSERTION_BLOCKS = (8, 10)  # Zero-based indices of blocks 9 and 11.
SEED = 22


def parameter_layer(name):
    """Return the layer-decay index and whether the parameter trains in warmup."""
    if name.startswith(("relations.", "core.head.")):
        return 13.0, True
    require(name.startswith("core."), "Unexpected parameter prefix: " + name)
    if name.startswith("core.blocks."):
        index = int(name.split(".")[2])
        require(0 <= index < 12, "Invalid backbone block index.")
        return float(index + 1), False
    if name.startswith("core.fc_norm."):
        return 13.0, False
    return 0.0, False


class LocalClassifier(nn.Module):
    """Optionally apply an LRM after blocks 9 and 11."""

    parameter_layer = staticmethod(parameter_layer)

    def __init__(self, core, *, use_lrm=True):
        super().__init__()
        require(
            len(core.blocks) == 12
            and core.num_features == WIDTH
            and core.patch_embed.num_patches == 1568
            and (core.head.in_features, core.head.out_features) == (WIDTH, 7)
            and isinstance(core.fc_norm, nn.LayerNorm)
            and tuple(core.fc_norm.normalized_shape) == (WIDTH,)
            and not core.with_cp,
            "Expected a ViT-B/16 with mean pooling, fc_norm and a seven-class head.",
        )
        reference = next(core.parameters())
        require(reference.dtype == torch.float32, "Construct the model in FP32.")
        self.core = core
        self.relations = nn.ModuleDict({
            str(index): LocalRelationModule(seed=SEED + index)
            for index in INSERTION_BLOCKS if use_lrm
        })
        self.relations.to(reference.device)
        self.train(core.training)
        self._active = False

    def optimizer_lr_scale(self, name, layer_decay):
        layer, _ = self.parameter_layer(name)
        return layer_decay ** (13 - layer)

    def _after_block(self, key):
        def update(_module, _args, tokens):
            require(
                tokens.ndim == 3 and tuple(tokens.shape[1:]) == (1568, WIDTH),
                "Expected [B,1568,768] transformer tokens.",
            )
            grid = tokens.reshape(tokens.shape[0], *GRID, WIDTH)
            return self.relations[key](grid).reshape_as(tokens)

        return update

    def forward(self, video):
        require(
            torch.is_tensor(video)
            and video.ndim == 5
            and len(video) > 0
            and tuple(video.shape[1:]) == (3, 16, 224, 224)
            and video.dtype == torch.float32,
            "Expected ImageNet-normalized float32 RGB clips [B,3,16,224,224].",
        )
        require(not self._active, "Forward hooks cannot be re-entered.")
        self._active = True
        handles = []
        try:
            for key in self.relations:
                block = self.core.blocks[int(key)]
                handles.append(block.register_forward_hook(self._after_block(key)))
            logits = self.core(video)
            require(logits.shape == (len(video), 7), "Expected seven logits per clip.")
            return logits
        finally:
            for handle in handles:
                handle.remove()
            self._active = False
