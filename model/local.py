"""Local Relation Module for matching tokens within a feature-time slice."""

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 768
LATENT = 128
RADIUS = 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _patches(x):
    """Return [B,T,H,W,25,C] neighborhoods in row-major spatial order."""
    b, t, h, w, c = x.shape
    kernel = 2 * RADIUS + 1
    x = x.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w)
    return (
        F.unfold(x, kernel_size=kernel, padding=RADIUS)
        .reshape(b, t, c, kernel * kernel, h, w)
        .permute(0, 1, 4, 5, 3, 2)
    )


def local_correspondence(q, k, v, valid, *, direction, offset_bias):
    """Match spatial neighbors and encode the displacement and peak weight.

    Only the support mask shifts in time. Each entry reads keys and values
    from the query slice, with separate tensor paths for gradient accumulation.
    """
    require(direction in (-1, 1), "Expected a first- or last-slice mask.")
    k, v = k.clone(), v.clone()
    support = torch.roll(valid, -direction, dims=1)
    support[:, 0 if direction == -1 else -1] = False
    candidates = _patches((valid & support)[..., None].float()).squeeze(-1).bool()
    allowed = valid[..., None] & candidates

    keys, values = _patches(k), _patches(v)
    cosine = (F.normalize(q, dim=-1)[..., None, :] * F.normalize(keys, dim=-1)).sum(-1)
    scores = cosine * 10.0 + offset_bias
    weights = scores.masked_fill(~allowed, -1e9).softmax(-1) * allowed
    # An unsupported entry contributes zero, including its statistics.
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(
        torch.finfo(weights.dtype).tiny
    )
    matched = (weights[..., None] * values).sum(-2)

    axis = torch.arange(-RADIUS, RADIUS + 1, device=q.device, dtype=q.dtype) / RADIUS
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    stats = torch.cat((weights @ offsets, weights.amax(-1, keepdim=True)), dim=-1)
    return matched, stats, allowed.any(-1)


class LocalRelationModule(nn.Module):
    """Same-slice matching followed by a zero-initialized residual projection.

    On a complete grid, both entries agree at interior slices. The first
    slice retains only the second entry and the last retains only the first.
    """

    descriptor_width = LATENT + 2 * (LATENT + 3)

    def __init__(self, *, seed=30):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.norm = nn.LayerNorm(WIDTH)
            self.qkv = nn.Linear(WIDTH, 3 * LATENT)
            self.offset_bias = nn.Parameter(torch.zeros((2 * RADIUS + 1) ** 2))
            self.fuse = nn.Sequential(
                nn.Linear(self.descriptor_width, 2 * LATENT), nn.GELU()
            )
            self.up = nn.Linear(2 * LATENT, WIDTH)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def descriptor(self, q, k, v, valid):
        left, sl, hl = local_correspondence(
            q, k, v, valid, direction=-1, offset_bias=self.offset_bias
        )
        right, sr, hr = local_correspondence(
            q, k, v, valid, direction=1, offset_bias=self.offset_bias
        )
        dl = (left - v) * hl[..., None]
        dr = (right - v) * hr[..., None]
        return torch.cat((v, dl, dr, sl, sr), dim=-1)

    def forward(self, tokens, valid=None):
        require(
            tokens.ndim == 5 and tokens.shape[-1] == WIDTH,
            "Expected [B,T,H,W,768] tokens.",
        )
        if valid is None:
            valid = torch.ones(tokens.shape[:-1], dtype=torch.bool, device=tokens.device)
        require(
            valid.shape == tokens.shape[:-1] and valid.dtype == torch.bool,
            "Expected a boolean [B,T,H,W] mask.",
        )
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            q, k, v = self.qkv(self.norm(tokens.float())).chunk(3, -1)
            relation = self.descriptor(q, k, v, valid)
            residual = self.up(self.fuse(relation)) * valid[..., None]
            return tokens + residual.to(tokens.dtype)
