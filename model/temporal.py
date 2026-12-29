"""ASFormer-C prediction from frozen clip scores.

Each target receives a window of clips from the same recording. The ASFormer
implementation is adapted from ChinaYi/ASFormer under the MIT license
(see licenses/LICENSE_asformer.txt).
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def decoder_scale(idx_decoder, p=3):
    return math.exp(-p * idx_decoder)


class AttentionHelper(nn.Module):
    """Scaled dot-product attention with a sliding-window mask."""

    def __init__(self):
        super(AttentionHelper, self).__init__()
        self.softmax = nn.Softmax(dim=-1)

    def scalar_dot_att(self, proj_query, proj_key, proj_val, padding_mask):
        m, c1, l1 = proj_query.shape
        m, c2, l2 = proj_key.shape

        assert c1 == c2

        energy = torch.bmm(
            proj_query.permute(0, 2, 1), proj_key
        )
        attention = energy / np.sqrt(c1)
        attention = attention + torch.log(
            padding_mask + 1e-6
        )
        attention = self.softmax(attention)
        attention = attention * padding_mask
        attention = attention.permute(0, 2, 1)
        out = torch.bmm(proj_val, attention)
        return out, attention


class AttLayer(nn.Module):
    """1x1 query/key/value projections and sliding-window attention."""

    def __init__(self, q_dim, k_dim, v_dim, r1, r2, r3, bl, stage, att_type):
        super(AttLayer, self).__init__()

        self.query_conv = nn.Conv1d(
            in_channels=q_dim, out_channels=q_dim // r1, kernel_size=1
        )
        self.key_conv = nn.Conv1d(
            in_channels=k_dim, out_channels=k_dim // r2, kernel_size=1
        )
        self.value_conv = nn.Conv1d(
            in_channels=v_dim, out_channels=v_dim // r3, kernel_size=1
        )

        self.conv_out = nn.Conv1d(
            in_channels=v_dim // r3, out_channels=v_dim, kernel_size=1
        )

        self.bl = bl
        self.stage = stage
        self.att_type = att_type
        assert self.att_type == "sliding_att"
        assert self.stage in ["encoder", "decoder"]

        self.att_helper = AttentionHelper()
        self.register_buffer("window_mask", self.construct_window_mask())
        self.fast_short_windows = True

    def construct_window_mask(self):
        window_mask = torch.zeros((1, self.bl, self.bl + 2 * (self.bl // 2)))
        for i in range(self.bl):
            window_mask[:, i, i : i + self.bl] = 1
        return window_mask

    def forward(self, x1, x2, mask):
        # Decoder Q and K use the current block. V uses hidden features from the previous stage.
        query = self.query_conv(x1)
        key = self.key_conv(x1)

        if self.stage == "decoder":
            assert x2 is not None
            value = self.value_conv(x2)
        else:
            value = self.value_conv(x1)

        return self._sliding_window_self_att(query, key, value, mask)

    def _sliding_window_self_att(self, q, k, v, mask):
        m_batchsize, c1, L = q.size()
        _, c2, _ = k.size()
        _, c3, _ = v.size()

        # Preserve the softmax mass of padded keys in short windows.
        if self.fast_short_windows and self.bl >= 2 * L:
            energy = torch.bmm(q.transpose(1, 2), k) / math.sqrt(c1)
            energy = energy + math.log(1.0 + 1e-6)
            missing = self.bl + 2 * (self.bl // 2) - L
            extra = energy.new_full((m_batchsize, L, 1), math.log(missing * 1e-6))
            att = F.softmax(torch.cat((energy, extra), dim=-1), dim=-1)[..., :L]
            output = torch.bmm(v, att.transpose(1, 2))
            return self.conv_out(F.relu(output)) * mask[:, 0:1, :]
        nb = L // self.bl
        if L % self.bl != 0:
            q = torch.cat(
                [q, torch.zeros((m_batchsize, c1, self.bl - L % self.bl)).to(q.device)],
                dim=-1,
            )
            k = torch.cat(
                [k, torch.zeros((m_batchsize, c2, self.bl - L % self.bl)).to(q.device)],
                dim=-1,
            )
            v = torch.cat(
                [v, torch.zeros((m_batchsize, c3, self.bl - L % self.bl)).to(q.device)],
                dim=-1,
            )
            nb += 1
        padding_mask = torch.cat(
            [
                torch.ones((m_batchsize, 1, L)).to(q.device) * mask[:, 0:1, :],
                torch.zeros((m_batchsize, 1, self.bl * nb - L)).to(q.device),
            ],
            dim=-1,
        )

        q = (
            q.reshape(m_batchsize, c1, nb, self.bl)
            .permute(0, 2, 1, 3)
            .reshape(m_batchsize * nb, c1, self.bl)
        )

        k = torch.cat(
            [
                torch.zeros(m_batchsize, c2, self.bl // 2).to(q.device),
                k,
                torch.zeros(m_batchsize, c2, self.bl // 2).to(q.device),
            ],
            dim=-1,
        )
        v = torch.cat(
            [
                torch.zeros(m_batchsize, c3, self.bl // 2).to(q.device),
                v,
                torch.zeros(m_batchsize, c3, self.bl // 2).to(q.device),
            ],
            dim=-1,
        )
        padding_mask = torch.cat(
            [
                torch.zeros(m_batchsize, 1, self.bl // 2).to(q.device),
                padding_mask,
                torch.zeros(m_batchsize, 1, self.bl // 2).to(q.device),
            ],
            dim=-1,
        )

        k = torch.stack(
            [
                k[:, :, i * self.bl : (i + 1) * self.bl + (self.bl // 2) * 2]
                for i in range(nb)
            ],
            dim=1,
        ).reshape(
            m_batchsize * nb, c2, self.bl + 2 * (self.bl // 2)
        )
        v = torch.stack(
            [
                v[:, :, i * self.bl : (i + 1) * self.bl + (self.bl // 2) * 2]
                for i in range(nb)
            ],
            dim=1,
        ).reshape(m_batchsize * nb, c3, self.bl + 2 * (self.bl // 2))
        padding_mask = torch.stack(
            [
                padding_mask[:, :, i * self.bl : (i + 1) * self.bl + (self.bl // 2) * 2]
                for i in range(nb)
            ],
            dim=1,
        ).reshape(
            m_batchsize * nb, 1, self.bl + 2 * (self.bl // 2)
        )
        final_mask = self.window_mask.repeat(m_batchsize * nb, 1, 1) * padding_mask

        output, attention = self.att_helper.scalar_dot_att(q, k, v, final_mask)
        output = self.conv_out(F.relu(output))

        output = (
            output.reshape(m_batchsize, nb, -1, self.bl)
            .permute(0, 2, 1, 3)
            .reshape(m_batchsize, -1, nb * self.bl)
        )
        output = output[:, :, 0:L]
        return output * mask[:, 0:1, :]


class ConvFeedForward(nn.Module):
    def __init__(self, dilation, in_channels, out_channels):
        super(ConvFeedForward, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv1d(
                in_channels, out_channels, 3, padding=dilation, dilation=dilation
            ),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layer(x)


class AttModule(nn.Module):
    """Dilated convolution, instance normalization, attention and residual."""

    def __init__(
        self, dilation, in_channels, out_channels, r1, r2, att_type, stage, alpha
    ):
        super(AttModule, self).__init__()
        self.feed_forward = ConvFeedForward(dilation, in_channels, out_channels)
        self.instance_norm = nn.InstanceNorm1d(in_channels, track_running_stats=False)
        self.att_layer = AttLayer(
            in_channels,
            in_channels,
            out_channels,
            r1,
            r1,
            r2,
            dilation,
            att_type=att_type,
            stage=stage,
        )
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout()
        self.alpha = alpha

    def forward(self, x, f, mask):
        out = self.feed_forward(x)
        # Non-affine instance normalization of one observation is zero.
        normalized = (
            torch.zeros_like(out) if out.shape[-1] == 1 else self.instance_norm(out)
        )
        out = self.alpha * self.att_layer(normalized, f, mask) + out
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return (x + out) * mask[:, 0:1, :]


class Encoder(nn.Module):
    def __init__(
        self,
        num_layers,
        r1,
        r2,
        num_f_maps,
        input_dim,
        num_classes,
        channel_masking_rate,
        att_type,
        alpha,
    ):
        super(Encoder, self).__init__()
        self.conv_1x1 = nn.Conv1d(input_dim, num_f_maps, 1)
        self.layers = nn.ModuleList(
            [
                AttModule(
                    2**i, num_f_maps, num_f_maps, r1, r2, att_type, "encoder", alpha
                )
                for i in range(num_layers)
            ]
        )

        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)
        self.dropout = nn.Dropout2d(p=channel_masking_rate)
        self.channel_masking_rate = channel_masking_rate

    def forward(self, x, mask):
        if self.channel_masking_rate > 0:
            x = x.unsqueeze(2)
            x = self.dropout(x)
            x = x.squeeze(2)

        feature = self.conv_1x1(x)
        for layer in self.layers:
            feature = layer(feature, None, mask)

        out = self.conv_out(feature) * mask[:, 0:1, :]

        return out, feature


class Decoder(nn.Module):
    def __init__(
        self, num_layers, r1, r2, num_f_maps, input_dim, num_classes, att_type, alpha
    ):
        super(Decoder, self).__init__()
        self.conv_1x1 = nn.Conv1d(input_dim, num_f_maps, 1)
        self.layers = nn.ModuleList(
            [
                AttModule(
                    2**i, num_f_maps, num_f_maps, r1, r2, att_type, "decoder", alpha
                )
                for i in range(num_layers)
            ]
        )
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x, fencoder, mask):
        feature = self.conv_1x1(x)
        for layer in self.layers:
            feature = layer(feature, fencoder, mask)

        out = self.conv_out(feature) * mask[:, 0:1, :]

        return out, feature


class MyTransformer(nn.Module):
    """One encoder and three successive refinement stages."""

    def __init__(
        self,
        num_decoders,
        num_layers,
        r1,
        r2,
        num_f_maps,
        input_dim,
        num_classes,
        channel_masking_rate,
    ):
        super(MyTransformer, self).__init__()
        self.encoder = Encoder(
            num_layers,
            r1,
            r2,
            num_f_maps,
            input_dim,
            num_classes,
            channel_masking_rate,
            att_type="sliding_att",
            alpha=1,
        )
        self.decoders = nn.ModuleList(
            [
                copy.deepcopy(
                    Decoder(
                        num_layers,
                        r1,
                        r2,
                        num_f_maps,
                        num_classes,
                        num_classes,
                        att_type="sliding_att",
                        alpha=decoder_scale(s),
                    )
                )
                for s in range(num_decoders)
            ]
        )

    def forward(self, x, mask):
        out, feature = self.encoder(x, mask)
        outputs = out.unsqueeze(0)

        for decoder in self.decoders:
            out, feature = decoder(
                F.softmax(out, dim=1) * mask[:, 0:1, :], feature * mask[:, 0:1, :], mask
            )
            outputs = torch.cat((outputs, out.unsqueeze(0)), dim=0)

        return outputs


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_head(name):
    _require(
        isinstance(name, str) and name.lower() in ("asformer", "asformer-c", "asformer_c"),
        "Expected ASFormer-C.",
    )
    return "asformer"


def canonical_context(value):
    if value in ("off", 1, "1"):
        return "1"
    if value == "full":
        return "full"
    _require(str(value) in ("3", "5", "9"), "context must be off/1/3/5/9/full")
    return str(value)


def _autocast_enabled(device_type):
    try:
        return torch.is_autocast_enabled(device_type)
    except TypeError:
        return (
            torch.is_autocast_cpu_enabled()
            if device_type == "cpu"
            else torch.is_autocast_enabled()
        )


def _valid_lengths(valid, shape, device):
    _require(
        valid.shape == shape
        and valid.dtype == torch.bool
        and valid.device == device
        and bool(valid.any(1).all()),
        "each row requires a nonempty real segment",
    )
    lengths = valid.sum(1)
    _require(
        torch.equal(
            valid, torch.arange(shape[1], device=device)[None] < lengths[:, None]
        ),
        "validity must be a contiguous left-aligned segment",
    )
    return lengths


def temporal_objective(stages, targets, valid, *, smooth_weight=0.15, cap=16.0):
    """Sum cross-entropy and truncated temporal smoothing across four stages.

    Adjacent predictions are compared in recording order even for target-only
    windows. The earlier prediction in each pair is detached.
    """
    _require(
        stages.ndim == 4
        and stages.shape[0] == 4
        and stages.shape[1:3] == targets.shape
        and stages.shape[-1] == 7
        and targets.dtype == torch.long
        and targets.device == stages.device,
        "ASFormer-C requires four stages of seven-class outputs",
    )
    _valid_lengths(valid, tuple(targets.shape), stages.device)
    _require(
        smooth_weight == 0.15 and cap == 16.0, "Expected smoothing weight 0.15 and squared-error cap 16."
    )
    ce, smooth = stages.sum() * 0, stages.sum() * 0
    pair = valid[:, 1:] & valid[:, :-1]
    use_smoothing = bool(pair.any())
    for prediction in stages:
        ce = ce + F.cross_entropy(prediction[valid], targets[valid])
        if use_smoothing:
            log = F.log_softmax(prediction, dim=-1)
            error = (log[:, 1:] - log[:, :-1].detach()).square().clamp(0, cap)
            smooth = smooth + error[pair].mean()
    loss = ce + smooth_weight * smooth
    return loss, ce, smooth


class ContextModel(nn.Module):
    """Classify each target from the seven logits per clip in its window."""

    def __init__(
        self,
        head="asformer",
        seed=22,
        context="full",
        *,
        direction="bidirectional",
        query_windows="per_target",
        window_microbatch=4,
        activation_checkpointing=True,
        input_width=7,
        channels=64,
        asformer_layers=10,
    ):
        super().__init__()
        self.head_name, self.context = canonical_head(head), canonical_context(context)
        _require(direction == "bidirectional",
                 "ASFormer-C requires bidirectional windows.")
        self.direction = direction
        _require(query_windows == "per_target", "use one cropped window per target")
        _require(type(window_microbatch) is int and window_microbatch > 0,
                 "window_microbatch must be a positive integer")
        _require(type(activation_checkpointing) is bool,
                 "activation_checkpointing must be boolean")
        self.query_windows = query_windows
        self.window_microbatch = window_microbatch
        self.activation_checkpointing = activation_checkpointing
        self.settings = dict(
            input_width=input_width,
            channels=channels,
            asformer_layers=asformer_layers,
        )
        _require(
            type(seed) is int
            and seed >= 0
            and all(type(x) is int and x > 0 for x in self.settings.values()),
            "positive integer head dimensions and nonnegative seed required",
        )
        _require(
            channels % 2 == 0,
            "ASFormer channel reduction requires an even channel width",
        )
        self.seed, self.input_width = seed, input_width
        self.stage_count = 4
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.head = MyTransformer(
                3, asformer_layers, 2, 2, channels, input_width, 7, 0.3
            )

    def _sequence(self, x):
        return self.head(x.transpose(1, 2), x.new_ones((len(x), 1, x.shape[1])))

    def _layout(self, length):
        radius = length if self.context == "full" else (int(self.context) - 1) // 2
        return [(max(0, i - radius), min(length, i + radius + 1), i - max(0, i - radius))
                for i in range(length)]

    def _target_logits(self, windows, positions):
        values = self._sequence(windows).permute(0, 1, 3, 2)
        index = positions[None, :, None, None].expand(
            self.stage_count, len(windows), 1, 7
        )
        return torch.gather(values, 2, index).squeeze(2)

    def _per_target(self, x, valid, lengths):
        """Crop before normalization and keep independent dropout per target."""
        outputs = [[None] * int(length) for length in lengths.tolist()]
        buckets = defaultdict(list)
        for row, length in enumerate(lengths.tolist()):
            for target, (lo, hi, position) in enumerate(self._layout(length)):
                buckets[hi - lo].append((row, target, lo, hi, position))
        for size, entries in sorted(buckets.items()):
            for lo in range(0, len(entries), self.window_microbatch):
                batch = entries[lo : lo + self.window_microbatch]
                windows = torch.stack(
                    [x[row, start:end] for row, _, start, end, _ in batch]
                )
                positions = torch.tensor(
                    [position for _, _, _, _, position in batch],
                    device=x.device, dtype=torch.long,
                )
                if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
                    values = checkpoint(
                        self._target_logits, windows, positions,
                        use_reentrant=False, preserve_rng_state=True,
                    )
                else:
                    values = self._target_logits(windows, positions)
                for j, (row, target, _, _, _) in enumerate(batch):
                    outputs[row][target] = values[:, j]
        padded = []
        for row, length in enumerate(lengths.tolist()):
            values = torch.stack(outputs[row], dim=1)
            if length < x.shape[1]:
                values = F.pad(values, (0, 0, 0, x.shape[1] - length))
            padded.append(values)
        return torch.stack(padded, dim=1)

    def forward(self, features, valid, *, all_stages=False):
        """Return final [B,L,7], or [stages,B,L,7], excluding padded context."""
        _require(
            features.ndim == 3
            and features.shape[-1] == self.input_width
            and features.dtype == torch.float32
            and not _autocast_enabled(features.device.type),
            "Expected FP32 clip scores with autocast disabled.",
        )
        lengths = _valid_lengths(valid, tuple(features.shape[:2]), features.device)
        x = features.detach()
        out = self._per_target(x, valid, lengths)
        return out if all_stages else out[-1]
