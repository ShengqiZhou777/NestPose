"""Spatial refinement of nested, aligned flow fields."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, tensor):
        return F.silu(self.skip(tensor) + self.body(tensor))


class Refinement(NamedTuple):
    fields: torch.Tensor
    gates: torch.Tensor
    residuals: torch.Tensor


class NestedFlowRefiner(nn.Module):
    """Refine [B, parent/child, DINO/SAM, (dPy,dPx,logit), H, W] inputs."""

    def __init__(self, prior=(0.85, 0.5), *, mode="full"):
        super().__init__()
        if (
            mode not in {"gate_only", "safe", "full"}
            or len(prior) != 2
            or not all(0 < w < 1 for w in prior)
        ):
            raise ValueError("Expected a supported mode and two interior DINO priors")
        self.mode = mode
        values = torch.tensor(prior, dtype=torch.float32).repeat_interleave(2)
        self.register_buffer("prior", values)
        self.register_buffer(
            "complement", torch.tensor([1 - w for w in prior]).repeat_interleave(2)
        )
        self.register_buffer("prior_logit", values.logit())
        sobel_x = (
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
        )
        self.register_buffer("sobel", torch.stack((sobel_x.T, sobel_x))[:, None])
        channels = (32, 64, 128, 256)
        self.encoder = nn.ModuleList(
            ResidualBlock(inp, out)
            for inp, out in zip((20, *channels[:-1]), channels, strict=True)
        )
        self.decoder = nn.ModuleList(
            ResidualBlock(inp + out, out)
            for inp, out in zip(channels[:0:-1], channels[-2::-1], strict=True)
        )
        self.gate = nn.Conv2d(32, 4, 1)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(self.prior_logit)
        if mode != "gate_only":
            # Each target receives the other target's fused flow and logits explicitly.
            output_channels = 2 if mode == "safe" else 3
            self.refine = nn.ModuleList(
                nn.Sequential(ResidualBlock(38, 32), nn.Conv2d(32, output_channels, 1))
                for _ in range(2)
            )
            for head in self.refine:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)

    def _optics(self, gray):
        gradient = (
            F.conv2d(gray, self.sobel, padding=1).float().norm(dim=1, keepdim=True)
        )
        return torch.cat((gray, gradient), dim=1)

    @staticmethod
    def _target_features(fields):
        dino, sam = fields.unbind(dim=1)
        v_dino, v_sam = dino[:, :2], sam[:, :2]
        p_dino, p_sam = dino[:, 2:], sam[:, 2:]
        cues = torch.cat(
            (v_dino, (p_dino / 3).tanh(), v_sam, (p_sam / 3).tanh()), dim=1
        )
        agreement = torch.cat(
            (
                F.cosine_similarity(v_dino, v_sam, dim=1)[:, None],
                v_dino.norm(dim=1, keepdim=True) - v_sam.norm(dim=1, keepdim=True),
                p_dino.sigmoid() - p_sam.sigmoid(),
            ),
            dim=1,
        )
        return cues, agreement

    def _features(self, inputs):
        skips = []
        for layer in self.encoder:
            if skips:
                inputs = F.avg_pool2d(inputs, 2, ceil_mode=True)
            inputs = layer(inputs)
            skips.append(inputs)
        for layer, skip in zip(self.decoder, skips[-2::-1], strict=True):
            inputs = F.interpolate(
                inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            inputs = layer(torch.cat((inputs, skip), dim=1))
        return inputs

    def forward(self, flows: torch.Tensor, gray: torch.Tensor) -> Refinement:
        if (
            flows.ndim != 6
            or flows.shape[1:4] != (2, 2, 3)
            or gray.shape != (flows.shape[0], 1, *flows.shape[-2:])
        ):
            raise ValueError(
                "NFR requires two targets, two three-channel models and aligned grayscale"
            )
        flows, gray = flows.float(), gray.float()
        parent, child = (
            self._target_features(target) for target in flows.unbind(dim=1)
        )
        optics = self._optics(gray)
        if self.mode == "gate_only":
            zeros = tuple(torch.zeros_like(cue) for cue in parent)
            # Shared parameters, independent feature passes. GroupNorm has no batch coupling.
            target_inputs = [
                torch.cat((a[0], b[0], a[1], b[1], optics), dim=1)
                for a, b in ((parent, zeros), (zeros, child))
            ]
            features = self._features(torch.cat(target_inputs))
            with torch.autocast(features.device.type, enabled=False):
                a, b = self.gate(features.float()).chunk(2)
            logits = torch.cat((a[:, :2], b[:, 2:]), dim=1)
        else:
            features = self._features(
                torch.cat((parent[0], child[0], parent[1], child[1], optics), dim=1)
            )
            with torch.autocast(features.device.type, enabled=False):
                logits = self.gate(features.float())

        # Keep the FP32 static coefficients exact even under autocast. Both coefficients
        # are evaluated from their own prior to preserve legacy rounding at Step 0.
        anchor = self.prior_logit[None, :, None, None]
        movement = logits.sigmoid() - anchor.sigmoid()
        alpha = (self.prior[None, :, None, None] + movement).clamp(0, 1)
        beta = (self.complement[None, :, None, None] - movement).clamp(0, 1)
        batch, _, height, width = alpha.shape
        gates = alpha.reshape(batch, 2, 2, height, width)
        alpha, beta = (
            value.reshape_as(gates)[:, :, [0, 0, 1]] for value in (alpha, beta)
        )
        base = alpha * flows[:, :, 0] + beta * flows[:, :, 1]
        if self.mode == "gate_only":
            return Refinement(base, gates, torch.zeros_like(base))
        scales = base.new_tensor(
            (0.6, 0.6) if self.mode == "safe" else (0.6, 0.6, 3.0)
        )[None, :, None, None]
        residuals = torch.stack(
            [
                scales
                * head(torch.cat((features, base[:, i], base[:, 1 - i]), dim=1))
                .float()
                .tanh()
                for i, head in enumerate(self.refine)
            ],
            dim=1,
        )
        if self.mode == "safe":
            residuals = torch.cat((residuals, torch.zeros_like(base[:, :, 2:])), dim=2)
        return Refinement(base + residuals, gates, residuals)
