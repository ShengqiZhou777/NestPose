"""Matched-input ablations and a shape-conditioned two-head decoder."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nestpose.phenotypes import ROI_SHAPE
from nestpose.splitting import _block, register_model, unordered_loss

CHANNELS = {"image": 6, "nested": 8, "local": 12, "adaptive": 12}


@register_model("shape_prior")
class ShapePrior(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.mode = cfg["mode"]
        self.loss_weight = cfg["partition_weight"]
        w = cfg["width"]
        keep = torch.arange(12) < CHANNELS[self.mode]
        self.register_buffer("keep", keep[None, :, None, None], persistent=False)
        self.stem = _block(12, w)
        self.deep = nn.Sequential(_block(w, 2 * w), _block(2 * w, 4 * w))
        self.modulate = nn.Sequential(
            nn.Linear(10, 2 * w), nn.SiLU(), nn.Linear(2 * w, 8 * w)
        )
        nn.init.zeros_(self.modulate[-1].weight)
        nn.init.zeros_(self.modulate[-1].bias)
        self.count = nn.Sequential(
            _block(4 * w, 4 * w),
            nn.AdaptiveAvgPool2d((1, 3)),
            nn.Flatten(),
            nn.Linear(12 * w, 1),
        )
        self.cut = nn.Sequential(
            nn.Conv2d(5 * w, w, 3, padding=1), nn.SiLU(), nn.Conv2d(w, 1, 1)
        )

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        labels: Tensor | None = None,
        pairs: Tensor | None = None,
    ) -> dict:
        early = self.stem(x * self.keep)
        latent = self.deep(early)
        # All modes learn a global affine transformation. Only the adaptive mode
        # receives shape information for the individual cell.
        if self.mode != "adaptive":
            context = torch.zeros_like(context)
        scale, shift = self.modulate(context).chunk(2, 1)
        latent = (
            latent * (1 + 0.5 * scale.tanh()[:, :, None, None])
            + 0.5 * shift.tanh()[:, :, None, None]
        )
        logits = self.count(latent).flatten().float()
        dense = F.interpolate(
            latent, size=early.shape[-2:], mode="bilinear", align_corners=False
        )
        cut = self.cut(torch.cat([early, dense], 1))
        partition = F.interpolate(
            cut.float(), size=ROI_SHAPE, mode="bilinear", align_corners=False
        )[:, 0]
        loss = None
        if labels is not None:
            if pairs is None:
                raise ValueError("Missing signed ownership targets")
            count = F.binary_cross_entropy_with_logits(logits, labels.float())
            n = pairs.ne(0).any((-2, -1)).sum().clamp_min(1)
            fit = unordered_loss(partition, pairs) * len(pairs) / n
            loss = count + self.loss_weight * fit
        return {
            "loss": loss,
            "labels": labels,
            "logits": logits,
            "partition": partition,
        }
