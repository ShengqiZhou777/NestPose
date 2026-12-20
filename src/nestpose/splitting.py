"""Optional single-parent classification and unordered two-way child partition."""

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .phenotypes import ROI_SHAPE, CanonicalROI

_MODELS: dict[str, type[nn.Module]] = {}


def register_model(name: str) -> Callable:
    def register(cls: type[nn.Module]) -> type[nn.Module]:
        if name in _MODELS:
            raise ValueError(f"Duplicate split model: {name}")
        _MODELS[name] = cls
        return cls

    return register


def split_model(name: str, cfg: dict) -> nn.Module:
    return _MODELS[name](cfg)


def crop_features(frame: CanonicalROI, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Preserve size after alignment. Never feed a true or predicted child to the model."""
    view = frame.features(rgb, mask)
    size = np.full(ROI_SHAPE, np.log(mask.sum() / 4000), dtype=np.float32)
    return np.concatenate((view, size[None]))


def _block(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, stride=2, padding=1, bias=False),
        nn.GroupNorm(4, width),
        nn.SiLU(),
        nn.Conv2d(width, width, 3, padding=1, bias=False),
        nn.GroupNorm(4, width),
        nn.SiLU(),
    )


@register_model("gate")
class MultiplicityGate(nn.Module):
    """Estimate evidence for more than one child from the parent crop."""

    def __init__(self, cfg: dict):
        super().__init__()
        w = cfg["width"]
        self.net = nn.Sequential(
            _block(6, w),
            _block(w, 2 * w),
            _block(2 * w, 4 * w),
            _block(4 * w, 4 * w),
            nn.AdaptiveAvgPool2d((1, 3)),
            nn.Flatten(),
            nn.Linear(12 * w, 1),
        )

    def forward(self, x: Tensor, labels: Tensor | None = None) -> dict:
        logits = self.net(x).flatten().float()
        loss = (
            F.binary_cross_entropy_with_logits(logits, labels.float())
            if labels is not None
            else None
        )
        return {"logits": logits, "loss": loss, "labels": labels}


def unordered_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """BCE for the better orientation per image. Labels are -1/+1, 0 means ignore."""
    signed = logits.float() * labels
    valid = labels.ne(0)
    costs = torch.stack(
        [(F.softplus(sign * signed) * valid).sum((-2, -1)) for sign in (-1, 1)]
    )
    return (costs.amin(0) / valid.sum((-2, -1)).clamp_min(1)).mean()


@register_model("partition")
class ChildPartition(nn.Module):
    """Two-way local partition. Coordinates allow both transverse and oblique splits."""

    def __init__(self, cfg: dict):
        super().__init__()
        w = cfg["width"]
        grid = torch.meshgrid(
            *(torch.linspace(-1, 1, n) for n in ROI_SHAPE), indexing="ij"
        )
        self.register_buffer("coords", torch.stack(grid)[None], persistent=False)
        self.local = _block(8, w)
        self.context = nn.Sequential(_block(w, 2 * w), _block(2 * w, 4 * w))
        self.head = nn.Sequential(
            nn.Conv2d(5 * w, w, 3, padding=1), nn.SiLU(), nn.Conv2d(w, 1, 1)
        )

    def forward(self, x: Tensor, labels: Tensor | None = None) -> dict:
        local = self.local(torch.cat((x, self.coords.expand(len(x), -1, -1, -1)), 1))
        context = F.interpolate(
            self.context(local),
            size=local.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        mask = self.head(torch.cat((local, context), 1))
        logits = F.interpolate(
            mask.float(), size=ROI_SHAPE, mode="bilinear", align_corners=False
        )[:, 0]
        loss = unordered_loss(logits, labels) if labels is not None else None
        return {"logits": logits, "loss": loss, "labels": labels}
