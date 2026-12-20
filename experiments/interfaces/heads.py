"""An explicit contact likelihood and an independent, orientation-routed partition."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nestpose.phenotypes import ROI_SHAPE
from nestpose.splitting import _block, register_model


def cues(x: Tensor) -> Tensor:
    """Brightness and thickness departures measured strictly from the input crop."""
    gray = (x[:, 0:1] + 2 * x[:, 1:2] + x[:, 2:3]) * 0.25
    extended = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = extended[:, :, 1:-1, 2:] - extended[:, :, 1:-1, :-2]
    gy = extended[:, :, 2:, 1:-1] - extended[:, :, :-2, 1:-1]
    distance = x[:, 7:8]
    narrow = (F.max_pool2d(distance, 9, stride=1, padding=4) - distance) * x[:, 6:7]
    return torch.cat([x, gx, gy, narrow], 1)


class FieldEncoder(nn.Module):
    def __init__(self, width: int, channels: int):
        super().__init__()
        self.local = _block(15, width)
        self.deep = nn.Sequential(
            _block(width, 2 * width), _block(2 * width, 4 * width)
        )
        self.output = nn.Sequential(
            nn.Conv2d(5 * width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, channels, 1),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        early = self.local(cues(x))
        features = self.deep(early)
        up = F.interpolate(
            features, size=early.shape[-2:], mode="bilinear", align_corners=False
        )
        field = self.output(torch.cat([early, up], 1))
        return F.interpolate(
            field.float(), size=x.shape[-2:], mode="bilinear", align_corners=False
        ), features


@register_model("interface_evidence")
class InterfaceEvidence(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.net = FieldEncoder(cfg["width"], 1)
        self.k = cfg["evidence"]["top"]
        self.weight = cfg["evidence"]["weight"]

    def forward(
        self, x: Tensor, labels: Tensor | None = None, *, target: Tensor | None = None
    ) -> dict:
        raw = self.net(x)[0][:, 0]
        support = x[:, 6] > 0.5
        logits = raw.masked_fill(~support, -30.0)
        top = logits.flatten(1).topk(self.k, dim=1).values
        count = support.sum((-2, -1))
        n = count.clamp(max=self.k)
        keep = torch.arange(self.k, device=x.device)[None] < n[:, None]
        score = (top * keep).sum(1) / n.clamp_min(1)
        score = score.masked_fill(n == 0, -30.0)
        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(score, labels.float())
            if self.weight:
                if target is None:
                    raise ValueError("Pixel evidence needs contact targets")
                y = target.float() * support
                pos = (F.softplus(-raw) * y).sum((1, 2)) / y.sum((1, 2)).clamp_min(1)
                neg = support.float() - y
                bg = (F.softplus(raw) * neg).sum((1, 2)) / neg.sum((1, 2)).clamp_min(1)
                loss = loss + self.weight * (
                    pos.sum() / labels.sum().clamp_min(1) + bg.mean()
                )
        return {"loss": loss, "labels": labels, "logits": score, "field": logits}


def costs(values: Tensor, labels: Tensor) -> Tensor:
    """Per-view, per-direction BCE, independent of the arbitrary sibling ID order."""
    signed = values.float() * labels[:, None]
    valid = labels[:, None].ne(0)
    first = (F.softplus(signed) * valid).sum((-2, -1))
    second = (F.softplus(-signed) * valid).sum((-2, -1))
    return torch.minimum(first, second) / valid.sum((-2, -1)).clamp_min(1)


@register_model("direction_partition")
class DirectionPartition(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        w = cfg["width"]
        self.net = FieldEncoder(w, 4)
        self.route = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(), nn.Linear(24 * w, 4)
        )
        self.strength = cfg["direction"]["strength"]
        self.temperature = cfg["direction"]["temperature"]
        y, x = torch.meshgrid(
            *[torch.arange(k, dtype=torch.float32) for k in ROI_SHAPE], indexing="ij"
        )
        self.register_buffer("grid", torch.stack((x, y))[None], persistent=False)

    def anchors(self, mask: Tensor) -> Tensor:
        """Four line normals in standardized coordinates of the predicted support."""
        m = mask[:, None].float()
        area = m.sum((-2, -1), keepdim=True).clamp_min(1)
        delta = self.grid - (self.grid * m).sum((-2, -1), keepdim=True) / area
        var = (m * delta.square()).sum((-2, -1), keepdim=True) / area
        x, y = (delta / var.clamp_min(1).sqrt()).unbind(1)
        return self.strength * torch.stack(
            (x, (x + y) / math.sqrt(2), y, (y - x) / math.sqrt(2)), 1
        )

    def forward(self, x: Tensor, labels: Tensor | None = None) -> dict:
        anchor = self.anchors(x[:, 6] > 0.5)
        offset, deep = self.net(x)
        hypotheses = anchor + self.strength * offset.tanh()
        logits = self.route(deep).float()
        loss = None
        if labels is not None:
            if labels.ndim != 3:
                raise ValueError("Signed ownership tensor required")
            target = F.softmax(
                -costs(anchor, labels) / self.temperature, dim=1
            ).detach()
            loss = (
                (target * (costs(hypotheses, labels) - F.log_softmax(logits, 1)))
                .sum(1)
                .mean()
            )
        return {"loss": loss, "labels": labels, "logits": logits, "field": hypotheses}
