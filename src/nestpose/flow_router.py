"""Spatial routing of aligned native and promoted coarse cell fields.

Each field contains (dy, dx, centered foreground logit). The caller promotes
the coarse field to the native grid and standardizes grayscale per full image.
"""

import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .alignment import tile_starts

__all__ = [
    "CrossScaleFlowRouter",
    "build_disagreement_features",
    "infer_tiled_flow_router",
    "load_flow_router",
    "save_flow_router",
]

_ARCHITECTURE = {
    "kind": "CrossScaleFlowRouter",
    "version": 1,
    "features": "native-coarse-difference-cosine-logit-gray-v1",
    "widths": [10, 32, 64, 64, 64, 32],
    "groups": 8,
    "head": ["flow_gate", "prob_gate", "dy", "dx", "dp"],
}


def build_disagreement_features(native: Tensor, coarse: Tensor, gray: Tensor) -> Tensor:
    """Return ten BCHW features from two B×3×H×W fields and B×1×H×W gray."""
    if native.ndim != 4 or native.shape[1] != 3 or coarse.shape != native.shape:
        raise ValueError("Expected two aligned B×3×H×W fields")
    if gray.shape != native[:, :1].shape:
        raise ValueError("Expected B×1×H×W grayscale on the field grid")
    vn, vc = native[:, :2], coarse[:, :2]
    pn, pc = native[:, 2:], coarse[:, 2:]

    def norm(v: Tensor) -> Tensor:
        return torch.linalg.vector_norm(v, dim=1, keepdim=True)

    cosine = (vn * vc).sum(dim=1, keepdim=True) / (
        norm(vn).clamp_min(1e-4) * norm(vc).clamp_min(1e-4)
    )
    return torch.cat(
        (
            vn / 5,
            pn.clamp(-6, 6) / 6,
            vc / 5,
            pc.clamp(-6, 6) / 6,
            norm(vn - vc) / 5,
            cosine,
            (pn - pc).clamp(-6, 6) / 6,
            gray,
        ),
        dim=1,
    )


class _Block(nn.Module):
    def __init__(self, inputs: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(inputs, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _skip(x: Tensor, skip: Tensor) -> Tensor:
    up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((up, skip), dim=1)


class CrossScaleFlowRouter(nn.Module):
    """Blend two fields with independent spatial weights for vectors and logits.

    The five-channel head preserves the original fold state dict layout. In
    gate-only mode the last three channels never contribute to the result.
    """

    def __init__(self, static_weight: float, gate_only: bool = True):
        super().__init__()
        if not 0 < static_weight < 1 or type(gate_only) is not bool:
            raise ValueError("Expected 0 < static_weight < 1 and a boolean gate_only")
        self.static_weight = float(static_weight)
        self.gate_only = gate_only
        self.base_logit = math.log(static_weight / (1 - static_weight))
        self.enc1 = _Block(10, 32)
        self.enc2 = _Block(32, 64)
        self.bot = _Block(64, 64)
        self.dec2 = _Block(128, 64)
        self.dec1 = _Block(96, 32)
        self.out = nn.Conv2d(32, 5, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self, native: Tensor, coarse: Tensor, gray: Tensor, return_gates: bool = False
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        features = build_disagreement_features(native, coarse, gray)
        e1 = self.enc1(features)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        bottleneck = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.dec2(_skip(bottleneck, e2))
        # Keep the sigmoid and blend in FP32 even with BF16 convolutions.
        raw = self.out(self.dec1(_skip(d2, e1))).float()
        af = torch.sigmoid(self.base_logit + raw[:, :1])
        ap = torch.sigmoid(self.base_logit + raw[:, 1:2])
        flow = af * native[:, :2] + (1 - af) * coarse[:, :2]
        prob = ap * native[:, 2:] + (1 - ap) * coarse[:, 2:]
        if not self.gate_only:
            flow = flow + raw[:, 2:4].tanh()
            prob = prob + 0.5 * raw[:, 4:].tanh()
        fields = torch.cat((flow, prob), dim=1)
        return (fields, af, ap) if return_gates else fields


@torch.inference_mode()
def infer_tiled_flow_router(
    router: CrossScaleFlowRouter,
    native: np.ndarray,
    coarse: np.ndarray,
    gray: np.ndarray,
    side: int = 512,
    stride: int = 384,
    return_gates: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Route CHW fields, returning float32 CHW and optionally (α_flow, α_prob).

    Gray is HW. Positive Hann weights cover even the four image corners.
    The model's device determines execution, with BF16 autocast on CUDA.
    """
    if (
        gray.ndim != 2
        or native.shape != (3, *gray.shape)
        or coarse.shape != native.shape
    ):
        raise ValueError("Expected aligned 3×H×W fields and H×W grayscale")
    if side < 4 or min(gray.shape) < 4 or not 0 < stride <= side:
        raise ValueError("Need at least 4 pixels per axis and 0 < stride <= side")
    height, width = gray.shape
    h, w = min(height, side), min(width, side)
    ys = tile_starts(height, h, min(stride, h))
    xs = tile_starts(width, w, min(stride, w))
    wy, wx = (np.hanning(n + 2)[1:-1].astype(np.float32) for n in (h, w))
    window = np.outer(wy, wx)
    total = np.zeros((5 if return_gates else 3, height, width), np.float32)
    weights = np.zeros_like(gray, dtype=np.float32)
    device = next(router.parameters()).device
    for y in ys:
        for x in xs:
            region = np.s_[..., y : y + h, x : x + w]
            patch = np.concatenate((native[region], coarse[region], gray[None][region]))
            tile = torch.from_numpy(patch[None]).to(device, dtype=torch.float32)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                parts = router(
                    tile[:, :3], tile[:, 3:6], tile[:, 6:], return_gates=return_gates
                )
                result = torch.cat(parts, dim=1) if return_gates else parts
            total[region] += result[0].float().cpu().numpy() * window
            weights[region] += window
    if weights.min() <= 0:
        raise ValueError("Uncovered FlowRouter pixels")
    total /= weights
    if not np.isfinite(total).all():
        raise ValueError("Non-finite FlowRouter output")
    return (total[:3], total[3:]) if return_gates else total


def _digest(receipt: dict, state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode())
    for key, tensor in sorted(state.items()):
        digest.update(key.encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _manifest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase manifest SHA-256")
    return value


def save_flow_router(
    path: str | Path, router: CrossScaleFlowRouter, manifest_sha256: str
) -> None:
    """Atomically store float32 parameters and a digest binding them to the receipt."""
    receipt = {
        "architecture": _ARCHITECTURE,
        "manifest_sha256": _manifest(manifest_sha256),
        "static_weight": router.static_weight,
        "gate_only": router.gate_only,
    }
    state = {k: v.detach().cpu().float() for k, v in router.state_dict().items()}
    payload = {"receipt": receipt, "state": state, "sha256": _digest(receipt, state)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_flow_router(
    path: str | Path,
    manifest_sha256: str,
    *,
    static_weight: float | None = None,
    gate_only: bool = True,
    device: str | torch.device = "cpu",
) -> CrossScaleFlowRouter:
    """Load a verified router. Full ablation checkpoints require explicit opt-in."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    receipt = blob.get("receipt", {})
    if (
        receipt.get("architecture") != _ARCHITECTURE
        or receipt.get("manifest_sha256") != _manifest(manifest_sha256)
        or receipt.get("gate_only") is not gate_only
        or (static_weight is not None and receipt.get("static_weight") != static_weight)
        or blob.get("sha256") != _digest(receipt, blob["state"])
    ):
        raise ValueError(f"Incompatible or corrupt FlowRouter checkpoint: {path}")
    router = CrossScaleFlowRouter(receipt["static_weight"], gate_only)
    router.load_state_dict(blob["state"], strict=True)
    return router.to(device).eval()
