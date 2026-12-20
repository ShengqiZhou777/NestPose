"""Weighted and linear fusion and the Pre-Euler Containment Gate."""

from typing import TypeVar

import numpy as np
import torch
from torch.nn import functional as F

Field = TypeVar("Field", np.ndarray, torch.Tensor)


def _pointwise(values: torch.Tensor, operation: str) -> torch.Tensor:
    if values.device.type != "cpu":
        return getattr(values, operation)()
    # CPU SIMD and scalar tails can round differently. Pad to a full vector
    # and keep each slice below PyTorch's CPU parallelization grain so thread
    # boundaries cannot reintroduce scalar tails.
    flat = values.contiguous().view(-1)
    padded = F.pad(flat, (0, (-flat.numel()) % 64), value=0.5)
    chunks = [getattr(chunk, operation)() for chunk in padded.split(16384)]
    result = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
    return result[: flat.numel()].view(values.shape)


def _validate_fields(dino: Field, sam: Field, weight: float) -> None:
    if not 0.0 <= weight <= 1.0:
        raise ValueError("Expected a DINO weight in [0, 1]")
    if dino.shape != sam.shape or dino.ndim < 3 or dino.shape[-3] != 3:
        raise ValueError("Fusion requires aligned three-channel flow fields")


def linear_fusion(dino: Field, sam: Field, weight: float) -> Field:
    """Blend aligned flow vectors and logits with a fixed DINO prior."""
    _validate_fields(dino, sam, weight)
    return weight * dino + (1 - weight) * sam


def weighted_fusion(
    dino: torch.Tensor, sam: torch.Tensor, weight: float
) -> torch.Tensor:
    """Fuse aligned [..., (dPy, dPx, logit), H, W] fields before Euler dynamics.

    The DINO prior weights foreground probabilities directly and weights each
    vector in proportion to its source's foreground probability plus 0.05.
    Interior weights use at least FP32 to keep the logit clamp finite. Each
    endpoint returns the source field exactly, including its original logits.
    """
    _validate_fields(dino, sam, weight)
    if weight == 0.0:
        return sam
    if weight == 1.0:
        return dino

    dtype = torch.promote_types(
        torch.float32, torch.promote_types(dino.dtype, sam.dtype)
    )
    dino, sam = dino.to(dtype), sam.to(dtype)
    p_dino, p_sam = (
        _pointwise(field[..., 2:3, :, :], "sigmoid") for field in (dino, sam)
    )
    complement = 1.0 - weight
    confidence_dino = weight * (p_dino + 0.05)
    confidence_sam = complement * (p_sam + 0.05)
    alpha = confidence_dino / (confidence_dino + confidence_sam)
    flow = alpha * dino[..., :2, :, :] + (1.0 - alpha) * sam[..., :2, :, :]
    probability = weight * p_dino + complement * p_sam
    logit = _pointwise(probability.clamp(1e-6, 1 - 1e-6), "logit")
    return torch.cat((flow, logit), dim=-3)


def containment_gate(
    parent_logit: torch.Tensor,
    child_logit: torch.Tensor,
    *,
    parent_threshold: float,
    gamma: float,
) -> torch.Tensor:
    """Damp child logits below the parent foreground cutoff before dynamics."""
    if gamma <= 0.0:
        return child_logit
    return child_logit - gamma * F.relu(parent_threshold - parent_logit)
