"""Cellpose and nested-flow training objectives."""

import numpy as np
from torch.nn import functional as F


def containment_loss(child_logit, parent_foreground, valid=None):
    support = F.max_pool2d(parent_foreground[:, None].float(), 3, stride=1, padding=1)[
        :, 0
    ]
    leakage = child_logit.sigmoid() * (1 - support)
    if valid is None:
        return leakage.mean()
    return (leakage * valid).sum() / valid.sum().clamp_min(1)


def refinement_loss(result, targets, *, containment_weight=0.0, supervision=None):
    """Match Cellpose's 5× unit flow and BCE logit conventions."""
    fields, gates, residuals = result
    bce = F.binary_cross_entropy_with_logits(
        fields[:, :, 2], targets[:, :, 2], reduction="none"
    )
    flow = (fields[:, :, :2] - 5 * targets[:, :, :2]).square().mean(dim=2) / 2
    if supervision is None:
        fit = (bce + flow).mean()
    else:
        fit = (
            ((flow + bce) * supervision).sum((-2, -1))
            / supervision.sum((-2, -1)).clamp_min(1)
        ).mean()
    smooth = sum(
        delta.abs().mean()
        for axis in (-2, -1)
        if gates.shape[axis] > 1
        for delta in (gates.diff(dim=axis),)
    )
    regularization = 0.002 * residuals.square().mean() + 0.01 * smooth
    if not containment_weight:
        return fit + regularization
    valid = None if supervision is None else supervision[:, 1]
    return (
        fit
        + regularization
        + containment_weight
        * containment_loss(fields[:, 1, 2], targets[:, 0, 2], valid)
    )


def sparse_weight(labels, opposite, overlap, *, partial, background):
    """Mask unknown EVICAN pixels and ambiguous same-target overlaps."""
    if not partial or background:
        return np.ones_like(labels, dtype=bool)
    return ((labels > 0) | (opposite > 0)) & ~overlap


def sparse_base_weight(labels, overlap, target, *, background):
    """Base nucleus negatives come from cells with an annotated nucleus."""
    mask = labels[target]
    unknown = overlap[target]
    support = np.zeros_like(mask)
    if target == 1 and not background:
        parent = labels[0]
        linked = np.unique(parent[(mask > 0) & (parent > 0) & ~overlap[0]])
        support = np.isin(parent, linked)
        unknown = unknown | overlap[0]
    return sparse_weight(mask, support, unknown, partial=True, background=background)


def cellpose_loss(prediction, target, supervision=None, flow_weight=None):
    prediction, target = prediction.float(), target.float()
    flow = (prediction[:, :2] - 5 * target[:, :2]).square().mean(dim=1) / 2
    if flow_weight is not None:
        flow = flow * flow_weight
    foreground = F.binary_cross_entropy_with_logits(
        prediction[:, 2], target[:, 2], reduction="none"
    )
    total = flow + foreground
    return total.mean() if supervision is None else (total * supervision).mean()


def sister_seam_loss(
    logits, seam, child_logit, outside, *, positive_weight=20.0, containment_weight=0.1
):
    """Auxiliary boundary and exterior suppression terms for paired complete GT."""
    logits = logits.float()
    boundary = F.binary_cross_entropy_with_logits(
        logits, seam.float(), pos_weight=logits.new_tensor(positive_weight)
    )
    exterior = (
        child_logit.float().sigmoid() * outside
    ).sum() / outside.sum().clamp_min(1)
    return 0.1 * boundary + containment_weight * exterior
