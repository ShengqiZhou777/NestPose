"""Random sampling, tensor conversion, flow targets and learning rates."""

from math import cos, pi

import numpy as np
import torch

from ..losses import sparse_weight


def _rng(config):
    seed = config.get("seed", 20261127)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def _tensor(values, device):
    return torch.from_numpy(np.ascontiguousarray(values)).to(
        device, dtype=torch.float32
    )


def unit_flow_target(labels, device):
    from cellpose.dynamics import masks_to_flows_gpu

    valid = labels > 0
    target = np.zeros((3, *labels.shape), np.float32)
    if valid.any():
        dense = np.zeros(labels.shape, np.int32)
        dense[valid] = np.unique(labels[valid], return_inverse=True)[1] + 1
        target[:2], _ = masks_to_flows_gpu(dense, device=device)
        target[2] = valid
    return target


def _weights(labels, overlap, data, row):
    if not data.partial:
        return np.ones_like(labels, dtype=bool)
    return np.stack(
        [
            sparse_weight(
                mask,
                labels[1 - i],
                overlap[i],
                partial=True,
                background=row.get("background", False),
            )
            for i, mask in enumerate(labels)
        ]
    )


def _center(labels, rng):
    h, w = labels.shape
    if (labels > 0).any() and rng.random() < 0.8:
        points = np.column_stack(np.nonzero(labels))
        return points[int(rng.integers(len(points)))]
    return rng.uniform(0, max(h - 1, 0)), rng.uniform(0, max(w - 1, 0))


def _shuffled(rows, rng):
    while True:
        yield from (rows[i] for i in rng.permutation(len(rows)))


def _training_order(rows, rng, positive_probability=None):
    if positive_probability is not None:
        background = [row for row in rows if row.get("background", False)]
        foreground = [row for row in rows if not row.get("background", False)]
        if background and foreground:
            blank, annotated = _shuffled(background, rng), _shuffled(foreground, rng)
            while True:
                yield next(annotated if rng.random() < positive_probability else blank)
    yield from _shuffled(rows, rng)


def _learning_rate(step, steps, warmup):
    if not warmup:
        return 1.0
    if step <= warmup:
        return step / warmup
    return 0.1 + 0.45 * (1 + cos(pi * (step - warmup) / (steps - warmup)))
