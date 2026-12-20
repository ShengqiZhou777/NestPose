"""D4-Equivariant Flow Alignment, paired crops and tiled field reconstruction."""

from itertools import product

import numpy as np
import torch


def zero_pad(array, border=16, *, minimum=0, value=0):
    """Pad the physical frame, then extend the lower edges for tile coverage."""
    height, width = array.shape[-2:]
    if border < 0:
        raise ValueError("border must be nonnegative")
    spatial = [
        (border, max(border, minimum - size - border)) for size in (height, width)
    ]
    return np.pad(
        array,
        [(0, 0)] * (array.ndim - 2) + spatial,
        mode="constant",
        constant_values=value,
    )


def d4(values, turns: int, mirror: bool, *, flow: bool = False):
    """Rotate counterclockwise, then reflect across the horizontal image axis x."""
    turns %= 4
    tensor = isinstance(values, torch.Tensor)
    rotated = (
        values.rot90(turns, (-2, -1)) if tensor else np.rot90(values, turns, (-2, -1))
    )
    if mirror:
        rotated = rotated.flip(-1) if tensor else np.flip(rotated, -1)
    if not flow:
        return rotated if tensor else rotated.copy()
    y, x = rotated[..., 0, :, :], rotated[..., 1, :, :]
    y, x = ((y, x), (-x, y), (-y, -x), (x, -y))[turns]
    vector = (
        torch.stack((y, -x if mirror else x), -3)
        if tensor
        else np.stack((y, -x if mirror else x), -3)
    )
    parts = (vector, rotated[..., 2:, :, :])
    return torch.cat(parts, -3) if tensor else np.concatenate(parts, -3)


def training_crop(
    rgb, labels, weight, side, center, scale=1.0, angle=0.0, turns=0, mirror=False
):
    """Warp RGB, HW or stacked CHW labels, and supervision on the same grid."""
    import cv2

    y, x = center
    matrix = cv2.getRotationMatrix2D((float(x), float(y)), angle, scale)
    matrix[:, 2] += (side - 1) / 2 - np.asarray((x, y))

    def warp(values, order, border=0):
        return cv2.warpAffine(
            values,
            matrix,
            (side, side),
            flags=order,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border,
        )

    pixels = warp(np.moveaxis(rgb, 0, -1), cv2.INTER_LINEAR)

    # OpenCV does not interpolate arbitrary unsigned integer label types.
    def warp_ids(mask):
        return warp(mask.astype(np.float64), cv2.INTER_NEAREST).astype(mask.dtype)

    instances = (
        warp_ids(labels)
        if labels.ndim == 2
        else np.stack([warp_ids(m) for m in labels])
    )
    supervision = warp(weight.astype(np.uint8), cv2.INTER_NEAREST, 1)
    return tuple(
        d4(value, turns, mirror)
        for value in (np.moveaxis(pixels, -1, 0), instances, supervision)
    )


def tile_starts(extent: int, side: int, stride: int) -> list[int]:
    if not 0 < stride <= side <= extent:
        raise ValueError("Expected 0 < stride <= tile size <= extent")
    starts = list(range(0, extent - side + 1, stride))
    if starts[-1] != extent - side:
        starts.append(extent - side)
    return starts


def cosine_tile_window(side: int) -> np.ndarray:
    if side < 1:
        raise ValueError("Expected a positive tile size")
    taper = np.sin(np.pi * (np.arange(side) + 0.5) / side) ** 2
    return np.outer(taper, taper).astype(np.float32)


def stitch_tiles(predict, *arrays, side, stride, border=16):
    """Apply a tile predictor and normalize cosine weights to unity on the native grid."""
    height, width = arrays[0].shape[-2:]
    if any(array.shape[-2:] != (height, width) for array in arrays):
        raise ValueError("Tile inputs must share one spatial grid")
    padded = [zero_pad(array, border, minimum=side) for array in arrays]
    hs, ws = padded[0].shape[-2:]
    counts = np.zeros((hs, ws), dtype=np.float32)
    weights = cosine_tile_window(side)
    result = None
    for y, x in product(tile_starts(hs, side, stride), tile_starts(ws, side, stride)):
        patch = np.s_[..., y : y + side, x : x + side]
        field = np.asarray(predict(*(item[patch] for item in padded)), dtype=np.float32)
        if result is None:
            result = np.zeros((*field.shape[:-2], hs, ws), dtype=np.float32)
        result[patch] += field * weights
        counts[patch] += weights
    result /= counts
    result = np.ascontiguousarray(
        result[..., border : border + height, border : border + width]
    )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite stitched field")
    return result
