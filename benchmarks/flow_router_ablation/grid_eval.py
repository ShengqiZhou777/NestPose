"""Frozen native and half-scale backbone inference for the FlowRouter study."""

from itertools import islice, product

import numpy as np
import torch

from benchmarks.external_sota.protocol import GRID as NATIVE
from nestpose.alignment import cosine_tile_window, tile_starts, zero_pad
from nestpose.data import work_image
from nestpose.infer import _read_model, autocast_on
from nestpose.models import FlowBackbone


def rgb_for(data, row, config):
    ds = config["image"]["downsample"]
    image = data.image(row)
    if image.shape[:2] != NATIVE:
        raise ValueError(f"Unexpected native image shape {image.shape}")
    rgb = work_image(image, ds, config["image"]["clip"])
    if rgb.shape != (3, NATIVE[0] // ds, NATIVE[1] // ds):
        raise ValueError(f"Unexpected model input shape {rgb.shape}")
    return rgb


def load_model(name, checkpoint, kind, target, device):
    if kind == "official":
        model = FlowBackbone(name, initial=checkpoint)
    else:
        architecture, state = _read_model(checkpoint, "base")
        if architecture.pop("target") != target or architecture["name"] != name:
            raise ValueError(f"Backbone or target mismatch in {checkpoint}")
        model = FlowBackbone(**architecture)
        model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def infer_model(model, rgb, config, device):
    return tile_patches(
        model,
        rgb,
        config["inference"]["border"],
        device,
        batch_size=2 if model.name == "cpdino" else 8,
    )


def tile_patches(model, rgb, border, device, batch_size=8):
    side, stride = model.side, model.side * 3 // 4
    padded = zero_pad(rgb, border, minimum=side)
    height, width = padded.shape[-2:]
    patches = (
        np.s_[y : y + side, x : x + side]
        for y, x in product(
            tile_starts(height, side, stride), tile_starts(width, side, stride)
        )
    )
    blend = cosine_tile_window(side)
    total = np.zeros((3, height, width), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    tiles = 0
    while batch := list(islice(patches, batch_size)):
        packed = np.stack([padded[..., *patch] for patch in batch])
        inputs = torch.from_numpy(packed).to(device)
        with torch.inference_mode(), autocast_on(device):
            predictions = model(inputs).float().cpu().numpy()
        for patch, field in zip(batch, predictions, strict=True):
            total[..., *patch] += field[:3] * blend
            weights[patch] += blend
        tiles += len(batch)
    total /= weights
    h, w = rgb.shape[-2:]
    output = np.ascontiguousarray(total[..., border : border + h, border : border + w])
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite stitched field")
    return output, tiles
