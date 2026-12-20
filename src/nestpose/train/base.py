"""Train one backbone for one segmentation target."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from ..alignment import training_crop
from ..data import sha256, write_json
from ..infer import _base_path, autocast_on, save_model
from ..losses import cellpose_loss, sister_seam_loss, sparse_base_weight
from ..models import FlowBackbone
from ..phenotypes import geometry_targets
from .sampling import (
    _center,
    _learning_rate,
    _rng,
    _tensor,
    _training_order,
    unit_flow_target,
)


def train_base(data, manifest, config, output, name, target, initial, device):
    rng = _rng(config)
    output = Path(output)
    target_index = data.targets.index(target)
    base = config.get("base", {})
    opts = {**base.get("common", {}), **base.get(name, {})}
    side = opts.get("side", {"cpdino": 512, "cpsam_v2": 256, "tiny": 32}[name])
    steps, batch = opts.get("steps", 600), opts.get("batch_size", 1)
    if steps <= 0 or batch <= 0:
        raise ValueError("Base steps and batch size must be positive")
    use_seam = bool(
        opts.get("sister_seam", False) and target_index == 1 and not data.partial
    )
    if name != "tiny" and initial is None:
        raise ValueError("Pass local official Cellpose weights with --initial")
    profile = opts.get("profile", "vitl")
    architecture = {
        "name": name,
        "side": side,
        "sister_seam": use_seam,
        "profile": profile,
        "checkpoint_blocks": opts.get("checkpoint_blocks", 0),
    }
    model = FlowBackbone(initial=initial, **architecture).to(device)
    lr = opts.get("lr", 1e-5)
    warmup = int(steps * opts.get("warmup_fraction", 0.0))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=opts.get("weight_decay", 0.01)
    )
    rows = data.split("train")
    order = _training_order(rows, rng)
    transform = config.get("augmentation", {}).get(target, "d4")
    if transform not in {"d4", "rotation"}:
        raise ValueError(f"Unknown augmentation {transform}")
    losses = []
    for step in range(steps):
        inputs, targets, weights, geometry = [], [], [], []
        for row in islice(order, batch):
            rgb, labels, overlap = data.work(row, config)
            mask = labels[target_index]
            weight = (
                sparse_base_weight(
                    labels,
                    overlap,
                    target_index,
                    background=row.get("background", False),
                )
                if data.partial
                else np.ones_like(mask, dtype=bool)
            )
            center = _center(mask, rng)
            scale = float(rng.uniform(*opts.get("scale", (0.8, 1.25))))
            angle = float(rng.uniform(0, 360)) if transform == "rotation" else 0.0
            turns, mirror = (
                (int(rng.integers(4)) if transform == "d4" else 0),
                bool(rng.integers(2)),
            )
            pixels, instances, supervision = training_crop(
                rgb,
                labels if use_seam else mask,
                weight,
                side,
                center,
                scale,
                angle,
                turns,
                mirror,
            )
            if use_seam:
                parent, instances = instances
                geometry.append(geometry_targets(parent, instances))
            inputs.append(pixels)
            targets.append(unit_flow_target(instances, device))
            weights.append(supervision)
        optimizer.zero_grad(set_to_none=True)
        with autocast_on(device):
            prediction = model(_tensor(np.stack(inputs), device))
        flow_weight = None
        if use_seam:
            seams = np.stack([item[0] for item in geometry])
            flow_weight = 1 + 6 * _tensor(
                np.stack([binary_dilation(item, iterations=2) for item in seams]),
                device,
            )
        loss = cellpose_loss(
            prediction,
            _tensor(np.stack(targets), device),
            _tensor(np.stack(weights), device),
            flow_weight,
        )
        if use_seam:
            outside = _tensor(np.stack([item[1] for item in geometry]), device)
            loss = loss + sister_seam_loss(
                prediction[:, 3], _tensor(seams, device), prediction[:, 2], outside
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), opts.get("clip_grad", 5.0), error_if_nonfinite=True
        )
        optimizer.param_groups[0]["lr"] = lr * _learning_rate(step + 1, steps, warmup)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % max(1, steps // 5) == 0:
            print(
                f"{name}/{target} step {step + 1}/{steps} loss={losses[-1]:.6f}",
                flush=True,
            )
    path = _base_path(output, name, target)
    save_model(path, model, kind="base", target=target, **architecture)
    write_json(
        path.with_suffix(".json"),
        {
            "checkpoint_sha256": sha256(path),
            "manifest_sha256": sha256(manifest),
            "initial_sha256": None if initial is None else sha256(initial),
            "loss": losses,
            "train_ids": [row["id"] for row in rows],
            "config": config,
            "device": str(device),
            "torch_version": str(torch.__version__),
        },
    )
    return path
