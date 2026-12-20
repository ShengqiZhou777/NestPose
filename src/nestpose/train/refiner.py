"""Fit the nested refiner and lock the selected decoder."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch

from ..alignment import d4, zero_pad
from ..data import sha256, write_json
from ..infer import autocast_on, geometry_settings, load_refiner, save_model, write_lock
from ..losses import refinement_loss
from ..models import NestedFlowRefiner
from .cache import FlowCache, extract_flows
from .calibration import calibrate
from .sampling import (
    _learning_rate,
    _rng,
    _tensor,
    _training_order,
    _weights,
    unit_flow_target,
)


def _refiner_samples(data, row, cache, config, device, side, rng):
    flow, gray = cache.read(row)
    labels, overlap = data.work_masks(row, config.get("image", {}).get("downsample", 1))
    if labels.shape[-2:] != gray.shape:
        raise ValueError(f"Flow cache is off-grid for {row['id']}")
    weight = _weights(labels, overlap, data, row)
    h, w = gray.shape
    bottom, right = max(0, h - side), max(0, w - side)
    if rng is None:
        y, x, turns, mirror = bottom // 2, right // 2, 0, False
    else:
        y, x = int(rng.integers(bottom + 1)), int(rng.integers(right + 1))
        if (
            data.partial
            and not row.get("background", False)
            and labels.any()
            and rng.random() < 0.8
        ):
            points = np.column_stack(np.nonzero(labels.any(axis=0)))
            cy, cx = points[int(rng.integers(len(points)))]
            y = int(np.clip(cy - rng.integers(side), 0, bottom))
            x = int(np.clip(cx - rng.integers(side), 0, right))
        turns, mirror = int(rng.integers(4)), bool(rng.integers(2))
    patch = np.s_[..., y : y + side, x : x + side]
    flow, gray, labels, weight = (
        zero_pad(value[patch], 0, minimum=side)
        for value in (flow, gray, labels, weight)
    )
    targets = np.stack([unit_flow_target(mask, device) for mask in labels])
    return tuple(
        d4(value, turns, mirror, flow=index in (0, 2))
        for index, value in enumerate((flow, gray[None], targets, weight))
    )


def _fit_nfr(data, config, cache, output, device, mode, seed_rng):
    opts = config.get("nfr", {})
    prior = tuple(opts.get("prior", config["inference"]["weights"]))
    model = NestedFlowRefiner(prior, mode=mode).to(device)
    train, val = data.split("train"), data.split("val")
    side, batch, steps = (
        opts.get("side", 512),
        opts.get("batch_size", 2),
        opts.get("steps", 600),
    )
    if side < 8 or min(batch, steps) < 1:
        raise ValueError("Expected NFR side >= 8 and positive steps and batch size")
    lr = opts.get("lr", 3e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sampling = (
        opts.get("annotated_probability") if mode in {"safe", "gate_only"} else None
    )
    order = _training_order(train, seed_rng, sampling)
    warmup = min(opts.get("warmup_steps", 50), steps - 1)
    val = val[:: opts.get("checkpoint_val_stride", 1)]
    default_containment = 0.5 if mode == "full" else 0.0
    best = float("inf")
    history = []

    def objective(rows, rng, containment):
        samples = [
            _refiner_samples(data, row, cache, config, device, side, rng)
            for row in rows
        ]
        flows, gray, target, weight = (
            _tensor(np.stack(values), device) for values in zip(*samples, strict=True)
        )
        with autocast_on(device):
            prediction = model(flows, gray)
        return refinement_loss(
            prediction, target, containment_weight=containment, supervision=weight
        )

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(
            islice(order, batch),
            seed_rng,
            opts.get("containment_weight", default_containment),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = lr * _learning_rate(step + 1, steps, warmup)
        optimizer.step()
        if (step + 1) % max(
            1, opts.get("validate_every", steps // 4)
        ) == 0 or step + 1 == steps:
            model.eval()
            with torch.no_grad():
                value = float(
                    np.mean([float(objective([row], None, 0.0)) for row in val])
                )
            model.train()
            history.append(
                {"step": step + 1, "train": float(loss.detach()), "val": value}
            )
            print(
                f"NFR {mode} step {step + 1}/{steps} val_loss={value:.6f}", flush=True
            )
            if value < best:
                best = value
                save_model(
                    output / "refiner.pt",
                    model,
                    kind="nfr",
                    prior=list(prior),
                    mode=mode,
                )
    return history


def train_nfr(
    data, manifest, config, output, base_dir, cache_dir, device, mode, fusion
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = _rng(config)
    if fusion == "nfr" and len(data.targets) != 2:
        raise ValueError("NFR requires paired targets")
    cache_dir = Path(cache_dir) if cache_dir else output / "flows"
    if not (cache_dir / "cache.json").exists():
        if base_dir is None:
            raise ValueError(
                "Pass --base to extract flows or supply a complete --flow-cache"
            )
        extract_flows(
            data,
            manifest,
            config,
            base_dir,
            cache_dir,
            device,
            single=fusion == "single",
        )
    cache = FlowCache(
        cache_dir, manifest, config, data, base_dir, single=fusion == "single"
    )
    refiner, digest, history = None, None, []
    if fusion == "nfr":
        history = _fit_nfr(data, config, cache, output, device, mode, rng)
        digest = sha256(output / "refiner.pt")
        refiner = load_refiner(output, {"refiner_sha256": digest}, device)
    weights, thresholds, gamma, receipt = calibrate(
        data, config, cache, fusion, device, refiner
    )
    write_json(output / "calibration.json", {"history": history, **receipt})
    return write_lock(
        output,
        {
            "version": 1,
            "fit_split": "val",
            "manifest_sha256": sha256(manifest),
            "fusion": fusion,
            "validation_ids": [row["id"] for row in data.split("val")],
            "targets": list(data.targets),
            "base_sha256": cache.description["base_sha256"],
            "refiner_sha256": digest,
            "weights": weights,
            "thresholds": thresholds,
            "gamma": gamma,
            "geometry": geometry_settings(config),
            "decoder": config.get("decoder", {}),
            "calibration_sha256": sha256(output / "calibration.json"),
        },
    )
