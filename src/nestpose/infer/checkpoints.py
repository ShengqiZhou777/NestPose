"""Model storage and validation-locked decoder settings."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from ..data import read_recipe, sha256, write_json
from ..models import NestedFlowRefiner


def save_model(path, model, **architecture):
    """Store a BF16 model state and constructor metadata using an atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = dict(model.named_parameters())
    state = {
        key: value.detach().cpu().bfloat16()
        if key in params and value.is_floating_point()
        else value.detach().cpu()
        for key, value in model.state_dict().items()
    }
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({"architecture": architecture, "state": state}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_model(path, kind):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    architecture = dict(checkpoint["architecture"])
    if architecture.pop("kind") != kind:
        raise ValueError(f"Expected a {kind} checkpoint: {path}")
    return architecture, checkpoint["state"]


def _base_path(directory, name, target):
    return Path(directory) / f"{name}-{target}.pt"


def geometry_settings(config):
    opts = config.get("inference", {})
    nfr = config.get("nfr", {})
    return {
        "image": config.get("image", {}),
        "border": opts.get("border", 16),
        "strides": opts.get("strides", {}),
        "seam_alpha": opts.get("seam_alpha", 0.0),
        "nfr_side": nfr.get("side", 512),
        "nfr_stride": nfr.get("stride"),
    }


def write_lock(directory, payload):
    path = Path(directory) / "decoder.json"
    write_json(path, payload)
    path.with_suffix(".sha256").write_text(f"{sha256(path)}\n")
    return path


def read_lock(directory, fusion, targets, config, base):
    path = Path(directory) / "decoder.json"
    digest = path.with_suffix(".sha256").read_text().strip()
    if sha256(path) != digest:
        raise ValueError(f"Decoder SHA-256 mismatch: {path}")
    lock = read_recipe(path)
    if (
        lock["version"] != 1
        or lock["fit_split"] != "val"
        or lock["fusion"] != fusion
        or lock["targets"] != list(targets)
        or lock["base_sha256"] != base
        or lock["decoder"] != config.get("decoder", {})
        or lock["geometry"] != geometry_settings(config)
        or lock["calibration_sha256"] != sha256(path.with_name("calibration.json"))
    ):
        raise ValueError(f"Decoder lock does not match this inference recipe: {path}")
    if (
        len(lock["thresholds"]) != len(targets)
        or not np.isfinite(lock["thresholds"]).all()
        or len(lock["weights"]) != len(targets)
        or not all(0 <= value <= 1 for value in lock["weights"])
        or not np.isfinite(lock["gamma"])
        or lock["gamma"] < 0
    ):
        raise ValueError(f"Invalid thresholds, weights or gamma in {path}")
    return lock


def load_refiner(directory, lock, device):
    path = Path(directory) / "refiner.pt"
    if sha256(path) != lock["refiner_sha256"]:
        raise ValueError(f"NFR checkpoint SHA-256 mismatch: {path}")
    arch, state = _read_model(path, "nfr")
    model = NestedFlowRefiner(**arch)
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)
