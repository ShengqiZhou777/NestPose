"""Fold ensembles, instance decoding and division probabilities."""

import numpy as np
import torch
from scipy.special import expit

from ..data import sha256
from ..models import CanonDivEncoder, CanonDivHead
from ..phenotypes import mother_views
from .checkpoints import _read_model, load_refiner, read_lock
from .fields import DenseBackbones, decode, fuse_fields, gate_fields


class Predictor:
    """Average fold-level pre-Euler fields and decode once per target."""

    def __init__(self, base_dirs, lock_dirs, config, targets, mode, device):
        self.config, self.targets, self.mode, self.device = (
            config,
            tuple(targets),
            mode,
            device,
        )
        self.folds = []
        fusion = "nfr" if mode == "nfr_containment" else mode
        if lock_dirs and len(lock_dirs) != len(base_dirs):
            raise ValueError(
                "Provide one decoder lock directory per base model directory"
            )
        if fusion == "nfr" and not lock_dirs:
            raise ValueError("NFR requires validation-locked decoder directories")
        for index, directory in enumerate(base_dirs):
            base = DenseBackbones(
                directory, self.targets, config, device, single=fusion == "single"
            )
            if lock_dirs:
                lock_dir = lock_dirs[index]
                recipe = read_lock(lock_dir, fusion, targets, config, base.digests)
                refiner = (
                    load_refiner(lock_dir, recipe, device) if fusion == "nfr" else None
                )
            else:
                opts = config["inference"]
                recipe = {
                    "weights": opts["weights"],
                    "thresholds": opts["thresholds"],
                    "gamma": opts.get("gamma", 0.0),
                }
                refiner = None
            self.folds.append((base, recipe, refiner))

    def dense(self, rgb):
        accumulated = None
        thresholds = []
        for base, recipe, refiner in self.folds:
            fields = fuse_fields(
                base(rgb, self.targets),
                self.mode,
                recipe["weights"],
                refiner=refiner,
                gray=rgb.mean(0),
                config=self.config,
                device=self.device,
            )
            cutoffs = recipe["thresholds"]
            if self.mode in {"nfr_containment", "weighted_fusion"}:
                fields = gate_fields(fields, cutoffs[0], recipe["gamma"])
            if accumulated is None:
                accumulated = fields.copy()
            else:
                accumulated += fields
            thresholds.append(cutoffs)
        return accumulated / len(self.folds), np.mean(thresholds, axis=0)

    def predict(self, rgb):
        dense, cutoffs = self.dense(rgb)
        masks = [
            decode(field, threshold, self.device, self.config.get("decoder", {}))
            for field, threshold in zip(dense, cutoffs, strict=True)
        ]
        return masks, dense[:, 2]


def division_components(path, weights, device):
    options, state = _read_model(path, "division")
    expected = options.pop("encoder_sha256")
    if expected is not None and (weights is None or sha256(weights) != expected):
        raise ValueError("CanonDiv encoder SHA-256 mismatch")
    if options["tiny"]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(options["seed"])
            encoder = CanonDivEncoder(tiny=True)
    else:
        encoder = CanonDivEncoder(weights)
    head = CanonDivHead(encoder.channels, options["hidden"])
    head.load_state_dict(state)
    return encoder.to(device).eval(), head.to(device).eval(), options["min_area"]


@torch.inference_mode()
def division_scores(components, rgb, parent, child_logit, device):
    encoder, head, min_area = components
    scores = {}
    for identity, crop in mother_views(
        parent, rgb, expit(child_logit), min_area=min_area
    ):
        values = torch.from_numpy(crop)[None].to(device)
        scores[identity] = head(encoder(values[:, :3]), values[:, 3:4]).sigmoid().item()
    return scores
