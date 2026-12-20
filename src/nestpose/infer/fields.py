"""Generate and fuse dense fields before Euler integration."""

from contextlib import nullcontext

import numpy as np
import torch
from scipy.special import expit

from ..alignment import stitch_tiles
from ..data import sha256
from ..models import FlowBackbone, containment_gate, linear_fusion, weighted_fusion
from .checkpoints import _base_path, _read_model

STATIC_FUSIONS = ("weighted_fusion", "linear_fusion")
FUSIONS = (*STATIC_FUSIONS, "nfr", "single")
MODES = (*FUSIONS, "nfr_containment")


BACKBONES = ("cpdino", "cpsam_v2", "tiny")


def autocast_on(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


class DenseBackbones:
    def __init__(self, directory, targets, config, device, *, single=False):
        opts = config.get("inference", {})
        self.names = tuple(opts["backbones"][:1] if single else opts["backbones"])
        if len(self.names) != (1 if single else 2):
            raise ValueError("Select two backbones for fusion, or use single mode")
        if self.names not in {
            ("cpdino", "cpsam_v2"),
            ("tiny", "tiny"),
            ("tiny",),
            ("cpdino",),
            ("cpsam_v2",),
        }:
            raise ValueError("Fusion order is CPDINO then Cellpose-SAM v2")
        self.device = device
        self.border = opts.get("border", 16)
        self.strides = opts.get("strides", {})
        self.seam_alpha = opts.get("seam_alpha", 0.0)
        self.models, self.digests = {}, {}
        for target in targets:
            for name in self.names:
                key = (name, target)
                if key in self.models:
                    continue
                path = _base_path(directory, *key)
                arch, state = _read_model(path, "base")
                if arch.pop("target") != target or arch["name"] != name:
                    raise ValueError(f"Checkpoint target/backbone mismatch: {path}")
                self.models[key] = FlowBackbone(**arch)
                self.models[key].load_state_dict(state)
                self.models[key].to(device).eval().requires_grad_(False)
                self.digests[path.name] = sha256(path)

    @torch.inference_mode()
    def __call__(self, rgb, targets):
        fields = []
        for target in targets:
            branches = []
            for name in self.names:
                model = self.models[name, target]

                def patch(image, model=model):
                    inp = torch.from_numpy(np.ascontiguousarray(image))[None].to(
                        self.device
                    )
                    with autocast_on(self.device):
                        return model(inp)[0].float().cpu().numpy()

                side = model.side
                dense = stitch_tiles(
                    patch,
                    rgb,
                    side=side,
                    stride=self.strides.get(name, side * 3 // 4),
                    border=self.border,
                )
                if dense.shape[0] == 4:
                    dense[2] -= self.seam_alpha * expit(dense[3])
                branches.append(dense[:3])
            fields.append(np.stack(branches))
        return np.stack(fields)


@torch.inference_mode()
def refine_fields(model, flows, gray, config, device):
    opts = config.get("nfr", {})

    def patch(dense, optics):
        x = torch.from_numpy(np.ascontiguousarray(dense))[None].to(device)
        g = torch.from_numpy(np.ascontiguousarray(optics))[None, None].to(device)
        with autocast_on(device):
            return model(x, g).fields[0].float().cpu().numpy()

    side = opts.get("side", 512)
    return stitch_tiles(
        patch,
        flows,
        gray,
        side=side,
        stride=opts.get("stride", side * 3 // 4),
        border=config.get("inference", {}).get("border", 16),
    )


def fuse_fields(
    fields, mode, weights, *, refiner=None, gray=None, config=None, device=None
):
    if mode == "single":
        return fields[:, 0]
    if mode in {"nfr", "nfr_containment"}:
        if refiner is None:
            raise ValueError("NFR prediction requires a trained refiner")
        return refine_fields(refiner, fields, gray, config, device)
    if len(weights) != len(fields) or fields.shape[1] != 2:
        raise ValueError(
            "Fusion requires a weight for each target and two dense fields"
        )
    if mode == "linear_fusion":
        return np.stack(
            [linear_fusion(a, b, w) for w, (a, b) in zip(weights, fields, strict=True)]
        )
    if mode != "weighted_fusion":
        raise ValueError(f"Unknown fusion mode: {mode}")
    return np.stack(
        [
            weighted_fusion(
                torch.from_numpy(a).to(device), torch.from_numpy(b).to(device), w
            )
            .cpu()
            .numpy()
            for w, (a, b) in zip(weights, fields, strict=True)
        ]
    )


def gate_fields(fields, cutoff, gamma):
    if not gamma:
        return fields
    if len(fields) != 2:
        raise ValueError("The Containment Gate requires a parent and child")
    gated = fields.copy()
    gated[1, 2] = containment_gate(
        torch.from_numpy(fields[0, 2]),
        torch.from_numpy(fields[1, 2]),
        parent_threshold=cutoff,
        gamma=gamma,
    ).numpy()
    return gated


def decode(field, threshold, device, options):
    from cellpose.dynamics import resize_and_compute_masks

    return resize_and_compute_masks(
        field[:2],
        field[2],
        niter=options.get("iterations", 200),
        cellprob_threshold=threshold,
        flow_threshold=options.get("flow_threshold", 0.4),
        min_size=options.get("min_size", 15),
        max_size_fraction=options.get("max_size_fraction", 0.4),
        device=device,
    )
