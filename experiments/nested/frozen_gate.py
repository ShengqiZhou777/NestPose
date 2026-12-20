"""Exploratory control with frozen public ViT-B features and the CanonDiv classifier."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import timm
import torch
from crops import OUT
from fields import checked, roster
from fit import DEVICE, check_gpu, load_training
from safetensors.torch import load_file
from torch.nn import functional as F

from nestpose.data import read_recipe, sha256, write_json
from nestpose.infer import save_model
from nestpose.models import CanonDivHead
from nestpose.train import _learning_rate

WEIGHT_SHA = "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"
MODEL = "vit_base_patch16_dinov3.lvd1689m"


def encoder() -> torch.nn.Module:
    path = checked(os.environ["NESTPOSE_VIT"], WEIGHT_SHA)
    net = timm.create_model(MODEL, pretrained=False, num_classes=0).to(DEVICE)
    net.load_state_dict(load_file(path, device="cuda:0"), strict=True)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def embed(net: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    vectors = []
    mean = torch.tensor(net.pretrained_cfg["mean"], device=DEVICE)[None, :, None, None]
    std = torch.tensor(net.pretrained_cfg["std"], device=DEVICE)[None, :, None, None]
    for batch in x.split(96):
        rgb = F.interpolate(
            batch[:, :3].float(), scale_factor=2, mode="bilinear", align_corners=False
        )
        with torch.autocast("cuda", torch.bfloat16):
            tokens = net.forward_features((rgb - mean) / std)[
                :, net.num_prefix_tokens :
            ]
        patches = tokens.float().transpose(1, 2).reshape(len(batch), 768, 8, 24)
        vectors.append(CanonDivHead.pool(patches, batch[:, 3:4]))
    return torch.cat(vectors)


def load_head(path: Path) -> torch.nn.Module:
    checked(path, read_recipe(path.with_suffix(".json"))["sha256"])
    data = torch.load(path, map_location=DEVICE, weights_only=True)
    if data["architecture"]["encoder_sha256"] != WEIGHT_SHA:
        raise ValueError("Frozen encoder mismatch")
    head = CanonDivHead(channels=768).to(DEVICE)
    head.load_state_dict(data["state"])
    return head.classifier.eval().requires_grad_(False)


@torch.no_grad()
def scores(model: torch.nn.Module, features: torch.Tensor) -> torch.Tensor:
    return model(features).squeeze(-1).sigmoid().mean(0)


def train_head(
    data: dict, vectors: torch.Tensor, cfg: dict, fold: int, seed: int, path: Path
) -> None:
    torch.manual_seed(seed)
    m = CanonDivHead(channels=768).to(DEVICE)
    opt = torch.optim.AdamW(
        m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True
    )
    pos, neg = [
        torch.where((data["fold"] != fold) & (data["labels"] == b))[0]
        for b in (True, False)
    ]
    steps = cfg["gate"]["steps"]
    n = cfg["gate"]["batch_size"]
    p = round(n * cfg["gate"]["positive_fraction"])
    logs = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        ix = torch.cat(
            [
                v[torch.randint(len(v), (count,), device=DEVICE)]
                for v, count in ((pos, p), (neg, n - p))
            ]
        )
        feats = vectors[torch.randint(2, (n,), device=DEVICE), ix]
        opt.zero_grad(set_to_none=True)
        lr = cfg["lr"] * _learning_rate(
            step, steps, round(steps * cfg["warmup_fraction"])
        )
        opt.param_groups[0]["lr"] = lr
        loss = F.binary_cross_entropy_with_logits(
            m.classifier(feats).flatten(), data["labels"][ix].float()
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 25 == 0:
            logs.append(
                {"step": step, "loss": loss.item(), "lr": lr, "grad_norm": norm.item()}
            )
    save_model(path, m, kind="multiplicity", encoder_sha256=WEIGHT_SHA, channels=768)
    rows = [r["id"] for r in roster() if r["split"] == "train" and r["fold"] != fold]
    write_json(
        path.with_suffix(".json"),
        {
            "kind": "gate",
            "excluded_fold": fold,
            "seed": seed,
            "log": logs,
            "train_fields": rows,
            "sha256": sha256(path),
            "seconds": time.monotonic() - start,
            "parameters": sum(p.numel() for p in m.parameters()),
        },
    )
    print(fold, seed, logs[0]["loss"], logs[-1]["loss"], flush=True)


def main(dest: Path) -> None:
    check_gpu()
    ref = OUT / "fit_v1"
    cfg = read_recipe(ref / "recipe.json")["config"]
    net = encoder()
    d = load_training()
    dest.mkdir(exist_ok=False)
    write_json(
        dest / "recipe.json",
        {
            "config": cfg,
            "encoder": MODEL,
            "encoder_sha256": WEIGHT_SHA,
            "partition_from": str(ref),
            "timm": timm.__version__,
            "torch": str(torch.__version__),
            "gpu": str(torch.cuda.get_device_properties(0)),
            "inputs": {
                str(p): sha256(p)
                for p in [OUT / "extension.md", ref / "recipe.json", Path(__file__)]
            },
        },
    )
    vec = torch.stack([embed(net, d["x"]), embed(net, d["x"].flip(-1))])
    assert torch.isfinite(vec).all()
    print("DINOv3 features", vec.shape, vec.device, flush=True)
    out = torch.full((len(cfg["seed"]), len(d["labels"])), torch.nan, device=DEVICE)
    for fold in (1, 2, 3, 4, 0):
        for si, seed in enumerate(cfg["seed"]):
            path = dest / f"gate-{fold}-{seed}.pt"
            train_head(d, vec, cfg, fold, seed, path)
            if fold:
                held = d["fold"] == fold
                out[si, held] = scores(load_head(path), vec[:, held])
    assert torch.isfinite(out).all()
    np.savez(
        dest / "calibration.npz",
        scores=out.cpu().numpy(),
        **{k: d[k].cpu().numpy() for k in ("labels", "fold", "areas")},
    )
    entries = {str(s): row for s, row in zip(cfg["seed"], out, strict=True)}
    entries.update(ensemble=out.mean(0), area=d["areas"].float())
    thresholds = {
        str(q): {
            k: float(torch.quantile(v[~d["labels"]], q)) for k, v in entries.items()
        }
        for q in (cfg["quantile"], *cfg["sensitivity"])
    }
    write_json(dest / "thresholds.json", thresholds)
    print(thresholds, "peak MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    main(parser.parse_args().dest)
