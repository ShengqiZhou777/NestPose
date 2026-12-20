"""GPU-only fit and out-of-fold calibration of the two optional ROI heads."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from crops import CFG, OUT
from fields import roster

from nestpose.data import read_recipe, sha256, write_json
from nestpose.infer import save_model
from nestpose.splitting import split_model
from nestpose.train import _learning_rate

DEVICE = torch.device("cuda:0")


def check_gpu() -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one checked GPU")
    props = torch.cuda.get_device_properties(0)
    uuid = f"GPU-{props.uuid}"
    if (
        os.environ.get("EXPECTED_GPU_UUID", uuid) != uuid
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("GPU UUID or BF16 support mismatch")
    print(
        torch.__version__,
        torch.version.cuda,
        props,
        torch.cuda.mem_get_info(),
        flush=True,
    )


def load_training() -> dict:
    tensors = []
    for r in roster():
        if r["split"] != "train":
            continue
        with np.load(OUT / "train_crops" / (r["id"] + ".npz"), allow_pickle=False) as f:
            row = {
                k: torch.as_tensor(f[k], device=DEVICE)
                for k in ("x", "labels", "pairs", "areas")
            }
        row["fold"] = torch.full_like(row["areas"], r["fold"])
        tensors.append(row)
    data = {key: torch.cat([row[key] for row in tensors]) for key in tensors[0]}
    if not torch.isfinite(data["x"]).all():
        raise ValueError("nonfinite input")
    return data


def train_one(
    data: dict,
    cfg: dict,
    kind: str,
    fold: int,
    seed: int,
    path: Path,
    smoke: bool = False,
) -> dict:
    opts = cfg[kind]
    gate = kind == "gate"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = split_model(kind, cfg).to(DEVICE, memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True
    )
    train = data["fold"] != fold
    y = data["labels"] if gate else data["pairs"]
    pos = torch.where(train & (y if gate else y.ne(0).any((-2, -1))))[0]
    neg = torch.where(train & ~data["labels"])[0]
    n = opts["batch_size"]
    p = int(n * opts["positive_fraction"]) if gate else n
    if not len(pos) or not len(neg):
        raise ValueError("Insufficient labeled crops")
    steps = 100 if smoke else opts["steps"]
    warmup = round(steps * cfg["warmup_fraction"])
    logs = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(1, steps + 1):
        if not smoke or step == 1:
            ix = pos[torch.randint(len(pos), (p,), device=DEVICE)]
            if gate:
                ix = torch.cat(
                    (ix, neg[torch.randint(len(neg), (n - p,), device=DEVICE)])
                )
        x = data["x"][ix].float()
        target = y[ix]
        if not smoke:
            axes = [a for a in (-2, -1) if rng.random() < 0.5]
            if axes:
                x = x.flip(axes)
                if not gate:
                    target = target.flip(axes)
            x[:, :3].mul_(0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=DEVICE)).add_(
                0.03 * torch.randn(n, 3, 1, 1, device=DEVICE)
            )
        opt.zero_grad(set_to_none=True)
        lr = cfg["lr"] * _learning_rate(step, steps, warmup)
        opt.param_groups[0]["lr"] = lr
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(x.contiguous(memory_format=torch.channels_last), target)[
                "loss"
            ]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 25 == 0 or step == steps:
            logs.append(
                {"step": step, "lr": lr, "loss": loss.item(), "grad_norm": norm.item()}
            )
    torch.cuda.synchronize()
    stats = {
        "kind": kind,
        "seed": seed,
        "excluded_fold": fold,
        "train_fields": [
            r["id"] for r in roster() if r["split"] == "train" and r["fold"] != fold
        ],
        "positive_crops": len(pos),
        "negatives": len(neg) if gate else 0,
        "batch": n,
        "positive_per_batch": p,
        "parameters": sum(a.numel() for a in model.parameters()),
        "log": logs,
        "seconds": time.monotonic() - start,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    print(
        kind,
        fold,
        seed,
        stats["parameters"],
        len(pos),
        round(stats["seconds"], 2),
        logs[0]["loss"],
        logs[-1]["loss"],
        flush=True,
    )
    if smoke:
        if logs[-1]["loss"] >= logs[0]["loss"] * 0.5:
            raise RuntimeError("single-batch learning check failed")
    else:
        save_model(path, model, kind=kind, width=cfg["width"])
        stats["sha256"] = sha256(path)
    write_json(path.with_suffix(".json"), stats)
    return stats


def restore(path: Path) -> torch.nn.Module:
    meta = read_recipe(path.with_suffix(".json"))
    if sha256(path) != meta["sha256"]:
        raise ValueError(f"Invalid checkpoint {path}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model = split_model(meta["kind"], ckpt["architecture"]).to(DEVICE)
    model.load_state_dict(ckpt["state"])
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def predict(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", torch.bfloat16):
        result = torch.cat([model(z.float())["logits"] for z in x.split(128)])
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return result


def main(dest: Path, smoke: bool) -> None:
    check_gpu()
    cfg = read_recipe(CFG)
    dest.mkdir(parents=True, exist_ok=False)
    write_json(
        dest / "recipe.json",
        {
            "config": cfg,
            "precision": "BF16 autocast, FP32 master parameters",
            "optimizer": "AdamW, one group, fused, norm clip 1, no accumulation",
            "gpu": str(torch.cuda.get_device_properties(0)),
            "torch": str(torch.__version__),
            "inputs": {
                str(p): sha256(p)
                for p in [
                    CFG,
                    Path(__file__),
                    Path("src/nestpose/splitting.py"),
                    OUT / "train_crops/index.json",
                    OUT / "protocol.md",
                ]
            },
        },
    )
    d = load_training()
    if smoke:
        for kind in ("gate", "partition"):
            train_one(d, cfg, kind, 0, cfg["seed"][0], dest / f"{kind}.pt", True)
        return
    scores = torch.full((len(cfg["seed"]), len(d["labels"])), torch.nan, device=DEVICE)
    for fold in [1, 2, 3, 4, 0]:
        test = d["fold"] == fold
        for si, seed in enumerate(cfg["seed"]):
            for kind in ("gate", "partition"):
                path = dest / f"{kind}-{fold}-{seed}.pt"
                train_one(d, cfg, kind, fold, seed, path)
                if fold and kind == "gate":
                    scores[si, test] = predict(restore(path), d["x"][test]).sigmoid()
    if not torch.isfinite(scores).all():
        raise RuntimeError("Missing OOF scores")
    np.savez(
        dest / "calibration.npz",
        scores=scores.cpu().numpy(),
        **{k: d[k].cpu().numpy() for k in ("labels", "fold", "areas")},
    )
    values = {str(seed): s for seed, s in zip(cfg["seed"], scores, strict=True)}
    values.update(ensemble=scores.mean(0), area=d["areas"].float())
    thresholds = {
        str(q): {
            k: float(torch.quantile(v[~d["labels"]], q)) for k, v in values.items()
        }
        for q in (cfg["quantile"], *cfg["sensitivity"])
    }
    write_json(dest / "thresholds.json", thresholds)
    print(thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.dest, args.smoke)
