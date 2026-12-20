"""CUDA-only matched fits for fixed-identity boundary corrections."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from edge_data import EDGE, ROOT
from edge_model import INPUTS
from fit import DEVICE, check_gpu
from geometry import GROUPS
from inputs import development
from survey import OUT

from nestpose.data import read_recipe, sha256, write_json
from nestpose.infer import save_model
from nestpose.splitting import split_model
from nestpose.train import _learning_rate


def train_set() -> tuple:
    folder = ROOT / "train_full119"
    rows = development("train")
    views = []
    samples = []
    n_types = np.zeros(1 + len(GROUPS))
    for i, r in enumerate(rows):
        with np.load(folder / f"{r['id']}.npz", allow_pickle=False) as f:
            x = f["x"]
            height, width = x.shape[:2]
            y = f["labels"]
            n_types += np.bincount(x[..., 11][y != 255], minlength=len(n_types))
            data = np.concatenate([x, y[..., None]], -1).reshape(-1, 13)
            views.append(torch.from_numpy(data).to(DEVICE))
            samples.append(
                torch.as_tensor(f["anchors"], device=DEVICE, dtype=torch.long)
                + i * height * width
            )
    return (
        torch.cat(views),
        torch.cat(samples),
        (height, width),
        n_types / n_types.sum(),
    )


def train_one(mode: str, seed: int, inputs: tuple, dest: Path, smoke: bool) -> None:
    images, points, (height, width), _ = inputs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = {**EDGE, "mode": mode}
    model = split_model("outer_edge", cfg).to(DEVICE, memory_format=torch.channels_last)
    batch, side = cfg["batch"], cfg["side"]
    seq = torch.arange(side, device=DEVICE)
    offsets = width * seq[None, :, None] + seq[None, None, :]
    steps = 100 if smoke else cfg["steps"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True
    )
    logs = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(1, steps + 1):
        if not smoke or step == 1:
            selected = points[torch.randint(len(points), (batch,), device=DEVICE)]
            bx = ((selected % width) - side // 2).clamp(0, width - side)
            by = ((selected // width) % height - side // 2).clamp(0, height - side)
            anchors = selected // (width * height) * (width * height) + by * width + bx
            crop = images[anchors[:, None, None] + offsets]
            if not smoke:
                crop = torch.rot90(crop, int(rng.integers(4)), (1, 2))
                if rng.random() < 0.5:
                    crop = crop.flip(2)
                crop = crop.contiguous()
        lr = cfg["lr"] * _learning_rate(step, steps, min(steps // 10, cfg["warmup"]))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(crop[..., :12], crop[..., 12])["loss"]
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 100 == 0:
            logs.append(
                {
                    "step": step,
                    "loss": loss.detach().item(),
                    "grad_norm": grad.item(),
                    "lr": lr,
                }
            )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if smoke and logs[-1]["loss"] >= logs[0]["loss"]:
        raise RuntimeError("Failed fixed-batch learning test")
    path = dest / f"{mode}-{seed}.pt"
    save_model(path, model, kind="outer_edge", **cfg)
    write_json(
        path.with_suffix(".json"),
        {
            "mode": mode,
            "seed": seed,
            "sha256": sha256(path),
            "logs": logs,
            "seconds": elapsed,
            "parameters": sum(p.numel() for p in model.parameters()),
            "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        },
    )
    print(mode, seed, round(elapsed, 2), logs[0]["loss"], logs[-1]["loss"], flush=True)


def load(folder: Path, mode: str, seed: int) -> torch.nn.Module:
    path = folder / f"{mode}-{seed}.pt"
    meta = read_recipe(path.with_suffix(".json"))
    if meta["seed"] != seed or meta["mode"] != mode or meta["sha256"] != sha256(path):
        raise ValueError("Checkpoint mismatch")
    data = torch.load(path, map_location=DEVICE, weights_only=True)
    net = split_model("outer_edge", data["architecture"])
    net.load_state_dict(data["state"])
    return (
        net.to(DEVICE, memory_format=torch.channels_last).requires_grad_(False).eval()
    )


@torch.inference_mode()
def infer(folder: Path, source: str) -> None:
    dest = folder / source
    info = read_recipe(folder / "run.json")
    frequency = torch.tensor(info["frequency"], device=DEVICE)
    if info["config"] != EDGE or info["fields"] != [
        r["id"] for r in development("train")
    ]:
        raise ValueError("Invalid recipe or training roster")
    nets = {m: [load(folder, m, s) for s in EDGE["seeds"]] for m in EDGE["modes"]}
    margin = math.log(EDGE["confidence"] / (1 - EDGE["confidence"]))
    dest.mkdir(exist_ok=False)
    files = {}
    for r in development("val"):
        with np.load(
            ROOT / f"val_{source}" / f"{r['id']}.npz", allow_pickle=False
        ) as f:
            x = torch.as_tensor(f["x"], device=DEVICE)[None]
            band = torch.as_tensor(f["band"], device=DEVICE)
        before = x[0, :, :, 3].bool()
        out = {}
        for name in [*INPUTS, "average"]:
            models = nets["adaptive" if name == "average" else name]
            freq = frequency if name == "average" else None
            with torch.autocast("cuda", torch.bfloat16):
                logits = torch.stack(
                    [m(x, frequency=freq)["logits"][0] for m in models]
                )
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite edge prediction")
            raw = torch.cat([logits.mean(0, keepdim=True), logits])
            new = torch.where(band, raw > torch.where(before, -margin, margin), before)
            out[name] = np.packbits(new.cpu().numpy(), axis=-1)
        path = dest / f"{r['id']}.npz"
        with path.open("xb") as stream:
            np.savez(stream, **out)
        files[path.name] = sha256(path)
        print(source, r["id"], flush=True)
    write_json(
        dest / "receipt.json",
        {"files": files, "peak_MiB": torch.cuda.max_memory_allocated() / 2**20},
    )


def main(action: str, folder: Path) -> None:
    check_gpu()
    if action == "val":
        for name in ("d4", "full119"):
            infer(folder, name)
        return
    data = train_set()
    folder.mkdir(exist_ok=False)
    write_json(
        folder / "run.json",
        {
            "fields": [r["id"] for r in development("train")],
            "frequency": data[3].tolist(),
            "torch": str(torch.__version__),
            "device": str(torch.cuda.get_device_properties(0)),
            "config": EDGE,
            "inputs": {
                str(p): sha256(p)
                for p in [
                    OUT / "parent_protocol.md",
                    ROOT / "train_full119/index.json",
                    *sorted(Path(__file__).parent.glob("edge*.py")),
                ]
            },
        },
    )
    if action == "smoke":
        train_one("adaptive", 41, data, folder, True)
        return
    for mode in EDGE["modes"]:
        for seed in EDGE["seeds"]:
            train_one(mode, seed, data, folder, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["smoke", "train", "val"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    main(args.action, args.folder)
