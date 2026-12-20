"""Train matched conditional heads on one explicitly selected GPU."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from fit import DEVICE, check_gpu
from geometry import CFG
from inputs import development
from network import CHANNELS
from survey import OUT

from nestpose.child_edits import align_partitions
from nestpose.data import read_recipe, sha256, write_json
from nestpose.infer import save_model
from nestpose.splitting import split_model
from nestpose.train import _learning_rate


def load_data(role: str, source: str) -> tuple[dict, list]:
    training = role == "train" and source == "full119"
    folder = OUT / f"views_{role}_{source}"
    keys = ["x", "context", "ids", "double", "eligible"]
    if training:
        keys += ["n_gt", "valid", "pairs", "strict"]
    data, records = [], []
    for row in development(role):
        with np.load(folder / f"{row['id']}.npz", allow_pickle=False) as z:
            batch = {key: torch.as_tensor(z[key], device=DEVICE) for key in keys}
            batch["fold"] = torch.full_like(batch["ids"], row["fold"])
        data.append(batch)
        records.append(
            {"field": row["id"], "fold": row["fold"], "n": len(batch["ids"])}
        )
    return {key: torch.cat([b[key] for b in data]) for key in data[0]}, records


def augment(x: torch.Tensor, targets: torch.Tensor, rng: np.random.Generator) -> tuple:
    axes = [d for d in (-1, -2) if rng.random() < 0.5]
    if axes:
        x = x.flip(axes)
        targets = targets.flip(axes)
        if -1 in axes:
            x[:, 8].neg_()
        if -2 in axes:
            x[:, 9].neg_()
    scale = 0.92 + 0.16 * torch.rand(len(x), 1, 1, 1, device=x.device)
    x[:, :3].mul_(scale).add_(0.025 * torch.randn(len(x), 3, 1, 1, device=x.device))
    x[:, 11:12].mul_(scale)
    return x, targets


def restore(path: Path) -> torch.nn.Module:
    rec = read_recipe(path.with_suffix(".json"))
    if sha256(path) != rec["sha256"]:
        raise ValueError("Checkpoint changed")
    data = torch.load(path, map_location=DEVICE, weights_only=True)
    net = split_model("shape_prior", data["architecture"])
    net.load_state_dict(data["state"])
    return (
        net.eval().to(DEVICE, memory_format=torch.channels_last).requires_grad_(False)
    )


def fit(
    data: dict, mode: str, fold: int, seed: int, dest: Path, smoke: bool = False
) -> Path:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = {**CFG, "mode": mode}
    path = dest / f"{mode}-{fold}-{seed}.pt"
    net = split_model("shape_prior", cfg).to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True
    )
    train = (data["fold"] != fold) & data["valid"]
    y = data["n_gt"] >= 2
    pos, neg = [torch.where(train & b)[0] for b in (y, ~y)]
    n, p = cfg["batch"], cfg["positive"]
    steps = 120 if smoke else cfg["steps"]
    logs = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(1, steps + 1):
        if step == 1 or not smoke:
            ix = torch.cat(
                [
                    indices[torch.randint(len(indices), (k,), device=DEVICE)]
                    for indices, k in ((pos, p), (neg, n - p))
                ]
            )
        x, target = data["x"][ix].float(), data["pairs"][ix]
        if not smoke:
            x, target = augment(x, target, rng)
        lr = cfg["lr"] * _learning_rate(step, steps, min(steps // 10, cfg["warmup"]))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = net(
                x.contiguous(memory_format=torch.channels_last),
                data["context"][ix],
                y[ix],
                target,
            )
            loss = out["loss"]
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps:
            logs.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "norm": float(grad),
                    "lr": lr,
                }
            )
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    if smoke and logs[-1]["loss"] >= 0.5 * logs[0]["loss"]:
        raise RuntimeError("Unable to learn a fixed batch")
    save_model(path, net, kind="shape_prior", **cfg)
    info = {
        "mode": mode,
        "excluded": fold,
        "seed": seed,
        "sha256": sha256(path),
        "fields": [r["id"] for r in development("train") if r["fold"] != fold],
        "n_pos": len(pos),
        "n_neg": len(neg),
        "log": logs,
        "seconds": seconds,
        "parameters": sum(p.numel() for p in net.parameters()),
        "peak_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    write_json(path.with_suffix(".json"), info)
    print(
        mode,
        fold,
        seed,
        len(pos),
        round(seconds, 2),
        logs[0]["loss"],
        logs[-1]["loss"],
        flush=True,
    )
    return path


@torch.inference_mode()
def predict(
    paths: list, data: dict, ix: torch.Tensor, mean: torch.Tensor | None = None
) -> tuple:
    gates, cuts = [], []
    for path in paths:
        net = restore(path)
        probs, values = [], []
        for idx in ix.split(96):
            x = data["x"][idx].float().contiguous(memory_format=torch.channels_last)
            ctx = (
                data["context"][idx]
                if mean is None
                else mean[None].expand(len(idx), -1)
            )
            with torch.autocast("cuda", torch.bfloat16):
                r = net(x, ctx)
            probs.append(r["logits"].sigmoid())
            values.append(r["partition"])
        gates.append(torch.cat(probs))
        cuts.append(torch.cat(values))
    z = torch.stack(cuts)
    if not torch.isfinite(z).all() or not torch.isfinite(torch.stack(gates)).all():
        raise ValueError("Nonfinite predictions")
    consensus = align_partitions(z, data["x"][ix, 3])
    return torch.stack([torch.stack(gates).mean(0), *gates]).cpu().numpy(), np.packbits(
        torch.stack([consensus, *cuts]).gt(0).cpu().numpy(), axis=-1
    )


def inference(
    dest: Path, data: dict, records: list, mode: str, role: str, source: str
) -> dict:
    result, parts = [], []
    order = []
    for fold in [1, 2, 3, 4] if role == "train" else [0]:
        ix = (
            torch.where(data["fold"] == fold)[0]
            if fold
            else torch.arange(len(data["ids"]), device=DEVICE)
        )
        kind = "adaptive" if mode == "average" else mode
        paths = [dest / f"{kind}-{fold}-{seed}.pt" for seed in CFG["seeds"]]
        mean = None
        if mode == "average":
            mean = torch.tensor(
                read_recipe(dest / "run.json")["means"][str(fold)], device=DEVICE
            )
        for fp in paths:
            meta = read_recipe(fp.with_suffix(".json"))
            expect = [r["id"] for r in development("train") if r["fold"] != fold]
            if (
                meta["fields"] != expect
                or meta["excluded"] != fold
                or meta["mode"] != kind
            ):
                raise ValueError("Unexpected checkpoint inputs")
        gate, cut = predict(paths, data, ix, mean)
        order.extend(ix.cpu().tolist())
        result.append(gate)
        parts.append(cut)
    idx = np.argsort(order)
    assert sorted(order) == list(range(len(data["ids"])))
    prob = np.concatenate(result, axis=1)[:, idx]
    part = np.concatenate(parts, axis=1)[:, idx]
    fp = dest / f"{role}_{source}_{mode}.npz"
    with fp.open("xb") as stream:
        np.savez(
            stream,
            prob=prob,
            part=part,
            ids=data["ids"].cpu().numpy(),
            field=np.concatenate([np.repeat(r["field"], r["n"]) for r in records]),
        )
    if role == "train" and source == "full119":
        single = (
            (data["eligible"] & ~data["double"] & (data["n_gt"] == 1)).cpu().numpy()
        )
        correct = (data["eligible"] & data["strict"]).cpu().numpy()
        if not correct.any():
            raise ValueError("No strict double eligible for calibration")
        split = np.quantile(prob[:, single], CFG["split_quantile"], axis=1)
        merge = np.minimum(
            split, np.quantile(prob[:, correct], CFG["merge_quantile"], axis=1)
        )
        return {
            "split": split.tolist(),
            "merge": merge.tolist(),
            "n_single": int(single.sum()),
            "n_correct": int(correct.sum()),
            "score_hash": sha256(fp),
        }
    return {"score_hash": sha256(fp)}


def main(dest: Path, action: str) -> None:
    check_gpu()
    if action in ("val", "transfer"):
        info = read_recipe(dest / "run.json")
        if info["config"] != CFG:
            raise ValueError("Recipe mismatch")
        read_recipe(dest / "thresholds.json")
        for source in ["d4", "full119"] if action == "val" else ["d4"]:
            role = "val" if action == "val" else "train"
            data, records = load_data(role, source)
            for mode in [*CHANNELS, "average"]:
                print(
                    source,
                    mode,
                    inference(dest, data, records, mode, role, source),
                    flush=True,
                )
        return
    dest.mkdir(exist_ok=False)
    data, records = load_data("train", "full119")
    means = {
        str(f): data["context"][(data["fold"] != f) & data["valid"]]
        .mean(0)
        .cpu()
        .tolist()
        for f in range(5)
    }
    write_json(
        dest / "run.json",
        {
            "means": means,
            "config": CFG,
            "records": records,
            "gpu": str(torch.cuda.get_device_properties(0)),
            "torch": str(torch.__version__),
            "hashes": {
                str(p): sha256(p)
                for p in [
                    *sorted(Path(__file__).parent.glob("*.py")),
                    OUT / "protocol.md",
                    OUT / "views_train_full119/index.json",
                ]
            },
        },
    )
    if action == "smoke":
        fit(data, "adaptive", 1, 41, dest, True)
        return
    thresholds = {}
    for mode in CHANNELS:
        for fold in (1, 2, 3, 4, 0):
            for seed in CFG["seeds"]:
                fit(data, mode, fold, seed, dest)
        thresholds[mode] = inference(dest, data, records, mode, "train", "full119")
        print(mode, "calibration", thresholds[mode], flush=True)
    thresholds["average"] = inference(
        dest, data, records, "average", "train", "full119"
    )
    write_json(dest / "thresholds.json", thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "train", "transfer", "val"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.dest, args.action)
