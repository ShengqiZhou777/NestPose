"""Single-device training and cross-fitted scoring of interface evidence and cut direction."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from fit import DEVICE, check_gpu
from fit_priors import augment, load_data
from heads import DirectionPartition, InterfaceEvidence
from inputs import development
from labels import CONFIG, RECIPE, ROOT
from survey import OUT

from nestpose.data import read_recipe, sha256, write_json
from nestpose.infer import save_model
from nestpose.train import _learning_rate

MODELS = {
    "evidence": InterfaceEvidence,
    "pooled": InterfaceEvidence,
    "direction": DirectionPartition,
}
SEEDS = RECIPE["seeds"]


def training_inputs() -> tuple:
    data, meta = load_data("train", "full119")
    index = read_recipe(ROOT / "labels/index.json")["records"]
    batches = []
    for rec, entry in zip(meta, index, strict=True):
        name = rec["field"]
        fp = ROOT / f"labels/{name}.npz"
        view = OUT / f"views_train_full119/{name}.npz"
        if (
            name != entry["field"]
            or sha256(fp) != entry["sha256"]
            or sha256(view) != entry["views_sha256"]
        ):
            raise ValueError("Supervision and view disagree")
        with np.load(fp, allow_pickle=False) as f:
            batches.append(
                {
                    k: torch.as_tensor(f[k], device=DEVICE)
                    for k in ("observed", "target", "ids")
                }
            )
    for k in batches[0]:
        value = torch.cat([b[k] for b in batches])
        if k == "ids" and not torch.equal(value, data[k]):
            raise ValueError("Target ID mismatch")
        data[k] = value
    return data, meta


def fit_one(
    d: dict, mode: str, fold: int, seed: int, dest: Path, *, smoke: bool = False
) -> Path:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = {**RECIPE, "kind": mode}
    if mode == "pooled":
        cfg["evidence"] = {**cfg["evidence"], "weight": 0.0}
    orient = mode == "direction"
    model = MODELS[mode](cfg).to(DEVICE, memory_format=torch.channels_last).train()
    args = cfg["direction" if orient else "evidence"]
    batch = args["batch"]
    p = args.get("positive", batch)
    fit = d["fold"] != fold
    usable = d["pairs"].ne(0).any((-2, -1)) if orient else d["observed"]
    positives = torch.where(fit & usable)[0]
    negatives = torch.where(fit & d["valid"] & (d["n_gt"] == 1))[0]
    if not len(positives) or not len(negatives):
        raise ValueError("Missing class in this fold")
    settings = cfg["optimizer"]
    steps = 120 if smoke else settings["steps"]
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
        fused=True,
    )
    logs = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(1, steps + 1):
        if not smoke or i == 1:
            ix = torch.cat(
                [
                    group[torch.randint(len(group), (n,), device=DEVICE)]
                    for group, n in ((positives, p), (negatives, batch - p))
                    if n
                ]
            )
        x = d["x"][ix].float()
        y = d["pairs"][ix] if orient else d["target"][ix].float() / 255.0
        if not smoke:
            x, y = augment(x, y, rng)
        x = x.contiguous(memory_format=torch.channels_last)
        lr = settings["lr"] * _learning_rate(
            i, steps, min(steps // 10, settings["warmup"])
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            result = model(x, y) if orient else model(x, d["observed"][ix], target=y)
            loss = result["loss"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if i == 1 or i % 50 == 0 or i == steps:
            logs.append(
                {
                    "step": i,
                    "loss": loss.detach().item(),
                    "lr": lr,
                    "grad_norm": norm.item(),
                }
            )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    print(
        mode,
        fold,
        seed,
        len(positives),
        round(elapsed, 2),
        logs[0]["loss"],
        logs[-1]["loss"],
        flush=True,
    )
    path = dest / f"{mode}-{fold}-{seed}.pt"
    save_model(path, model, **cfg)
    write_json(
        path.with_suffix(".json"),
        {
            "mode": mode,
            "excluded": fold,
            "seed": seed,
            "n_positive": len(positives),
            "n_negative": 0 if orient else len(negatives),
            "fields": [r["id"] for r in development("train") if r["fold"] != fold],
            "parameters": sum(t.numel() for t in model.parameters()),
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "sha256": sha256(path),
            "seconds": elapsed,
            "log": logs,
        },
    )
    if smoke and logs[-1]["loss"] >= 0.8 * logs[0]["loss"]:
        raise RuntimeError("Failed fixed-batch learning check")
    return path


def restore(
    folder: Path, mode: str, fold: int, seed: int, *, study: bool = True
) -> torch.nn.Module:
    p = folder / f"{mode}-{fold}-{seed}.pt"
    info = read_recipe(p.with_suffix(".json"))
    if info["sha256"] != sha256(p) or (
        info["mode"],
        info["excluded"],
        info["seed"],
    ) != (mode, fold, seed):
        raise ValueError(f"Invalid checkpoint {p}")
    if study and info["fields"] != [
        r["id"] for r in development("train") if r["fold"] != fold
    ]:
        raise ValueError("Inconsistent field roster")
    ckpt = torch.load(p, weights_only=True, map_location=DEVICE)
    model = MODELS[mode](ckpt["architecture"])
    model.load_state_dict(ckpt["state"])
    return (
        model.to(DEVICE, memory_format=torch.channels_last).eval().requires_grad_(False)
    )


@torch.inference_mode()
def infer_batch(models: list, x: torch.Tensor, mode: str) -> tuple:
    scores = []
    fields = []
    with torch.autocast("cuda", torch.bfloat16):
        for model in models:
            r = model(x.float().contiguous(memory_format=torch.channels_last))
            scores.append(
                r["logits"].softmax(1) if mode == "direction" else r["logits"].sigmoid()
            )
            fields.append(r["field"])
    prob = torch.stack(scores)
    value = torch.stack(fields)
    if not torch.isfinite(value).all() or not torch.isfinite(prob).all():
        raise ValueError("Nonfinite predictions")
    prob = torch.cat([prob.mean(0, keepdim=True), prob])
    if mode == "direction":
        # All heads use the same signed anchor convention, so no flip alignment is needed.
        ensemble = value.sigmoid().mean(0) > 0.5
        direction = prob[1:].argmax(-1)
        individual = (
            value.gather(
                2, direction[..., None, None, None].expand(-1, -1, 1, *value.shape[-2:])
            ).squeeze(2)
            > 0
        )
        masks = torch.cat([ensemble.transpose(0, 1), individual])
        dense = np.packbits(masks.cpu().numpy(), axis=-1)
    else:
        dense = (value.sigmoid().mean(0) * 255).round().byte().cpu().numpy()
    return prob.cpu().numpy(), dense


def infer(
    d: dict, meta: list, folder: Path, dest: Path, mode: str, role: str, source: str
) -> None:
    prob, outputs, order = [], [], []
    for fold in [1, 2, 3, 4] if role == "train" else [0]:
        members = [restore(folder, mode, fold, s) for s in SEEDS]
        rows = (
            torch.where(d["fold"] == fold)[0]
            if fold
            else torch.arange(len(d["ids"]), device=DEVICE)
        )
        order.extend(rows.cpu().tolist())
        for ix in rows.split(96):
            values, dense = infer_batch(members, d["x"][ix], mode)
            prob.append(values)
            outputs.append(dense)
    if sorted(order) != list(range(len(order))) or len(order) != len(d["ids"]):
        raise ValueError("Missing / duplicate cross-fit predictions")
    inv = np.argsort(order)
    names = np.concatenate([np.repeat(r["field"], r["n"]) for r in meta])
    scores = np.concatenate(prob, axis=1)[:, inv]
    dense = (
        np.concatenate(outputs, axis=1)[:, inv]
        if mode == "direction"
        else np.concatenate(outputs)[inv]
    )
    path = dest / f"{role}_{source}_{mode}.npz"
    with path.open("xb") as f:
        np.savez_compressed(
            f, ids=d["ids"].cpu().numpy(), field=names, score=scores, output=dense
        )
    print("inference", role, source, mode, len(names), flush=True)


def scores(old: np.ndarray, evidence: np.ndarray, pooled: np.ndarray) -> dict:
    w = RECIPE["prior_weight"]
    return {
        "prior": old,
        "fused": old * w + evidence * (1 - w),
        "evidence": evidence,
        "no_pixel_loss": old * w + pooled * (1 - w),
    }


def calibrate(d: dict, dest: Path) -> None:
    with np.load(OUT / "fit/train_full119_adaptive.npz") as previous:
        old = previous["prob"]
        with (
            np.load(dest / "train_full119_evidence.npz") as a,
            np.load(dest / "train_full119_pooled.npz") as b,
        ):
            for z in (a, b):
                if not all(np.array_equal(z[k], previous[k]) for k in ("ids", "field")):
                    raise ValueError("Threshold alignment failure")
            values = scores(old, a["score"], b["score"])
    valid = (d["eligible"] & ~d["double"] & (d["n_gt"] == 1)).cpu().numpy()
    if valid.sum() != 5559:
        raise ValueError("Unexpected negative count")
    cuts = {
        str(q): {
            k: np.quantile(a[:, valid], q, axis=1).tolist() for k, a in values.items()
        }
        for q in RECIPE["quantiles"]
    }
    if not np.allclose(
        cuts[str(RECIPE["primary"])]["prior"],
        read_recipe(OUT / "fit/thresholds.json")["adaptive"]["split"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("Historical threshold did not reproduce")
    write_json(dest / "thresholds.json", cuts)
    print("calibrated", cuts[str(RECIPE["primary"])])


def main(action: str, folder: Path) -> None:
    check_gpu()
    if action in ("train", "smoke"):
        folder.mkdir(exist_ok=False)
        d, meta = training_inputs()
        info = {
            "records": meta,
            "recipe": RECIPE,
            "gpu": str(torch.cuda.get_device_properties(0)),
            "torch": str(torch.__version__),
            "inputs": {
                str(p): sha256(p)
                for p in [
                    ROOT / "protocol.md",
                    CONFIG,
                    Path(__file__),
                    CONFIG.with_name("heads.py"),
                    CONFIG.with_name("labels.py"),
                    ROOT / "labels/index.json",
                    OUT / "fit/thresholds.json",
                ]
            },
        }
        write_json(folder / "run.json", info)
        for mode in MODELS:
            if action == "smoke":
                fit_one(d, mode, 1, 41, folder, smoke=True)
                continue
            for fold in (1, 2, 3, 4, 0):
                for seed in SEEDS:
                    fit_one(d, mode, fold, seed, folder)
            infer(d, meta, folder, folder, mode, "train", "full119")
        if action == "train":
            calibrate(d, folder)
    else:
        info = read_recipe(folder / "run.json")
        if info["recipe"] != RECIPE or not all(
            sha256(k) == v for k, v in info["inputs"].items()
        ):
            raise ValueError("Fit metadata changed")
        read_recipe(folder / "thresholds.json")
        dest = folder / "inference"
        dest.mkdir(exist_ok=False)
        for role, source in (("train", "d4"), ("val", "d4"), ("val", "full119")):
            d, meta = load_data(role, source)
            for mode in MODELS:
                infer(d, meta, folder, dest, mode, role, source)
            del d
        write_json(dest / "files.json", {p.name: sha256(p) for p in dest.glob("*.npz")})


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("action", choices=["smoke", "train", "infer"])
    cmd.add_argument("folder", type=Path)
    args = cmd.parse_args()
    main(args.action, args.folder)
