"""Run frozen heads on stored predictions. No ground-truth masks are loaded."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from crops import OUT, image
from fields import checked, prediction, roster
from fit import DEVICE, check_gpu, predict, restore

from nestpose.child_edits import align_partitions, apply_edits, candidates, split_pixels
from nestpose.cli import _save_mask
from nestpose.data import read_mask, read_recipe, sha256, write_json
from nestpose.splitting import crop_features


def baseline(row: dict, source: str) -> tuple:
    if source == "d4":
        return prediction(row)
    if source != "full119" or row["split"] != "val":
        raise ValueError("Unavailable prediction")
    d = OUT / source
    files = read_recipe(d / "receipt.json")["files"]
    names = [f"{row['id']}.{t}.png" for t in ("cell", "chloroplast")]
    return tuple(read_mask(checked(d / n, files[n])) for n in names)


def models_for(folder: Path, cfg: dict, fold: int, frozen=None) -> dict:
    models = {"encoder": frozen}
    expected = [
        r["id"] for r in roster() if r["split"] == "train" and r["fold"] != fold
    ]
    for kind in ("gate", "partition"):
        models[kind] = []
        root, loader = folder, restore
        if frozen is not None:
            from frozen_gate import load_head

            if kind == "gate":
                loader = load_head
            else:
                root = Path(read_recipe(folder / "recipe.json")["partition_from"])
        for seed in cfg["seed"]:
            path = root / f"{kind}-{fold}-{seed}.pt"
            meta = read_recipe(path.with_suffix(".json"))
            if meta["train_fields"] != expected or (
                meta["kind"],
                meta["excluded_fold"],
                meta["seed"],
            ) != (kind, fold, seed):
                raise ValueError("Unexpected training roster")
            models[kind].append(loader(path))
    return models


@torch.inference_mode()
def choices(
    items: list, rgb: np.ndarray, models: dict, cfg: dict, thresholds: dict
) -> tuple[dict, list]:
    main = str(cfg["quantile"])
    levels = [str(q) for q in cfg["sensitivity"]]
    seeds = [str(s) for s in cfg["seed"]]
    edits = {
        name: [] for name in ("area_axis", "gate_axis", "learned", *levels, *seeds)
    }
    if not items:
        return edits, []
    x = np.stack([crop_features(c.frame, rgb, c.mother) for c in items])
    x = torch.as_tensor(x, device=DEVICE, dtype=torch.float16)
    if models["encoder"] is None:
        gates = torch.stack([predict(model, x).sigmoid() for model in models["gate"]])
    else:
        from frozen_gate import embed
        from frozen_gate import scores as head_scores

        features = torch.stack([embed(models["encoder"], v) for v in (x, x.flip(-1))])
        gates = torch.stack([head_scores(model, features) for model in models["gate"]])
    if not torch.isfinite(gates).all():
        raise ValueError("Nonfinite gate scores")
    avg = gates.mean(0).cpu().numpy()
    probs = gates.cpu().numpy()
    selected = avg >= min(thresholds[q]["ensemble"] for q in [main, *levels])
    for i, seed in enumerate(seeds):
        selected |= probs[i] >= thresholds[main][seed]
    index = np.flatnonzero(selected)
    if len(index):
        batch = x[torch.as_tensor(index, device=DEVICE)]
        logits = torch.stack([predict(model, batch) for model in models["partition"]])
        average = align_partitions(logits, batch[:, 3]).cpu().numpy()
        individual = logits.cpu().numpy()
    scores = []
    for i, c in enumerate(items):
        scores.append(
            {
                "cell": c.parent_id,
                "child": c.child_id,
                "area": c.area,
                "score": float(avg[i]),
            }
        )
        use_area = c.area >= thresholds[main]["area"]
        use_gate = avg[i] >= thresholds[main]["ensemble"]
        if use_gate or use_area:
            right = split_pixels(c, cfg)
            if right is not None:
                if use_gate:
                    edits["gate_axis"].append((c, right))
                if use_area:
                    edits["area_axis"].append((c, right))
        if not selected[i]:
            continue
        j = np.searchsorted(index, i)
        part = split_pixels(c, cfg, average[j])
        if part is not None:
            for key in [main, *levels]:
                if avg[i] >= thresholds[key]["ensemble"]:
                    edits["learned" if key == main else key].append((c, part))
        for si, seed in enumerate(seeds):
            if probs[si, i] >= thresholds[main][seed]:
                part = split_pixels(c, cfg, individual[si, j])
                if part is not None:
                    edits[seed].append((c, part))
    return edits, scores


def run(folder: Path, role: str, source: str, dest: Path) -> None:
    check_gpu()
    recipe = read_recipe(folder / "recipe.json")
    cfg = recipe["config"]
    frozen = None
    if "encoder" in recipe:
        from frozen_gate import encoder

        frozen = encoder()
    thresholds = read_recipe(folder / "thresholds.json")
    dest.mkdir(parents=True, exist_ok=False)
    rows = [r for r in roster() if r["split"] == role]
    previous = -1
    files = {}
    for idx, row in enumerate(rows, 1):
        start = time.monotonic()
        fold = row["fold"] if role == "train" else 0
        if fold != previous:
            models = models_for(folder, cfg, fold, frozen)
            previous = fold
        parent, child = baseline(row, source)
        items = list(candidates(parent, child, cfg))
        edits, scores = choices(items, image(row), models, cfg, thresholds)
        record = {
            "field": row["id"],
            "role": role,
            "fold": fold,
            "source": source,
            "scores": scores,
            "edits": {},
        }
        for method, changes in edits.items():
            result = apply_edits(child, changes)
            if not np.array_equal(child > 0, result > 0):
                raise ValueError("Changed foreground support")
            mask = dest / f"{row['id']}.{method}.png"
            _save_mask(mask, result, "png")
            files[mask.name] = sha256(mask)
            record["edits"][method] = [
                {
                    "parent": c.parent_id,
                    "child": c.child_id,
                    "pixels": int(pixels.sum()),
                }
                for c, pixels in changes
            ]
        receipt = dest / f"{row['id']}.json"
        write_json(receipt, record)
        files[receipt.name] = sha256(receipt)
        print(
            idx,
            len(rows),
            row["id"],
            len(items),
            len(edits["learned"]),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    write_json(
        dest / "receipt.json",
        {
            "source": source,
            "role": role,
            "thresholds": thresholds,
            "files": files,
            "recipe": sha256(folder / "recipe.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["train", "val"])
    parser.add_argument("source", choices=["d4", "full119"])
    parser.add_argument("--fit", type=Path, default=OUT / "fit_v1")
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    run(
        args.fit,
        args.role,
        args.source,
        args.dest or OUT / f"{args.role}_{args.source}",
    )
