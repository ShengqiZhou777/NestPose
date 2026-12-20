"""Replay the validation-locked cross-scale recipe on archived development fields."""

from pathlib import Path

import cv2
from crops import OUT
from fields import TARGETS, checked, roster
from fit import DEVICE, check_gpu

from nestpose.cli import _save_mask
from nestpose.data import Dataset, read_recipe, sha256, write_json
from nestpose.infer import decode, fuse_fields, load_refiner, read_lock
from nestpose.train import FlowCache

ROOT = Path("outputs/archive/full119")
AUDIT = ROOT / "audit"
MANIFEST = AUDIT / "pt_manifest.json"


def load_source(data, recipe, fusion):
    scale = f"ds{recipe['ds']}"
    config = read_recipe(
        checked(ROOT / "work" / f"{scale}.yaml", recipe["config_sha256"])
    )
    # These cached fields outlive the intermediate base weights. The signed decoder
    # binds the expected checkpoint digests and FlowCache verifies each field on read.
    cache = FlowCache(ROOT / "cache" / scale, MANIFEST, config, data, base_dir=None)
    # Keep the archived JSON byte-identical when relocating its relative paths.
    relative = Path(recipe["source_lock"]).relative_to("outputs/full119")
    directory = checked(ROOT / relative, recipe["source_lock_sha256"]).parent
    lock = read_lock(
        directory, fusion, data.targets, config, cache.description["base_sha256"]
    )
    return config, cache, lock, directory


def replay(dest: Path, split: str) -> None:
    expected = {"train": 29, "val": 8}[split]
    check_gpu()
    cv2.setNumThreads(1)
    src = read_recipe(AUDIT / "cross_selection.json")
    data = Dataset(checked(MANIFEST, src["manifest_sha256"]))
    base = read_recipe(
        checked(AUDIT / "base_selection.json", src["base_selection_sha256"])
    )
    recipes = read_recipe(
        checked(AUDIT / "fusion_selection.json", src["fusion_selection_sha256"])
    )
    settings = src["methods"]["cross-mix"]
    if settings["gamma"] != 0 or settings["child_source"] != "ds1-nfr-gate":
        raise ValueError("Unexpected transfer recipe")
    wanted = {r["id"]: r["image_sha256"] for r in roster() if r["split"] == split}
    rows = [r for r in data.split(split) if r["id"] in wanted]
    if len(rows) != expected or any(r["image_sha256"] != wanted[r["id"]] for r in rows):
        raise ValueError(f"{split} roster changed")

    config, native, child, directory = load_source(
        data, recipes[settings["child_source"]], "nfr"
    )
    _, coarse, cell, _ = load_source(data, recipes["ds2-cw"], "weighted_fusion")
    if child["thresholds"][1] != settings["child_cutoff"]:
        raise ValueError("Child recipe mismatch")
    refiner = load_refiner(directory, child, DEVICE)
    weight = settings["weight_ds1"]
    dest.mkdir(exist_ok=False)
    files = {}
    for row in rows:
        fields, gray = native.read(row)
        high = fields[0, 0].copy()
        high[2] -= base["methods"]["ds1-cpdino"]["cell"]["threshold"]
        low = fuse_fields(
            coarse.read(row)[0], cell["fusion"], cell["weights"], device=DEVICE
        )[0]
        low = cv2.resize(
            low.transpose(1, 2, 0), high.shape[1:][::-1], interpolation=cv2.INTER_LINEAR
        ).transpose(2, 0, 1)
        low[2] -= cell["thresholds"][0]
        parent = weight * high + (1 - weight) * low
        organelle = fuse_fields(
            fields,
            child["fusion"],
            child["weights"],
            refiner=refiner,
            gray=gray,
            config=config,
            device=DEVICE,
        )[1]
        for target, field, cutoff in zip(
            TARGETS,
            (parent, organelle),
            (settings["cell_cutoff"], settings["child_cutoff"]),
            strict=True,
        ):
            mask = decode(field, cutoff, DEVICE, config["decoder"])
            path = dest / f"{row['id']}.{target}.png"
            _save_mask(path, mask, "png")
            files[path.name] = sha256(path)
        print("decoded", row["id"], flush=True)
    write_json(
        dest / "receipt.json",
        {"settings": settings, "manifest": sha256(MANIFEST), "files": files},
    )


if __name__ == "__main__":
    replay(OUT / "full119", "val")
