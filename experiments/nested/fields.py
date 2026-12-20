"""Read only nonsealed, manually annotated development fields and frozen OOF outputs."""

import os
from pathlib import Path

from nestpose.data import Dataset, read_mask, read_recipe, sha256

ROOT = Path("outputs/clean_benchmark")
MANUAL = Path(
    os.getenv(
        "NESTPOSE_MANUAL_MANIFEST",
        "../../datasets/phaeodactylum_master/manifests/nestpose_manual_v1.manifest.json",
    )
)
TARGETS = ("cell", "chloroplast")


def roster() -> list[dict]:
    manual = Dataset(MANUAL)
    sealed = set(
        read_recipe("outputs/archive/audit/leakage_audit.json")[
            "historical_sealed_ids_verified_against_original_sha256"
        ]
    )
    if sealed != {r["id"] for r in manual.split("test")} or len(sealed) != 9:
        raise ValueError("Historical exclusion roster changed")
    allowed = {r["id"]: r for role in ("train", "val") for r in manual.split(role)}
    rows = []
    for fold in range(1, 5):
        manifest = ROOT / f"folds/fold-{fold}.json"
        data = Dataset(manifest)
        for r in data.fields:
            identity = r["id"]
            if identity in sealed or r["split"] != "test":
                continue
            record = allowed[identity]
            if (
                not r["pure_manual"]
                or r["prior_pilot_used"]
                or r["gt_chl_outside_cell"] > 0.03
                or r["image_sha256"] != record["image_sha256"]
                or r["batch"] != "batch1_manual_v1"
            ):
                raise ValueError(f"Unexpected cohort for {identity}")
            for key in ("image", *TARGETS):
                path = Path(r["image"] if key == "image" else r["masks"][key])
                expected = record["image"] if key == "image" else record["masks"][key]
                if path.resolve() != (manual.root / expected).resolve():
                    raise ValueError(f"Unexpected input path for {identity}")
            rows.append({**r, "fold": fold, "split": record["split"]})
    for key in ("id", "orig_image_sha256", "work_image_sha256"):
        if len(rows) != 37 or len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Wrong or non-unique roster by {key}")
    return rows


def checked(path: Path | str, digest: str) -> Path:
    if sha256(path) != digest:
        raise ValueError(f"Content changed: {path}")
    return Path(path)


def truth(row: dict) -> tuple:
    return tuple(
        read_mask(checked(row["masks"][t], row["mask_sha256"][t])) for t in TARGETS
    )


def prediction(row: dict, method: str = "cross_scale_d4") -> tuple:
    fold, field = row["fold"], row["id"]
    folder = ROOT / "predictions" / method / f"fold-{fold}"
    lock = read_recipe(folder / "prediction.json")
    checked(ROOT / f"folds/fold-{fold}.json", lock["manifest_sha256"])
    if (
        lock["fold"] != fold
        or lock["method"] != method
        or field not in lock["test_ids"]
    ):
        raise ValueError(f"OOF prediction mismatch for {field}")
    names = [f"{field}.{t}.png" for t in TARGETS]
    return tuple(
        read_mask(checked(folder / name, lock["files_sha256"][name])) for name in names
    )
