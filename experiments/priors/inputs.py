"""Input selection for the morphology study. Load only fields in the development roster."""

from pathlib import Path

from fields import TARGETS, checked, prediction, roster
from survey import OUT

from nestpose.data import read_mask, read_recipe

PREV = Path("outputs/archive/nested_review")


def development(role: str) -> list[dict]:
    expected = {"train": 29, "val": 8}
    rows = [r for r in roster() if r["split"] == role]
    if len(rows) != expected[role]:
        raise ValueError(f"Unexpected {role} roster")
    return rows


def masks(row: dict, source: str) -> tuple:
    if source == "d4":
        return prediction(row)
    if source != "full119":
        raise ValueError(source)
    folder = OUT / "train_full119" if row["split"] == "train" else PREV / "full119"
    files = read_recipe(folder / "receipt.json")["files"]
    names = [f"{row['id']}.{t}.png" for t in TARGETS]
    return tuple(read_mask(checked(folder / n, files[n])) for n in names)
