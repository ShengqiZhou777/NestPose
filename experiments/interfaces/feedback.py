"""Explore whether strong evidence covers the actual candidate interface."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit import DEVICE, check_gpu
from inputs import development
from labels import ROOT
from routing import read_scores
from survey import OUT
from torch.nn import functional as F

from nestpose.data import sha256, write_json


@torch.inference_mode()
def agreement(
    heat: np.ndarray, regions: np.ndarray, support: np.ndarray, confidence: np.ndarray
) -> tuple:
    level = torch.as_tensor(heat, device=DEVICE, dtype=torch.float32) / 255.0
    mask = torch.as_tensor(support, device=DEVICE, dtype=torch.bool)
    side = torch.as_tensor(regions, device=DEVICE, dtype=torch.bool)
    if level.shape != mask.shape or level.shape != side.shape:
        raise ValueError("Expected aligned evidence, cut and support")

    def near(x):
        return F.max_pool2d(x.float()[:, None], 5, stride=1, padding=2)[:, 0] > 0

    line = mask & near(mask & side) & near(mask & ~side)
    mean = (level * line).sum((1, 2)) / line.sum((1, 2)).clamp_min(1)
    score = torch.as_tensor(confidence, device=DEVICE)
    return mean.cpu().numpy(), (mean * score).sqrt().cpu().numpy()


def field_rows(items, field, union):
    ang = items.angles[0].argmax(1)
    region = np.unpackbits(items.directions[ang, np.arange(len(ang))], axis=-1).astype(
        bool
    )
    value = items.gates["evidence"][0]
    trace, joint = agreement(items.heat, region, union, value)
    return {
        "field": field,
        "trace": trace,
        "joint": joint,
        **{k: v[0] for k, v in items.gates.items()},
    }


def main():
    check_gpu()
    dest = ROOT / "feedback"
    dest.mkdir(exist_ok=False)
    for role, source in (
        ("train", "full119"),
        ("train", "d4"),
        ("val", "d4"),
        ("val", "full119"),
    ):
        cohort = f"{role}_{source}"
        predictions = read_scores(ROOT / "fit", role, source)
        rows = []
        for row in development(role):
            key = row["id"]
            ids, scores = predictions[key]
            with np.load(OUT / f"views_{cohort}/{key}.npz", allow_pickle=False) as f:
                mask = f["x"][:, 6] > 0.5
                accepted = f["eligible"] & ~f["double"]
                if not np.array_equal(ids, f["ids"]):
                    raise ValueError("Wrong field or instance ordering")
            rows.append(
                pd.DataFrame({**field_rows(scores, key, mask), "parent": ids})[accepted]
            )
        table = pd.concat(rows, ignore_index=True)
        if role == "train" and source == "full119":
            fields = pd.read_csv(ROOT / cohort / "candidates.csv")[
                ["field", "parent", "gt_count"]
            ]
            merged = table.merge(fields, validate="one_to_one", on=["field", "parent"])
            neg = merged[merged.gt_count == 1]
            if len(neg) != 5559:
                raise ValueError("Unexpected calibration roster")
            thresholds = {
                k: float(np.quantile(neg[k].to_numpy(np.float32), 0.999))
                for k in (
                    "trace",
                    "joint",
                    "prior",
                    "fused",
                    "evidence",
                    "no_pixel_loss",
                )
            }
            write_json(dest / "thresholds.json", thresholds)
        table.to_csv(dest / f"{cohort}.csv", index=False)
        print(cohort, len(table), flush=True)
    write_json(
        dest / "receipt.json",
        {
            "protocol": sha256(ROOT / "feedback_protocol.md"),
            "script": sha256(Path(__file__)),
            "files": {p.name: sha256(p) for p in dest.iterdir()},
        },
    )


if __name__ == "__main__":
    main()
