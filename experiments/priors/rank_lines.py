"""Within-cell, equal-parent-weight ridge regression on candidate cut geometry."""

from collections import Counter

import numpy as np
import pandas as pd
import torch
from fit import DEVICE, check_gpu
from rank_features import ROOT
from survey import OUT

from nestpose.data import sha256, write_json

MODES = {"geometry": 10, "optics": 19, "conditioned": 30, "balanced": 30}
FIELDS = ["field", "parent", "source", "role"]


def fit_ranker(train: pd.DataFrame, mode: str) -> torch.Tensor:
    if set(train.role) != {"train"} or set(train.source) != {"full119"}:
        raise ValueError("Fit is restricted to full119 training fields")
    pieces = [v for _, v in train.groupby(FIELDS)]
    freq = Counter(v.iloc[0].direction for v in pieces)
    columns = [f"f{i}" for i in range(MODES[mode])]
    design = []
    for v in pieces:
        data = torch.as_tensor(
            v[[*columns, "quality"]].to_numpy(), device=DEVICE, dtype=torch.float64
        )
        wt = (
            1 / len(pieces)
            if mode != "balanced"
            else 1 / (len(freq) * freq[v.iloc[0].direction])
        )
        design.append((data - data.mean(0)) * np.sqrt(wt / len(data)))
    stacked = torch.cat(design)
    scales = stacked[:, :-1].norm(dim=0).clamp_min(1e-6)
    x, y = stacked[:, :-1] / scales, stacked[:, -1]
    coeff = torch.linalg.solve(
        x.T @ x + 0.1 * torch.eye(x.shape[1], device=DEVICE, dtype=x.dtype), x.T @ y
    )
    return coeff / scales


def select(weights: torch.Tensor, features: np.ndarray, tags: list) -> tuple:
    x = torch.as_tensor(features, device=weights.device, dtype=weights.dtype)
    z = x[:, : len(weights)] @ weights
    order = z.argsort(descending=True).tolist()
    a = order[0]
    angle = int(tags[a].split("_deg")[1])
    b = next(
        (
            k
            for k in order[1:]
            if 60 <= abs(int(tags[k].split("_deg")[1]) - angle) <= 120
        ),
        a,
    )
    return a, b


def main():
    check_gpu()
    path = ROOT / "candidates.csv"
    data = pd.read_csv(path)
    assert np.isfinite(data[[f"f{i}" for i in range(30)]].to_numpy()).all()
    index = pd.read_csv(OUT / "directions.csv")
    rows = []
    for mode in MODES:
        subsets = []
        for fold in [1, 2, 3, 4, 0]:
            train = data[
                (data.role == "train")
                & (data.source == "full119")
                & (data.fold != fold)
            ]
            w = fit_ranker(train, mode)
            assert w.is_cuda and torch.isfinite(w).all()
            fp = ROOT / f"{mode}-{fold}.json"
            if fp.exists():
                raise FileExistsError(fp)
            write_json(
                fp,
                {
                    "coefficients": w.cpu().tolist(),
                    "columns": [f"f{i}" for i in range(len(w))],
                    "fold_excluded": fold,
                    "fields": sorted(train.field.unique()),
                    "source_hash": sha256(path),
                    "parents": int(train.groupby(FIELDS).ngroups),
                    "device": str(w.device),
                    "regularization": 0.1,
                },
            )
            chosen = (
                data[data.role == "val"]
                if fold == 0
                else data[(data.role == "train") & (data.fold == fold)]
            )
            if set(chosen.field) & set(train.field):
                raise ValueError("Cross-fit leak")
            for keys, d in chosen.groupby(FIELDS):
                v = d[[f"f{i}" for i in range(len(w))]].to_numpy()
                a, b = select(w, v, d.tag.to_list())
                first = d.iloc[a]
                second = d.iloc[b]
                subsets.append(
                    {
                        **dict(zip(FIELDS, keys, strict=True)),
                        "first": first.tag,
                        "second": second.tag,
                        "quality_first": first.quality,
                        "quality_second": second.quality,
                        "top1": int(first.quality >= 0.5),
                        "top2": int(max(first.quality, second.quality) >= 0.5),
                    }
                )
        merged = index.merge(
            pd.DataFrame(subsets), on=FIELDS, how="left", validate="one_to_one"
        )
        merged["mode"] = mode
        merged["no_proposal"] = merged["top1"].isna()
        for k in ["top1", "top2"]:
            merged[k] = merged[k].fillna(0).astype(int)
        merged["with_adaptive"] = np.maximum(merged.correct, merged.top1)
        assert (merged.top1 <= merged.top2).all() and (merged.top2 <= merged.grid).all()
        rows.append(merged)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(ROOT / "ranked.csv", index=False)
    result["n"] = 1
    cols = ["n", "no_proposal", "correct", "top1", "top2", "with_adaptive", "grid"]
    summary = result.groupby(["source", "role", "mode"])[cols].sum()
    summary.to_csv(ROOT / "summary.csv")
    result.groupby(["source", "role", "mode", "direction"])[cols].sum().to_csv(
        ROOT / "by_direction.csv"
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
