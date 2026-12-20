"""Pooled segmentation metrics and paired, reactor-stratified field uncertainty."""

from itertools import product

import numpy as np
import pandas as pd
from geometry import CFG
from survey import OUT

from nestpose.data import read_recipe, sha256
from nestpose.metrics import holm

CORE = [
    "base",
    "geometry_merge",
    "image",
    "nested",
    "local",
    "adaptive",
    "average",
    "split_only",
    "merge_only",
    "adaptive_axis",
    "adaptive_neck",
]
COHORTS = ["train_full119", "train_d4", "val_full119", "val_d4"]
COUNTS = [
    "strict_multi_tp",
    "gt_multi_parents",
    "pred_multi_parents",
    "pairing_tp",
    "gt_pairs",
    "pred_pairs",
    "child_sum",
    "child_n",
    "cell_sum",
    "cell_n",
    "splits",
    "merges",
    "split_gt_one",
    "merged_gt_one",
    "merged_gt_multi",
    "gained",
    "lost",
]
NAMES = ["strict_f1", "recall", "precision", "pair_f1", "pq", "cell_pq"]


def ratios(counts: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f, g, h, i, j, *_ = np.moveaxis(counts, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * np.stack(
            [2 * a / (b + c), a / b, a / c, 2 * d / (e + f), 2 * g / h, 2 * i / j],
            axis=-1,
        )


def sample_indices(groups: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(20261212)
    strata = [np.flatnonzero(groups == x) for x in sorted(set(groups))]
    return np.concatenate(
        [rng.choice(idx, (10000, len(idx))) for idx in strata], axis=1
    )


def units(data: pd.DataFrame, name: str) -> tuple:
    block = data[data.method == name].sort_values("field")
    return block[COUNTS].to_numpy(dtype=float), block.reactor.to_numpy()


def compare(data: pd.DataFrame) -> list:
    results = []
    x, groups = units(data, "adaptive")
    sample = sample_indices(groups)
    swaps = np.array(list(product([False, True], repeat=len(x))))[..., None]
    for ref in ["base", "local", "average"]:
        y, other = units(data, ref)
        assert (groups == other).all()
        effect = ratios(x.sum(0)) - ratios(y.sum(0))
        boots = ratios(x[sample].sum(1)) - ratios(y[sample].sum(1))
        lo, hi = np.nanquantile(boots, [0.025, 0.975], axis=0)
        exact = ratios(np.where(swaps, x, y).sum(1)) - ratios(
            np.where(swaps, y, x).sum(1)
        )
        p = np.mean(np.abs(exact[:, 0]) >= abs(effect[0]) - 1e-12)
        for i, key in enumerate(NAMES):
            results.append(
                {
                    "ref": ref,
                    "metric": key,
                    "delta": effect[i],
                    "low": lo[i],
                    "high": hi[i],
                    "p": p if i == 0 else None,
                }
            )
    adj = holm({r["ref"]: r["p"] for r in results if r["metric"] == "strict_f1"})
    for r in results:
        if r["metric"] == "strict_f1":
            r["holm"] = adj[r["ref"]]
    return results


def conditional(data: pd.DataFrame, all_fields: pd.DataFrame) -> tuple:
    summary = []
    for attr in ["all", "group", "direction", "reactor", "field"]:
        for (m, group), v in data.assign(all="all").groupby(["method", attr]):
            summary.append(
                {
                    "method": m,
                    "stratum": attr,
                    "name": group,
                    "n": len(v),
                    "n_fields": v.field.nunique(),
                    "edits": int(v.edited.sum()),
                    "recovered": int(v.correct.sum()),
                    "percent": 100 * v.correct.mean(),
                    "n_boundary": int(v.boundary_f1.count()),
                    "boundary_f1": 100 * v.boundary_f1.mean(),
                }
            )
    pivot = data.pivot(index=["field", "parent"], columns="method", values="correct")
    assert pivot.notna().all().all()
    fields = all_fields.sort_values("field")
    sample = sample_indices(fields.reactor.to_numpy())
    tests = []
    for ref in ["axis", "neck", "image", "nested", "local", "average"]:
        delta = pivot.adaptive - pivot[ref]
        units = (
            delta.groupby("field")
            .agg(["sum", "size"])
            .reindex(fields.field, fill_value=0)
        )
        z = units.to_numpy()[sample].sum(1)
        with np.errstate(invalid="ignore"):
            dist = 100 * z[:, 0] / z[:, 1]
        low, high = np.nanquantile(dist, [0.025, 0.975])
        tests.append(
            {
                "ref": ref,
                "n": len(delta),
                "gains": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "n_changed_fields": delta[delta != 0]
                .index.get_level_values("field")
                .nunique(),
                "delta": delta.mean() * 100,
                "low": low,
                "high": high,
            }
        )
    return summary, tests


def analysis(cohort: str) -> dict:
    root = OUT / f"scores_{cohort}"
    receipt = read_recipe(root / "receipt.json")
    assert all(sha256(root / k) == v for k, v in receipt["files"].items())
    scores = pd.read_csv(root / "scores.csv")
    cases = pd.read_csv(root / "conditional.csv")
    assert len(scores) == receipt["n"] * scores.method.nunique()
    assert not scores.duplicated(["method", "field"]).any()
    for key in [
        "cell_sum",
        "cell_n",
        "gt_multi_parents",
        "gt_pairs",
        "child_pixels",
        "leaked_pixels",
    ]:
        assert scores.groupby("field")[key].nunique().eq(1).all()
    summary = []
    for name, g in [("all", scores), *scores.groupby("reactor")]:
        for method, rows in g.groupby("method"):
            c = rows[COUNTS].sum().to_numpy()
            summary.append(
                {
                    "reactor": name,
                    "method": method,
                    "n_fields": len(rows),
                    **dict(zip(COUNTS, c, strict=True)),
                    **dict(zip(NAMES, ratios(c), strict=True)),
                }
            )
    cond, changes = conditional(
        cases, scores.loc[scores.method == "base", ["field", "reactor"]]
    )
    out = {
        "summary": summary,
        "conditional_summary": cond,
        "conditional_delta": changes,
    }
    if cohort.startswith("val"):
        out["paired"] = compare(scores)
    return out


def main():
    tables = {}
    for cohort in COHORTS:
        if not (OUT / f"scores_{cohort}/receipt.json").exists():
            continue
        for key, rows in analysis(cohort).items():
            t = pd.DataFrame(rows)
            t.insert(0, "cohort", cohort)
            tables.setdefault(key, []).append(t)
    for k, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(OUT / f"{k}.csv", index=False)
    summary = pd.concat(tables["summary"], ignore_index=True)
    seeds = []
    for mode in CFG["modes"]:
        part = summary[
            (summary.reactor == "all")
            & summary.method.isin([f"{mode}_{seed}" for seed in CFG["seeds"]])
        ]
        for cohort, view in part.groupby("cohort"):
            assert len(view) == len(CFG["seeds"])
            for key in NAMES:
                seeds.append(
                    {
                        "cohort": cohort,
                        "method": mode,
                        "metric": key,
                        "mean": view[key].mean(),
                        "sd": view[key].std(),
                    }
                )
    if seeds:
        pd.DataFrame(seeds).to_csv(OUT / "seeds.csv", index=False)
    print(
        summary[(summary.reactor == "all") & summary.method.isin(CORE)][
            [
                "cohort",
                "method",
                "strict_multi_tp",
                "pred_multi_parents",
                "splits",
                "merges",
                "gained",
                "lost",
                "strict_f1",
                "pair_f1",
                "pq",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
