"""Field-paired and matched-budget aggregation, always stratified by prediction source."""

from itertools import product

import numpy as np
import pandas as pd
from compare import COUNTS, NAMES, ratios, sample_indices
from labels import ROOT
from routing import ANGLES
from scipy.stats import rankdata
from score_modules import COHORTS, CORE, EXTRA

from nestpose.data import read_recipe, sha256
from nestpose.metrics import holm

KEYS = COUNTS[:10]


def ranks(y, values):
    n = y.sum()
    if not n or n == len(y):
        return np.nan, np.nan
    roc = (rankdata(values)[y].mean() - (n + 1) / 2) / (len(y) - n)
    ix = np.argsort(-values)
    ends = np.r_[np.nonzero(np.diff(values[ix]))[0], len(values) - 1]
    hits = y[ix].cumsum()[ends]
    ap = np.dot(np.diff(np.r_[0, hits]), hits / (ends + 1)) / n
    return roc, ap


def paired(df: pd.DataFrame) -> list:
    groups = {k: v.sort_values("field") for k, v in df.groupby("method")}
    ref = groups["ref"]
    sample = sample_indices(ref.reactor.to_numpy())
    flips = np.asarray(list(product([False, True], repeat=len(ref))))[..., None]
    out = []
    for a, b in [
        ("AB", "ref"),
        ("A", "ref"),
        ("B", "ref"),
        ("AB", "base"),
        ("AB", "A"),
        ("AB", "B"),
        ("linked", "AB"),
    ]:
        left, right = groups[a], groups[b]
        if list(left.field) != list(right.field):
            raise ValueError("Unpaired comparison")
        x = left[KEYS].to_numpy(float)
        y = right[KEYS].to_numpy(float)
        delta = ratios(x.sum(0)) - ratios(y.sum(0))
        diffs = ratios(x[sample].sum(1)) - ratios(y[sample].sum(1))
        lo, hi = np.nanquantile(diffs, [0.025, 0.975], axis=0)
        null = ratios(np.where(flips, x, y).sum(1)) - ratios(
            np.where(flips, y, x).sum(1)
        )
        test = np.mean(np.abs(null[:, 0]) >= abs(delta[0]) - 1e-12)
        for j, m in enumerate(NAMES):
            out.append(
                {
                    "a": a,
                    "b": b,
                    "metric": m,
                    "delta": delta[j],
                    "low": lo[j],
                    "high": hi[j],
                    "p": test if j == 0 else None,
                }
            )
    adj = holm(
        {r["a"]: r["p"] for r in out if r["b"] == "ref" and r["metric"] == "strict_f1"}
    )
    for r in out:
        if r["b"] == "ref" and r["metric"] == "strict_f1":
            r["holm"] = adj[r["a"]]
    return out


def summarize(df: pd.DataFrame) -> list:
    result = []
    for group, tab in [("all", df), *df.groupby("reactor")]:
        for m, z in tab.groupby("method"):
            c = z[KEYS].sum().to_numpy(dtype=float)
            result.append(
                {
                    "unit": group,
                    "method": m,
                    "n": len(z),
                    **dict(zip(KEYS, c, strict=True)),
                    **dict(zip(NAMES, ratios(c), strict=True)),
                    **{
                        k: int(z[k].sum())
                        for k in ("edits", "false_single", "gained", "lost")
                    },
                }
            )
    return result


def examine(cases: pd.DataFrame, unit: pd.DataFrame) -> tuple:
    rows = []
    for attr in ("all", "direction", "group", "field"):
        for (head, part), sub in cases.assign(all="all").groupby(["head", attr]):
            rows.append(
                {
                    "head": head,
                    "axis": attr,
                    "subset": part,
                    "n": len(sub),
                    "fields": sub.field.nunique(),
                    "applied": int(sub.applied.sum()),
                    "hits": int(sub.hit.sum()),
                    "rate": 100 * sub.hit.mean(),
                    "boundary_n": int(sub.boundary_f1.count()),
                    "boundary_f1": 100 * sub.boundary_f1.mean(),
                    "heat_n": int(sub.heat_hit.count()),
                    "heat_at_24": 100 * sub.heat_hit.mean(),
                    "control_at_24": 100 * sub.pooled_hit.mean(),
                }
            )
    pivot = cases.pivot(index=["field", "parent"], columns="head", values="hit")
    assert pivot.notna().all().all()
    pivot["top2"] = pivot[["routed", "second"]].max(axis=1)
    pivot["any"] = pivot[list(map(str, ANGLES))].max(axis=1)
    pivot["old_or_routed"] = pivot[["old", "routed"]].max(axis=1)
    ref = unit.sort_values("field")
    ix = sample_indices(ref.reactor.to_numpy())
    effects = []
    for a, b in [
        ("routed", "old"),
        ("routed", "0"),
        ("coupled", "routed"),
        ("old_or_routed", "old"),
        ("top2", "routed"),
        ("any", "routed"),
    ]:
        change = pivot[a] - pivot[b]
        values = (
            change.groupby("field")
            .agg(["sum", "size"])
            .reindex(ref.field, fill_value=0)
            .to_numpy()
        )
        draws = values[ix].sum(1)
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanquantile(100 * draws[:, 0] / draws[:, 1], [0.025, 0.975])
        effects.append(
            {
                "a": a,
                "b": b,
                "n": len(change),
                "a_hits": int(pivot[a].sum()),
                "b_hits": int(pivot[b].sum()),
                "delta": 100 * change.mean(),
                "low": lo,
                "high": hi,
                "gains": int((change > 0).sum()),
                "losses": int((change < 0).sum()),
            }
        )
    return rows, effects


def identify(candidates: pd.DataFrame, cases: pd.DataFrame) -> tuple:
    valid = candidates.gt_count >= 1
    y = (candidates.gt_count[valid] >= 2).to_numpy()
    metrics, budgets = [], []
    for k in ("prior", "fused", "evidence", "no_pixel_loss"):
        auroc, ap = ranks(y, candidates.loc[valid, k].to_numpy())
        metrics.append(
            {
                "gate": k,
                "n_evaluated": len(y),
                "positive": int(y.sum()),
                "auroc": auroc,
                "ap": ap,
            }
        )
    for method, (gate, head) in {**CORE, **EXTRA}.items():
        eligible = candidates.sort_values(
            [gate, "field", "parent"], ascending=[False, True, True]
        ).copy()
        hits = cases[cases["head"] == head][["field", "parent", "hit"]]
        scores = eligible.merge(
            hits, on=["field", "parent"], how="left", validate="one_to_one"
        )
        if scores.hit.notna().sum() != len(hits):
            raise ValueError("Missing conditional record")
        for k in (1, 3, 5, 10, 20, 40):
            sub = scores.iloc[:k]
            budgets.append(
                {
                    "method": method,
                    "k": k,
                    "available": len(scores),
                    "true_multi": int((sub.gt_count >= 2).sum()),
                    "strict_recovered": int(sub.hit.sum()),
                    "gt_one": int((sub.gt_count == 1).sum()),
                }
            )
    return metrics, budgets


def main():
    tables = {}
    for cohort in COHORTS:
        folder = ROOT / cohort
        if not (folder / "receipt.json").is_file():
            continue
        check = read_recipe(folder / "receipt.json")
        assert all(
            sha256(folder / name) == value for name, value in check["files"].items()
        )
        df = pd.read_csv(folder / "metrics.csv")
        cases = pd.read_csv(folder / "conditional.csv", dtype={"head": str})
        candidates = pd.read_csv(folder / "candidates.csv")
        assert (
            not df.duplicated(["field", "method"]).any()
            and len(df) == df.method.nunique() * check["fields"]
        )
        assert not cases.duplicated(["field", "parent", "head"]).any()
        assert not candidates.duplicated(["field", "parent"]).any()
        assert (
            df.groupby("field")[
                [
                    "gt_multi_parents",
                    "gt_pairs",
                    "cell_sum",
                    "cell_n",
                    "leaked_pixels",
                    "child_pixels",
                ]
            ]
            .nunique()
            .eq(1)
            .all()
            .all()
        )
        cond, effect = examine(cases, df[df.method == "base"])
        gate, budget = identify(candidates, cases)
        data = {
            "summary": summarize(df),
            "conditional": cond,
            "effects": effect,
            "ranking": gate,
            "budget": budget,
        }
        if cohort.startswith("val"):
            data["paired"] = paired(df)
        for name, rows in data.items():
            t = pd.DataFrame(rows)
            t.insert(0, "cohort", cohort)
            tables.setdefault(name, []).append(t)
    for key, parts in tables.items():
        out = pd.concat(parts, ignore_index=True)
        out.to_csv(ROOT / f"{key}.csv", index=False)
        if key == "summary":
            t = out[(out.unit == "all") & out.method.isin(["base", *CORE, *EXTRA])]
            print(
                t[
                    [
                        "cohort",
                        "method",
                        "edits",
                        "false_single",
                        "strict_multi_tp",
                        "pred_multi_parents",
                        "strict_f1",
                        "pair_f1",
                        "pq",
                    ]
                ]
                .round(3)
                .to_string(index=False)
            )
            seeds = out[(out.unit == "all") & out.method.str.contains(r"_\d+$")].copy()
            if len(seeds):
                seeds["name"] = seeds.method.str.split("_").str[0]
                seeds.groupby(["cohort", "name"])[NAMES].agg(["mean", "std"]).to_csv(
                    ROOT / "seeds.csv"
                )


if __name__ == "__main__":
    main()
