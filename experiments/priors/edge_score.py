"""Reconstruct conservative contour edits and compare unchanged identities."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np
import pandas as pd
from compare import sample_indices
from edge_data import EDGE, ROOT
from fields import truth
from geometry import GROUPS
from inputs import development, masks

from nestpose.cli import _save_mask
from nestpose.data import read_recipe, sha256, write_json
from nestpose.metrics import (
    _hierarchy,
    _links,
    _matching,
    holm,
    instance_overlap,
    instance_scores,
)
from nestpose.phenotypes import Instances, instance_regions


def boxes(instances: Instances) -> list:
    m = EDGE["radius"] + 1
    return [
        (k, tuple(slice(max(0, s.start - m), s.stop + m) for s in box))
        for k, box, _ in instance_regions(instances)
    ]


def reconstruct(
    original: np.ndarray,
    owner: np.ndarray,
    band: np.ndarray,
    new_fg: np.ndarray,
    regions: list,
) -> tuple:
    if (new_fg[~band] != (original[~band] > 0)).any():
        raise ValueError("Out-of-band edit")
    result = np.where(new_fg, owner, 0)
    reverted = []
    for mid, region in regions:
        old = original[region] == mid
        new = result[region] == mid
        if np.array_equal(old, new):
            continue
        if (
            abs(new.sum() / old.sum() - 1) > EDGE["max_area_change"]
            or cv2.connectedComponents(new.astype(np.uint8), connectivity=8)[0]
            > cv2.connectedComponents(old.astype(np.uint8), connectivity=8)[0]
        ):
            result[region][new] = 0
            result[region][old] = mid
            reverted.append(mid)
    if ((original != 0) & (result != 0) & (original != result)).any():
        raise ValueError("Existing ID transfer")
    return result, reverted


def field(task: tuple) -> tuple:
    cv2.setNumThreads(1)
    row, source, dest = task
    name = row["id"]
    orig, child = masks(row, source)
    a, b = map(Instances.from_mask, (orig, child))
    g, k = map(Instances.from_mask, truth(row))
    gl = _links(g.overlap(k))
    cm = _matching(instance_overlap(k, b), 0.5)
    regions = boxes(a)
    with np.load(ROOT / f"val_{source}" / (name + ".npz")) as f:
        owner, band, lookup = f["owner"], f["band"], f["group_lookup"]
    fp = ROOT / "fit" / source / (name + ".npz")
    assert sha256(fp) == read_recipe(fp.parent / "receipt.json")["files"][fp.name]
    with np.load(fp, allow_pickle=False) as f:
        known = {
            name: np.unpackbits(f[name], axis=-1, count=orig.shape[1]).astype(bool)
            for name in f.files
        }
    assert np.array_equal(owner[orig > 0], orig[orig > 0])

    def options():
        yield "base", orig, []
        for kind, parts in known.items():
            for i, mask in enumerate(parts):
                if kind == "average" and i > 0:
                    continue
                arm = kind if i == 0 else f"{kind}_{EDGE['seeds'][i - 1]}"
                yield arm, *reconstruct(orig, owner, band, mask, regions)

    scores, details = [], []
    records = {"source": source, "field": name, "reactor": row["reactor"]}
    for method, labels, reverted in options():
        pred = Instances.from_mask(labels)
        if not np.array_equal(a.ids, pred.ids):
            raise ValueError("ID roster changed")
        iou = instance_overlap(g, pred)
        metrics, pm = instance_scores(iou)
        interaction = pred.overlap(b)
        px = int(b.areas.sum())
        h = _hierarchy(
            gl, _links(interaction), [pm, cm], px - int(interaction.sum()), px
        )
        key = {**records, "method": method}
        scores.append(
            {
                **key,
                **metrics,
                **h,
                "sum_iou": float(iou[pm].sum()),
                "n": sum(iou.shape),
                "reverted": len(reverted),
                "added": int(((orig == 0) & (labels > 0)).sum()),
                "removed": int(((orig > 0) & (labels == 0)).sum()),
            }
        )
        if method == "base":
            pairs = pm
            start = iou[pm]
        if "_" not in method:
            if method != "base":
                _save_mask(dest / f"{name}.{method}.png", labels, "png")
            for j, (ref, current) in enumerate(zip(*pairs, strict=True)):
                mid = int(a.ids[current])
                details.append(
                    {
                        **key,
                        "parent": mid,
                        "gt": int(g.ids[ref]),
                        "group": GROUPS[lookup[mid] - 1],
                        "base_iou": float(start[j]),
                        "new_iou": float(iou[ref, current]),
                        "before_area": a.areas[current],
                        "after_area": pred.areas[current],
                        "gt_area": g.areas[ref],
                        "reverted": mid in reverted,
                    }
                )
    print(name, len(scores), flush=True)
    return scores, details


def ratios(counts: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f, g, h, i, j = np.moveaxis(counts, -1, 0)
    return 100 * np.stack([2 * a / b, 2 * c / (d + e), 2 * f / (g + h), i / j], axis=-1)


def summarize(scores: pd.DataFrame, details: pd.DataFrame) -> None:
    names = ["cell_pq", "pair_f1", "strict_f1", "leakage"]
    cols = [
        "sum_iou",
        "n",
        "pairing_tp",
        "pred_pairs",
        "gt_pairs",
        "strict_multi_tp",
        "pred_multi_parents",
        "gt_multi_parents",
        "leaked_pixels",
        "child_pixels",
    ]
    result, paired = [], []
    for source, frame in scores.groupby("source"):
        frames = {m: v.sort_values("field") for m, v in frame.groupby("method")}
        ref = frames["base"]
        idx = sample_indices(ref.reactor.to_numpy())
        swaps = np.asarray(list(product([False, True], repeat=len(ref))))[..., None]
        for m, group in frames.items():
            assert list(group.field) == list(ref.field)
            result.append(
                {
                    "source": source,
                    "method": m,
                    **dict(
                        zip(names, ratios(group[cols].sum().to_numpy()), strict=True)
                    ),
                    "ap75": group.ap75.mean() * 100,
                    "ap90": group.ap90.mean() * 100,
                    **{
                        key: int(group[key].sum())
                        for key in (
                            "added",
                            "removed",
                            "reverted",
                            "strict_multi_tp",
                            "pairing_tp",
                            "tp50",
                        )
                    },
                }
            )
        comparisons = []
        for other in ("base", "local", "average"):
            x, y = [frames[z][cols].to_numpy() for z in ("adaptive", other)]
            delta = ratios(x.sum(0)) - ratios(y.sum(0))
            boots = ratios(x[idx].sum(1)) - ratios(y[idx].sum(1))
            lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
            perm = ratios(np.where(swaps, x, y).sum(1)) - ratios(
                np.where(swaps, y, x).sum(1)
            )
            p = np.mean(np.abs(perm[:, 0]) >= abs(delta[0]) - 1e-12)
            for j, key in enumerate(names):
                comparisons.append(
                    {
                        "source": source,
                        "ref": other,
                        "metric": key,
                        "delta": delta[j],
                        "low": lo[j],
                        "high": hi[j],
                        "p": p if j == 0 else None,
                    }
                )
        adjusted = holm(
            {r["ref"]: r["p"] for r in comparisons if r["metric"] == "cell_pq"}
        )
        for rec in comparisons:
            if rec["metric"] == "cell_pq":
                rec["holm"] = adjusted[rec["ref"]]
        paired.extend(comparisons)
    summary = pd.DataFrame(result)
    summary.to_csv(ROOT / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(ROOT / "paired.csv", index=False)
    details["delta"] = 100 * (details.new_iou - details.base_iou)
    details["improved"] = details.delta > 1e-10
    details["worse"] = details.delta < -1e-10
    details.groupby(["source", "method", "group"]).agg(
        n=("parent", "size"),
        fields=("field", "nunique"),
        initial_iou=("base_iou", "mean"),
        new_iou=("new_iou", "mean"),
        delta_pp=("delta", "mean"),
        improved=("improved", "sum"),
        regressed=("worse", "sum"),
        reverted=("reverted", "sum"),
    ).to_csv(ROOT / "groups.csv")
    print(summary[~summary.method.str.contains("_")].round(4).to_string(index=False))


def main() -> None:
    dest = ROOT / "predictions"
    dest.mkdir(exist_ok=False)
    scores, details = [], []
    jobs = [(r, s, dest / s) for s in ("d4", "full119") for r in development("val")]
    for name in ("d4", "full119"):
        (dest / name).mkdir()
    with ProcessPoolExecutor(4) as pool:
        for report, rows in pool.map(field, jobs):
            scores.extend(report)
            details.extend(rows)
    scores = pd.DataFrame(scores)
    details = pd.DataFrame(details)
    scores.to_csv(ROOT / "scores.csv", index=False)
    details.to_csv(ROOT / "instances.csv", index=False)
    summarize(scores, details)
    write_json(
        ROOT / "checks.json",
        {
            "n_rows": len(scores),
            "fields": scores.field.nunique(),
            "files": {
                str(fp.relative_to(ROOT)): sha256(fp)
                for fp in sorted(dest.rglob("*.png"))
            },
        },
    )


if __name__ == "__main__":
    main()
