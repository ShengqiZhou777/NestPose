"""Score cut feedback, equal review budgets and the unlabelled command export."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from aggregate import summarize
from evaluate import Field
from geometry import apply_plan, parents
from inputs import development, masks
from labels import ROOT
from routing import read_scores
from score_modules import COHORTS

from nestpose.cli import _save_mask
from nestpose.data import read_mask, read_recipe, sha256, write_json

DIR = ROOT / "feedback"


def native(job) -> tuple:
    cohort, row, estimates, plans = job
    key = row["id"]
    cell, child = masks(row, cohort.split("_", 1)[1])
    items = list(parents(cell, child))
    ids, pred = estimates
    assert np.array_equal(ids, [i.candidate.parent_id for i in items])
    field = Field(row, cell, child)
    _, original = field.match(child)
    stats, review = [], []
    for name, selected in plans.items():
        cuts = pred.plan(items, "evidence", "routed", {}, chosen=selected)
        if name == "review10":
            fp = ROOT / "review10" / f"{key}.proposed.tif"
            changed = read_mask(fp) if selected else child
            if selected:
                for mid in selected:
                    c = next(x.candidate for x in items if x.candidate.parent_id == mid)
                    view = changed[c.frame.region]
                    assert np.array_equal(
                        (view > child.max()) & c.support,
                        cuts.get(mid, np.zeros_like(c.support)),
                    )
        else:
            changed = apply_plan(child, items, cuts, set())
            if name == "joint":
                _save_mask(DIR / "edited" / f"{cohort}.{key}.png", changed, "png")
        assert np.array_equal(changed > 0, child > 0)
        scores, hits = field.match(changed)
        stats.append(
            {
                **scores,
                "method": name,
                "edits": len(cuts),
                "false_single": sum(field.count(i) == 1 for i in cuts),
                "gained": len(hits - original),
                "lost": len(original - hits),
            }
        )
        if name in ("review10", "joint"):
            for mid in selected:
                gt = (
                    int(field.gt.ids[field.mapping[mid]])
                    if mid in field.mapping
                    else -1
                )
                review.append(
                    {
                        "field": key,
                        "parent": mid,
                        "method": name,
                        "gt_id": gt,
                        "gt_count": field.count(mid),
                        "success": mid in hits,
                        "applied": mid in cuts,
                    }
                )
    return stats, review


def one_cohort(cohort: str, pool) -> tuple:
    thresholds = read_recipe(DIR / "thresholds.json")
    score = pd.read_csv(DIR / f"{cohort}.csv")
    targets = pd.read_csv(ROOT / cohort / "conditional.csv")
    ranked = score.merge(
        targets[targets["head"] == "routed"][["field", "parent", "hit"]],
        how="left",
        validate="one_to_one",
    )
    base = pd.read_csv(ROOT / cohort / "candidates.csv")
    ranked = ranked.merge(
        base[["field", "parent", "fold", "reactor", "gt_count"]], validate="one_to_one"
    )
    if len(ranked) != len(score):
        raise ValueError("Roster changed")
    budgets = []
    for gate in thresholds:
        for key in ("all", "reactor", "fold", "field"):
            if key == "fold" and cohort.startswith("val"):
                continue
            subsets = [("all", ranked)] if key == "all" else ranked.groupby(key)
            for label, part in subsets:
                order = part.sort_values(
                    [gate, "field", "parent"], ascending=[False, True, True]
                )
                for n in [1, 3, 5, 10, 20, 40]:
                    table = order.iloc[:n]
                    budgets.append(
                        {
                            "cohort": cohort,
                            "gate": gate,
                            "unit": key,
                            "group": label,
                            "fields": part.field.nunique(),
                            "k": n,
                            "positives": int((table.gt_count >= 2).sum()),
                            "hits": int(table.hit.sum()),
                            "gt_one": int((table.gt_count == 1).sum()),
                        }
                    )
    role, source = cohort.split("_")
    estimates = read_scores(ROOT / "fit", role, source)
    planned = {}
    if cohort == "val_d4":
        queue = pd.read_csv(ROOT / "review10/queue.csv")
        expected = score.sort_values(
            ["evidence", "field", "parent"], ascending=[False, True, True]
        ).iloc[:10]
        assert np.array_equal(
            queue[["field", "parent"]].values, expected[["field", "parent"]].values
        )
        assert np.allclose(queue.evidence, expected.evidence, atol=1e-6, rtol=0)
    for row in development(role):
        key = row["id"]
        sub = score[score.field == key]
        planned[key] = {
            name: set(sub[sub[name] >= t].parent) for name, t in thresholds.items()
        }
        if cohort == "val_d4":
            planned[key]["review10"] = set(queue[queue.field == key].parent)
    stats, events = [], []
    jobs = [
        (cohort, row, estimates[row["id"]], planned[row["id"]])
        for row in development(role)
    ]
    for scores, changes in pool.map(native, jobs):
        stats.extend(scores)
        events.extend(changes)
    df = pd.DataFrame(stats)
    df.to_csv(DIR / f"scored_{cohort}.csv", index=False)
    totals = pd.DataFrame(summarize(df))
    totals.insert(0, "cohort", cohort)
    for e in events:
        e["cohort"] = cohort
    return totals, events, budgets


def main() -> None:
    (DIR / "edited").mkdir(exist_ok=False)
    checked = read_recipe(DIR / "receipt.json")
    for f, v in checked["files"].items():
        assert sha256(DIR / f) == v
    totals, events, budgets = [], [], []
    with ProcessPoolExecutor(4) as pool:
        for cohort in COHORTS:
            results, rows, costs = one_cohort(cohort, pool)
            totals.append(results)
            events.extend(rows)
            budgets.extend(costs)
            print(cohort, flush=True)
    pd.DataFrame(budgets).to_csv(DIR / "review_budgets.csv", index=False)
    edits = pd.DataFrame(events)
    edits.to_csv(DIR / "events.csv", index=False)
    queue = pd.read_csv(ROOT / "review10/queue.csv")
    queue = queue.merge(
        edits[edits.method == "review10"], validate="one_to_one", on=["field", "parent"]
    )
    assert len(queue) == 10
    queue.to_csv(DIR / "review10_scored.csv", index=False)
    tables = pd.concat(totals, ignore_index=True)
    tables.to_csv(DIR / "summary.csv", index=False)
    print(
        tables[(tables.unit == "all") & (tables.cohort.str.startswith("val"))][
            [
                "cohort",
                "method",
                "edits",
                "false_single",
                "strict_multi_tp",
                "strict_f1",
                "pair_f1",
                "pq",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    write_json(
        DIR / "postcheck.json",
        {
            "review_matching": True,
            "review_hits": int(queue.success.sum()),
            "joint_masks": len(list((DIR / "edited").glob("*.png"))),
        },
    )


if __name__ == "__main__":
    main()
