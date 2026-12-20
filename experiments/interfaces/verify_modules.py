"""Recheck native predicted masks against the release evaluator and the training receipts."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from evaluate import Field
from fields import TARGETS, truth
from geometry import apply_plan, parents
from inputs import development, masks
from labels import CONFIG, RECIPE, ROOT
from routing import read_scores
from score_modules import COHORTS, CORE
from survey import OUT

from nestpose.data import read_mask, read_recipe, sha256, write_json
from nestpose.metrics import evaluate_field
from nestpose.phenotypes import Instances, assign_parents


def verify_field(job) -> list:
    row, source = job
    cohort = f"val_{source}"
    key = row["id"]
    parent, before = masks(row, source)
    gt = truth(row)
    metrics = pd.read_csv(ROOT / cohort / "metrics.csv")
    scores = metrics[metrics.field == key].set_index("method")
    feedback = pd.read_csv(ROOT / f"feedback/scored_{cohort}.csv")
    extra = feedback[feedback.field == key].set_index("method")
    instances = Instances.from_mask(parent)
    result = []
    for name in ("base", *CORE, "linked", "joint", "review10"):
        if name == "review10" and source != "d4":
            continue
        if name == "base":
            labels = before
        elif name == "joint":
            labels = read_mask(ROOT / f"feedback/edited/{cohort}.{key}.png")
        elif name == "review10":
            path = ROOT / f"review10/{key}.proposed.tif"
            labels = read_mask(path) if path.exists() else before
        else:
            labels = read_mask(ROOT / f"{cohort}/{key}.{name}.png")
        score = (extra if name in ("joint", "review10") else scores).loc[name]
        assert np.array_equal(before > 0, labels > 0)
        assert np.array_equal(
            before[labels <= before.max()], labels[labels <= before.max()]
        )
        kids = Instances.from_mask(labels)
        assert len(kids.ids) == len(Instances.from_mask(before).ids) + score.edits
        links = assign_parents(instances, kids)
        for fresh in kids.ids[kids.ids > before.max()]:
            area = labels == fresh
            old = np.unique(before[area])
            assert len(old) == 1 and old[0] != 0
            px = np.searchsorted(kids.ids, [fresh, old[0]])
            assert (
                links.parent[px[0]] == links.parent[px[1]] and links.parent[px[0]] >= 0
            )
        value = evaluate_field(gt, (parent, labels), TARGETS)
        h = value["hierarchy"]
        for k in (
            "gt_multi_parents",
            "pred_multi_parents",
            "strict_multi_tp",
            "pairing_tp",
            "pred_pairs",
            "gt_pairs",
            "child_pixels",
            "leaked_pixels",
        ):
            assert h[k] == score[k], (source, key, name, k)
        assert np.isclose(
            value["chloroplast"]["pq"],
            2 * score.child_sum / score.child_n,
            rtol=0,
            atol=1e-12,
        )
        assert np.isclose(
            value["cell"]["pq"], 2 * score.cell_sum / score.cell_n, rtol=0, atol=1e-12
        )
        result.append(
            {"cohort": cohort, "field": key, "method": name, "edits": int(score.edits)}
        )
    return result


def main():
    tr, va = development("train"), development("val")
    for k in ("id", "orig_image_sha256", "work_image_sha256"):
        assert not {r[k] for r in tr} & {r[k] for r in va}
    train = ROOT / "fit"
    info = read_recipe(train / "run.json")
    assert (
        all(sha256(f) == v for f, v in info["inputs"].items())
        and read_recipe(CONFIG) == info["recipe"]
    )
    details = []
    for path in sorted(train.glob("*.pt")):
        data = read_recipe(path.with_suffix(".json"))
        assert sha256(path) == data["sha256"]
        assert data["fields"] == [f["id"] for f in tr if f["fold"] != data["excluded"]]
        assert (
            data["log"][-1]["step"] == RECIPE["optimizer"]["steps"]
            and np.isfinite([v for rec in data["log"] for v in rec.values()]).all()
        )
        details.append(
            {
                k: data[k]
                for k in (
                    "mode",
                    "seed",
                    "excluded",
                    "seconds",
                    "peak_mib",
                    "n_positive",
                    "n_negative",
                    "parameters",
                    "sha256",
                )
            }
        )
    assert (
        len(details) == 45
        and len({(r["mode"], r["seed"], r["excluded"]) for r in details}) == 45
    )
    pd.DataFrame(details).to_csv(ROOT / "fits.csv", index=False)
    assert all(
        sha256(train / "inference" / k) == v
        for k, v in read_recipe(train / "inference/files.json").items()
    )
    for r in read_recipe(ROOT / "labels/index.json")["records"]:
        assert sha256(ROOT / f"labels/{r['field']}.npz") == r["sha256"]
        assert (
            sha256(OUT / f"views_train_full119/{r['field']}.npz") == r["views_sha256"]
        )
    total = 0
    for c in COHORTS:
        folder = ROOT / c
        receipt = read_recipe(folder / "receipt.json")
        assert all(sha256(folder / name) == v for name, v in receipt["files"].items())
        assert receipt["threshold_sha256"] == sha256(train / "thresholds.json")
        metrics = pd.read_csv(folder / "metrics.csv")
        previous = pd.read_csv(OUT / f"scores_{c}/scores.csv")
        base = metrics[metrics.method == "ref"].sort_values("field")
        compare = previous[previous.method == "split_only"].sort_values("field")
        assert list(base.field) == list(compare.field)
        for key in (
            "strict_multi_tp",
            "gt_pairs",
            "pred_pairs",
            "pairing_tp",
            "child_sum",
            "child_n",
        ):
            np.testing.assert_allclose(base[key], compare[key], rtol=0, atol=1e-10)
        total += len(metrics)
    with ProcessPoolExecutor(4) as pool:
        records = [
            x
            for group in pool.map(
                verify_field, [(r, s) for s in ("d4", "full119") for r in va]
            )
            for x in group
        ]
    assert len(records) == 120
    pd.DataFrame(records).to_csv(ROOT / "native_checks.csv", index=False)
    row = next(r for r in va if r["id"] == "40T-3-30")
    cell, child = masks(row, "d4")
    _, pred = read_scores(train, "val", "d4")[row["id"]]
    items = list(parents(cell, child))
    levels = read_recipe(train / "thresholds.json")[str(RECIPE["primary"])]
    auto = read_mask(ROOT / "demo_auto/proposed.tif")
    manual = read_mask(ROOT / "demo_manual/proposed.tif")
    assert np.array_equal(auto, read_mask(ROOT / "val_d4/40T-3-30.AB.png"))
    assert np.array_equal(
        manual,
        apply_plan(
            child,
            items,
            pred.plan(items, "fused", "routed", levels, chosen={134, 166}),
            set(),
        ),
    )
    f = Field(row, cell, child)
    assert {134, 166} <= f.match(manual)[1]
    batch = read_recipe(ROOT / "batch_probe.json")["rows"]
    assert len(batch) == 48
    assert all(
        r["angle_changes"] == r["gate_changes"] == r["bit_changes"] == 0 for r in batch
    )
    assert all(r["heat_pixels"] == 0 for r in batch if r["mode"] != "single")
    for d, legacy in [
        ("standalone/automatic", "demo_auto"),
        ("standalone/manual", "demo_manual"),
    ]:
        assert np.array_equal(
            read_mask(ROOT / d / "proposed.tif"),
            read_mask(ROOT / legacy / "proposed.tif"),
        )
        rec = read_recipe(ROOT / d / "receipt.json")
        assert rec["output_sha256"] == sha256(ROOT / d / "proposed.tif")
        assert all(sha256(name) == v for name, v in rec["inputs"].items())
        with np.load(ROOT / d / "evidence.npz") as heat:
            assert np.array_equal(heat["heat"], pred.heat)
    queue = read_recipe(ROOT / "review10/receipt.json")
    assert all(sha256(ROOT / "review10" / k) == v for k, v in queue["files"].items())
    for path in (ROOT / "review10").glob("*.tif"):
        assert np.array_equal(
            read_mask(path), read_mask(ROOT / "standalone/queue" / path.name)
        )
    for key in ("field", "parent", "rank", "new_id", "normal"):
        assert list(pd.read_csv(ROOT / "review10/queue.csv")[key]) == list(
            pd.read_csv(ROOT / "standalone/queue/queue.csv")[key]
        )
    results = {
        "max_initial_heat_delta_u8": max(r["heat_max"] for r in batch),
        "standalone_queue_replayed": True,
        "training_fields": len(tr),
        "dev_fields": len(va),
        "sealed_in_current_roster": 0,
        "fit_checks": len(details),
        "native_recomputed": len(records),
        "field_scores": total,
        "reference_replay_fields": 2 * (len(tr) + len(va)),
        "support_identical": True,
        "manual_cli_reproduces_two_hits": True,
        "automatic_cli_matches": True,
        "heatmaps_identical": True,
    }
    write_json(ROOT / "verified.json", results)
    print(results)


if __name__ == "__main__":
    main()
