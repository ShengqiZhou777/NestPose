"""Independent verification using the unmodified production evaluator."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from edge_data import EDGE, ROOT
from fields import TARGETS, truth
from geometry import CFG
from inputs import development, masks
from survey import OUT

from nestpose.data import read_mask, read_recipe, sha256, write_json
from nestpose.metrics import evaluate_field
from nestpose.phenotypes import Instances


def verify_case(args) -> list:
    row, source = args
    field = row["id"]
    gt = truth(row)
    cell, child = masks(row, source)
    folder = OUT / f"scores_val_{source}"
    inner = (
        pd.read_csv(folder / "scores.csv").query("field == @field").set_index("method")
    )
    edge = (
        pd.read_csv(ROOT / "scores.csv")
        .query("field == @field and source == @source")
        .set_index("method")
    )
    with np.load(ROOT / f"val_{source}" / f"{field}.npz") as cache:
        band, owner = cache["band"], cache["owner"]
    verified = []
    for method in ["base", "geometry_merge", *CFG["modes"], "average"]:
        pred = (
            child if method == "base" else read_mask(folder / f"{field}.{method}.png")
        )
        assert np.array_equal(pred > 0, child > 0)
        base = inner.loc[method]
        assert len(np.unique(pred)) == len(np.unique(child)) + base.splits - base.merges
        score = evaluate_field(gt, (cell, pred), TARGETS)
        assert np.isclose(
            score["chloroplast"]["pq"],
            2 * base.child_sum / base.child_n,
            rtol=0,
            atol=1e-12,
        )
        for key in (
            "strict_multi_tp",
            "pred_multi_parents",
            "gt_multi_parents",
            "gt_pairs",
            "pred_pairs",
            "pairing_tp",
            "leaked_pixels",
            "child_pixels",
        ):
            assert score["hierarchy"][key] == base[key]
        verified.append((source, field, "inner", method))
        if method == "geometry_merge":
            continue
        mask = (
            cell
            if method == "base"
            else read_mask(ROOT / "predictions" / source / f"{field}.{method}.png")
        )
        assert (mask[~band] == cell[~band]).all() and (
            mask[mask > 0] == owner[mask > 0]
        ).all()
        old, updated = map(Instances.from_mask, (cell, mask))
        assert np.array_equal(old.ids, updated.ids)
        assert (
            np.abs(updated.areas / old.areas - 1) <= EDGE["max_area_change"] + 1e-12
        ).all()
        score = evaluate_field(gt, (mask, child), TARGETS)
        current = edge.loc[method]
        for key in ("ap75", "ap90", "pq", "tp50"):
            assert np.isclose(score["cell"][key], current[key], rtol=0, atol=1e-12)
        for key in (
            "strict_multi_tp",
            "pred_multi_parents",
            "pairing_tp",
            "leaked_pixels",
            "child_pixels",
        ):
            assert score["hierarchy"][key] == current[key]
        verified.append((source, field, "outer", method))
    return verified


def check():
    train, val = development("train"), development("val")
    for key in ("id", "work_image_sha256", "orig_image_sha256"):
        assert not ({r[key] for r in train} & {r[key] for r in val})
    support = []
    for path in (OUT / "fit", ROOT / "fit"):
        meta = read_recipe(path / "run.json")
        assert all(
            sha256(p) == v for p, v in meta.get("hashes", meta.get("inputs")).items()
        )
        models = list(path.glob("*.pt"))
        expected = 60 if path == OUT / "fit" else 12
        assert len(models) == expected
        for p in models:
            rec = read_recipe(p.with_suffix(".json"))
            assert sha256(p) == rec["sha256"]
            expected = [r["id"] for r in train if r["fold"] != rec.get("excluded", 0)]
            if "excluded" in rec:
                assert rec["fields"] == expected
            else:
                assert meta["fields"] == expected
            logs = rec.get("log", rec.get("logs"))
            assert logs[-1]["step"] == meta["config"]["steps"]
            assert np.isfinite([v for a in logs for v in a.values()]).all()
            support.append(
                {
                    "task": path.parent.name,
                    "name": p.stem,
                    "seconds": rec["seconds"],
                    "parameters": rec["parameters"],
                    "start": logs[0]["loss"],
                    "end": logs[-1]["loss"],
                }
            )
    pd.DataFrame(support).to_csv(OUT / "fits.csv", index=False)
    with ProcessPoolExecutor(4) as pool:
        checks = list(
            pool.map(verify_case, [(r, s) for s in ("d4", "full119") for r in val])
        )
    checked = [x for group in checks for x in group]
    assert len(checked) == 208
    pd.DataFrame(checked, columns=["source", "field", "task", "method"]).to_csv(
        OUT / "recomputed.csv", index=False
    )
    result = {
        "manual_train": len(train),
        "manual_validation": len(val),
        "historical_excluded": 9,
        "checkpoint_roundtrips": len(support),
        "native_scores_recomputed": len(checked),
        "inner_masks_same_foreground": True,
        "outer_masks_preserve_ids_and_band": True,
        "inner_rows": sum(len(pd.read_csv(p)) for p in OUT.glob("scores_*/scores.csv")),
        "outer_rows": len(pd.read_csv(ROOT / "scores.csv")),
    }
    print(result)
    write_json(OUT / "verified.json", result)


if __name__ == "__main__":
    check()
