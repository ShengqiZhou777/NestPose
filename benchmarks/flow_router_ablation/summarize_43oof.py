"""Verify saved masks and summarize the matched four-arm FlowRouter benchmark."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from scipy.stats import wilcoxon

from benchmarks.flow_router_ablation.run_fold import (
    ARMS,
    NATIVE,
    OUT,
    dump,
    fold_path,
    metrics,
    read_mask,
    read_recipe,
    sha256,
)
from nestpose.flow_router import load_flow_router

LABELS = {
    "static": "Static",
    "gate_only": "Gate-Only",
    "residual_only": "Residual-Only",
    "full": "Full (gates + residuals)",
}
NAMES = (
    "PQ",
    "RQ",
    "SQ",
    "AP50",
    "AP75",
    "AP90",
    "Crossing R75",
    "Crossing merges",
    "Pairing F1",
    "Containment",
)
FIELD_KEYS = ("pq", "rq50", "sq50", "ap50", "ap75", "ap90")


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def hierarchy_scores(h):
    return {
        "pairing_f1": 2 * h["pairing_tp"] / (h["gt_pairs"] + h["pred_pairs"]),
        "containment": 1 - h["leaked_pixels"] / h["child_pixels"],
        **dict(h),
    }


def summarize(rows):
    totals = metrics.aggregate(rows)
    count = Counter()
    for r in rows.values():
        h = r["hierarchy"]
        count.update(
            {
                k: h[k]
                for k in (
                    "pairing_tp",
                    "gt_pairs",
                    "pred_pairs",
                    "leaked_pixels",
                    "child_pixels",
                )
            }
        )
    totals["hierarchy"] = hierarchy_scores(count)
    return totals


def gates(rows):
    output = {}
    for k in ("interior", "contact"):
        count = sum(r["gates"][k]["pixels"] for r in rows.values())
        total = sum(r["gates"][k]["sum"] for r in rows.values())
        output[k] = {"pixels": count, "alpha_flow_mean": total / count}
    output["contact_minus_interior"] = (
        output["contact"]["alpha_flow_mean"] - output["interior"]["alpha_flow_mean"]
    )
    return output


def vectors(rows, ids):
    val = []
    for identity in ids:
        r = rows[identity]
        f, c, h = (r[k] for k in ("full_field", "crossing_subset", "hierarchy"))
        val.append(
            [
                *(100 * f[k] for k in FIELD_KEYS),
                100 * c["tp75"] / c["n_gt"] if c["n_gt"] else np.nan,
                c["crossing_merged_with_neighbor"],
                100 * h["pairing_f1"],
                100 * (1 - h["leakage"]),
            ]
        )
    return np.asarray(val, dtype=np.float64)


def paired_effect(samples, groups):
    """Paired field bootstrap within fold × reactor and two-sided signed ranks."""
    output = {}
    rng = np.random.default_rng(20261214)
    for i, metric in enumerate(NAMES):
        values = samples[:, i]
        finite = np.isfinite(values)
        vectors_by_group = defaultdict(list)
        for value, group in zip(
            values[finite], np.asarray(groups, dtype=object)[finite], strict=True
        ):
            vectors_by_group[tuple(group)].append(value)
        x = np.round(values[finite], 12)
        replicates = np.zeros(10_000)
        for group in sorted(vectors_by_group):
            delta = vectors_by_group[group]
            replicates += rng.choice(
                delta, size=(len(replicates), len(delta)), replace=True
            ).sum(axis=1)
        nonzero = x[x != 0]
        output[metric] = {
            "unit": "instances per field"
            if metric == "Crossing merges"
            else "percentage points",
            "n_fields": len(x),
            "mean_field_delta": float(np.mean(values[finite])),
            "ci95": np.quantile(replicates / len(x), (0.025, 0.975)).tolist(),
            "wilcoxon_p": float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0,
            "positive": int((x > 0).sum()),
            "negative": int((x < 0).sum()),
            "ties": int((x == 0).sum()),
        }
    return output


def table_row(summary):
    f, c, h = (summary[k] for k in ("full_field", "crossing_subset", "hierarchy"))
    return [
        *(f"{100 * f[k]:.2f}%" for k in FIELD_KEYS),
        f"{100 * c['r75']:.2f}%",
        str(c["crossing_merged_with_neighbor"]),
        f"{100 * h['pairing_f1']:.2f}%",
        f"{100 * h['containment']:.2f}%",
    ]


def render(p):
    prefix = [
        "# Single-view FlowRouter mechanism ablation",
        "",
        "43 out-of-fold diatom fields across four frozen splits. Each fold uses the same native CPDINO and promoted **NFR Full** cell fields for all arms. The static blend and cutoff match the fold locks. The earlier cross-scale campaign used NFR Safe in folds 2 and 3, so its archived cell scores describe a different coarse source.",
        "",
        "| Arm | " + " | ".join(NAMES) + " |",
        "|---|" + "---:|" * len(NAMES),
    ]
    for method, labels in p["arm_labels"].items():
        prefix.append("| " + " | ".join([labels, *table_row(p["oof"][method])]) + " |")
    cell_pq = {arm: 100 * row["full_field"]["pq"] for arm, row in p["oof"].items()}
    ap90 = {arm: 100 * row["full_field"]["ap90"] for arm, row in p["oof"].items()}
    delta = p["paired"]["Full vs Gate-Only"]["PQ"]
    interaction = p["paired"]["Factorial interaction"]["PQ"]
    wins = p["paired"]["Gate-Only vs Static"]["PQ"]
    prefix += [
        "",
        f"Gate-Only improves cell PQ on {wins['positive']}/{wins['n_fields']} fields against Static.",
        "",
        (
            f"Against Static, Gate-Only changes pooled PQ by {cell_pq['gate_only'] - cell_pq['static']:+.2f} pp "
            f"and AP90 by {ap90['gate_only'] - ap90['static']:+.2f} pp. Residual-Only changes them by "
            f"{cell_pq['residual_only'] - cell_pq['static']:+.2f} and {ap90['residual_only'] - ap90['static']:+.2f} pp; "
            f"Full changes them by {cell_pq['full'] - cell_pq['static']:+.2f} and "
            f"{ap90['full'] - ap90['static']:+.2f} pp."
        ),
        (
            f"The mean paired PQ difference for Full versus Gate-Only is {delta['mean_field_delta']:+.3f} pp "
            f"(95% CI {delta['ci95'][0]:+.3f} to {delta['ci95'][1]:+.3f}). "
            f"The additive PQ interaction is {interaction['mean_field_delta']:+.3f} pp "
            f"(95% CI {interaction['ci95'][0]:+.3f} to {interaction['ci95'][1]:+.3f})."
        ),
        "",
        "Cell PQ/RQ/SQ and fixed-child metrics pool instances, links or pixels. AP50/AP75/AP90 are field means of TP/(TP+FP+FN) at the indicated matching IoU. Crossing recall pools eligible GT IDs. Crossing merges count crossing GT with topology-defined shared predictions.",
        "",
        "Trainable arms start from the same initialized trunk and zero head and use the same 2,400 crop draws per fold. Each runs 600 AdamW updates with peak LR 3e-4 and validates at steps 0, 200, 400 and 600. Static has no fitted parameters. The same archived single-view chloroplast mask is paired with every cell prediction for a given field. The blend uses FP32 gates and positive Hann weights normalized to unity. Each fold passed a zero-head decoded-mask identity check against the analytic static blend.",
        "",
        "## Fold results and checkpoint steps",
        "",
        "| Fold | Arm | Step | PQ | AP90 | Pairing F1 | Containment |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for fold, d in p["folds"].items():
        for arm in ARMS:
            values = table_row(d["scores"][arm])
            prefix.append(
                f"| {fold} | {LABELS[arm]} | {d['best_steps'][arm]} | "
                f"{values[0]} | {values[5]} | {values[-2]} | {values[-1]} |"
            )
    prefix += [
        "",
        "## Native flow gate by region",
        "",
        "| Arm | Interior α_flow | Contact α_flow | Contact − interior |",
        "|---|---:|---:|---:|",
    ]
    for arm, region in p["gates"].items():
        prefix.append(
            f"| {LABELS[arm]} | {region['interior']['alpha_flow_mean']:.4f} | "
            f"{region['contact']['alpha_flow_mean']:.4f} | {region['contact_minus_interior']:+.4f} |"
        )
    prefix += [
        "",
        "Contact uses foreground pixels with distinct labeled cell neighbors in a 3×3 window. Interior is other foreground excluding disconnected crossing-cell IDs. These are pixel-weighted summaries of the gate maps.",
        "",
        "## Paired field differences",
        "",
        "Intervals resample paired fields within fold × reactor (10,000 resamples). Wilcoxon p-values are two-sided and unadjusted. Deltas use percentage points except crossing merges, which use instances per field. These field means differ from pooled headline differences. The factorial interaction is Full − Gate-Only − Residual-Only + Static.",
        "",
        "| Comparison | Metric | n | Mean Δ | 95% CI | Wilcoxon p |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, data in p["paired"].items():
        for metric, x in data.items():
            lo, hi = x["ci95"]
            prefix.append(
                f"| {name} | {metric} | {x['n_fields']} | {x['mean_field_delta']:+.3f} | "
                f"[{lo:+.3f}, {hi:+.3f}] | {x['wilcoxon_p']:.4g} |"
            )
    return "\n".join(prefix) + "\n"


def main():
    out = {m: {} for m in ARMS}
    fold_meta = {}
    roster = {}
    for fold in (1, 2, 3, 4):
        directory = OUT / "folds" / f"fold-{fold}"
        result = read_recipe(directory / "results.json")
        selection_path = directory / "validation_selection.json"
        val = read_recipe(selection_path)
        manifest = fold_path(fold)
        rows = read_recipe(manifest)["fields"]
        samples = [r["id"] for r in rows if r["split"] == "test"]
        if (
            result["fold"] != fold
            or result["test_ids"] != samples
            or set(roster) & set(samples)
            or result["shared_fields_count"] != 43
            or sha256(selection_path) != result["selection_sha256"]
            or val["source"]["manifest_sha256"] != sha256(manifest)
            or result["gpu"]["free_bytes_at_start"] <= 14 * 2**30
            or len(val["val_ids"]) != 6
            or val["source"]["coarse_mode"] != "full"
            or val["train_ids"] != [r["id"] for r in rows if r["split"] == "train"]
            or val["val_ids"] != [r["id"] for r in rows if r["split"] == "val"]
            or val["shared_draw_count"] != 2400
        ):
            raise ValueError(f"Invalid Fold {fold} roster or provenance")
        roster.update(
            {r["id"]: (fold, r["reactor"]) for r in rows if r["split"] == "test"}
        )
        digests = val["checkpoint_sha256"]
        if set(digests) not in ({"gate_only"}, {"gate_only", "full", "residual_only"}):
            raise ValueError(f"Invalid retained arms for Fold {fold}")
        for arm, digest in digests.items():
            checkpoint = directory / f"{arm}_best.pt"
            if sha256(checkpoint) != digest:
                raise ValueError(f"Best checkpoint mismatch for Fold {fold}/{arm}")
            load_flow_router(
                checkpoint,
                sha256(manifest),
                static_weight=val["source"]["static_weight"],
                gate_only=arm == "gate_only",
            )
        for arm in ARMS:
            fields = result["fields"][arm]
            if set(fields) != set(samples) or set(
                result["prediction_sha256"][arm]
            ) != set(samples):
                raise ValueError(f"Missing predictions for Fold {fold}/{arm}")
            for fid, expected in result["prediction_sha256"][arm].items():
                png = directory / "predictions" / arm / f"{fid}.cell.png"
                if sha256(png) != expected or read_mask(png).shape != NATIVE:
                    raise ValueError(f"Prediction mismatch at {png}")
            out[arm].update(fields)
        fold_meta[str(fold)] = {
            "test_ids": samples,
            "source": val["source"],
            "best_steps": val["best_steps"],
            "static_equivalence": val["static_equivalence"],
            "shared_draw_count": val["shared_draw_count"],
            "shared_draws_sha256": val["shared_draws_sha256"],
            "scores": {m: summarize(result["fields"][m]) for m in ARMS},
            "gpu": result["gpu"],
        }
    if len(roster) != 43 or any(set(vals) != set(roster) for vals in out.values()):
        raise ValueError("Expected exactly 43 unique OOF fields for each arm")
    ids = sorted(roster)
    groups = [roster[k] for k in ids]
    v = {m: vectors(out[m], ids) for m in ARMS}
    pairs = (
        ("Gate-Only vs Static", v["gate_only"] - v["static"]),
        ("Residual-Only vs Static", v["residual_only"] - v["static"]),
        ("Full vs Static", v["full"] - v["static"]),
        ("Full vs Gate-Only", v["full"] - v["gate_only"]),
        ("Full vs Residual-Only", v["full"] - v["residual_only"]),
        (
            "Factorial interaction",
            v["full"] - v["gate_only"] - v["residual_only"] + v["static"],
        ),
    )
    payload = {
        "n_fields": len(ids),
        "native_grid": list(NATIVE),
        "arm_labels": LABELS,
        "folds": fold_meta,
        "by_field": out,
        "oof": {m: summarize(out[m]) for m in ARMS},
        "gates": {m: gates(out[m]) for m in ("gate_only", "full")},
        "paired": {k: paired_effect(vals, groups) for k, vals in pairs},
    }
    dump(OUT / "summary_43oof.json", payload)
    markdown = render(payload)
    (OUT / "MECHANISM_ABLATION.md").write_text(markdown)
    print("\n".join(markdown.splitlines()[:14]), flush=True)


if __name__ == "__main__":
    main()
