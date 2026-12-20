"""Score the frozen 43-field cell OOF table with the FlowRouter metric functions."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from benchmarks.cell_metrics import aggregate, cell_truth, crossing_ids, score_cell
from benchmarks.external_sota.protocol import (
    CLEAN,
    GRID,
    OUT,
    ROOT,
    dump,
    fold_path,
    frozen_protocol,
    read_mask,
    sha256,
)

METHODS = {
    "microsam_ais_tuned": "µSAM AIS (fine-tuned)",
    "convnext_unet": "ConvNeXt-Tiny U-Net",
    "cyto3_tuned": "Cellpose3 cyto3 (fine-tuned)",
    "omnipose": "Omnipose (fine-tuned)",
    "instanseg": "InstanSeg (fine-tuned)",
    "sam_half": "Cellpose-SAM v2 backbone (fine-tuned)",
    "cpdino_native": "Cellpose-DINO / CPDINO backbone (fine-tuned)",
    "flow_router_single": "NestPose + FlowRouter (historical Full, single-view)",
    "flow_router_d4": "NestPose + FlowRouter (historical Full) + D4",
}
EXTERNAL = ("omnipose", "instanseg")
ROUTER_VIEWS = {"flow_router_single": "single", "flow_router_d4": "d4"}
FULL_METRICS = ("pq", "rq50", "sq50", "ap50", "ap75", "ap90")
CROSSING_METRICS = ("r75", "r90", "mean_iou", "crossing_merged_with_neighbor")
FLOW_SUMMARY = ROOT / "outputs/flow_router/historical_full/oof43_summary.json"


def get_json(path):
    return json.loads(path.read_text())


def read_router_views(records):
    """Translate historical Full summary and field keys only at the archive boundary."""
    views = {}
    for method, view in ROUTER_VIEWS.items():
        key = method if method in records else f"acsr_{view}"
        views[method] = records[key]
    return views


def prediction_source(method, fold, splits):
    new = method in EXTERNAL
    directory = (OUT if new else CLEAN) / "predictions" / method / f"fold-{fold}"
    receipt_path = directory / "prediction.json"
    receipt = get_json(receipt_path)
    expected_ids = [row["id"] for row in splits["test"]]
    files = {f"{field_id}.cell.png" for field_id in expected_ids}
    if (
        receipt["method"] != method
        or receipt["fold"] != fold
        or receipt["test_ids"] != expected_ids
        or receipt["native_grid"] != list(GRID)
        or receipt["manifest_sha256"] != sha256(fold_path(fold))
        or {p.name for p in directory.glob("*.cell.png")} != files
        or not files.issubset(receipt["files_sha256"])
    ):
        raise ValueError(f"Invalid fold or native-grid roster in {receipt_path}")
    if new:
        run = OUT / "weights" / method / f"fold-{fold}"
        selection_path = run / "selection.json"
        selection = get_json(selection_path)
        if (
            selection["smoke"]
            or selection["fit_split"] != "train"
            or selection["selection_split"] != "val"
            or selection["method"] != method
            or selection["fold"] != fold
            or selection["manifest_sha256"] != receipt["manifest_sha256"]
            or selection["train_ids"] != [r["id"] for r in splits["train"]]
            or selection["val_ids"] != [r["id"] for r in splits["val"]]
            or receipt["selection_sha256"] != sha256(selection_path)
            or receipt["checkpoint_sha256"] != selection["checkpoint_sha256"]
            or receipt["checkpoint_sha256"] != sha256(run / "best.pt")
        ):
            raise ValueError(
                f"Prediction receipt lacks valid train/validation provenance: {receipt_path}"
            )
        archive = {}
    else:
        metrics = get_json(CLEAN / "scores" / method / f"fold-{fold}" / "metrics.json")
        if metrics["prediction_receipt_sha256"] != sha256(receipt_path):
            raise ValueError(f"Archived score receipt mismatch: {receipt_path}")
        archive = {r["field_id"]: r for r in metrics["fields"]}
        if set(archive) != set(expected_ids):
            raise ValueError(
                f"Archived scores have a different field roster: {receipt_path}"
            )
    return directory, receipt["files_sha256"], archive


def flow_router_fields(splits, published):
    by_method = {method: {} for method in ROUTER_VIEWS}
    for fold, split in splits.items():
        path = FLOW_SUMMARY.parent / f"fold-{fold}" / "results.json"
        by_field = read_router_views(get_json(path)["by_field"])
        receipt = get_json(path.parent / "prediction.json")
        ids = [r["id"] for r in split["test"]]
        expected = set(ids)
        if (
            receipt["test_ids"] != ids
            or receipt["fold"] != fold
            or receipt["gate_only"]
            or receipt["manifest_sha256"] != sha256(fold_path(fold))
            or receipt["nfr_mode"]
            != get_json(CLEAN / f"weights/fold-{fold}/nfr/cross_selection.json")[
                "choice"
            ]["nfr"]
        ):
            raise ValueError(f"Historical Full source mismatch in Fold {fold}")
        for view in ROUTER_VIEWS.values():
            for fid in ids:
                rel = f"pred_{view}/{fid}.cell.png"
                if sha256(path.parent / rel) != receipt["files_sha256"][rel]:
                    raise ValueError(f"Historical Full mask mismatch at {rel}")
        for method in ROUTER_VIEWS:
            if set(by_field[method]) != expected:
                raise ValueError(
                    f"FlowRouter field roster differs from fold {fold}: {method}"
                )
            by_method[method].update(by_field[method])
    for method, fields in by_method.items():
        # The source evaluates these exact field records with the same callable.
        recomputed = aggregate(dict(sorted(fields.items())))
        for section, metrics in recomputed.items():
            for key, value in metrics.items():
                if not np.isclose(
                    published[method][section][key], value, rtol=0, atol=1e-12
                ):
                    raise ValueError(
                        f"FlowRouter summary mismatch: {method}/{section}/{key}"
                    )
    return by_method


def render(summary, methods):
    colnames = (
        "Cell PQ",
        "RQ",
        "SQ",
        "AP50",
        "AP75",
        "AP90",
        "Crossing R75",
        "Crossing R90",
        "Crossing mean IoU",
        "Crossing merges",
    )
    lines = [
        "# Cell instance segmentation on the NestPose four-fold OOF benchmark",
        "",
        "43 unique held-out fields from the frozen clean benchmark, scored at 1824 × 2720.",
        "",
        "| Method | " + " | ".join(colnames) + " |",
        "|---|" + "---:|" * len(colnames),
    ]
    for method in methods:
        scores = summary[method]["full_field"]
        crossing = summary[method]["crossing_subset"]
        cells = [scores[k] for k in FULL_METRICS] + [
            crossing[k] for k in CROSSING_METRICS[:-1]
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    METHODS[method],
                    *(f"{v * 100:.2f}%" for v in cells),
                    str(crossing[CROSSING_METRICS[-1]]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "- Cell PQ, RQ and SQ pool instance counts and matched IoUs across fields. AP50/AP75/AP90 are the mean across fields of TP/(TP+FP+FN) at each IoU threshold.",
        "- Crossing GT comprises cell IDs with at least two 8-connected components. Crossing recall pools matched crossing GT, mean IoU averages best overlap per crossing GT, and merges count crossing GT sharing a topology-defined prediction with another GT instance.",
        "- The archived Cellpose-SAM v2 and CPDINO rows use the NestPose fold-tuned backbone arms `sam_half` (half-scale) and `cpdino_native` (native-scale). Both historical FlowRouter rows use gates and residuals with NFR Full in folds 1/4 and Safe in 2/3. See [the matched Gate-Only ablation](../flow_router/MECHANISM_ABLATION.md) for the all-Full coarse source.",
        "- The frozen folds sample two observed reactors. The original benchmark documents historical exposure of these fields in earlier project training manifests and synthetic-layout pools.",
        "",
    ]
    if all(method in methods for method in EXTERNAL):
        benchmark_pq = summary["cyto3_tuned"]["full_field"]["pq"]
        lines += [
            (
                f"The fine-tuned Cellpose3 reference scores {benchmark_pq * 100:.2f}% pooled cell PQ. "
                f"Omnipose reaches {summary['omnipose']['full_field']['pq'] * 100:.2f}% and "
                f"InstanSeg reaches {summary['instanseg']['full_field']['pq'] * 100:.2f}%."
            ),
            "",
            "Omnipose starts from the official `bact_phase_omni` checkpoint. InstanSeg adapts the official `brightfield_nuclei` single-target head to whole-cell masks. Both use fold-train cell labels for fine-tuning and fold-val scores for checkpoint and decoder selection. Both models use quarter-scale inputs. Both restore instance labels to the native pixel grid before scoring.",
            "",
        ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archived-only",
        action="store_true",
        help="Write a separately named archived-only comparison",
    )
    args = parser.parse_args()
    splits = frozen_protocol()
    flow = get_json(FLOW_SUMMARY)
    if flow["n_fields"] != 43:
        raise ValueError("Expected a 43-field archived FlowRouter summary")
    methods = [
        m
        for m in METHODS
        if m not in ROUTER_VIEWS and (not args.archived_only or m not in EXTERNAL)
    ]
    sources = {
        (m, f): prediction_source(m, f, s) for m in methods for f, s in splits.items()
    }
    records = {m: {} for m in methods}
    published = read_router_views(flow["summary_43oof"])
    records.update(flow_router_fields(splits, published))
    for fold, split in splits.items():
        for row in split["test"]:
            fid = row["id"]
            truth = cell_truth(row)
            crossing = np.isin(truth.ids, crossing_ids(truth, 1))
            for method, view in ROUTER_VIEWS.items():
                path = FLOW_SUMMARY.parent / f"fold-{fold}/pred_{view}/{fid}.cell.png"
                if score_cell(truth, read_mask(path), crossing) != records[method][fid]:
                    raise ValueError(f"Historical Full field score mismatch at {path}")
            for method in methods:
                directory, hashes, archive = sources[method, fold]
                path = directory / f"{fid}.cell.png"
                if sha256(path) != hashes[path.name]:
                    raise ValueError(f"Prediction SHA-256 differs from receipt: {path}")
                score = score_cell(truth, read_mask(path), crossing)
                if archive:
                    for key, value in score["full_field"].items():
                        original = archive[fid][f"cell_{key}"]
                        if value == original:
                            continue
                        if (
                            value is None
                            or original is None
                            or not np.isclose(value, original, rtol=0, atol=1e-12)
                        ):
                            raise ValueError(
                                f"Archived score mismatch: {method}, {fid}, {key}"
                            )
                records[method][fid] = score
            print(
                f"Scored Fold {fold} {fid} across {len(methods)} saved-mask arms",
                flush=True,
            )

    for method, fields in records.items():
        if len(fields) != 43:
            raise ValueError(f"Missing OOF results for {method}")
    summary = {
        m: aggregate(records[m]) if m not in ROUTER_VIEWS else published[m]
        for m in METHODS
        if m in records
    }
    payload = {
        "n_fields": 43,
        "native_grid": list(GRID),
        "folds": {
            str(f): {
                "manifest_sha256": sha256(fold_path(f)),
                "test_ids": [r["id"] for r in s["test"]],
            }
            for f, s in splits.items()
        },
        "flowrouter_summary_sha256": sha256(FLOW_SUMMARY),
        "metrics": "benchmarks.cell_metrics.score_cell and aggregate",
        "labels": {m: METHODS[m] for m in summary},
        "summary_43oof": summary,
        "by_field": records,
    }
    prefix = "_archived" if args.archived_only else ""
    dump(OUT / f"summary_43oof{prefix}.json", payload)
    report = render(summary, summary)
    (OUT / f"BENCHMARKS{prefix.upper()}.md").write_text(report)
    with (OUT / f"summary_43oof{prefix}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "n_fields", *FULL_METRICS, *CROSSING_METRICS])
        for m, data in summary.items():
            writer.writerow(
                [
                    METHODS[m],
                    43,
                    *(data["full_field"][k] for k in FULL_METRICS),
                    *(data["crossing_subset"][k] for k in CROSSING_METRICS),
                ]
            )
    print(report)


if __name__ == "__main__":
    main()
