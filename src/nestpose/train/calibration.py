"""Select thresholds, fusion weights and containment strength on validation data."""

from itertools import product

import numpy as np

from ..data import restore_grid
from ..infer import STATIC_FUSIONS, decode, fuse_fields, gate_fields
from ..metrics import (
    _rle_overlap,
    aggregate,
    eligible_coco_predictions,
    evaluate_coco_field,
    evaluate_field,
    instance_overlap,
    instance_scores,
    prediction_rles,
)
from ..phenotypes import Instances


def _field_score(truth, prediction):
    overlap = instance_overlap(
        Instances.from_mask(truth), Instances.from_mask(prediction)
    )
    return instance_scores(overlap)[0]


def _selection_value(entries, profile):
    def summarize(rows):
        ap = [item["ap75"] for item in rows if item["ap75"] is not None]
        if profile == "sparse":
            return float(
                np.mean(
                    [1.0 if item["ap75"] is None else item["ap75"] for item in rows]
                )
            )
        if not ap:
            return 0.0
        if profile == "complete":
            pq = [item["pq"] for item in rows if item["pq"] is not None]
            n_gt = sum(item["n_gt"] for item in rows)
            pooled = sum(item["tp50"] for item in rows) / n_gt if n_gt else 0.0
            return (float(np.mean(ap)) + float(np.mean(pq)) + pooled) / 3
        return float(np.mean(ap))

    rows = [score for _, score in entries]
    if not rows:
        raise ValueError("No annotated validation rows for calibration")
    manual = [score for row, score in entries if row.get("pure_manual", False)]
    mean = summarize(rows)
    return (
        (mean + 2 * summarize(manual)) / 3 if profile == "complete" and manual else mean
    )


def _validation(data, cache):
    for row in data.split("val"):
        fields, gray = cache.read(row)
        native, _ = data.masks(row)
        truth = (
            {
                target: [
                    item for item in data.coco_instances(row, target) if not item[2]
                ]
                for target in data.targets
            }
            if data.partial
            else None
        )
        yield row, fields, gray, native, truth


def calibrate(data, config, cache, fusion, device, refiner):
    options = config.get("calibration", {})
    cutoffs = tuple(options.get("threshold_grid", (-0.5, 0.0, 0.5)))
    default_weights = config["inference"]["weights"]
    profile = (
        "sparse"
        if data.partial
        else ("complete" if len(data.targets) == 2 else "single")
    )
    weight_grid = options.get("weight_grid", ())
    grid = [
        list(product(weight_grid or (weight,), cutoffs))
        if fusion in STATIC_FUSIONS
        else [(weight, cutoff) for cutoff in cutoffs]
        for weight in default_weights
    ]
    scores = [{} for _ in data.targets]
    for row, flows, gray, native, truth in _validation(data, cache):
        if fusion not in STATIC_FUSIONS:
            dense = fuse_fields(
                flows,
                fusion,
                default_weights,
                refiner=refiner,
                gray=gray,
                config=config,
                device=device,
            )
        sparse = data.partial and not row.get("background", False)
        for index, (target, candidates) in enumerate(
            zip(data.targets, grid, strict=True)
        ):
            if sparse and not truth[target]:
                continue
            # Reuse the fused field while sweeping thresholds for each prior.
            previous_weight, field = None, None
            for weight, cutoff in candidates:
                if fusion in STATIC_FUSIONS:
                    if weight != previous_weight:
                        field = fuse_fields(
                            flows[index : index + 1], fusion, [weight], device=device
                        )[0]
                        previous_weight = weight
                else:
                    field = dense[index]
                mask = restore_grid(
                    decode(field, cutoff, device, config.get("decoder", {})),
                    native.shape[-2:],
                )
                if truth is None:
                    score = _field_score(native[index], mask)
                else:
                    predictions = prediction_rles(mask)
                    if sparse:
                        predictions = eligible_coco_predictions(
                            truth[target], predictions, truth[data.targets[0]]
                        )
                    score = instance_scores(_rle_overlap(truth[target], predictions))[0]
                scores[index].setdefault((weight, cutoff), []).append((row, score))
    selections, receipt = [], {}
    for target, rows in zip(data.targets, scores, strict=True):
        entries = [
            {
                "weight": w,
                "threshold": c,
                "objective": _selection_value(values, profile),
            }
            for (w, c), values in rows.items()
        ]
        if not entries:
            raise ValueError(f"No eligible validation labels for {target}")
        best = min(
            entries,
            key=lambda item: (
                -item["objective"],
                abs(item["threshold"]),
                item["weight"],
                item["threshold"],
            ),
        )
        selections.append(best)
        receipt[target] = {"selected": best, "grid": entries}
    weights = [entry["weight"] for entry in selections]
    thresholds = [entry["threshold"] for entry in selections]
    gamma_grid = sorted(set(options.get("gamma_grid", (0.0, 0.5, 1.0, 2.0))) | {0.0})
    if not all(np.isfinite(gamma) and gamma >= 0 for gamma in gamma_grid):
        raise ValueError("Calibration gamma values must be nonnegative and finite")
    if len(data.targets) == 1 or fusion not in {"nfr", "weighted_fusion"}:
        gamma_grid = [0.0]
    gamma_records = {gamma: [] for gamma in gamma_grid}
    if len(gamma_grid) > 1:
        for row, flows, gray, native, truth in _validation(data, cache):
            dense = fuse_fields(
                flows,
                fusion,
                weights,
                refiner=refiner,
                gray=gray,
                config=config,
                device=device,
            )
            parent = restore_grid(
                decode(dense[0], thresholds[0], device, config.get("decoder", {})),
                native.shape[-2:],
            )
            for gamma in gamma_grid:
                gated = gate_fields(dense, thresholds[0], gamma)
                child = restore_grid(
                    decode(gated[1], thresholds[1], device, config.get("decoder", {})),
                    native.shape[-2:],
                )
                result = evaluate_field(native, (parent, child), data.targets)
                child_scored = True
                if truth is not None:
                    parent_name, child_name = data.targets
                    predicted = {
                        parent_name: prediction_rles(parent),
                        child_name: prediction_rles(child),
                    }
                    if not row.get("background", False):
                        predicted = {
                            target: eligible_coco_predictions(
                                truth[target], instances, truth[parent_name]
                            )
                            for target, instances in predicted.items()
                        }
                        child_scored = bool(truth[child_name])
                    result = evaluate_coco_field(result, truth, predicted, data.targets)
                gamma_records[gamma].append((row, result, child_scored))
        child_name = data.targets[1]

        def gamma_scope(entries):
            fields = [value for _, value, _ in entries]
            score_rows = [value[child_name] for _, value, scored in entries if scored]
            ap_values = [
                row["ap75"] if row["ap75"] is not None else 1.0
                for row in score_rows
                if profile == "sparse" or row["ap75"] is not None
            ]
            child_ap75 = float(np.mean(ap_values)) if ap_values else 0.0
            summary = aggregate(fields, data.targets)
            return {
                "objective": (child_ap75 + (summary["hierarchy"]["pairing_f1"] or 0.0))
                / 2,
                "tp50": sum(row["tp50"] for row in score_rows),
            }

        gamma_rows = []
        for gamma, records in gamma_records.items():
            scopes = {"all": gamma_scope(records)}
            manual = [item for item in records if item[0].get("pure_manual", False)]
            if manual and profile == "complete":
                scopes["pure_manual"] = gamma_scope(manual)
            overall = scopes["all"]["objective"]
            if "pure_manual" in scopes:
                overall = (overall + 2 * scopes["pure_manual"]["objective"]) / 3
            gamma_rows.append({"gamma": gamma, "scopes": scopes, "objective": overall})
        baseline = gamma_rows[0]["scopes"]
        eligible = [
            item
            for item in gamma_rows
            if all(
                item["scopes"][name]["tp50"] >= value["tp50"]
                for name, value in baseline.items()
            )
        ]
        gamma = min(eligible, key=lambda item: (-item["objective"], item["gamma"]))[
            "gamma"
        ]
    else:
        gamma_rows, gamma = [], 0.0
    return (
        weights,
        thresholds,
        gamma,
        {"target_grids": receipt, "gamma_grid": gamma_rows},
    )
