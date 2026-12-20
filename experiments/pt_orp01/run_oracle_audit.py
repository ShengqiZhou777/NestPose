"""Run the CPU-only Phase 1 audit with python -m experiments.pt_orp01.run_oracle_audit."""

import base64
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage

from .amodal_complete import (
    AXIAL_SEAM_PX,
    DRAFT_ROUND,
    DRAFT_STATUS,
    MANIFEST,
    MIN_COMPONENT_AREA,
    UNCOMPLETED_STATUS,
    exclusive_instances,
    generate_drafts,
    load_drafts,
    read_exclusive_labels,
    validation_fields,
    write_csv,
)
from .amodal_metrics import (
    metrics_from_statistics,
    pool_statistics,
    sufficient_statistics,
)

OUTPUT = Path(__file__).resolve().parents[2] / "outputs/archive/pt_orp01"
TASK = "PT-20261214-ORP01"


def embedded_png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def review_card(case_id, record, raw, masks, visible, label_roi):
    focal_id = record["cell_id"]
    draft = masks[focal_id]
    positive = label_roi > 0
    exclusive = np.full((*visible.shape, 3), (18, 23, 33), dtype=np.uint8)
    exclusive[positive] = (55, 64, 78)
    palette = [(175, 149, 221), (123, 176, 225), (216, 146, 176), (137, 194, 177)]
    for i, neighbor in enumerate(record["occluding_neighbor_ids"]):
        exclusive[masks[neighbor]] = palette[i % len(palette)]
    exclusive[visible] = (46, 207, 190)
    completed = exclusive.copy()
    completed[draft & ~ndimage.binary_erosion(draft)] = (225, 249, 247)
    completed[draft & ~visible] = (255, 189, 46)
    completed[draft & ~visible & ~ndimage.binary_erosion(draft)] = (255, 237, 160)

    panels = []
    for caption, image in (
        ("Raw brightfield ROI", raw),
        ("Original exclusive mask", Image.fromarray(exclusive)),
        ("PCHIP amodal draft", Image.fromarray(completed)),
    ):
        panels.append(
            f'<figure><img src="{embedded_png(image)}" alt="{caption}" loading="lazy" '
            f'width="{raw.width}" height="{raw.height}"><figcaption>{caption}</figcaption></figure>'
        )
    field_id = record["field_id"]
    neighbors = ", ".join(str(value) for value in record["occluding_neighbor_ids"])
    added = record["added_overlap_area"]
    unbridged = record["eligible_components"] - 1 - record["bridged_gaps"]
    gaps = f" · {unbridged} eligible gap(s) still unbridged" if unbridged else ""
    controls = "".join(
        f'<button type="button" data-choice="{choice}" aria-pressed="false">{choice}</button>'
        for choice in ("Accept", "Needs Edit", "Uncertain")
    )
    return (
        f'<article data-case="{case_id}" data-field="{field_id}" data-cell="{focal_id}">'
        f"<h2>{field_id} · Cell {focal_id}</h2><p>{DRAFT_STATUS} · "
        f"{added:,} added px ({record['area_underestimation_pct']:.2f}% of draft area) "
        f"· Neighbor IDs {neighbors}{gaps}</p>"
        f'<div class="panels">{"".join(panels)}</div><div class="buttons">{controls}</div>'
        "</article>"
    )


GALLERY_HEADER = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ORP01 · Amodal draft review</title>
<style>
:root { color-scheme: dark; font: 16px system-ui, sans-serif; background:#101521; color:#eef2f8; }
body { max-width:1200px; margin:auto; padding:1.2rem; }
header { position:sticky; top:0; z-index:1; background:#101521; padding:.65rem 0 1rem; }
h1 { margin:0; font-size:1.65rem; }
h2 { margin:0; font-size:1.15rem; }
p { margin:.55rem 0; color:#b7c2d4; }
article { padding:1rem; margin:0 0 1rem; background:#1a2231; border:1px solid #38445a; border-radius:.45rem; }
.panels { display:grid; grid-template-columns:repeat(3, minmax(125px, 1fr)); gap:.65rem; overflow-x:auto; }
figure { margin:0; text-align:center; }
img { display:block; width:100%; height:auto; image-rendering:pixelated; border-radius:.2rem; }
figcaption { padding:.4rem; }
button { font:inherit; cursor:pointer; padding:.35rem .65rem; background:#26334b; color:#f7f9fc;
         border:1px solid #65768f; border-radius:.25rem; }
button[aria-pressed="true"], #export { background:#103e39; border-color:#44dcca; }
.buttons { display:flex; flex-wrap:wrap; gap:.5rem; margin-top:.5rem; }
.teal { color:#56e6d3; } .gold { color:#ffc34e; } #status { margin-left:.6rem; }
</style>
</head>
<body>
<header>
<h1>ORP01 · Amodal draft review</h1>
<p>All completions are auto-draft awaiting expert review. Sorted by added overlap area.</p>
<p><span class="teal">Teal</span> visible focal cell · <span class="gold">Amber</span>
recovered shared pixels · White draft contour</p>
<button id="export" type="button">Export review_decisions.json</button>
<span id="status" role="status"></span>
</header>
<main>
"""

GALLERY_FOOTER = """</main>
<script>
"use strict";
const task = "PT-20261214-ORP01";
const draftRound = __DRAFT_ROUND__;
const storageKey = task + "-phase1-round" + draftRound + ":" + location.pathname;
const cases = Array.from(document.querySelectorAll("article[data-case]"));
const allowed = new Set(["Accept", "Needs Edit", "Uncertain"]);
let saved = {};
let persistent = true;
try {
  saved = JSON.parse(localStorage.getItem(storageKey) || "{}") || {};
} catch (error) {
  persistent = false;
}
const decisions = {};
function mark(card) {
  const id = card.dataset.case;
  for (const button of card.querySelectorAll("button[data-choice]")) {
    button.setAttribute("aria-pressed", String(button.dataset.choice === decisions[id]?.decision));
  }
}
function updateStatus() {
  const count = Object.keys(decisions).length;
  const suffix = persistent ? "" : " · Export before closing this tab";
  document.querySelector("#status").textContent = count + " / " + cases.length + " reviewed" + suffix;
}
for (const card of cases) {
  const id = card.dataset.case;
  const entry = saved[id];
  if (entry && allowed.has(entry.decision)) decisions[id] = entry;
  mark(card);
  card.addEventListener("click", event => {
    const button = event.target.closest("button[data-choice]");
    if (!button) return;
    if (button.dataset.choice === decisions[id]?.decision) {
      delete decisions[id];
    } else {
      decisions[id] = {
        case_id: id,
        field_id: card.dataset.field,
        focal_cell_id: Number(card.dataset.cell),
        decision: button.dataset.choice,
        updated_at: new Date().toISOString()
      };
    }
    try {
      localStorage.setItem(storageKey, JSON.stringify(decisions));
    } catch (error) {
      persistent = false;
    }
    mark(card);
    updateStatus();
  });
}
document.querySelector("#export").addEventListener("click", () => {
  const payload = {
    task,
    draft_round: draftRound,
    draft_status: "auto-draft awaiting expert review",
    exported_at: new Date().toISOString(),
    decisions: cases.map(card => decisions[card.dataset.case]).filter(Boolean)
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "review_decisions.json";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
updateStatus();
</script>
</body>
</html>
"""


def record_counts(rows):
    pairs = {
        (r["field_id"], min(r["cell_id"], neighbor), max(r["cell_id"], neighbor))
        for r in rows
        for neighbor in r["occluding_neighbor_ids"]
    }
    focal = [row for row in rows if row["occluding_neighbor_ids"]]
    completed = [row for row in rows if row["status"] == DRAFT_STATUS]
    failures = Counter()
    for row in rows:
        failures.update(row["unbridged_gap_reasons"])
    return {
        "total_cells": len(rows),
        "multi_component_candidates": sum(
            row["eligible_components"] >= 2 for row in rows
        ),
        "occlusion_supported_focal_cells": len(focal),
        "completed_focal_cells": len(completed),
        "partial_completions": sum(
            row["bridged_gaps"] < row["eligible_components"] - 1 for row in completed
        ),
        "neighbor_occlusion_uncompleted_cells": sum(
            row["status"] == UNCOMPLETED_STATUS for row in rows
        ),
        "lacking_supported_completion_cells": sum(
            row["status"] == "no_supported_completion" for row in rows
        ),
        "subthreshold_fragment_cells": sum(
            row["status"] == "fragments_below_threshold" for row in rows
        ),
        "unique_crossing_pairs": len(pairs),
        "crossing_subset_cells": len(
            {(field, cell) for field, a, b in pairs for cell in (a, b)}
        ),
        "added_overlap_area": sum(row["added_overlap_area"] for row in completed),
        "bridged_gaps": sum(row["bridged_gaps"] for row in completed),
        "one_pixel_closings": sum(row["one_pixel_closings"] for row in completed),
        "neighbor_supported_unbridged_gaps": sum(
            row["neighbor_supported_unbridged_gaps"] for row in rows
        ),
        "completed_border_touching_cells": sum(
            row["touches_image_border"] for row in completed
        ),
        "unbridged_gap_reasons": dict(failures),
    }


def oracle_audit(output, fields, records):
    scopes = ("full_field", "crossing_subset")
    arms = ("oracle_exclusive", "oracle_independent")
    results = {(scope, arm): [] for scope in scopes for arm in arms}
    csv_rows = []
    for field in fields:
        rows = [record for record in records if record["field_id"] == field.field_id]
        counts = record_counts(rows)
        original = exclusive_instances(read_exclusive_labels(field))
        drafts = load_drafts(output / "amodal_drafts" / f"{field.field_id}.npz")
        if drafts.keys() != original.keys():
            raise ValueError(
                f"Saved instance IDs differ from original labels in {field.field_id}"
            )
        crossing_ids = {
            cell_id
            for row in rows
            if row["occluding_neighbor_ids"]
            for cell_id in [row["cell_id"], *row["occluding_neighbor_ids"]]
        }
        for scope, ids in zip(
            scopes, (sorted(drafts), sorted(crossing_ids)), strict=True
        ):
            gt = [drafts[cell_id] for cell_id in ids]
            for arm, predictions in zip(
                arms, ([original[cell_id] for cell_id in ids], gt), strict=True
            ):
                stats = sufficient_statistics(gt, predictions)
                scores = metrics_from_statistics(stats)
                if scores["foreground_dice"] != 1.0:
                    raise ValueError(
                        f"Draft changed the foreground union for {field.field_id}, {scope}"
                    )
                if (
                    arm == "oracle_exclusive"
                    and scores["amodal_aji_plus"]
                    > scores["theoretical_aji_ceiling"] + 1e-12
                ):
                    raise ValueError(
                        f"Exclusive Oracle exceeds its AJI+ bound for {field.field_id}, {scope}"
                    )
                results[scope, arm].append(stats)
                serializable_stats = {
                    **stats,
                    "tiny_exclusive_gt_indices": [
                        ids[i] for i in stats["tiny_exclusive_gt_indices"]
                    ],
                }
                serializable_stats["tiny_exclusive_gt_cell_ids"] = (
                    serializable_stats.pop("tiny_exclusive_gt_indices")
                )
                csv_rows.append(
                    {
                        "field_id": field.field_id,
                        "scope": scope,
                        "oracle": arm,
                        **counts,
                        **scores,
                        **serializable_stats,
                    }
                )

    overall = {scope: {} for scope in scopes}
    for (scope, arm), per_field in results.items():
        pooled = pool_statistics(per_field)
        overall[scope][arm] = {**metrics_from_statistics(pooled), **pooled}

    summary = {
        "task_id": TASK,
        "phase": 1,
        "draft_round": DRAFT_ROUND,
        "calibration": "Day 4 Oracle",
        "draft_status": DRAFT_STATUS,
        "validation_manifest": str(MANIFEST),
        "selection": {
            "batch": "batch1_manual_v1",
            "manual_v1_split": "val",
            "split_assets_opened": ["val"],
        },
        "validation_field_ids": [field.field_id for field in fields],
        "evaluation_reference": "Original visible pixels with constrained PCHIP additions",
        "oracle_exclusive": "Original uint16 PNG cell instances",
        "oracle_independent": "Independent drafts scored against themselves",
        "geometry": {
            "gap_support": (
                "PCHIP additions are limited to the axial intervals between measured facing component edges. "
                "Gap IDs require a direct ray through original positive neighbor labels."
            ),
            "axial_seam_px_per_bank": AXIAL_SEAM_PX,
        },
        "crossing_subset": (
            "Each field's detected occluded focal cells and their occluder IDs, with IDs deduplicated. "
            "Includes unfilled gaps with a direct axial ray through original positive neighbor labels."
        ),
        "metric_definitions": {
            "aggregation": "Pool pixel and instance counts across fields. Count MAE is the mean of per-field absolute errors.",
            "l_repr": "(sum of GT instance areas minus GT foreground union area) / sum of GT instance areas",
            "theoretical_aji_ceiling": "For exclusive predictions, AJI+ numerator <= GT union area and denominator >= total GT area.",
            "merge_rate": "Fraction of predictions covering >=20% of each of at least two eligible GT exclusive regions.",
            "split_rate": "Fraction of eligible GT exclusive regions each covered >=20% by at least two predictions.",
            "tiny_exclusive_gt": f"Exclusive regions smaller than {MIN_COMPONENT_AREA} px are counted separately, including zero.",
            "area_mape_pct": "Mean absolute percentage error over positive-IoU AJI+ matches only. See area_matched_count.",
            "area_underestimation_pct": "100 * added_overlap_area / (orig_area + added_overlap_area).",
            "empty_conventions": (
                "Both-empty mask IoU, PQ, Dice, DQ and SQ are 1. SQ is 0 with no TP in a nonempty field. "
                "Undefined area, merge and split rates use null in JSON and an empty CSV value."
            ),
        },
        "counts": record_counts(records),
        "metrics": overall,
    }
    write_csv(output / "per_field_oracle.csv", csv_rows)
    (output / "oracle_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main():
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(f"Existing output is read-only: {OUTPUT}")
    fields = validation_fields()
    cards = []

    def capture_case(case_id, record, raw, masks, visible, label_roi):
        cards.append(
            (
                -record["added_overlap_area"],
                case_id,
                review_card(case_id, record, raw, masks, visible, label_roi),
            )
        )

    with TemporaryDirectory(prefix=".pt_orp01-run-", dir=OUTPUT.parent) as directory:
        staged = Path(directory)
        records = generate_drafts(staged, fields, capture_case)
        summary = oracle_audit(staged, fields, records)
        (staged / "gallery.html").write_text(
            GALLERY_HEADER
            + "\n".join(card for _, _, card in sorted(cards))
            + GALLERY_FOOTER.replace("__DRAFT_ROUND__", str(DRAFT_ROUND)),
            encoding="utf-8",
        )
        OUTPUT.mkdir()
        for path in sorted(staged.iterdir()):
            path.rename(OUTPUT / path.name)
    print(
        f"Published {len(fields)} validation fields and {len(cards)} review cards to {OUTPUT}"
    )
    print(json.dumps(summary["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
