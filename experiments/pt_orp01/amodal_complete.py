"""Construct validation-only amodal auto-drafts and LabelMe review crops."""

import csv
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from .amodal_metrics import InstanceMask

DATASET = Path("/mnt/ssd0/sqzhou/datasets/phaeodactylum_master")
MANIFEST = DATASET / "manifests/master_fields.jsonl"
DRAFT_STATUS = "auto-draft awaiting expert review"
DRAFT_ROUND = 2
UNCOMPLETED_STATUS = "neighbor_occlusion_uncompleted"
MIN_COMPONENT_AREA = 15
AXIAL_SEAM_PX = 1.0
CONNECTIVITY = np.ones((3, 3), dtype=bool)
WALL_CONNECTIVITY = ndimage.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class ValidationField:
    field_id: str
    image_path: Path
    cell_path: Path
    shape: tuple[int, int]
    n_cells: int


def validation_fields():
    fields = []
    root = DATASET.resolve(strict=True)
    with MANIFEST.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if (row.get("batch"), row.get("manual_v1_split")) != (
                "batch1_manual_v1",
                "val",
            ):
                continue
            field_id = row["field_id"]
            if Path(field_id).name != field_id or field_id in {".", ".."}:
                raise ValueError(f"Invalid field ID {field_id!r}")
            paths = []
            for key, directory in (("image_rel", "images"), ("cell_rel", "cell")):
                expected = Path(directory) / f"{field_id}.png"
                if (
                    Path(row[key]) != expected
                    or (root / expected).resolve(strict=True) != root / expected
                ):
                    raise ValueError(
                        f"Unexpected {key} for validation field {field_id}"
                    )
                paths.append(root / expected)
            if row["orig_shape"] != row["work_shape"]:
                raise ValueError(
                    f"Working grid differs from the original ROI grid in {field_id}"
                )
            fields.append(
                ValidationField(
                    field_id, *paths, tuple(row["orig_shape"]), row["n_cells"]
                )
            )
    if len(fields) != 8 or len({field.field_id for field in fields}) != 8:
        raise ValueError(
            "Expected exactly eight distinct Batch 1 manual validation fields"
        )
    return sorted(fields, key=lambda field: field.field_id)


def read_exclusive_labels(field):
    labels = cv2.imread(str(field.cell_path), cv2.IMREAD_UNCHANGED)
    if labels is None or labels.dtype != np.uint16 or labels.shape != field.shape:
        raise ValueError(
            f"Expected uint16 cell labels on the manifest grid for {field.field_id}"
        )
    return labels


def exclusive_instances(labels):
    return {
        cell_id: InstanceMask(box[0].start, box[1].start, labels[box] == cell_id)
        for cell_id, box in enumerate(
            ndimage.find_objects(labels.astype(np.int32)), start=1
        )
        if box is not None
    }


def pca_coordinates(components, eligible):
    y, x = np.nonzero(np.isin(components, eligible))
    positions = np.column_stack((x, y))
    center = positions.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(positions - center, rowvar=False))
    major = axes[:, -1]
    if major[np.argmax(np.abs(major))] < 0:
        major = -major
    xx = np.arange(components.shape[1])[None, :] - center[0]
    yy = np.arange(components.shape[0])[:, None] - center[1]
    return xx * major[0] + yy * major[1], -xx * major[1] + yy * major[0]


def wall_samples(component, wall_allowed, s, w):
    """Sample visible outer walls at one-pixel axial intervals.

    Use the full silhouette for selecting each side of a cross-section, then
    discard samples on occluder-facing cut edges and the image frame.
    """
    edge = component & ~ndimage.binary_erosion(component, WALL_CONNECTIVITY)
    visible_wall = (edge & wall_allowed)[component]
    along, across = s[component], w[component]
    first_bin = int(np.floor(along.min()))
    axial_bin = np.floor(along).astype(int) - first_bin
    low = np.full(axial_bin.max() + 1, np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, axial_bin, across)
    np.maximum.at(high, axial_bin, across)
    two_sides = (high - low)[axial_bin] >= 1
    results = []
    for extremum, is_outer in (
        (np.min, across <= low[axial_bin] + 0.9),
        (np.max, across >= high[axial_bin] - 0.9),
    ):
        keep = visible_wall & is_outer & two_sides
        bins = np.unique(axial_bin[keep])
        centers = first_bin + bins + 0.5
        # Keep the outermost valid sample from each cross-section.
        abscissae, ordinates = [], []
        for bin_index, center in zip(bins, centers):
            candidates = across[keep & (axial_bin == bin_index)]
            abscissae.append(center)
            ordinates.append(extremum(candidates))
        results.append(np.column_stack((abscissae, ordinates)))
    return results


def bridge_profile(left, right):
    """Fit a non-extrapolating PCHIP through visible wall knots on both banks."""
    if len(left) == 0 or len(right) == 0 or left[-1, 0] >= right[0, 0]:
        return None
    # Compress adjacent raster samples near each bank into up to six local
    # knots. Three-pixel groups reduce pixel stair steps in endpoint slopes.
    banks = []
    for bank in (left[::-1], right):
        local = bank[np.abs(bank[:, 0] - bank[0, 0]) <= 17]
        groups = np.floor(np.abs(local[:, 0] - local[0, 0]) / 3).astype(int)
        banks.append(
            np.array([np.median(local[groups == g], axis=0) for g in np.unique(groups)])
        )
    knots = np.concatenate((banks[0][::-1], banks[1]))
    return PchipInterpolator(knots[:, 0], knots[:, 1], extrapolate=False)


def joining_pixels(candidate, left_contact, right_contact):
    regions, _ = ndimage.label(candidate, CONNECTIVITY)
    left_ids = np.unique(regions[left_contact & candidate])
    right_ids = np.unique(regions[right_contact & candidate])
    return np.isin(regions, np.intersect1d(left_ids, right_ids))


def supported_axial_gap(labels, cell_id, left, right, s, w, interior):
    """Locate the gap between facing component pixels on each transverse bin.

    Each supporting ray crosses only original neighbor IDs. The accepted
    start and end are measured from the original foreground, independently of
    the wall samples used by PCHIP.
    """
    banks = []
    for component, extremum in ((left, np.argmax), (right, np.argmin)):
        yy, xx = np.nonzero(component)
        bins = np.floor(w[yy, xx] + 0.5).astype(int)
        bank = {}
        for cross_bin in np.unique(bins):
            rows, cols = yy[bins == cross_bin], xx[bins == cross_bin]
            i = extremum(s[rows, cols])
            bank[cross_bin] = np.array([rows[i], cols[i]])
        banks.append(bank)
    # An axial ray can follow a parallel neighbor to a distant point where
    # a bent segment re-enters its transverse bin. Limit a ray's length to
    # the closest bank separation plus one narrower bank width.
    nearest_bank_distance = ndimage.distance_transform_edt(~left)[right].min()
    bank_width = min(np.ptp(w[left]), np.ptp(w[right]))
    max_gap_length = nearest_bank_distance + max(2.0, bank_width)
    witnesses, rays = set(), []
    for cross_bin in sorted(banks[0].keys() & banks[1].keys()):
        a, b = banks[0][cross_bin], banks[1][cross_bin]
        start, end = s[tuple(a)], s[tuple(b)]
        if not 0 < end - start <= max_gap_length:
            continue
        steps = int(np.max(np.abs(a - b)))
        yy, xx = np.rint(np.linspace(a, b, steps + 1)[1:-1]).astype(int).T
        values = labels[yy, xx]
        if len(values) and np.all(
            (values > 0) & (values != cell_id) & interior[yy, xx]
        ):
            rays.append((cross_bin, start, end))
            witnesses.add(frozenset(values.tolist()))

    gap = np.zeros_like(left)
    if not rays:
        return gap, set()

    # If one ray already crosses a set of labels, a larger set that contains
    # it supplies no evidence that its extra labels bridge the gap. This
    # removes touching neighbors grazed only by the outermost rays.
    minimal_witnesses = [
        ids for ids in witnesses if not any(other < ids for other in witnesses)
    ]
    neighbors = set().union(*minimal_witnesses)

    # A digital line can miss one transverse bin at an oblique cut. Fill at
    # most one such bin from its adjacent measured endpoints.
    rays = np.asarray(rays)
    breaks = 1 + np.flatnonzero(np.diff(rays[:, 0]) > 2)
    for section in np.split(rays, breaks):
        cross, starts, ends = section.T
        support = (w >= cross[0] - 0.5) & (w < cross[-1] + 0.5)
        start = np.interp(w[support], cross, starts)
        end = np.interp(w[support], cross, ends)
        gap[support] = (s[support] >= start - AXIAL_SEAM_PX) & (
            s[support] <= end + AXIAL_SEAM_PX
        )
    return gap, neighbors


def complete_crossing(labels, cell_id, meaningful_components, components, interior):
    """Bridge adjacent axial segments only through a connected labeled occluder."""
    s, w = pca_coordinates(components, meaningful_components)
    ordered = sorted(
        meaningful_components, key=lambda index: np.median(s[components == index])
    )
    pieces = [components == index for index in ordered]
    added = np.zeros_like(interior)
    bridged_gaps = 0
    one_pixel_closings = 0
    unfilled_occluders = set()
    supported_unfilled = 0
    failures = {}
    for left, right in pairwise(pieces):
        gap, gap_ids = supported_axial_gap(labels, cell_id, left, right, s, w, interior)
        if not gap_ids:
            reason = "no_positive_neighbor_bridge"
            failures[reason] = failures.get(reason, 0) + 1
            continue

        occluders = np.isin(labels, sorted(gap_ids))
        # Only gap-local contacts are artificial cut edges. Sample the
        # normal wall where a neighboring cell touches the visible segment.
        cut_zone = (s >= s[gap].min()) & (s <= s[gap].max())
        cut_edges = ndimage.binary_dilation(occluders & cut_zone, CONNECTIVITY)
        allowed_wall = interior & ~cut_edges
        left_walls = wall_samples(left, allowed_wall, s, w)
        right_walls = wall_samples(right, allowed_wall, s, w)
        top, bottom = (bridge_profile(a, b) for a, b in zip(left_walls, right_walls))
        if top is None or bottom is None:
            reason = "missing_or_overlapping_wall_anchors"
        else:
            top_w = top(np.clip(s, top.x[0], top.x[-1]))
            bot_w = bottom(np.clip(s, bottom.x[0], bottom.x[-1]))
            # Half a pixel allows rasterization of a wall through a pixel square.
            corridor = (top_w <= bot_w) & (w >= top_w - 0.5) & (w <= bot_w + 0.5)
            allowed_additions = gap & occluders & interior
            candidate = allowed_additions & corridor
            left_contact = ndimage.binary_dilation(left, CONNECTIVITY)
            right_contact = ndimage.binary_dilation(right, CONNECTIVITY)
            bridge = joining_pixels(candidate, left_contact, right_contact)
            if not bridge.any() and candidate.any():
                # One 3x3 closing can join raster notches. Every extra pixel
                # must still be inside an original positive neighbor label.
                support = candidate | left | right
                closing = ndimage.binary_closing(support, CONNECTIVITY)
                bridge = joining_pixels(
                    (candidate | closing) & allowed_additions,
                    left_contact,
                    right_contact,
                )
                if bridge.any():
                    one_pixel_closings += 1
            if bridge.any():
                added |= bridge
                bridged_gaps += 1
                continue
            reason = (
                "empty_profile_inside_gap"
                if not candidate.any()
                else "neighbor_gap_not_connected"
            )
        failures[reason] = failures.get(reason, 0) + 1
        unfilled_occluders.update(gap_ids)
        supported_unfilled += 1
    return (
        added,
        bridged_gaps,
        one_pixel_closings,
        failures,
        unfilled_occluders,
        supported_unfilled,
    )


def inspect_field(labels, original, field_id):
    """Return all independent instances and per-cell completion dispositions."""
    drafts = {}
    records = []
    height, width = labels.shape
    for cell_id, item in original.items():
        y0, x0, y1, x1 = item.bbox
        # Outside pixels are needed to recognize cut edges and corridor walls.
        y, x = max(y0 - 2, 0), max(x0 - 2, 0)
        end_y, end_x = min(y1 + 2, height), min(x1 + 2, width)
        block = labels[y:end_y, x:end_x]
        focal = block == cell_id
        components, n_components = ndimage.label(focal, CONNECTIVITY)
        sizes = np.bincount(components.ravel())
        eligible = np.flatnonzero(sizes[1:] >= MIN_COMPONENT_AREA) + 1
        border = y0 == 0 or x0 == 0 or y1 == height or x1 == width
        area = int(sizes[1:].sum())
        neighbors = set()
        added_under = []
        n_added = bridged = closings = supported_unfilled = 0
        failures = {}
        status = (
            "single_component" if n_components == 1 else "fragments_below_threshold"
        )
        drafts[cell_id] = item
        if len(eligible) >= 2:
            rows, columns = np.ogrid[y:end_y, x:end_x]
            interior = (
                (rows > 0) & (rows < height - 1) & (columns > 0) & (columns < width - 1)
            )
            added, bridged, closings, failures, neighbors, supported_unfilled = (
                complete_crossing(block, cell_id, eligible, components, interior)
            )
            n_added = int(added.sum())
            status = UNCOMPLETED_STATUS if neighbors else "no_supported_completion"
            if n_added:
                if np.any(added & ((block == 0) | focal)):
                    raise RuntimeError(
                        f"Completion escaped occluder labels in {field_id} cell {cell_id}"
                    )
                added_under = np.unique(block[added]).tolist()
                neighbors.update(added_under)
                combined = focal | added
                yy, xx = np.nonzero(combined)
                a, b, c, d = yy.min(), xx.min(), yy.max() + 1, xx.max() + 1
                drafts[cell_id] = InstanceMask(
                    int(y + a), int(x + b), combined[a:c, b:d]
                )
                status = DRAFT_STATUS
        records.append(
            {
                "field_id": field_id,
                "cell_id": cell_id,
                "orig_area": area,
                "added_overlap_area": n_added,
                "area_underestimation_pct": 100 * n_added / (area + n_added),
                "occluding_neighbor_ids": sorted(neighbors),
                "status": status,
                "visible_components": n_components,
                "eligible_components": len(eligible),
                "bridged_gaps": bridged,
                "one_pixel_closings": closings,
                "neighbor_supported_unbridged_gaps": supported_unfilled,
                "added_under_neighbor_ids": added_under,
                "unbridged_gap_reasons": failures,
                "touches_image_border": border,
            }
        )
    return drafts, records


def save_drafts(path, drafts, records, shape):
    masks = list(drafts.values())
    packed = [np.packbits(item.mask.ravel()) for item in masks]
    offsets = np.cumsum([0, *(item.size for item in packed)], dtype=np.int64)
    np.savez_compressed(
        path,
        ids=np.array(list(drafts), dtype=np.uint16),
        bboxes_yxyx=np.array([item.bbox for item in masks], dtype=np.int32),
        packed_masks=np.concatenate(packed),
        byte_offsets=offsets,
        image_shape=np.array(shape),
        completed_cell_ids=np.array(
            [row["cell_id"] for row in records if row["added_overlap_area"]],
            dtype=np.uint16,
        ),
        draft_status=DRAFT_STATUS,
    )


def load_drafts(path):
    with np.load(path, allow_pickle=False) as archive:
        data = archive["packed_masks"]
        offsets = archive["byte_offsets"]
        drafts = {}
        for i, (cell_id, (y0, x0, y1, x1)) in enumerate(
            zip(archive["ids"], archive["bboxes_yxyx"], strict=True)
        ):
            shape = (int(y1 - y0), int(x1 - x0))
            pixels = np.unpackbits(
                data[offsets[i] : offsets[i + 1]], count=shape[0] * shape[1]
            )
            drafts[int(cell_id)] = InstanceMask(int(y0), int(x0), pixels.reshape(shape))
    return drafts


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in record.items()
                }
            )


def roi_masks(field, original, focal, record, image):
    cell_id = record["cell_id"]
    neighbors = {
        neighbor: original[neighbor] for neighbor in record["occluding_neighbor_ids"]
    }
    boxes = np.array([item.bbox for item in [focal, *neighbors.values()]])
    y, x = np.maximum(boxes[:, :2].min(axis=0) - 12, 0).tolist()
    y1, x1 = np.minimum(boxes[:, 2:].max(axis=0) + 12, field.shape).tolist()
    raw = image.crop((x, y, x1, y1))
    masks = {}
    for key, item in [(cell_id, focal), *neighbors.items()]:
        mask = np.zeros((y1 - y, x1 - x), dtype=bool)
        a, b, c, d = item.bbox
        mask[a - y : c - y, b - x : d - x] = item.mask
        masks[key] = mask
    visible = np.zeros_like(masks[cell_id])
    a, b, c, d = original[cell_id].bbox
    visible[a - y : c - y, b - x : d - x] = original[cell_id].mask
    return raw, (x, y), masks, visible


def labelme_shapes(mask, cell_id, label, description):
    """Trace outer polygons at native resolution, retaining group/instance IDs."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    shapes = []
    for contour in contours:
        points = contour[:, 0].astype(float).tolist()
        if len(points) < 3:
            # LabelMe requires three vertices, including degenerate raster fragments.
            points += [points[-1]] * (3 - len(points))
        shapes.append(
            {
                "label": label,
                "points": points,
                "group_id": cell_id,
                "description": description,
                "shape_type": "polygon",
                "flags": {},
                "mask": None,
            }
        )
    return shapes


def export_labelme(directory, case_id, field, record, raw, offset, masks):
    png = directory / f"{case_id}.png"
    raw.save(png)
    focal_id = record["cell_id"]
    shapes = []
    for cell_id, mask in masks.items():
        if cell_id != focal_id:
            label, description = (
                "occluding_neighbor",
                f"Original exclusive cell {cell_id}",
            )
        elif record["status"] == DRAFT_STATUS:
            label, description = "focal_amodal_draft", DRAFT_STATUS
        else:
            label, description = (
                "focal_visible_segments",
                "Neighbor-occluded gap awaiting manual completion",
            )
        shapes.extend(labelme_shapes(mask, cell_id, label, description))
    annotation = {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": png.name,
        "imageData": None,
        "imageHeight": raw.height,
        "imageWidth": raw.width,
        "source_field_id": field.field_id,
        "source_image": f"images/{field.image_path.name}",
        "original_image_offset_xy": list(offset),
        "original_image_shape_yx": list(field.shape),
        "focal_cell_id": record["cell_id"],
        "occluding_neighbor_ids": record["occluding_neighbor_ids"],
        "completion_status": record["status"],
        "draft_round": DRAFT_ROUND,
        "polygon_storage": "External polygons grouped by cell ID. Pixel-exact masks are in amodal_drafts.",
    }
    (directory / f"{case_id}.json").write_text(
        json.dumps(annotation, indent=2) + "\n", encoding="utf-8"
    )


def generate_drafts(output, fields, review_case):
    draft_dir = output / "amodal_drafts"
    roi_dir = output / "labelme_rois"
    draft_dir.mkdir()
    roi_dir.mkdir()
    all_records = []
    for index, field in enumerate(fields, start=1):
        labels = read_exclusive_labels(field)
        original = exclusive_instances(labels)
        if len(original) != field.n_cells:
            raise ValueError(
                f"Cell count disagrees with the validation manifest for {field.field_id}"
            )
        drafts, records = inspect_field(labels, original, field.field_id)
        save_drafts(draft_dir / f"{field.field_id}.npz", drafts, records, field.shape)
        with Image.open(field.image_path) as source:
            if source.size[::-1] != field.shape:
                raise ValueError(
                    f"ROI image grid differs from cell mask grid in {field.field_id}"
                )
            image = source.convert("RGB")
        for record in records:
            if not record["occluding_neighbor_ids"]:
                continue
            cell_id = record["cell_id"]
            case_id = f"{field.field_id}__cell_{cell_id:04d}"
            raw, offset, masks, visible = roi_masks(
                field, original, drafts[cell_id], record, image
            )
            export_labelme(roi_dir, case_id, field, record, raw, offset, masks)
            if record["status"] == DRAFT_STATUS:
                x, y = offset
                label_roi = labels[y : y + raw.height, x : x + raw.width]
                review_case(case_id, record, raw, masks, visible, label_roi)
        all_records.extend(records)
        completed = sum(row["status"] == DRAFT_STATUS for row in records)
        print(
            f"Drafts {index}/{len(fields)} {field.field_id}: {completed} completions / {len(records)} cells",
            flush=True,
        )
    write_csv(output / "per_cell_overlap.csv", all_records)
    return all_records
