"""Sparse annotations, prediction masks and COCO evaluation."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from ..phenotypes import Instances, instance_regions
from .instances import _hierarchy, _links, instance_scores


def prediction_rles(labels, scores=None):
    from pycocotools import mask as coco

    rows = []
    for identity, box, support in instance_regions(Instances.from_mask(labels)):
        mask = np.zeros(labels.shape, np.uint8, order="F")
        mask[box] = support
        score = (
            1.0
            if scores is None
            else float(np.mean(scores[box][support], dtype=np.float64))
        )
        if not np.isfinite(score):
            raise ValueError("Instance confidence must be finite")
        rows.append((identity, coco.encode(mask), score))
    return rows


def _rle_overlap(first, second, *, containment=False):
    from pycocotools import mask as coco

    if not first or not second:
        return np.zeros((len(first), len(second)))
    a, b = ([row[1] for row in rows] for rows in (first, second))
    return coco.iou(b, a, [int(containment)] * len(a)).T


def eligible_coco_predictions(truth, prediction, parent_truth):
    """Keep detections overlapping a label or mostly inside known cell support."""
    from pycocotools import mask as coco

    if not prediction:
        return []
    known = [item[1] for item in parent_truth]
    support = coco.merge(known) if known else None
    hit = (_rle_overlap(truth, prediction) > 0).any(axis=0)
    return [
        item
        for intersects, item in zip(hit, prediction, strict=True)
        if intersects
        or (
            support is not None
            and 2 * coco.area(coco.merge([item[1], support], intersect=True))
            >= coco.area(item[1])
        )
    ]


def evaluate_coco_field(base, truth, prediction, targets):
    """Use independent instances for sparse COCO AP/PQ and pairing."""
    from pycocotools import mask as coco

    matches = []
    clean = {
        target: [item for item in truth[target] if not item[2]] for target in targets
    }
    for target in targets:
        row, match = instance_scores(_rle_overlap(clean[target], prediction[target]))
        base[target].update(row)
        matches.append(match)
    parent, child = targets
    links = [
        _links(_rle_overlap(group[parent], group[child], containment=True))
        for group in (clean, prediction)
    ]
    parents = [item[1] for item in prediction[parent]]
    children = [item[1] for item in prediction[child]]
    union = coco.merge(parents) if parents else None
    pixels = sum(int(coco.area(rle)) for rle in children)
    inside = (
        sum(
            int(coco.area(coco.merge([rle, union], intersect=True))) for rle in children
        )
        if union
        else 0
    )
    base["hierarchy"] = _hierarchy(*links, matches, pixels - inside, pixels)
    return base


def coco_scores(fields, targets):
    """Official COCO mask AP with provided crowd flags, ranking and maxDets=100."""
    from pycocotools import mask as coco
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, annotations, predictions = [], [], []
    categories = [{"id": i, "name": name} for i, name in enumerate(targets, 1)]
    for index, (identity, shape, truth, guesses) in enumerate(fields, 1):
        images.append(
            {"id": index, "file_name": identity, "height": shape[0], "width": shape[1]}
        )
        for category in categories:
            i, name = category["id"], category["name"]
            for _, rle, crowd in truth[name]:
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": index,
                        "category_id": i,
                        "segmentation": rle,
                        "iscrowd": crowd,
                        "area": float(coco.area(rle)),
                        "bbox": coco.toBbox(rle).tolist(),
                    }
                )
            for _, rle, score in guesses[name]:
                predictions.append(
                    {
                        "image_id": index,
                        "category_id": i,
                        "segmentation": rle,
                        "score": score,
                    }
                )
    ground_truth = COCO()
    ground_truth.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "info": {},
    }
    with redirect_stdout(StringIO()):
        ground_truth.createIndex()
        if predictions:
            predicted = ground_truth.loadRes(predictions)
        else:
            predicted = COCO()
            predicted.dataset = {
                "images": images,
                "annotations": [],
                "categories": categories,
            }
            predicted.createIndex()
        evaluator = COCOeval(ground_truth, predicted, "segm")
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"]

    def mean(array):
        eligible = array[array >= 0]
        return float(eligible.mean()) if eligible.size else None

    return {
        name: {
            "ap50": mean(values[0, :, :, 0, -1]),
            "ap75": mean(values[5, :, :, 0, -1]),
            "map": mean(values[:, :, :, 0, -1]),
        }
        for name, values in [
            ("combined", precision),
            *((target, precision[:, :, i : i + 1]) for i, target in enumerate(targets)),
        ]
    }
