"""Instance segmentation, containment and paired comparisons."""

from .coco import _rle_overlap as _rle_overlap
from .coco import (
    coco_scores,
    eligible_coco_predictions,
    evaluate_coco_field,
    prediction_rles,
)
from .instances import _hierarchy as _hierarchy
from .instances import _links as _links
from .instances import _matching as _matching
from .instances import (
    aggregate,
    evaluate_field,
    f1,
    fraction,
    instance_overlap,
    instance_scores,
    mutual_support,
)
from .statistics import holm, paired_difference

__all__ = [
    "aggregate",
    "coco_scores",
    "eligible_coco_predictions",
    "evaluate_coco_field",
    "evaluate_field",
    "f1",
    "fraction",
    "holm",
    "instance_overlap",
    "instance_scores",
    "mutual_support",
    "paired_difference",
    "prediction_rles",
]
