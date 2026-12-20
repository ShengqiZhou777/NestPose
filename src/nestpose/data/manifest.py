"""Build and validate split manifests for paired, sparse and single-level data."""

import json
import os
from pathlib import Path

import numpy as np

from .io import image_files, read_image, read_mask, sha256, work_image, write_json

SPLITS = ("train", "val", "test")


def _coerce_rle(segmentation, height, width):
    from pycocotools import mask as coco

    if isinstance(segmentation, list):
        return coco.merge(coco.frPyObjects(segmentation, height, width))
    if isinstance(segmentation["counts"], list):
        return coco.frPyObjects(segmentation, height, width)
    return segmentation


def _coco_entries(source, targets, root, split, relative):
    content = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    categories = {
        str(cat["name"]).casefold(): cat["id"] for cat in content["categories"]
    }
    if any(target.casefold() not in categories for target in targets):
        raise ValueError(f"COCO categories must include {targets}")
    ids = {categories[name.casefold()]: name for name in targets}
    images = {}
    for image in content["images"]:
        key = image["id"]
        if key in images:
            raise ValueError(f"Duplicate COCO image ID {key} in {source}")
        filename = Path(image["file_name"])
        if filename.is_absolute() or ".." in filename.parts:
            raise ValueError(f"Expected a relative COCO image filename: {filename}")
        path = root / split / filename
        if not path.is_file():
            path = root / filename
        identity = f"{split}__{filename.stem}"
        images[key] = {
            "id": identity,
            "split": split,
            "image": relative(path),
            "image_sha256": sha256(path),
            "group": str(image.get("group", identity)),
            "width": image["width"],
            "height": image["height"],
            "background": bool(
                image.get("background", filename.name.endswith("_Background.jpg"))
            ),
            "coco": {target: [] for target in targets},
        }
        for difficulty in ("easy", "medium", "difficult"):
            if (
                split == "test"
                and f"eval2019_{difficulty}" in Path(source).stem.lower()
            ):
                images[key]["subset"] = difficulty
    for annotation in content["annotations"]:
        target = ids.get(annotation["category_id"])
        if target is not None:
            images[annotation["image_id"]]["coco"][target].append(
                {
                    key: annotation[key]
                    for key in ("id", "segmentation", "iscrowd")
                    if key in annotation
                }
            )
    if any(row["background"] and any(row["coco"].values()) for row in images.values()):
        raise ValueError("A declared blank control contains positive annotations")
    return sorted(images.values(), key=lambda row: row["id"])


def prepare(
    root,
    output,
    *,
    layout,
    targets,
    coco=None,
    metadata=None,
    drop_train_duplicates=False,
):
    """Build a relocatable manifest with user-declared train/val/test roles."""
    root, output = Path(root), Path(output)
    targets = tuple(targets)
    if layout not in {"coco", "paired", "single"}:
        raise ValueError(f"Unknown data layout {layout}")
    if len(targets) != (1 if layout == "single" else 2) or len(set(targets)) != len(
        targets
    ):
        raise ValueError(
            "Expected one target for single-level data, and two distinct targets for paired data"
        )
    if any(not target.isidentifier() for target in targets):
        raise ValueError("Targets must be identifier names")
    if (layout == "coco") != bool(coco) or (coco and set(coco) - set(SPLITS)):
        raise ValueError("Provide split-specific COCO files with the COCO layout")

    def relative(path):
        return os.path.relpath(path.resolve(), output.parent.resolve())

    fields = []
    for split in SPLITS:
        if layout == "coco":
            for source in coco.get(split, ()):
                fields.extend(_coco_entries(source, targets, root, split, relative))
            continue
        directory = root / split
        if not directory.exists():
            continue
        images = image_files(directory / "images")
        labels = {
            target: image_files(directory / ("masks" if layout == "single" else target))
            for target in targets
        }
        for target, maps in labels.items():
            if set(images) != set(maps):
                raise ValueError(f"Image/mask stem mismatch in {split}/{target}")
        for identity, path in images.items():
            masks = {target: relative(labels[target][identity]) for target in targets}
            fields.append(
                {
                    "id": identity,
                    "split": split,
                    "image": relative(path),
                    "masks": masks,
                    "image_sha256": sha256(path),
                    "group": identity,
                }
            )
    extra = {} if metadata is None else json.loads(Path(metadata).read_text())
    if set(extra) - {row["id"] for row in fields}:
        raise ValueError("Metadata contains unknown field IDs")
    for row in fields:
        details = extra.get(row["id"], {})
        for key in ("group", "background", "pure_manual", "dividing", "subset"):
            if key in details:
                row[key] = details[key]
    excluded = []
    if drop_train_duplicates:
        held_out = {
            row["image_sha256"] for row in fields if row["split"] in {"val", "test"}
        }
        excluded = [
            row["id"]
            for row in fields
            if row["split"] == "train" and row["image_sha256"] in held_out
        ]
        dropped = set(excluded)
        fields = [row for row in fields if row["id"] not in dropped]
    manifest = {
        "excluded_duplicate_train_ids": sorted(excluded),
        "version": 1,
        "layout": layout,
        "targets": list(targets),
        "fields": fields,
    }
    check_split_isolation(manifest)
    write_json(output, manifest)
    return manifest


def check_split_isolation(manifest):
    if manifest.get("version") != 1 or not manifest.get("fields"):
        raise ValueError("Expected a nonempty version 1 manifest")
    if manifest.get("layout") not in {"paired", "coco", "single"}:
        raise ValueError("Invalid manifest layout")
    targets = manifest.get("targets", [])
    if (
        len(targets) != (1 if manifest["layout"] == "single" else 2)
        or len(set(targets)) != len(targets)
        or any(not target.isidentifier() for target in targets)
    ):
        raise ValueError("Invalid manifest targets")
    ids, paths, groups, hashes = set(), set(), {}, {}
    for row in manifest["fields"]:
        identity, split = row["id"], row["split"]
        if (
            split not in SPLITS
            or not identity
            or Path(identity).name != identity
            or identity in {".", ".."}
        ):
            raise ValueError(f"Invalid field or split: {identity}")
        path = os.path.normpath(row["image"])
        if identity in ids or path in paths:
            raise ValueError(f"Duplicate field ID or image path: {identity}")
        ids.add(identity)
        paths.add(path)
        for mapping, key in (
            (groups, row.get("group", identity)),
            (hashes, row["image_sha256"]),
        ):
            if mapping.setdefault(key, split) != split:
                raise ValueError(
                    f"Cross-split group or duplicate image content: {identity}"
                )


class Dataset:
    """Load rows lazily, so training leaves test images and labels unopened."""

    def __init__(self, manifest):
        path = Path(manifest)
        content = json.loads(path.read_text())
        check_split_isolation(content)
        self.root = path.parent
        self.targets = tuple(content["targets"])
        self.fields = content["fields"]
        self.partial = content["layout"] == "coco"

    def split(self, name):
        rows = [row for row in self.fields if row["split"] == name]
        if not rows:
            raise ValueError(f"Manifest split {name} is empty")
        return rows

    def image(self, row):
        return read_image(self.root / row["image"])

    def coco_instances(self, row, target):
        """Preserve overlap and crowd annotations for COCO evaluation."""
        return [
            (
                ann["id"],
                _coerce_rle(ann["segmentation"], row["height"], row["width"]),
                int(ann.get("iscrowd", 0)),
            )
            for ann in row["coco"][target]
        ]

    def masks(self, row):
        if not self.partial:
            labels = np.stack(
                [read_mask(self.root / row["masks"][target]) for target in self.targets]
            )
            return labels, np.zeros_like(labels, dtype=bool)
        from pycocotools import mask as coco

        labels, overlaps = [], []
        for target in self.targets:
            shape = (row["height"], row["width"])
            label = np.zeros(shape, np.uint32)
            overlap = np.zeros(shape, bool)
            for index, (_, rle, crowd) in enumerate(
                self.coco_instances(row, target), 1
            ):
                pixels = coco.decode(rle).astype(bool)
                if crowd:
                    overlap |= pixels
                else:
                    overlap |= pixels & (label > 0)
                    label[pixels] = index
            labels.append(label)
            overlaps.append(overlap)
        return np.stack(labels), np.stack(overlaps)

    def work_masks(self, row, factor, native_shape=None):
        labels, overlap = self.masks(row)
        if native_shape is not None and labels.shape[-2:] != native_shape:
            raise ValueError(f"Image and label grids differ for {row['id']}")
        if factor == 2:
            pad = ((0, 0), (0, labels.shape[-2] % 2), (0, labels.shape[-1] % 2))
            labels = np.pad(labels, pad, mode="edge")[..., 1::2, 1::2]
            overlap = np.pad(overlap, pad, mode="edge")[..., 1::2, 1::2]
        return labels, overlap

    def work(self, row, config):
        image = self.image(row)
        opts = config.get("image", {})
        factor = opts.get("downsample", 1)
        rgb = work_image(image, factor, opts.get("clip", True))
        labels, overlap = self.work_masks(row, factor, image.shape[:2])
        return rgb, labels, overlap
