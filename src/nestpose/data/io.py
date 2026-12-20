"""Recipes, digests and native-grid image I/O."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def read_recipe(path):
    path = Path(path)
    content = path.read_text()
    if path.suffix.lower() == ".json":
        config = json.loads(content)
    else:
        import yaml

        config = yaml.safe_load(content)
    if not isinstance(config, dict):
        raise TypeError("Expected a configuration mapping")
    # Normalize stored v1 recipes in memory. Their SHA-256 binds the original bytes.
    modes = {"cw_peff": "weighted_fusion", "peff": "linear_fusion"}
    inference = config.get("inference")
    if isinstance(inference, dict) and inference.get("mode") in modes:
        inference["mode"] = modes[inference["mode"]]
    if "fit_split" in config and config.get("fusion") in modes:
        config["fusion"] = modes[config["fusion"]]
    return config


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def image_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Expected an image directory: {directory}")
    found = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem in found:
            raise ValueError(f"Duplicate image stem {path.stem} in {directory}")
        found[path.stem] = path
    return found


def read_image(path):
    with Image.open(path) as image:
        values = np.array(image)
        if values.ndim == 2 and image.mode != "P":
            return np.repeat(values[..., None], 3, axis=-1)
        return np.array(image.convert("RGB"))


def read_mask(path):
    if Path(path).suffix.lower() in {".tif", ".tiff"}:
        import tifffile

        labels = tifffile.imread(path)
    else:
        with Image.open(path) as image:
            labels = np.array(image)
    if labels.ndim != 2 or labels.dtype.kind not in "iub" or (labels < 0).any():
        raise ValueError(f"Expected a nonnegative integer instance mask: {path}")
    if labels.max(initial=0) > np.iinfo(np.uint32).max:
        raise ValueError(f"Instance ID exceeds uint32: {path}")
    return labels.astype(np.uint32, copy=False)


def work_image(image, downsample=1, clip=True):
    values = image.astype(np.float32)
    if downsample == 2:
        height, width = values.shape[:2]
        if height % 2 or width % 2:
            values = np.pad(
                values, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge"
            )
        h, w = values.shape[:2]
        values = values.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    elif downsample != 1:
        raise ValueError("downsample must be 1 or 2")
    if not np.isfinite(values).all():
        raise ValueError("Image contains nonfinite pixels")
    low, high = np.percentile(values, (1, 99), axis=(0, 1)).astype(np.float32)
    span = high - low
    rgb = np.divide(
        values - low,
        span,
        out=np.zeros_like(values),
        where=span > (1e-6 if clip else 1e-3),
    )
    return np.ascontiguousarray(np.moveaxis(np.clip(rgb, 0, 1) if clip else rgb, -1, 0))


def restore_grid(array, shape):
    if array.shape[-2:] == tuple(shape):
        return array
    return array.repeat(2, axis=-2).repeat(2, axis=-1)[..., : shape[0], : shape[1]]
