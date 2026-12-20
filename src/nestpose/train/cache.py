"""Extract and verify train and validation flow fields."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..data import read_recipe, sha256, work_image, write_json
from ..infer import DenseBackbones, geometry_settings


def extract_flows(data, manifest, config, base_dir, cache, device, *, single=False):
    """Extract only train/validation dense flows in one-entry-per-field caches."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    predictor = DenseBackbones(base_dir, data.targets, config, device, single=single)
    digests = {}
    image_opts = config.get("image", {})

    for role in ("train", "val"):
        rows = data.split(role)
        for index, row in enumerate(rows, 1):
            rgb = work_image(
                data.image(row),
                image_opts.get("downsample", 1),
                image_opts.get("clip", True),
            )
            fields = predictor(rgb, data.targets)
            path = cache / f"{row['id']}.npz"
            with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                np.savez(temporary, flow=fields, gray=rgb.mean(0))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            digests[row["id"]] = sha256(path)
            if index % 50 == 0 or index == len(rows):
                print(f"Dense flows {role} {index}/{len(rows)} in {cache}", flush=True)
    write_json(
        cache / "cache.json",
        {
            "manifest_sha256": sha256(manifest),
            "base_sha256": predictor.digests,
            "geometry": geometry_settings(config),
            "fields": digests,
        },
    )


class FlowCache:
    def __init__(self, path, manifest, config, data, base_dir, *, single=False):
        self.path = Path(path)
        self.description = read_recipe(self.path / "cache.json")
        if self.description["manifest_sha256"] != sha256(manifest) or self.description[
            "geometry"
        ] != geometry_settings(config):
            raise ValueError("Flow cache manifest or geometry mismatch")
        names = (
            config["inference"]["backbones"][:1]
            if single
            else config["inference"]["backbones"]
        )
        expected = {f"{name}-{target}.pt" for name in names for target in data.targets}
        if set(self.description["base_sha256"]) != expected:
            raise ValueError("Flow cache checkpoint roster mismatch")
        if base_dir is not None and any(
            sha256(Path(base_dir) / name) != digest
            for name, digest in self.description["base_sha256"].items()
        ):
            raise ValueError("Flow cache base checkpoint SHA-256 mismatch")
        ids = {row["id"] for split in ("train", "val") for row in data.split(split)}
        if set(self.description["fields"]) != ids:
            raise ValueError(
                "Flow cache must contain exactly the train and validation IDs"
            )
        self.verified = set()
        self.shape = (len(data.targets), len(names), 3)

    def read(self, row):
        identity = row["id"]
        path = self.path / f"{identity}.npz"
        if identity not in self.verified:
            if sha256(path) != self.description["fields"][identity]:
                raise ValueError(f"Flow cache SHA-256 mismatch: {path}")
            self.verified.add(identity)
        with np.load(path, allow_pickle=False) as stream:
            flow, gray = (
                stream[key].astype(np.float32, copy=False) for key in ("flow", "gray")
            )
        if (
            gray.ndim != 2
            or flow.shape != (*self.shape, *gray.shape)
            or not (np.isfinite(flow).all() and np.isfinite(gray).all())
        ):
            raise ValueError(f"Expected finite aligned flow and gray arrays: {path}")
        return flow, gray
