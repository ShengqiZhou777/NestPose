"""Predict evidence and choose an orientation without access to annotations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from evaluate import seam
from fit import DEVICE
from fit_modules import SEEDS, infer_batch, restore, scores
from fit_priors import predict as old_predict
from geometry import Parent, features, partition
from labels import RECIPE
from survey import OUT

from nestpose.data import read_recipe

ANGLES = (0, 45, 90, 135)


@dataclass(frozen=True)
class Routing:
    gates: dict[str, np.ndarray]
    previous: np.ndarray
    angles: np.ndarray
    directions: np.ndarray
    heat: np.ndarray
    control: np.ndarray | None = None

    def split(
        self, item: Parent, i: int, method: str, seed: int = 0
    ) -> np.ndarray | None:
        if method == "old":
            code = self.previous[seed, i]
        elif method == "routed":
            k = int(self.angles[0, i].argmax()) if seed == 0 else 3 + seed
            code = self.directions[k, i]
        elif method == "coupled":
            return self.coupled(item, i)[1]
        else:
            code = self.directions[ANGLES.index(int(method)), i]
        return partition(item, np.unpackbits(code, axis=-1).astype(bool))

    def coupled(self, item: Parent, i: int) -> tuple[int, np.ndarray | None]:
        candidate = item.candidate
        prior = self.angles[0, i]
        best = int(prior.argmax())
        cut = self.split(item, i, "routed")
        weights = np.zeros(len(ANGLES))
        options = []
        for k, angle in enumerate(ANGLES):
            piece = self.split(item, i, str(angle))
            options.append(piece)
            if piece is None:
                continue
            near = seam(piece, candidate.support & ~piece)
            view = candidate.frame.forward(near, order=0)
            if view.any():
                weights[k] = prior[k] * (0.05 + float(self.heat[i][view].mean()) / 255)
        if weights.any():
            best = int(weights.argmax())
            cut = options[best]
        return ANGLES[best], cut

    def plan(
        self,
        items: list[Parent],
        gate: str,
        method: str,
        thresholds: dict,
        seed: int = 0,
        chosen: set[int] | None = None,
    ) -> dict[int, np.ndarray]:
        cuts = {}
        for i, p in enumerate(items):
            if not p.can_edit or p.second_id is not None:
                continue
            mid = p.candidate.parent_id
            if chosen is not None:
                if mid not in chosen:
                    continue
            elif self.gates[gate][seed, i] < thresholds[gate][seed]:
                continue
            cut = self.split(p, i, method, seed)
            if cut is not None:
                cuts[mid] = cut
        return cuts


def read_scores(run: Path, role: str, source: str) -> dict:
    stem = f"{role}_{source}"
    dest = run if stem == "train_full119" else run / "inference"
    with np.load(OUT / f"fit/{stem}_adaptive.npz", allow_pickle=False) as z:
        old = dict(z)
    new = {}
    for mode in ("evidence", "direction", "pooled"):
        with np.load(dest / f"{stem}_{mode}.npz", allow_pickle=False) as z:
            if any(not np.array_equal(old[k], z[k]) for k in ("ids", "field")):
                raise ValueError("Mismatched prediction IDs")
            new[mode] = (z["score"], z["output"])
    gate = scores(old["prob"], new["evidence"][0], new["pooled"][0])
    result = {}
    for field in np.unique(old["field"]):
        ix = np.flatnonzero(old["field"] == field)
        result[str(field)] = (
            old["ids"][ix],
            Routing(
                {k: v[:, ix] for k, v in gate.items()},
                old["part"][:, ix],
                new["direction"][0][:, ix],
                new["direction"][1][:, ix],
                new["evidence"][1][ix],
                new["pooled"][1][ix],
            ),
        )
    return result


@torch.inference_mode()
def live(items: list[Parent], rgb: np.ndarray, run: Path, prior: Path) -> Routing:
    if read_recipe(run / "run.json")["recipe"] != RECIPE:
        raise ValueError("Configuration mismatch")
    x, ctx = zip(*(features(item, rgb) for item in items), strict=True)
    data = {
        "x": torch.as_tensor(np.asarray(x), device=DEVICE, dtype=torch.float16),
        "context": torch.as_tensor(np.asarray(ctx), device=DEVICE),
    }
    # Keep BF16 kernel shapes constant even for the last, partial field batch.
    n = len(items)
    extra = -n % 96
    if extra:
        data = {
            k: torch.cat((v, v[-1:].expand(extra, *v.shape[1:])))
            for k, v in data.items()
        }
    old, previous = old_predict(
        [prior / f"adaptive-0-{s}.pt" for s in SEEDS],
        data,
        torch.arange(n + extra, device=DEVICE),
    )

    def forward(mode):
        models = [restore(run, mode, 0, s, study=False) for s in SEEDS]
        batches = [infer_batch(models, x, mode) for x in data["x"].split(96)]
        probs, dense = zip(*batches, strict=True)
        return np.concatenate(probs, axis=1), np.concatenate(
            dense, axis=1 if mode == "direction" else 0
        )

    evidence, heat = forward("evidence")
    angles, cuts = forward("direction")
    return Routing(
        {
            k: v[:, :n]
            for k, v in scores(old, evidence, evidence).items()
            if k != "no_pixel_loss"
        },
        previous[:, :n],
        angles[:, :n],
        cuts[:, :n],
        heat[:n],
    )
