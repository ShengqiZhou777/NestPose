"""Frozen NestPose cell benchmark metadata, data access and model selection."""

import argparse
import hashlib
import json
import os
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "outputs/clean_benchmark"
OUT = ROOT / "outputs/external_sota"
GRID = (1824, 2720)
FOLDS = (1, 2, 3, 4)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fold_path(fold):
    return CLEAN / "folds" / f"fold-{fold}.json"


def fold_splits(fold):
    rows = json.loads(fold_path(fold).read_text())["fields"]
    splits = {
        split: [r for r in rows if r["split"] == split]
        for split in ("train", "val", "test")
    }
    expected = (26, 6, 11) if fold < 4 else (27, 6, 10)
    if len(rows) != 43 or tuple(map(len, splits.values())) != expected:
        raise ValueError(f"Invalid fold {fold} split sizes")
    for key in ("id", "work_image_sha256", "orig_image_sha256"):
        for a, b in combinations(splits.values(), 2):
            if {row[key] for row in a} & {row[key] for row in b}:
                raise ValueError(f"Fold {fold} has cross-split {key} overlap")
    if len({row["id"] for row in rows}) != 43:
        raise ValueError(f"Fold {fold} does not contain 43 unique fields")
    return splits


def frozen_protocol():
    splits = {fold: fold_splits(fold) for fold in FOLDS}
    test_ids = Counter(r["id"] for s in splits.values() for r in s["test"])
    if len(test_ids) != 43 or set(test_ids.values()) != {1}:
        raise ValueError("OOF tests must partition the 43 fields")
    for split in splits.values():
        if {r["id"] for rows in split.values() for r in rows} != set(test_ids):
            raise ValueError("Folds use different field rosters")
    return splits


def load_image(row):
    path = Path(row["image"])
    if sha256(path) != row["work_image_sha256"]:
        raise ValueError(f"Image digest mismatch for {row['id']}")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape != (*GRID, 3):
        raise ValueError(f"Unexpected RGB grid {rgb.shape} for {row['id']}")
    return rgb


def load_truth(row, *, allow_test=False):
    if row["split"] == "test" and not allow_test:
        raise ValueError("Cell labels for the test split require scoring mode")
    path = Path(row["masks"]["cell"])
    if sha256(path) != row["mask_sha256"]["cell"]:
        raise ValueError(f"Cell GT digest mismatch for {row['id']}")
    return read_mask(path)


def read_mask(path):
    with Image.open(path) as image:
        if image.mode != "I;16":
            raise ValueError(f"Expected 16-bit labels in {path}, got {image.mode}")
        mask = np.asarray(image)
    if mask.shape != GRID:
        raise ValueError(f"Unexpected label grid {mask.shape} in {path}")
    return mask


def native_mask(labels):
    labels = np.asarray(labels)
    if (
        labels.shape != GRID
        or not np.issubdtype(labels.dtype, np.integer)
        or labels.min() < 0
        or labels.max() > 65535
    ):
        raise ValueError(f"Invalid native prediction {labels.shape}/{labels.dtype}")
    return labels.astype(np.uint16, copy=False)


def save_mask(path, labels):
    tmp = path.with_suffix(".tmp.png")
    Image.fromarray(native_mask(labels)).save(tmp, compress_level=4)
    tmp.replace(path)


def admit_gpu():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.isdecimal() or torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one physical GPU")
    free, total = torch.cuda.mem_get_info(0)
    if free <= 14 * 2**30:
        raise RuntimeError(f"GPU {visible} has only {free / 2**30:.2f} GiB free")
    if total - free > 2 * 2**30:
        raise RuntimeError(
            f"GPU {visible} is already allocated: {(total - free) / 2**30:.2f} GiB used"
        )
    gpu = {
        "physical_id": int(visible),
        "name": torch.cuda.get_device_name(0),
        "free_bytes_at_start": free,
        "total_bytes": total,
        "torch": torch.__version__,
    }
    print("GPU admission", gpu, flush=True)
    return gpu


def normalize(rgb, percentile):
    low, high = np.percentile(
        rgb[::4, ::4], [percentile, 100 - percentile], axis=(0, 1)
    )
    return (rgb.astype(np.float32) - low.astype(np.float32)) / np.maximum(
        high - low, 1e-3
    ).astype(np.float32)


class TrainingCrops:
    """Visit every train field each epoch, with one cell-centred and one random crop."""

    def __init__(self, rows, prepare, side, batch, seed):
        self.side = side
        self.batch = batch
        self.rng = np.random.default_rng(seed)
        self.fields = []
        for row in rows:
            if row["split"] != "train":
                raise ValueError(f"Non-training field {row['id']}")
            image, labels = prepare(load_image(row)), load_truth(row)
            labels = cv2.resize(
                labels, image.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT
            )
            ys, xs = np.where(labels[::4, ::4] > 0)
            self.fields.append((image, labels, 4 * ys, 4 * xs))

    def __iter__(self):
        side = self.side
        pairs = [(i, centered) for i in range(len(self.fields)) for centered in (0, 1)]
        while True:
            self.rng.shuffle(pairs)
            for start in range(0, len(pairs), self.batch):
                crops = []
                for i, centered in pairs[start : start + self.batch]:
                    image, labels, ys, xs = self.fields[i]
                    if centered:
                        point = self.rng.integers(len(ys))
                        jitter = self.rng.integers(-side // 4, side // 4, size=2)
                        y, x = np.clip(
                            np.array([ys[point], xs[point]]) - side // 2 + jitter,
                            0,
                            np.array(labels.shape) - side,
                        )
                    else:
                        y, x = self.rng.integers(0, np.array(labels.shape) - side + 1)
                    rgb = image[y : y + side, x : x + side]
                    mask = labels[y : y + side, x : x + side]
                    turns, flip = self.rng.integers((4, 2))
                    rgb, mask = np.rot90(rgb, turns), np.rot90(mask, turns)
                    if flip:
                        rgb, mask = rgb[:, ::-1], mask[:, ::-1]
                    rgb = rgb * self.rng.uniform(0.85, 1.15) + self.rng.uniform(
                        -0.1, 0.1
                    )
                    crops.append((rgb.transpose(2, 0, 1), mask))
                images, labels = zip(*crops, strict=True)
                yield np.stack(images).astype(np.float32), np.stack(labels)


def validation_scores(truth, pred):
    from nestpose.metrics import instance_overlap, instance_scores
    from nestpose.phenotypes import Instances

    picked = Instances.from_mask(native_mask(pred))
    iou = instance_overlap(truth, picked)
    stats, _ = instance_scores(iou)
    return {key: stats[key] for key in ("pq", "ap75", "ap90")}


def validate(adapter, validation, parameters):
    scores = [{} for _ in parameters]
    for identity, image, truth in validation:
        field = adapter.dense(image)
        for result, params in zip(scores, parameters, strict=True):
            result[identity] = validation_scores(truth, adapter.decode(field, params))
        print(f"Validation {identity}", flush=True)
    return [
        {
            "parameters": params,
            "fields": fields,
            **{
                key: float(np.mean([s[key] for s in fields.values()]))
                for key in ("pq", "ap75", "ap90")
            },
        }
        for params, fields in zip(parameters, scores, strict=True)
    ]


def selection(result):
    return (result["pq"] + 0.5 * result["ap75"] + 0.25 * result["ap90"], result["pq"])


def atomic_weights(path, state):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(adapter, train, val, run, fold, smoke, gpu):
    from nestpose.phenotypes import Instances

    seed = 20261214 + fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = adapter.initialize()
    step_count = 3 if smoke else adapter.snapshots[-1]
    snapshots = {3} if smoke else set(adapter.snapshots)
    train_crops = iter(
        TrainingCrops(
            train[:1] if smoke else train,
            adapter.prepare,
            adapter.side,
            adapter.batch,
            seed,
        )
    )
    if smoke:
        val = val[:1]
    validation = [
        (r["id"], adapter.prepare(load_image(r)), Instances.from_mask(load_truth(r)))
        for r in val
    ]
    optimizer = adapter.optimizer()
    checkpoint = run / "best.pt"
    best, history = None, []
    losses = []
    for step in range(1, step_count + 1):
        model.train()
        images, masks = next(train_crops)
        optimizer.zero_grad(set_to_none=True)
        loss = adapter.training_loss(images, masks)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 10.0, error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or smoke:
            print(f"Step {step}/{step_count} loss={np.mean(losses):.6f}", flush=True)
            losses.clear()
        if step in snapshots:
            model.eval()
            with torch.no_grad():
                original = validate(adapter, validation, (adapter.grid[0],))[0]
            original["step"] = step
            history.append(original)
            print(f"Checkpoint {step} validation PQ={original['pq']:.4f}", flush=True)
            if best is None or selection(original) > selection(best):
                best = original
                atomic_weights(checkpoint, model.state_dict())

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        grid = [best] + (
            validate(adapter, validation, adapter.grid[1:]) if not smoke else []
        )
    chosen = max(grid, key=selection)
    receipt = {
        "method": adapter.name,
        "fold": fold,
        "smoke": smoke,
        "fit_split": "train",
        "selection_split": "val",
        "selection": "maximize mean PQ + 0.5 AP75 + 0.25 AP90; ties use mean PQ",
        "train_ids": [r["id"] for r in (train[:1] if smoke else train)],
        "val_ids": [r["id"] for r in val],
        "manifest_sha256": sha256(fold_path(fold)),
        "train_spec": {
            "seed": seed,
            "side": adapter.side,
            "batch": adapter.batch,
            "steps": step_count,
            **adapter.spec,
        },
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_step": best["step"],
        "initial_sha256": sha256(adapter.weights),
        "checkpoint_validation": history,
        "decoder_validation": grid,
        "chosen": chosen,
        "gpu": gpu,
    }
    if smoke:
        with torch.no_grad():
            labels = adapter.decode(
                adapter.dense(validation[0][1]), chosen["parameters"]
            )
        save_mask(run / f"{val[0]['id']}.cell.png", labels)
    dump(run / "selection.json", receipt)


def read_selection(adapter, run, fold, splits):
    receipt_path = run / "selection.json"
    receipt = json.loads(receipt_path.read_text())
    checkpoint = run / "best.pt"
    if (
        receipt["smoke"]
        or receipt["fit_split"] != "train"
        or receipt["selection_split"] != "val"
        or receipt["train_ids"] != [row["id"] for row in splits["train"]]
        or receipt["val_ids"] != [row["id"] for row in splits["val"]]
        or receipt["method"] != adapter.name
        or receipt["fold"] != fold
        or receipt["manifest_sha256"] != sha256(fold_path(fold))
        or receipt["checkpoint_sha256"] != sha256(checkpoint)
        or receipt["initial_sha256"] != sha256(adapter.weights)
        or any(receipt["train_spec"][k] != v for k, v in adapter.spec.items())
    ):
        raise ValueError(f"Invalid frozen selection in {run}")
    return receipt


def predict(adapter, splits, run, fold):
    receipt_path = run / "selection.json"
    receipt = read_selection(adapter, run, fold, splits)
    checkpoint = run / "best.pt"
    test = splits["test"]
    model = adapter.initialize()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    dest = OUT / "predictions" / adapter.name / f"fold-{fold}"
    dest.mkdir(parents=True, exist_ok=True)
    digests = {}
    with torch.no_grad():
        for i, row in enumerate(test, 1):
            label = adapter.decode(
                adapter.dense(adapter.prepare(load_image(row))),
                receipt["chosen"]["parameters"],
            )
            pred = dest / f"{row['id']}.cell.png"
            save_mask(pred, label)
            if not np.array_equal(read_mask(pred), label):
                raise ValueError(f"PNG round trip failed for {pred}")
            digests[pred.name] = sha256(pred)
            print(f"Predicted {i}/{len(test)} {row['id']}", flush=True)
    dump(
        dest / "prediction.json",
        {
            "method": adapter.name,
            "fold": fold,
            "manifest_sha256": sha256(fold_path(fold)),
            "selection_sha256": sha256(receipt_path),
            "checkpoint_sha256": sha256(checkpoint),
            "native_grid": list(GRID),
            "test_ids": [r["id"] for r in test],
            "files_sha256": digests,
        },
    )


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("stage", choices=("smoke", "fit", "predict"))
    parser.add_argument("--fold", type=int, choices=FOLDS, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    return parser


def check_args(parser, args):
    if args.stage == "smoke" and args.fold != 1:
        parser.error("Run the smoke check on Fold 1")
    if not args.weights.is_file():
        parser.error(f"Missing upstream checkpoint {args.weights}")


def setup_device():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return admit_gpu()


def run(adapter_class):
    parser = argument_parser(adapter_class.__doc__)
    args = parser.parse_args()
    check_args(parser, args)
    run_stage(adapter_class(args.weights), args)


def run_stage(adapter, args):
    gpu = setup_device()
    splits = frozen_protocol()[args.fold]
    smoke = args.stage == "smoke"
    run_dir = (
        OUT / ("smoke" if smoke else "weights") / adapter.name / f"fold-{args.fold}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "predict":
        predict(adapter, splits, run_dir, args.fold)
    else:
        if (run_dir / "selection.json").exists():
            raise FileExistsError(f"Completed selection already exists in {run_dir}")
        fit(adapter, splits["train"], splits["val"], run_dir, args.fold, smoke, gpu)
