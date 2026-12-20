"""Train the three FlowRouter mechanism arms against their shared static control."""

import argparse
import copy
import hashlib
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/flow_router"
RUNTIME = ROOT / "outputs/runtime"
if not __package__:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

from benchmarks import cell_metrics as metrics
from benchmarks.external_sota.protocol import (
    CLEAN,
    admit_gpu,
    dump,
    fold_path,
    read_mask,
    save_mask,
    sha256,
)
from benchmarks.external_sota.protocol import GRID as NATIVE
from benchmarks.flow_router_ablation.grid_eval import infer_model, rgb_for
from nestpose.alignment import d4
from nestpose.data import Dataset, read_recipe
from nestpose.flow_router import (
    CrossScaleFlowRouter,
    infer_tiled_flow_router,
    load_flow_router,
    save_flow_router,
)
from nestpose.infer import (
    autocast_on,
    decode,
    geometry_settings,
    load_refiner,
    refine_fields,
)
from nestpose.losses import cellpose_loss
from nestpose.metrics import _hierarchy, _links, _matching, instance_overlap
from nestpose.phenotypes import Instances
from nestpose.train import (
    FlowCache,
    _learning_rate,
    _rng,
    _shuffled,
    _tensor,
    unit_flow_target,
)

DEVICE = torch.device("cuda:0")
STEPS = 600
SNAPSHOTS = (200, 400, 600)
SIDE = 512
BATCH = 4
LR = 3e-4
ARMS = ("static", "gate_only", "residual_only", "full")
TRAINED = ARMS[1:]
CUTOFF = 0.0


def build_arm(weight, arm):
    """Only the residual control needs a frozen pair of gate logits."""
    if arm not in ARMS:
        raise ValueError(f"Unknown ablation arm: {arm}")
    router = CrossScaleFlowRouter(weight, gate_only=arm in ("static", "gate_only"))
    if arm == "residual_only":
        router.out.register_forward_hook(_freeze_gates)
    return router


def _freeze_gates(_module, _inputs, raw):
    return torch.cat((torch.zeros_like(raw[:, :2]), raw[:, 2:]), dim=1)


class FrozenFold:
    """Verify frozen inputs and retain one temporary field pair per fold role."""

    def __init__(self, fold, directory):
        # Only extraction needs the local frozen backbone definitions.
        for path in (Path(__file__).resolve().parent, RUNTIME / "pydeps", CLEAN):
            if str(path) not in sys.path:
                sys.path.append(str(path))
        import nestpose_eval as ne
        from base_fit import BRANCHES

        self.manifest = fold_path(fold)
        self.data = Dataset(self.manifest)
        self.rows = {s: self.data.split(s) for s in ("train", "val", "test")}
        count = (26, 6, 11) if fold < 4 else (27, 6, 10)
        if tuple(map(len, self.rows.values())) != count:
            raise ValueError(f"Unexpected split sizes for Fold {fold}")
        self.model_root = CLEAN / "weights" / f"fold-{fold}"
        cross_path = self.model_root / "nfr/cross_selection.json"
        full_path = self.model_root / "nfr/full/decoder.json"
        cross = read_recipe(cross_path)
        locked = read_recipe(full_path)
        self.weight = float(cross["choice"]["native_weight"])
        self.coarse_cutoff = float(locked["thresholds"][0])
        self.models = ne.FoldModels(fold, BRANCHES)
        del self.models.models["cpdino_native", "chloroplast"]
        self.native_cfg = self.models.config["cpdino_native"]
        self.half_cfg = self.models.config["sam_half"]
        self.native_cutoff = float(self.models.thresholds("cpdino_native")[0])
        digest = sha256(self.manifest)
        if (
            not cross["choice"]["cell_threshold"] == CUTOFF
            or cross["manifest_sha256"] != digest
            or locked["manifest_sha256"] != digest
            or locked != cross["nfr"]["full"]
            or locked["fit_split"] != "val"
            or locked["geometry"] != geometry_settings(self.half_cfg)
            or locked["validation_ids"] != [r["id"] for r in self.rows["val"]]
            or cross["val_ids"] != [r["id"] for r in self.rows["val"]]
            or cross["train_ids"] != [r["id"] for r in self.rows["train"]]
            or cross["source_checkpoints"]
            != {
                "/".join(k): r["checkpoint_sha256"]
                for k, r in self.models.locks.items()
            }
        ):
            raise ValueError(f"Unmatched fold sources for Fold {fold}")
        self.refiner = load_refiner(full_path.parent, locked, DEVICE)
        self.coarse_cache = FlowCache(
            self.model_root / "nfr/flows",
            self.manifest,
            self.half_cfg,
            self.data,
            None,
        )
        if self.coarse_cache.description["base_sha256"] != locked["base_sha256"]:
            raise ValueError(
                "Half-scale source checkpoints differ from the NFR Full lock"
            )
        self.child_dir = CLEAN / "predictions/cross_scale" / f"fold-{fold}"
        child_receipt = self.child_dir / "prediction.json"
        self.child_lock = read_recipe(child_receipt)
        if (
            self.child_lock["test_ids"] != [r["id"] for r in self.rows["test"]]
            or self.child_lock["manifest_sha256"] != digest
            or self.child_lock["D4_averages"] != 1
            or self.child_lock["validation_lock_sha256"] != sha256(cross_path)
        ):
            raise ValueError("Archived single-view child roster differs from fold")
        self.provenance = {
            "manifest_sha256": digest,
            "full_decoder_sha256": sha256(full_path),
            "full_refiner_sha256": locked["refiner_sha256"],
            "cross_selection_sha256": sha256(cross_path),
            "frozen_sources": cross["source_checkpoints"],
            "native_config_sha256": sha256(RUNTIME / "configs/ds1.yaml"),
            "half_config_sha256": sha256(RUNTIME / "configs/ds2.yaml"),
            "static_weight": self.weight,
            "native_threshold": self.native_cutoff,
            "coarse_threshold": self.coarse_cutoff,
            "archived_mode": cross["choice"]["nfr"],
            "coarse_mode": "full",
            "cutoff": CUTOFF,
            "native_decoder": self.native_cfg["decoder"],
            "child_receipt_sha256": sha256(child_receipt),
        }
        self.cache = directory / "shared_fields"
        self.cache.mkdir(exist_ok=True)
        receipt = self.cache / "sources.json"
        if receipt.is_file() and read_recipe(receipt) != self.provenance:
            raise ValueError("Temporary field cache was built from different sources")
        dump(receipt, self.provenance)

    def child(self, row):
        path = self.child_dir / f"{row['id']}.chloroplast.png"
        expected = self.child_lock["files_sha256"][path.name]
        if sha256(path) != expected:
            raise ValueError(f"Fixed-child digest mismatch: {path}")
        return Instances.from_mask(read_mask(path)), expected

    def fields(self, row):
        import nestpose_eval as ne

        identity = row["id"]
        path = self.cache / f"{row['split']}.{identity}.npy"
        if not path.is_file():
            if sha256(row["image"]) != row["work_image_sha256"]:
                raise ValueError(f"Image digest mismatch: {identity}")
            high = rgb_for(self.data, row, self.native_cfg)
            native = infer_model(
                self.models.models["cpdino_native", "cell"],
                high,
                self.native_cfg,
                DEVICE,
            )[0]
            native = ne.centered(native, self.native_cutoff)
            if row["split"] == "test":
                half = rgb_for(self.data, row, self.half_cfg)
                coarse_inputs = self.models.coarse(half)
                half_gray = ne.coarse_gray(half)
            else:
                coarse_inputs, half_gray = self.coarse_cache.read(row)
            coarse = refine_fields(
                self.refiner, coarse_inputs, half_gray, self.half_cfg, DEVICE
            )[0]
            coarse = ne.centered(ne.promote_field(coarse), self.coarse_cutoff)
            gray = high.mean(0).astype(np.float32)
            gray = (gray - gray.mean()) / max(float(gray.std()), 1e-4)
            fields = np.concatenate((native, coarse, gray[None]), axis=0).astype(
                np.float32
            )
            if fields.shape != (7, *NATIVE) or not np.isfinite(fields).all():
                raise ValueError(f"Invalid extracted fields: {identity}")
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, fields, allow_pickle=False)
            tmp.replace(path)
            print(f"Extracted {row['split']} fields {identity}", flush=True)
        arrays = np.load(path, mmap_mode="r", allow_pickle=False)
        if arrays.shape != (7, *NATIVE) or arrays.dtype != np.float32:
            raise ValueError(f"Invalid cached fields: {path}")
        return arrays


def predict_fields(router, field, gates=False):
    output = infer_tiled_flow_router(
        router, field[:3], field[3:6], field[6], side=SIDE, return_gates=gates
    )
    return np.concatenate(output) if gates else output


def cell_mask(fields, cfg):
    labels = decode(fields[:3].copy(), CUTOFF, DEVICE, cfg["decoder"])
    if labels.shape != NATIVE or labels.min() < 0 or labels.max() > 65535:
        raise ValueError("Router decoder produced an invalid uint16 label image")
    return labels


def batch_for(order, rng, bank, draws):
    crops = []
    for _ in range(BATCH):
        identity = next(order)["id"]
        field, target, fg = bank[identity]
        height, width = field.shape[-2:]
        if fg.size and rng.random() < 0.85:
            cy, cx = divmod(int(rng.choice(fg)), width)
        else:
            cy, cx = int(rng.integers(height)), int(rng.integers(width))
        y = max(0, min(height - SIDE, cy - SIDE // 2))
        x = max(0, min(width - SIDE, cx - SIDE // 2))
        turns, mirror = int(rng.integers(4)), bool(rng.integers(2))
        draws.append([identity, y, x, turns, mirror])
        patch = field[:, y : y + SIDE, x : x + SIDE]
        crops.append(
            np.concatenate(
                (
                    d4(patch[:3], turns, mirror, flow=True),
                    d4(patch[3:6], turns, mirror, flow=True),
                    d4(patch[6:], turns, mirror),
                    d4(
                        target[:, y : y + SIDE, x : x + SIDE].astype(np.float32),
                        turns,
                        mirror,
                        flow=True,
                    ),
                )
            )
        )
    batch = _tensor(np.stack(crops), DEVICE)
    return batch[:, :3], batch[:, 3:6], batch[:, 6:7], batch[:, 7:]


def validation_record(router, role, cfg):
    router.eval()
    records = {
        fid: metrics.score_cell(
            truth, cell_mask(predict_fields(router, field), cfg), crossing
        )
        for fid, field, truth, crossing in role
    }
    agg = metrics.aggregate(records)
    scores = agg["full_field"]
    return {
        **scores,
        "objective": scores["pq"] + 0.5 * scores["ap75"] + 0.25 * scores["ap90"],
    }


def fit_arms(fold, data, routers, work):
    bank = {}
    for row in data.rows["train"]:
        field = data.fields(row)
        labels = read_mask(row["masks"]["cell"])
        if sha256(row["masks"]["cell"]) != row["mask_sha256"]["cell"]:
            raise ValueError(f"Train cell digest mismatch: {row['id']}")
        bank[row["id"]] = (
            field,
            unit_flow_target(labels, DEVICE).astype(np.float16),
            np.flatnonzero(labels),
        )
    val = []
    for row in data.rows["val"]:
        truth = metrics.cell_truth(row)
        val.append(
            (
                row["id"],
                data.fields(row),
                truth,
                np.isin(truth.ids, metrics.crossing_ids(truth, 1)),
            )
        )
    field = val[0][1]
    static = predict_fields(routers["static"], field, gates=True)
    expected = data.weight * field[:3] + (1.0 - data.weight) * field[3:6]
    max_error = float(np.abs(static[:3] - expected).max())
    gate_error = float(np.abs(static[3:] - data.weight).max())
    if max_error > 1e-5 or gate_error > 1e-6:
        raise ValueError(f"Zero-head mismatch: field {max_error}, gates {gate_error}")
    equal_mask = np.array_equal(
        cell_mask(static, data.native_cfg), cell_mask(expected, data.native_cfg)
    )
    if not equal_mask:
        raise ValueError(
            "Zero-head and analytic static masks differ on the identity check"
        )
    print(
        f"Zero-head static equivalence verified, max error {max_error:.3g}", flush=True
    )

    for arm in TRAINED:
        if not torch.equal(routers[arm].out.weight, routers["static"].out.weight):
            raise ValueError("Heads differ at initialization")
    initial = validation_record(routers["static"], val, data.native_cfg)
    history = {m: [{"step": 0, **initial}] for m in ARMS}
    best = {m: (0, initial["objective"]) for m in ARMS}
    snapshots = {m: copy.deepcopy(routers[m].state_dict()) for m in TRAINED}
    opts = {
        m: torch.optim.AdamW(routers[m].parameters(), lr=LR, weight_decay=1e-4)
        for m in TRAINED
    }
    seed = 20261214 + fold
    rng = _rng({"seed": seed})
    order = _shuffled(data.rows["train"], rng)
    draws = []
    for step in range(1, STEPS + 1):
        native, coarse, gray, target = batch_for(order, rng, bank, draws)
        step_loss = {}
        for arm in TRAINED:
            router, optimizer = routers[arm], opts[arm]
            router.train()
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = LR * _learning_rate(step, STEPS, 50)
            with autocast_on(DEVICE):
                prediction = router(native, coarse, gray)
            loss = cellpose_loss(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                router.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
            step_loss[arm] = float(loss.detach())
        if step % 100 == 0:
            print(f"Shared batch {step}/{STEPS} {step_loss}", flush=True)
        if step in SNAPSHOTS:
            for arm in TRAINED:
                record = validation_record(routers[arm], val, data.native_cfg)
                history[arm].append({"step": step, **record})
                if record["objective"] > best[arm][1]:
                    best[arm] = (step, record["objective"])
                    snapshots[arm] = copy.deepcopy(routers[arm].state_dict())
                print(
                    f"Validation step {step} {arm} PQ={record['pq']:.4f} AP90={record['ap90']:.4f}",
                    flush=True,
                )

    checkpoints = {}
    for arm in TRAINED:
        path = work / f"{arm}_best.pt"
        routers[arm].load_state_dict(snapshots[arm])
        save_flow_router(path, routers[arm], data.provenance["manifest_sha256"])
        checkpoints[arm] = sha256(path)
    return {
        "train_ids": [r["id"] for r in data.rows["train"]],
        "val_ids": [r["id"] for r in data.rows["val"]],
        "source": data.provenance,
        "seed": seed,
        "updates_per_trainable_arm": STEPS,
        "batch_size": BATCH,
        "crop_side": SIDE,
        "shared_draws_sha256": hashlib.sha256(repr(draws).encode()).hexdigest(),
        "shared_draw_count": len(draws),
        "optimizer": "AdamW with 50-step warmup and cosine schedule",
        "peak_lr": LR,
        "validation_objective": "pooled PQ + 0.5 field-mean AP75 + 0.25 field-mean AP90",
        "static_equivalence": {
            "field_max_abs_error": max_error,
            "gate_max_abs_error": gate_error,
            "decoded_mask_identical": equal_mask,
            "field_id": val[0][0],
        },
        "validation": history,
        "best_steps": {k: v[0] for k, v in best.items()},
        "checkpoint_sha256": checkpoints,
    }


def gate_record(alpha, truth, crossing_ids):
    from scipy import ndimage

    foreground = truth > 0
    maximum = ndimage.maximum_filter(truth, size=3)
    minimum = ndimage.minimum_filter(np.where(foreground, truth, maximum), size=3)
    contact = foreground & (maximum != minimum)
    interior = foreground & ~contact & ~np.isin(truth, crossing_ids)
    return {
        name: {
            "sum": float(alpha[mask].sum(dtype=np.float64)),
            "pixels": int(mask.sum()),
        }
        for name, mask in (("interior", interior), ("contact", contact))
    }


def score_test(data, routers, work):
    fields = {m: {} for m in ARMS}
    digests = {m: {} for m in ARMS}
    children = {}
    for arm in ARMS:
        (work / "predictions" / arm).mkdir(parents=True, exist_ok=True)
    for row in data.rows["test"]:
        identity = row["id"]
        field = data.fields(row)
        truth = metrics.cell_truth(row)
        child_truth_path = row["masks"]["chloroplast"]
        if sha256(child_truth_path) != row["mask_sha256"]["chloroplast"]:
            raise ValueError(f"Chloroplast GT digest mismatch: {identity}")
        child_gt = Instances.from_mask(read_mask(child_truth_path))
        crossing_ids = metrics.crossing_ids(truth, 1)
        crossing = np.isin(truth.ids, crossing_ids)
        child, children[identity] = data.child(row)
        gt_links = _links(truth.overlap(child_gt))
        child_match = _matching(instance_overlap(child_gt, child), 0.5)
        for arm, router in routers.items():
            need_gates = arm in ("gate_only", "full")
            output = predict_fields(router, field, gates=need_gates)
            mask = cell_mask(output, data.native_cfg)
            path = work / "predictions" / arm / f"{identity}.cell.png"
            save_mask(path, mask)
            digests[arm][identity] = sha256(path)
            parent = Instances.from_mask(mask)
            record = metrics.score_cell(truth, mask, crossing)
            record["reactor"] = row["reactor"]
            record["hierarchy"] = _hierarchy(
                gt_links,
                _links(parent.overlap(child)),
                (_matching(instance_overlap(truth, parent), 0.5), child_match),
                int(np.count_nonzero((parent.mask == 0) & (child.mask > 0))),
                int(child.areas.sum()),
            )
            if need_gates:
                record["gates"] = gate_record(output[3], truth.mask, crossing_ids)
            fields[arm][identity] = record
        print(f"Scored shared test fields {identity} across all four arms", flush=True)
    return fields, digests, children


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    gpu = admit_gpu()
    out = OUT / "folds" / f"fold-{args.fold}"
    out.mkdir(exist_ok=True)
    result = out / "results.json"
    if result.is_file():
        raise FileExistsError(result)
    data = FrozenFold(args.fold, out)
    torch.manual_seed(20261214 + args.fold)
    routers = {m: build_arm(data.weight, m).to(DEVICE) for m in ARMS}
    initial = routers["static"].state_dict()
    for arm in TRAINED:
        routers[arm].load_state_dict(initial)
    selection_path = out / "validation_selection.json"
    if selection_path.is_file():
        selection = read_recipe(selection_path)
        if selection["source"] != data.provenance:
            raise ValueError("Frozen validation selection uses different source fields")
    else:
        selection = fit_arms(args.fold, data, routers, out)
        dump(selection_path, selection)
    for arm in TRAINED:
        path = out / f"{arm}_best.pt"
        if sha256(path) != selection["checkpoint_sha256"][arm]:
            raise ValueError(f"Invalid checkpoint digest: {path}")
        selected = load_flow_router(
            path,
            data.provenance["manifest_sha256"],
            static_weight=data.weight,
            gate_only=arm == "gate_only",
        )
        routers[arm].load_state_dict(selected.state_dict())
    for router in routers.values():
        router.eval()
    records, digests, children = score_test(data, routers, out)
    dump(
        result,
        {
            "fold": args.fold,
            "fields": records,
            "prediction_sha256": digests,
            "fixed_child_sha256": children,
            "selection_sha256": sha256(selection_path),
            "test_ids": [r["id"] for r in data.rows["test"]],
            "shared_fields_count": len(list(data.cache.glob("*.npy"))),
            "gpu": gpu,
        },
    )


if __name__ == "__main__":
    main()
