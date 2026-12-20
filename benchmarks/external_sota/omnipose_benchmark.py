"""Fine-tune official Omnipose distance-field weights on diatom cell instances."""

import json
import warnings
from importlib.metadata import version

import cv2
import numpy as np
import torch

if __package__:
    from . import protocol
else:
    import protocol


SCALES = {0.25: "quarter", 0.5: "half"}


def parse_args(argv=None):
    parser = protocol.argument_parser(__doc__)
    parser.add_argument(
        "--scale",
        type=float,
        choices=SCALES,
        default=0.25,
        help="Fraction of native height and width (default 0.25)",
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Fit or replay an isolated validation pilot without test images",
    )
    parser.add_argument(
        "--compare-quarter",
        action="store_true",
        help="Compare the half-scale pilot with the locked quarter-scale fit",
    )
    args = parser.parse_args(argv)
    if args.compare_quarter and not (args.val_only and args.scale == 0.5):
        parser.error("--compare-quarter requires --scale 0.5 --val-only")
    if args.val_only and args.stage != "fit":
        parser.error("--val-only requires the fit stage")
    protocol.check_args(parser, args)
    return args


class OmniposeBaseline:
    """Retain the pretrained network, Omnipose flow targets and decoder."""

    name = "omnipose"
    side = 192
    batch = 4
    snapshots = (400, 1100, 2200)
    grid = (
        {"mask_threshold": 0.0, "flow_threshold": 0.0},
        {"mask_threshold": -1.0, "flow_threshold": 0.0},
        {"mask_threshold": -2.0, "flow_threshold": 0.0},
        {"mask_threshold": 0.0, "flow_threshold": 0.4},
        {"mask_threshold": -1.0, "flow_threshold": 0.4},
        {"mask_threshold": -1.0, "flow_threshold": 0.0, "cluster": True},
        {"mask_threshold": -1.0, "flow_threshold": 0.0, "cluster": True, "eps": 2.25},
    )

    def __init__(self, weights, scale=0.25):
        self.scale_name = SCALES[scale]
        self.model_grid = tuple(int(size * scale) for size in protocol.GRID)
        if scale == 0.5:
            self.name = "omnipose_halfscale"
        self.weights = weights
        self.device = torch.device("cuda:0")
        self.spec = {
            "upstream": f"omnipose {version('omnipose')}",
            "initial_model": "bact_phase_omni",
            "optimizer": "RAdam",
            "learning_rate": 0.001,
            "weight_decay": 0.00001,
            "loss": "official Omnipose distance, gradient, boundary and affinity losses",
            "input_scale": scale,
            "boundary_criterion": "BCEWithLogitsLoss for the v1.1.4 raw boundary channel",
            "normalization_percentiles": [1, 99],
            "input_channels": "grayscale and zero",
            "resize_labels": "nearest-exact",
            "inference": f"whole {self.scale_name}-scale field with the training normalization",
            "symmetry_regularizer_weight": 0,
        }

    def initialize(self):
        from cellpose_omni.models import CellposeModel
        from omnipose import core

        self.core = core
        warnings.filterwarnings(
            "ignore",
            message="Parameter `area_threshold` is deprecated.*",
            category=FutureWarning,
            module=r"omnipose\.core",
        )
        checkpoint = torch.load(self.weights, map_location="cpu", weights_only=True)
        self.model = CellposeModel(
            gpu=True, device=self.device, nchan=2, nclasses=3, omni=True, net_avg=False
        )
        self.model.net.module.load_state_dict(checkpoint, strict=True)
        self.model._set_criterion()
        # The release passes raw boundary logits to its probability BCE criterion.
        self.model.BCELoss = torch.nn.BCEWithLogitsLoss()
        self.model.batch_size = 4
        return self.model.net

    def optimizer(self):
        return torch.optim.RAdam(
            self.model.net.parameters(), lr=0.001, weight_decay=0.00001
        )

    def prepare(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None]
        gray = cv2.resize(
            protocol.normalize(gray, 1.0),
            self.model_grid[::-1],
            interpolation=cv2.INTER_AREA,
        )
        return np.stack((gray, np.zeros_like(gray)), axis=-1)

    def training_loss(self, images, masks):
        with torch.no_grad():
            generated = self.core.masks_to_flows_batch(
                masks, links=[None] * len(masks), device=self.device, omni=True, dim=2
            )
            mask, boundary, distance, flow = (
                torch.stack([value[(Ellipsis,) + region] for region in generated[4]])
                for value in generated[:4]
            )
            targets = self.core.batch_labels(
                mask,
                boundary,
                distance,
                flow,
                (self.side, self.side),
                dim=2,
                nclasses=4,
                device=self.device,
            )
        x = torch.from_numpy(images).to(self.device)
        # The pretrained auxiliary channel is empty throughout training and inference.
        x[:, 1].zero_()
        loss, _ = self.model.loss_fn(targets, self.model.net(x)[0], ext_loss=[])
        return loss

    def dense(self, image):
        field, _ = self.model._run_net(
            image,
            normalize=False,
            augment=False,
            tile=False,
        )
        if field.shape[-1] != 4 or not np.isfinite(field).all():
            raise ValueError("Invalid Omnipose distance or flow field")
        return np.ascontiguousarray(field.transpose(2, 0, 1))

    def decode(self, field, params):
        mask = self.core.compute_masks(
            field[:2].copy(),
            field[2].copy(),
            bd=field[3].copy(),
            omni=True,
            nclasses=4,
            dim=2,
            use_gpu=True,
            device=self.device,
            min_size=15,
            **params,
        )[0]
        if mask.max(initial=0) > 65535:
            raise ValueError("Omnipose mask exceeds the uint16 label range")
        return cv2.resize(
            mask.astype(np.uint16),
            protocol.GRID[::-1],
            interpolation=cv2.INTER_NEAREST_EXACT,
        )


def dense_preservation(model, image):
    """Check the tensor entering the actual network, including padding."""
    seen = 0

    def inspect_input(_module, args):
        nonlocal seen
        x = args[0][0].detach().cpu().numpy()
        if np.any(x[1]):
            raise ValueError("The network auxiliary channel must remain zero")
        rh, rw = image.shape[:2]
        dy = (x.shape[1] - rh) // 2
        dx = (x.shape[2] - rw) // 2
        if not np.array_equal(x[0, dy : dy + rh, dx : dx + rw], image[..., 0]):
            raise ValueError("The network input was rescaled or displaced")
        seen += 1

    handle = model.model.net.module.register_forward_pre_hook(inspect_input)
    try:
        model.dense(image)
    finally:
        handle.remove()
    if seen != 1:
        raise ValueError(f"Expected one whole-field network call, saw {seen}")
    return {
        "whole_field_calls": seen,
        "image_grid": list(image.shape[:2]),
        "input_intensity_bit_equal": True,
        "auxiliary_channel_all_zero": True,
    }


@torch.no_grad()
def replay(adapter, directory, selection, validation):
    """Reproduce the locked scores and count splits and merges at native scale."""
    from nestpose.metrics import mutual_support
    from nestpose.phenotypes import Instances

    model = adapter.initialize()
    model.load_state_dict(
        torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    fields = {}
    for row in validation:
        image = adapter.prepare(protocol.load_image(row))
        truth = Instances.from_mask(protocol.load_truth(row))
        mask = adapter.decode(adapter.dense(image), selection["chosen"]["parameters"])
        pred = Instances.from_mask(mask)
        intersection = truth.overlap(pred)
        support = mutual_support(truth, pred, intersection)
        fields[row["id"]] = {
            **protocol.validation_scores(truth, mask),
            "split_gt_instances": int((support.sum(axis=1) >= 2).sum()),
            "merged_pred_instances": int((support.sum(axis=0) >= 2).sum()),
            "n_gt": len(truth.ids),
            "n_pred": len(pred.ids),
        }
    report = {
        "model_grid": list(adapter.model_grid),
        "fields": fields,
        "selection": selection["chosen"],
        "checkpoint_step": selection["checkpoint_step"],
        "checkpoint_sha256": selection["checkpoint_sha256"],
    }
    for key in ("pq", "ap75", "ap90"):
        report[key] = float(np.mean([row[key] for row in fields.values()]))
        if not np.isclose(report[key], selection["chosen"][key], rtol=0, atol=1e-8):
            raise RuntimeError(
                f"{adapter.name} replay mismatches its locked validation {key}"
            )
    for key in ("split_gt_instances", "merged_pred_instances", "n_gt", "n_pred"):
        report[key] = sum(row[key] for row in fields.values())
    return report


def validation_pilot(adapter, args):
    fold = args.fold
    splits = protocol.fold_splits(fold)
    training, validation = splits["train"], splits["val"]
    if args.compare_quarter:
        quarter = OmniposeBaseline(args.weights)
        reference = protocol.OUT / "weights/omnipose" / f"fold-{fold}"
        locked = protocol.read_selection(quarter, reference, fold, splits)

    gpu = protocol.setup_device()
    directory = (
        protocol.OUT
        / "pilots"
        / f"omnipose-corrected-{adapter.scale_name}scale-fold-{fold}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    preservation = directory / "input_preservation.json"
    if not (directory / "selection.json").is_file():
        adapter.initialize()
        image = adapter.prepare(protocol.load_image(validation[0]))
        protocol.dump(preservation, dense_preservation(adapter, image))
        protocol.fit(adapter, training, validation, directory, fold, False, gpu)
    selected = protocol.read_selection(adapter, directory, fold, splits)
    report = replay(adapter, directory, selected, validation)
    payload = {
        "fold": fold,
        "fit_split": "train",
        "selection_split": "val",
        "test_fields_accessed": 0,
        "manifest_sha256": selected["manifest_sha256"],
        "pretrained_sha256": selected["initial_sha256"],
        "train_ids": selected["train_ids"],
        "val_ids": selected["val_ids"],
        "scoring_grid": list(protocol.GRID),
        "selection": selected["selection"],
        "topology": "10% mutual support. Splits count GT with multiple predictions and merges count predictions with multiple GT.",
        "input_preservation": json.loads(preservation.read_text()),
        f"{adapter.scale_name}_scale": report,
        "gpu": gpu,
    }
    destination = directory / "validation.json"
    if args.compare_quarter:
        baseline = replay(quarter, reference, locked, validation)
        payload["quarter_scale"] = baseline
        payload["half_minus_quarter"] = {
            key: report[key] - baseline[key]
            for key in ("pq", "ap90", "split_gt_instances", "merged_pred_instances")
        }
        if fold == 1:
            destination = protocol.OUT / "omnipose_halfscale_pilot.json"
        else:
            destination = directory / "comparison.json"
    protocol.dump(destination, payload)
    print("Validation results", destination, flush=True)


def main(argv=None):
    args = parse_args(argv)
    adapter = OmniposeBaseline(args.weights, args.scale)
    if args.val_only:
        validation_pilot(adapter, args)
    else:
        protocol.run_stage(adapter, args)


if __name__ == "__main__":
    main()
