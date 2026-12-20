"""The NestPose command-line interface."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .data import (
    SPLITS,
    Dataset,
    image_files,
    prepare,
    read_image,
    read_mask,
    read_recipe,
    restore_grid,
    work_image,
    write_json,
)
from .infer import (
    BACKBONES,
    FUSIONS,
    MODES,
    Predictor,
    division_components,
    division_scores,
)
from .metrics import (
    aggregate,
    coco_scores,
    evaluate_coco_field,
    evaluate_field,
    holm,
    paired_difference,
    prediction_rles,
)
from .phenotypes import phenotype_rows
from .train import train_base, train_div, train_nfr


def _pairs(items):
    result = {}
    for item in items:
        name, pipe, value = item.partition("=")
        if not pipe or name not in SPLITS or not value:
            raise ValueError("Expected --coco SPLIT=FILE")
        result.setdefault(name, []).append(value)
    return result


def _configured(args, dataset=None):
    config = read_recipe(args.config)
    targets = tuple(config["targets"])
    if dataset is not None and dataset.targets != targets:
        raise ValueError("Config targets and manifest targets differ")
    return config, targets


def _prepare(args):
    targets = args.targets or (
        read_recipe(args.config)["targets"] if args.config else None
    )
    if targets is None:
        raise ValueError("Provide --targets or --config")
    manifest = prepare(
        args.root,
        args.output,
        layout=args.layout,
        targets=targets,
        coco=_pairs(args.coco),
        metadata=args.metadata,
        drop_train_duplicates=args.drop_train_duplicates,
    )
    print(f"{len(manifest['fields'])} fields in {args.output}")
    if excluded := manifest["excluded_duplicate_train_ids"]:
        print(
            f"Excluded {len(excluded)} duplicate training fields: {', '.join(excluded)}"
        )


def _train_base(args):
    data = Dataset(args.manifest)
    config, targets = _configured(args, data)
    if args.target is not None and args.target not in targets:
        raise ValueError(f"Unknown target {args.target}")
    for target in targets if args.target is None else (args.target,):
        print(
            train_base(
                data,
                args.manifest,
                config,
                args.output,
                args.backbone,
                target,
                args.initial,
                torch.device(args.device),
            )
        )


def _train_nfr(args):
    data = Dataset(args.manifest)
    config, _ = _configured(args, data)
    print(
        train_nfr(
            data,
            args.manifest,
            config,
            args.output,
            args.base,
            args.flow_cache,
            torch.device(args.device),
            args.mode,
            args.fusion,
        )
    )


def _train_div(args):
    data = Dataset(args.manifest)
    config, _ = _configured(args, data)
    print(
        train_div(
            data,
            args.manifest,
            config,
            args.output,
            args.encoder_weights,
            torch.device(args.device),
        )
    )


def _save_mask(path, labels, output_format):
    if output_format == "png":
        from PIL import Image

        if labels.max(initial=0) > np.iinfo(np.uint16).max:
            raise ValueError("PNG cannot store >65535 instances. Use TIFF.")
        Image.fromarray(labels.astype(np.uint16)).save(path)
    else:
        import tifffile

        dtype = (
            np.uint16 if labels.max(initial=0) <= np.iinfo(np.uint16).max else np.uint32
        )
        tifffile.imwrite(path, labels.astype(dtype), photometric="minisblack")


def _predict(args):
    data = Dataset(args.manifest) if args.manifest else None
    config, targets = _configured(args, data)
    device = torch.device(args.device)
    if args.pixel_size is not None and (
        not np.isfinite(args.pixel_size) or args.pixel_size <= 0
    ):
        raise ValueError("Pixel size must be positive and finite")
    mode = args.mode or config.get("inference", {}).get("mode", "weighted_fusion")
    predictor = Predictor(args.base, args.decoder, config, targets, mode, device)
    components = None
    if args.division:
        if not args.phenotypes or len(targets) != 2:
            raise ValueError("CanonDiv requires --phenotypes and two targets")
        components = division_components(args.division, args.encoder_weights, device)
    if data is not None:
        images = {row["id"]: data.root / row["image"] for row in data.split(args.split)}
    else:
        selected = args.input
        images = (
            image_files(selected) if selected.is_dir() else {selected.stem: selected}
        )
    if not images:
        raise ValueError("No supported images found")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fields = []
    image_opts = config.get("image", {})
    for index, (identity, path) in enumerate(images.items(), 1):
        image = read_image(path)
        rgb = work_image(
            image, image_opts.get("downsample", 1), image_opts.get("clip", True)
        )
        masks, logits = predictor.predict(rgb)
        division = None
        if components is not None:
            division = division_scores(components, rgb, masks[0], logits[1], device)
        confidence = {}
        native = [restore_grid(mask, image.shape[:2]) for mask in masks]
        from .phenotypes import Instances, instance_regions

        for name, mask, logit in zip(targets, native, logits, strict=True):
            filename = output / f"{identity}.{name}.{args.format}"
            _save_mask(filename, mask, args.format)
            native_logit = restore_grid(logit, image.shape[:2])
            confidence[name] = {
                str(label): float(native_logit[box][support].mean(dtype=np.float64))
                for label, box, support in instance_regions(Instances.from_mask(mask))
            }
        write_json(output / f"{identity}.scores.json", confidence)
        if args.phenotypes:
            fields.extend(
                phenotype_rows(
                    *native,
                    division=division,
                    field=identity,
                    pixel_size=args.pixel_size,
                )
            )
        if index % 50 == 0 or index == len(images):
            print(f"Predicted {index}/{len(images)} fields in {output}", flush=True)
    if args.phenotypes:
        cols = [
            "field",
            "parent_id",
            "area_px",
            "centroid_y",
            "centroid_x",
            "major_axis_px",
            "minor_axis_px",
            "child_ids",
            "child_count",
            "child_area_ratio",
            "child_leaked_pixels",
            "leakage_flag",
            "p_dividing",
        ]
        if args.pixel_size is not None:
            cols.extend(("area_um2", "major_axis_um", "minor_axis_um"))
        with (output / "phenotypes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, cols)
            writer.writeheader()
            writer.writerows(fields)


def _prediction_masks(directory, identity, targets):
    selected = []
    for target in targets:
        matches = [
            directory / f"{identity}.{target}.{ext}" for ext in ("tif", "tiff", "png")
        ]
        paths = [path for path in matches if path.is_file()]
        if len(paths) != 1:
            raise ValueError(
                f"Expected exactly one predicted mask for {identity}/{target} in {directory}"
            )
        selected.append(read_mask(paths[0]))
    return selected


def _rles(masks, targets, confidence=None):
    result = {}
    for target, mask in zip(targets, masks, strict=True):
        rows = prediction_rles(mask)
        scores = confidence.get(target, {}) if confidence is not None else {}
        result[target] = [
            (identity, rle, scores.get(str(identity), score))
            for identity, rle, score in rows
        ]
    return result


def _field_results(data, rows, directory):
    directory = Path(directory)
    fields, coco = {}, []
    for row in rows:
        identity = row["id"]
        truth, _ = data.masks(row)
        pred = _prediction_masks(directory, identity, data.targets)
        base = evaluate_field(truth, pred, data.targets)
        confidence_path = directory / f"{identity}.scores.json"
        scores = (
            json.loads(confidence_path.read_text())
            if confidence_path.exists()
            else None
        )
        pred_rle = _rles(pred, data.targets, scores)
        if data.partial:
            annotations = {
                name: data.coco_instances(row, name) for name in data.targets
            }
            base = evaluate_coco_field(base, annotations, pred_rle, data.targets)
        else:
            annotations = {
                target: [(identity, mask, 0) for identity, mask, _ in instances]
                for target, instances in _rles(truth, data.targets).items()
            }
        fields[identity] = base
        coco.append((identity, truth.shape[-2:], annotations, pred_rle))
    return fields, coco


def _markdown(summary, targets):
    def fmt(value):
        return "—" if value is None else f"{value:.4f}"

    records = [f"# NestPose evaluation · {summary['split']}", ""]
    for scope, values in summary["scopes"].items():
        records.extend(
            (
                f"## {scope} ({values['fields']} fields)",
                "",
                "| Target | AP50 | AP75 | AP90 | PQ | R50 | mSA | Pixel IoU | COCO AP50 | COCO AP75 | COCO mAP |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for target in targets:
            metrics, coco = values["metrics"][target], values["coco"][target]
            cells = [
                metrics[k]
                for k in ("ap50", "ap75", "ap90", "pq", "r50", "msa", "pixel_iou")
            ]
            cells.extend(coco[k] for k in ("ap50", "ap75", "map"))
            records.append("| " + " | ".join([target, *map(fmt, cells)]) + " |")
        topology = values["metrics"][targets[0]]
        records.extend(
            (
                "",
                (
                    f"Border R50 **{fmt(topology['border_r50'])}**, "
                    f"crossing AP75 **{fmt(topology['crossing_ap75'])}**."
                ),
                "",
            )
        )
        if "hierarchy" in values["metrics"]:
            info = values["metrics"]["hierarchy"]
            records.extend(
                (
                    (
                        f"Pairing F1 **{fmt(info['pairing_f1'])}**, leakage **{fmt(info['leakage'])}**, "
                        f"strict multi-child F1 **{fmt(info['strict_multi_f1'])}**."
                    ),
                    "",
                )
            )
    if "paired" in summary:
        records.extend(
            (
                f"## Paired comparisons by {summary['paired_unit']}",
                "",
                "| Endpoint | n | Mean delta | 95% bootstrap CI | Wilcoxon p | Holm p |",
                "| --- | ---: | ---: | --- | ---: | ---: |",
            )
        )
        for endpoint, entry in summary["paired"].items():
            interval = (
                "—" if entry["ci95"] is None else ", ".join(map(fmt, entry["ci95"]))
            )
            records.append(
                f"| {endpoint} | {entry['n']} | {fmt(entry['delta'])} | {interval} | "
                f"{fmt(entry['wilcoxon_p'])} | {fmt(entry['holm_p'])} |"
            )
    return "\n".join(records) + "\n"


def _evaluate(args):
    data = Dataset(args.manifest)
    rows = data.split(args.split)
    fields, coco = _field_results(data, rows, args.predictions)
    scopes = {"all": list(fields)}
    for row in rows:
        if row.get("pure_manual", False):
            scopes.setdefault("pure_manual", []).append(row["id"])
        if row.get("subset") and row["subset"] not in {"all", "pure_manual"}:
            scopes.setdefault(row["subset"], []).append(row["id"])
    groups = {}
    for scope, ids in scopes.items():
        selected = set(ids)
        groups[scope] = {
            "fields": len(ids),
            "metrics": aggregate(
                [fields[i] for i in ids],
                data.targets,
                pool_recall=not data.partial and len(data.targets) > 1,
            ),
            "coco": coco_scores(
                [entry for entry in coco if entry[0] in selected], data.targets
            ),
        }
    summary = {
        "split": args.split,
        "targets": data.targets,
        "scopes": groups,
        "per_field": fields,
    }
    if args.reference:
        reference, _ = _field_results(data, rows, args.reference)
        endpoints = [
            (target, key)
            for target in data.targets
            for key in ("ap50", "ap75", "ap90", "pq", "r50", "msa", "pixel_iou")
        ]
        endpoints.extend(
            (data.targets[0], key) for key in ("border_r50", "crossing_ap75")
        )
        if len(data.targets) == 2:
            endpoints.extend(
                ("hierarchy", key)
                for key in ("pairing_f1", "leakage", "strict_multi_f1")
            )
        paired = {
            f"{target}.{key}": paired_difference(
                [row[target][key] for row in fields.values()],
                [reference[i][target][key] for i in fields],
                replicates=args.bootstrap,
                groups=[row["group"] for row in rows]
                if args.paired_unit == "group"
                else None,
            )
            for target, key in endpoints
        }
        adjusted = holm({key: row["wilcoxon_p"] for key, row in paired.items()})
        summary["paired_unit"] = args.paired_unit
        summary["paired"] = {
            key: {**row, "holm_p": adjusted[key]} for key, row in paired.items()
        }
    output = Path(args.output)
    write_json(output / "metrics.json", summary)
    (output / "metrics.md").write_text(_markdown(summary, data.targets))
    print(f"Evaluated {len(rows)} fields in {output}")


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parser():
    root = argparse.ArgumentParser(
        prog="nestpose",
        description="Nested parent–child flow-field instance segmentation.",
    )
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = root.add_subparsers(dest="command", required=True)

    def command(name, description, handler):
        sub = commands.add_parser(name, help=description, description=description)
        sub.set_defaults(handler=handler)
        sub.add_argument("--output", required=True, type=Path)
        return sub

    def training(name, description, handler):
        sub = command(name, description, handler)
        sub.add_argument("--manifest", required=True, type=Path)
        sub.add_argument("--config", required=True, type=Path)
        sub.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0")
        return sub

    sub = command(
        "prepare",
        "Prepare a split manifest from paired masks, COCO or single-level masks.",
        _prepare,
    )
    sub.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Split-directory root, or COCO image directory",
    )
    sub.add_argument("--layout", choices=("paired", "coco", "single"), required=True)
    sub.add_argument("--targets", nargs="+", help="Target names in parent, child order")
    sub.add_argument("--config", type=Path, help="Read target names from YAML or JSON")
    sub.add_argument(
        "--coco",
        action="append",
        default=[],
        metavar="SPLIT=FILE",
        help="Repeat for each COCO split",
    )
    sub.add_argument(
        "--metadata",
        type=Path,
        help="JSON mapping field IDs to groups and optional division labels",
    )

    sub.add_argument(
        "--drop-train-duplicates",
        action="store_true",
        help="Exclude training files with duplicate content in validation or test and record the IDs",
    )

    sub = training(
        "train-base",
        "Fine-tune one foundation backbone for one or all targets.",
        _train_base,
    )
    sub.add_argument("--backbone", choices=BACKBONES, required=True)
    sub.add_argument("--target", help="Train all targets when omitted")
    sub.add_argument(
        "--initial", type=Path, help="Official local Cellpose model checkpoint"
    )

    sub = training(
        "train-nfr",
        "Train a nested refiner or calibrate static fusion on validation fields.",
        _train_nfr,
    )
    sub.add_argument("--base", type=Path, help="Directory of trained flow checkpoints")
    sub.add_argument(
        "--flow-cache", type=Path, help="Dense flow cache directory to build or reuse"
    )
    sub.add_argument("--mode", choices=("full", "safe", "gate_only"), default="full")
    sub.add_argument("--fusion", choices=FUSIONS, default="nfr")

    sub = training(
        "train-div",
        "Fit a mother-level classifier over frozen canonical ROI features.",
        _train_div,
    )
    sub.add_argument(
        "--encoder-weights", type=Path, help="Local DINOv3 ViT-L checkpoint"
    )

    sub = command(
        "evaluate",
        "Evaluate native-grid masks and write JSON and Markdown metrics.",
        _evaluate,
    )
    sub.add_argument("--manifest", required=True, type=Path)
    sub.add_argument("--predictions", required=True, type=Path)
    sub.add_argument(
        "--reference",
        type=Path,
        help="Optional comparator predictions for paired tests",
    )
    sub.add_argument("--split", choices=SPLITS, default="test")
    sub.add_argument(
        "--bootstrap",
        type=_positive,
        default=10000,
        help="Number of paired field bootstrap samples",
    )

    sub.add_argument(
        "--paired-unit",
        choices=("field", "group"),
        default="field",
        help="Bootstrap and test fields or acquisition groups",
    )

    sub = command(
        "predict",
        "Predict a single field or directory and optionally export phenotypes.",
        _predict,
    )
    inputs = sub.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Image file or directory")
    inputs.add_argument(
        "--manifest", type=Path, help="Predict one manifest split with its field IDs"
    )
    sub.add_argument(
        "--split", choices=SPLITS, default="test", help="Manifest split to predict"
    )
    sub.add_argument("--config", required=True, type=Path)
    sub.add_argument(
        "--base",
        required=True,
        type=Path,
        action="append",
        help="Repeat for fold ensembling",
    )
    sub.add_argument(
        "--decoder",
        type=Path,
        action="append",
        help="Decoder lock directory, once per fold",
    )
    sub.add_argument(
        "--mode",
        choices=MODES,
        help="Defaults to the configured mode or weighted_fusion",
    )
    sub.add_argument("--format", choices=("tif", "png"), default="tif")
    sub.add_argument("--device", default="cpu")
    sub.add_argument("--phenotypes", action="store_true")
    sub.add_argument("--pixel-size", type=float, help="Micrometres per native pixel")
    sub.add_argument(
        "--division", type=Path, help="Optional CanonDiv division.pt checkpoint"
    )
    sub.add_argument(
        "--encoder-weights", type=Path, help="Local DINOv3 ViT-L checkpoint"
    )
    return root


def main(argv=None):
    interface = parser()
    args = interface.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, TypeError, OSError) as error:
        interface.exit(2, f"nestpose: {error}\n")


if __name__ == "__main__":
    main()
