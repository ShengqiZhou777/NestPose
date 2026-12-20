"""CPU CLI smoke test with local-only, generated microscopy surrogates."""

import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image

from nestpose.cli import main
from nestpose.data import Dataset, read_mask, read_recipe, sha256
from nestpose.infer import decode
from nestpose.train import unit_flow_target


def test_euler_round_trip_nonempty_instance():
    labels = np.zeros((32, 32), dtype=np.uint16)
    y, x = np.indices(labels.shape)
    labels[(y - 15) ** 2 + (x - 16) ** 2 <= 7**2] = 1
    device = torch.device("cpu")
    field = unit_flow_target(labels, device)
    field[:2] *= 5
    field[2] = field[2] * 8 - 4
    result = decode(
        field, 0.0, device, {"iterations": 40, "min_size": 4, "flow_threshold": 0.4}
    )
    np.testing.assert_array_equal(result > 0, labels > 0)


def test_full_cli_pipeline(tmp_path):
    torch.set_num_threads(1)
    root = tmp_path / "inputs"
    manifest, cfg = tmp_path / "manifest.json", tmp_path / "recipe.json"
    cfg.write_text(
        json.dumps(
            {
                "targets": ["cell", "chloroplast"],
                "seed": 31,
                "base": {
                    "tiny": {
                        "side": 24,
                        "steps": 9,
                        "lr": 0.03,
                        "scale": [1.0, 1.0],
                        "sister_seam": True,
                    }
                },
                "nfr": {"side": 24, "steps": 2, "batch_size": 1, "validate_every": 1},
                "inference": {
                    "mode": "weighted_fusion",
                    "backbones": ["tiny", "tiny"],
                    "weights": [0.7, 0.6],
                    "thresholds": [0.0, 0.0],
                    "border": 4,
                },
                "calibration": {
                    "threshold_grid": [-0.25, 0.0],
                    "gamma_grid": [0.0, 0.5],
                },
                "decoder": {"iterations": 18, "min_size": 4, "flow_threshold": 0.0},
                "division": {
                    "encoder": "tiny",
                    "min_area": 12,
                    "epochs": 2,
                    "hidden": 16,
                },
            }
        )
    )
    metadata = tmp_path / "metadata.json"
    details = {}
    for i, split in enumerate(("train", "val", "test")):
        for j in range(2):
            stem = f"{split}_{j}"
            h, w = 29, 32
            y, x = np.indices((h, w))
            cells = np.zeros((h, w), np.uint16)
            first = (y - 7 - i) ** 2 + (x - 8 - j) ** 2 < 36
            second = (y - 20) ** 2 / 25 + (x - 20 - j) ** 2 / 49 < 1
            cells[first], cells[second] = 5, 19
            children = np.zeros_like(cells)
            children[(y - 7 - i) ** 2 + (x - 8 - j) ** 2 < 10] = 7
            children[(y - 20) ** 2 + (x - 17 - j) ** 2 <= 4] = 23
            children[(y - 20) ** 2 + (x - 23 - j) ** 2 <= 4] = 32
            noise = np.random.default_rng(i * 2 + j).integers(0, 10, (h, w))
            pixels = np.stack(
                [
                    20 + 120 * (cells > 0) + noise,
                    15 + 125 * (children > 0) + noise,
                    18 + 100 * (cells > 0) + noise,
                ],
                axis=-1,
            ).astype(np.uint8)
            for folder, values in (
                ("images", pixels),
                ("cell", cells),
                ("chloroplast", children),
            ):
                directory = root / split / folder
                directory.mkdir(parents=True, exist_ok=True)
                Image.fromarray(values).save(directory / f"{stem}.png")
            details[stem] = {"pure_manual": True, "dividing": {"5": 0, "19": 1}}
    metadata.write_text(json.dumps(details))

    def cli(*arguments):
        return main([str(argument) for argument in arguments])

    cli(
        "prepare",
        "--root",
        root,
        "--layout",
        "paired",
        "--config",
        cfg,
        "--metadata",
        metadata,
        "--output",
        manifest,
    )
    base, nfr, div, dense = (
        tmp_path / name for name in ("base", "nfr", "div", "flows")
    )
    train_arguments = ("--manifest", manifest, "--config", cfg)
    cli("train-base", *train_arguments, "--output", base, "--backbone", "tiny")
    cli(
        "train-nfr",
        *train_arguments,
        "--output",
        nfr,
        "--base",
        base,
        "--flow-cache",
        dense,
        "--mode",
        "safe",
    )
    assert set(read_recipe(dense / "cache.json")["fields"]) == {
        "train_0",
        "train_1",
        "val_0",
        "val_1",
    }
    lock = read_recipe(nfr / "decoder.json")
    assert lock["validation_ids"] == ["val_0", "val_1"]
    assert lock["fit_split"] == "val"
    assert set(lock["base_sha256"]) == {"tiny-cell.pt", "tiny-chloroplast.pt"}
    assert sha256(nfr / "decoder.json") == (nfr / "decoder.sha256").read_text().strip()

    cli("train-div", *train_arguments, "--output", div)
    assert read_recipe(div / "division.json")["train_mothers"] == 4
    pred, fusion_pred, eval_results = (
        tmp_path / name for name in ("prediction", "fusion", "evaluation")
    )
    predict_arguments = (
        "--input",
        root / "test" / "images",
        "--config",
        cfg,
        "--base",
        base,
    )
    cli(
        "predict",
        *predict_arguments,
        "--output",
        pred,
        "--mode",
        "nfr_containment",
        "--decoder",
        nfr,
        "--phenotypes",
        "--division",
        div / "division.pt",
        "--pixel-size",
        ".25",
    )
    assert read_mask(pred / "test_0.cell.tif").shape == (29, 32)
    with (pred / "phenotypes.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert {"parent_id", "leakage_flag", "p_dividing", "area_um2"} <= set(
            reader.fieldnames
        )
        rows = list(reader)
        assert rows and all(0 <= float(item["p_dividing"]) <= 1 for item in rows)

    weighted = tmp_path / "weighted"
    cli(
        "train-nfr",
        *train_arguments,
        "--output",
        weighted,
        "--flow-cache",
        dense,
        "--fusion",
        "weighted_fusion",
    )
    lock = read_recipe(weighted / "decoder.json")
    assert lock["fusion"] == "weighted_fusion"
    assert lock["refiner_sha256"] is None
    cli(
        "predict",
        *predict_arguments,
        "--output",
        fusion_pred,
        "--decoder",
        weighted,
        "--format",
        "png",
    )
    assert (fusion_pred / "test_1.chloroplast.png").is_file()
    cli(
        "evaluate",
        "--manifest",
        manifest,
        "--predictions",
        pred,
        "--reference",
        fusion_pred,
        "--output",
        eval_results,
        "--bootstrap",
        "100",
    )
    result = read_recipe(eval_results / "metrics.json")
    assert set(result["per_field"]) == {"test_0", "test_1"}
    assert {"all", "pure_manual"} == set(result["scopes"])
    assert result["scopes"]["all"]["metrics"]["cell"]["ap50"] is not None
    assert result["scopes"]["all"]["coco"]["cell"]["map"] is not None
    assert "holm_p" in result["paired"]["cell.ap75"]
    assert "Paired comparisons by field" in (eval_results / "metrics.md").read_text()

    ensemble = tmp_path / "ensemble"
    cli(
        "predict",
        "--manifest",
        manifest,
        "--split",
        "test",
        "--config",
        cfg,
        "--mode",
        "linear_fusion",
        "--base",
        base,
        "--base",
        base,
        "--output",
        ensemble,
    )
    assert (ensemble / "test_1.cell.tif").is_file()
    single = tmp_path / "single"
    cli(
        "predict",
        "--input",
        root / "test" / "images" / "test_0.png",
        "--config",
        cfg,
        "--base",
        base,
        "--mode",
        "single",
        "--output",
        single,
    )
    assert (single / "test_0.chloroplast.tif").is_file()

    (nfr / "decoder.json").write_text(json.dumps({**lock, "gamma": 9.0}))
    with pytest.raises(SystemExit, match="2"):
        cli(
            "predict",
            *predict_arguments,
            "--output",
            tmp_path / "rejected",
            "--mode",
            "nfr_containment",
            "--decoder",
            nfr,
        )


def test_prepare_coco_preserves_same_target_overlap_and_detects_split_group_leakage(
    tmp_path,
):
    from nestpose.data import check_split_isolation

    Image.fromarray(np.zeros((15, 17), np.uint8)).save(tmp_path / "overlap.png")
    manifest = tmp_path / "manifest.json"
    coco = tmp_path / "input.json"
    annotation = {
        "images": [{"id": 9, "width": 17, "height": 15, "file_name": "overlap.png"}],
        "categories": [{"id": 1, "name": "cell"}, {"id": 2, "name": "nucleus"}],
        "annotations": [
            {
                "id": 10,
                "image_id": 9,
                "category_id": 1,
                "segmentation": [[1, 1, 8, 1, 8, 8, 1, 8]],
            },
            {
                "id": 11,
                "image_id": 9,
                "category_id": 1,
                "segmentation": [[5, 5, 12, 5, 12, 12, 5, 12]],
            },
            {
                "id": 12,
                "image_id": 9,
                "category_id": 2,
                "segmentation": [[3, 3, 6, 3, 6, 6, 3, 6]],
            },
        ],
    }
    coco.write_text(json.dumps(annotation))
    main(
        [
            "prepare",
            "--layout",
            "coco",
            "--targets",
            "cell",
            "nucleus",
            "--root",
            str(tmp_path),
            "--output",
            str(manifest),
            "--coco",
            f"train={coco}",
        ]
    )
    dataset = Dataset(manifest)
    (row,) = dataset.split("train")
    masks, overlap = dataset.masks(row)
    assert len(dataset.coco_instances(row, "cell")) == 2
    assert masks.shape == (2, 15, 17)
    assert int(overlap[0].sum()) == 9
    broken = read_recipe(manifest)
    broken["fields"].append(
        {
            **row,
            "id": "second",
            "image": "second.png",
            "split": "val",
            "image_sha256": "new",
        }
    )
    with pytest.raises(ValueError, match="Cross-split"):
        check_split_isolation(broken)


def test_official_style_coco_namespaces_and_duplicate_exclusion(tmp_path):
    root = tmp_path / "images"
    layout = {"train": {"same": 30, "dupe": 40}, "val": {"same": 80, "kept": 40}}
    annotations = []
    for name, files in layout.items():
        directory = root / name
        directory.mkdir(parents=True)
        images = []
        for index, (stem, value) in enumerate(files.items(), 1):
            filename = stem + ".png"
            Image.fromarray(np.full((8, 8), value, np.uint8)).save(directory / filename)
            images.append(
                {
                    "id": index,
                    "file_name": filename,
                    "height": 8,
                    "width": 8,
                    "background": True,
                }
            )
        labels = tmp_path / f"{name}.json"
        labels.write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": [],
                    "categories": [
                        {"id": 1, "name": "cell"},
                        {"id": 2, "name": "nucleus"},
                    ],
                }
            )
        )
        annotations.extend(("--coco", f"{name}={labels}"))
    manifest = tmp_path / "prepared.json"
    arguments = [
        "prepare",
        "--root",
        str(root),
        "--output",
        str(manifest),
        "--layout",
        "coco",
        "--targets",
        "cell",
        "nucleus",
        *annotations,
    ]
    with pytest.raises(SystemExit, match="2"):
        main(arguments)
    main([*arguments, "--drop-train-duplicates"])
    prepared = read_recipe(manifest)
    assert [row["id"] for row in prepared["fields"]] == [
        "train__same",
        "val__kept",
        "val__same",
    ]
    assert prepared["excluded_duplicate_train_ids"] == ["train__dupe"]


def test_single_level_native_mask_manifest(tmp_path):
    train = tmp_path / "train"
    (train / "images").mkdir(parents=True)
    (train / "masks").mkdir()
    Image.fromarray(np.ones((9, 7), dtype=np.uint8)).save(
        train / "images" / "scene.png"
    )
    Image.fromarray(np.ones((9, 7), dtype=np.uint16) * 2049).save(
        train / "masks" / "scene.png"
    )
    manifest = tmp_path / "prepared.json"
    main(
        [
            "prepare",
            "--root",
            str(tmp_path),
            "--output",
            str(manifest),
            "--layout",
            "single",
            "--targets",
            "cell",
        ]
    )
    data = Dataset(manifest)
    (row,) = data.split("train")
    rgb, mask, overlap = data.work(row, {"image": {"downsample": 2}})
    assert rgb.shape == (3, 5, 4)
    assert mask.shape == (1, 5, 4)
    assert (mask == 2049).all() and not overlap.any()
