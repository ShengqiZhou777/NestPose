"""Unit coverage plus opt-in replay against an independent archived Fold 1 mask."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from nestpose import (
    CrossScaleFlowRouter,
    build_disagreement_features,
    infer_tiled_flow_router,
    load_flow_router,
    save_flow_router,
)
from nestpose.alignment import d4

MANIFEST = "a" * 64


def fields():
    rng = torch.Generator().manual_seed(314)
    return tuple(torch.randn(2, c, 19, 27, generator=rng) for c in (3, 3, 1))


def test_feature_order_and_zero_norm():
    native = torch.tensor([3.0, 4.0, -9]).view(1, 3, 1, 1)
    coarse = torch.tensor([0.0, 0.0, 7]).view_as(native)
    gray = torch.full_like(native[:, :1], 0.3)
    x = build_disagreement_features(native, coarse, gray)
    torch.testing.assert_close(
        x.flatten(), torch.tensor([0.6, 0.8, -1, 0, 0, 1, 1, 0, -1, 0.3])
    )
    with pytest.raises(ValueError):
        build_disagreement_features(native, coarse, native)


@pytest.mark.parametrize("gate_only", [True, False])
def test_zero_head_matches_static(gate_only):
    native, coarse, gray = fields()
    router = CrossScaleFlowRouter(0.65, gate_only)
    result, af, ap = router(native, coarse, gray, return_gates=True)
    expected = 0.65 * native + 0.35 * coarse
    assert (result - expected).abs().max() < 1e-6
    for gate in (af, ap):
        assert (gate - 0.65).abs().max() < 1e-6


def test_gate_only_ignores_residuals_and_routes_logits_separately():
    model = CrossScaleFlowRouter(0.5)
    with torch.no_grad():
        model.out.bias.copy_(torch.tensor([2.0, -2.0, 1.0, -1.0, 2.0]))
    native, coarse, gray = fields()
    prediction, af, ap = model(native, coarse, gray, return_gates=True)
    assert torch.all((af > 0.5) & (af < 1) & (ap > 0) & (ap < 0.5))
    weights = torch.cat([af, af, ap], 1)
    torch.testing.assert_close(prediction, weights * native + (1 - weights) * coarse)
    prediction.sum().backward()
    assert model.out.weight.grad[2:].count_nonzero() == 0
    assert model.out.weight.grad[:2].count_nonzero() > 0
    full = CrossScaleFlowRouter(0.5, gate_only=False)
    full.load_state_dict(model.state_dict())
    delta = torch.tensor([1.0, -1.0, 2.0]).tanh() * torch.tensor([1.0, 1.0, 0.5])
    torch.testing.assert_close(
        full(native, coarse, gray), prediction + delta[None, :, None, None]
    )


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("mirror", [False, True])
def test_d4_nonsquare_vector_and_scalar_roundtrip(turns, mirror):
    native, coarse, gray = fields()
    transformed = []
    for source, vector in ((native, True), (coarse, True), (gray, False)):
        view = d4(source, turns, mirror, flow=vector)
        restored = d4(d4(view, 0, mirror, flow=vector), -turns, False, flow=vector)
        assert torch.equal(restored, source)
        transformed.append(view)
    model = CrossScaleFlowRouter(0.65)
    assert torch.equal(
        model(*transformed), d4(model(native, coarse, gray), turns, mirror, flow=True)
    )


def test_native_grid_coverage():
    # Route constants through the actual accumulator. Any hole or denominator
    # clamp, including at a one-tile corner, changes the expected field.
    shape = (1824, 2720)
    x = np.ones((3, *shape), np.float32)
    router = CrossScaleFlowRouter(0.65)
    result, gates = infer_tiled_flow_router(router, x, x, x[0], return_gates=True)
    assert np.count_nonzero(result == 0) == 0
    np.testing.assert_allclose(result, 1, rtol=0, atol=1e-7)
    np.testing.assert_allclose(gates, 0.65, rtol=0, atol=1e-6)


def test_small_grid_and_invalid_stride():
    native, coarse, gray = (x[0].numpy() for x in fields())
    router = CrossScaleFlowRouter(0.65)
    result = infer_tiled_flow_router(router, native, coarse, gray[0])
    np.testing.assert_allclose(result, 0.65 * native + 0.35 * coarse, rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        infer_tiled_flow_router(router, native, coarse, gray[0], side=16, stride=17)


@pytest.mark.parametrize("gate_only", [True, False])
def test_receipt_and_replay(tmp_path, gate_only):
    path = tmp_path / "best.pt"
    with pytest.raises(FileNotFoundError):
        load_flow_router(path, MANIFEST)
    model = CrossScaleFlowRouter(0.65, gate_only)
    torch.nn.init.normal_(model.out.weight)
    save_flow_router(path, model, MANIFEST)
    restored = load_flow_router(path, MANIFEST, static_weight=0.65, gate_only=gate_only)
    x = fields()
    assert torch.equal(model(*x), restored(*x))
    for digest, weight, mode in (
        ("b" * 64, 0.65, gate_only),
        (MANIFEST, 0.5, gate_only),
        (MANIFEST, 0.65, not gate_only),
    ):
        with pytest.raises(ValueError):
            load_flow_router(path, digest, static_weight=weight, gate_only=mode)
    payload = torch.load(path, weights_only=True)
    payload["receipt"]["static_weight"] = 0.7
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_flow_router(path, MANIFEST, gate_only=gate_only)


@pytest.mark.skipif(
    "NESTPOSE_REPLAY_FOLD1" not in os.environ,
    reason="requires private OOF artifacts and an explicit idle CUDA device",
)
def test_fold1_archived_mask_parity(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    from benchmarks.flow_router_ablation.run_fold import (
        FrozenFold,
        admit_gpu,
        cell_mask,
        read_mask,
        read_recipe,
        sha256,
    )

    admit_gpu()
    directory = Path(os.environ["NESTPOSE_REPLAY_FOLD1"])
    selection = directory / "validation_selection.json"
    records = read_recipe(directory / "results.json")
    assert sha256(selection) == records["selection_sha256"]
    fold = FrozenFold(1, tmp_path)
    assert fold.provenance == read_recipe(selection)["source"]
    row = fold.rows["test"][0]
    assert row["id"] == "40T-2-11"
    expected = directory / "predictions/gate_only/40T-2-11.cell.png"
    assert sha256(expected) == records["prediction_sha256"]["gate_only"][row["id"]]
    digest = sha256(fold.manifest)
    router = load_flow_router(
        directory / "gate_only_best.pt", digest, static_weight=fold.weight
    )
    path = tmp_path / "roundtrip.pt"
    save_flow_router(path, router, digest)
    restored = load_flow_router(
        path, digest, static_weight=fold.weight, device="cuda:0"
    )
    x = fold.fields(row)
    output = infer_tiled_flow_router(restored, x[:3], x[3:6], x[6])
    actual = cell_mask(output, fold.native_cfg)
    np.testing.assert_array_equal(actual, read_mask(expected))
