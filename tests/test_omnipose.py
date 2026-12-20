"""Exercise the benchmark CLI and native-grid geometry without Omnipose or CUDA."""

import numpy as np
import pytest

from benchmarks.external_sota import omnipose_benchmark as omni


@pytest.mark.parametrize(
    "scale, shape, name",
    [("0.25", (456, 680), "omnipose"), ("0.5", (912, 1360), "omnipose_halfscale")],
)
def test_scale_geometry(monkeypatch, scale, shape, name):
    monkeypatch.setattr(omni, "version", lambda _: "1.1.4")
    args = omni.parse_args(
        ["fit", "--fold", "1", "--weights", __file__, "--scale", scale]
    )
    adapter = omni.OmniposeBaseline(args.weights, args.scale)
    image = np.arange(1824 * 2720 * 3, dtype=np.uint8).reshape(1824, 2720, 3)
    prepared = adapter.prepare(image)
    assert adapter.name == name
    assert adapter.spec["input_scale"] == float(scale)
    assert prepared.shape == (*shape, 2)
    assert prepared[..., 0].max() > 0 and not prepared[..., 1].any()


def test_pilot_is_validation_only():
    opts = ["--fold", "1", "--weights", __file__, "--scale", "0.5", "--val-only"]
    args = omni.parse_args(["fit", *opts, "--compare-quarter"])
    assert args.val_only and args.compare_quarter
    with pytest.raises(SystemExit):
        omni.parse_args(["predict", *opts])
    with pytest.raises(SystemExit):
        omni.parse_args(["fit", *opts[:4], "--val-only", "--compare-quarter"])
