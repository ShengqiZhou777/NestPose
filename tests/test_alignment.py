import numpy as np
import pytest
import torch

from nestpose.alignment import (
    cosine_tile_window,
    d4,
    stitch_tiles,
    training_crop,
    zero_pad,
)


def test_zero_border_with_tile_extension():
    source = np.ones((3, 2, 4))
    output = zero_pad(source, border=2, minimum=9)
    assert output.shape == (3, 9, 9)
    assert np.array_equal(output[:, 2:4, 2:6], source)
    assert output.sum() == source.sum()


@pytest.mark.parametrize(
    "turns,expected", list(enumerate([(2, 3), (-3, 2), (-2, -3), (3, -2)]))
)
@pytest.mark.parametrize("mirror", [False, True])
def test_d4_vectors_and_scalar_coordinates(turns, expected, mirror):
    impulse = np.zeros((3, 3, 5), np.float32)
    impulse[:, 1, 3] = (2, 3, 5)
    values = d4(impulse, turns, mirror, flow=True)
    expected_y, expected_x = expected
    assert max(values[0].ravel(), key=abs) == expected_y
    assert max(values[1].ravel(), key=abs) == (-expected_x if mirror else expected_x)
    assert np.array_equal(values[2], d4(impulse[2], turns, mirror))
    assert np.array_equal(
        values, d4(torch.from_numpy(impulse), turns, mirror, flow=True).numpy()
    )


def test_cosine_unity_at_nonuniform_overlap():
    window = cosine_tile_window(11)
    assert window.min() > 0
    assert np.allclose(window, window.T)
    data = np.full((2, 21, 34), 2.5, dtype=np.float32)
    result = stitch_tiles(
        lambda tile: np.full_like(tile, 2.5), data, side=11, stride=7, border=2
    )
    np.testing.assert_allclose(result, data, rtol=1e-6)


def test_rotation_uses_zero_fill_and_keeps_ids():
    rgb = np.ones((3, 9, 9), np.float32)
    label = np.full((9, 9), 100_000, dtype=np.uint32)
    image, mask, weight = training_crop(rgb, label, label > 0, 13, (4, 4), angle=45)
    assert set(np.unique(mask)) == {0, 100_000}
    assert image[:, 0, 0].sum() == 0
    assert weight.min() == 1


def test_paired_crop_matches_separate_transforms():
    rng = np.random.default_rng(42)
    rgb = rng.random((3, 19, 29), dtype=np.float32)
    labels = rng.integers(0, 2**32, (2, 19, 29), dtype=np.uint32)
    args = (rgb[0] > 0.5, 23, (5, 17), 0.85, 27, 3, True)
    image, pair, weight = training_crop(rgb, labels, *args)
    for actual, source in zip(pair, labels, strict=True):
        expected_image, expected_mask, expected_weight = training_crop(
            rgb, source, *args
        )
        np.testing.assert_array_equal(image, expected_image)
        np.testing.assert_array_equal(actual, expected_mask)
        np.testing.assert_array_equal(weight, expected_weight)
