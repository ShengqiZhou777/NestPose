import os

import numpy as np
import pytest
import torch

from nestpose.child_edits import align_partitions, apply_edits, candidates, split_pixels
from nestpose.phenotypes import ROI_SHAPE, Instances, assign_parents
from nestpose.splitting import split_model, unordered_loss

CFG = {
    "width": 8,
    "min_area": 50,
    "min_containment": 0.8,
    "min_child_pixels": 25,
    "min_child_fraction": 0.15,
}


def masks():
    parent = np.zeros((50, 90), np.uint32)
    parent[5:35, 3:83] = 123
    child = np.zeros_like(parent)
    child[4:30, 15:60] = 2**25
    return parent, child


def test_native_id_conservation_and_ambiguous_cases():
    parent, child = masks()
    original = child.copy()
    (item,) = candidates(parent, child, CFG)
    assert split_pixels(item, CFG, np.ones(ROI_SHAPE)) is None
    for scores in (None, np.indices(ROI_SHAPE)[0] - 31.5):
        half = split_pixels(item, CFG, scores)
        changed = apply_edits(child, [(item, half)])
        np.testing.assert_array_equal(child, original)
        np.testing.assert_array_equal(changed > 0, child > 0)
        assert changed.max() == 2**25 + 1
        assert assign_parents(
            Instances.from_mask(parent), Instances.from_mask(changed)
        ).child_count.tolist() == [2]
        assert list(candidates(parent, changed, CFG)) == []
        with pytest.raises(ValueError):
            apply_edits(child, [(item, half)] * 2)
    parent[:22] = 0
    assert list(candidates(parent, child, CFG)) == []


def test_split_empty_and_no_id_overflow():
    parent, child = masks()
    assert not list(candidates(parent, np.zeros_like(child), CFG))
    child[child > 0] = 2**32 - 1
    (item,) = candidates(parent, child, CFG)
    with pytest.raises(ValueError, match="uint32"):
        apply_edits(child, [(item, split_pixels(item, CFG))])


@pytest.mark.skipif(
    os.environ.get("NESTPOSE_GPU_TEST") != "1", reason="opt-in CUDA experiment"
)
def test_gpu_partition_symmetry_and_model_contract():
    x = torch.randn((2, 6, *ROI_SHAPE), device="cuda")
    labels = torch.randint(-1, 2, (2, *ROI_SHAPE), device="cuda").float()
    logits = torch.randn_like(labels)
    flipped = labels.clone()
    flipped[1].neg_()
    torch.testing.assert_close(
        unordered_loss(logits, labels), unordered_loss(logits, flipped)
    )
    aligned = align_partitions(torch.stack([logits, -logits]), torch.ones_like(labels))
    torch.testing.assert_close(aligned, logits.sigmoid() - 0.5)
    for name, y, shape in [
        ("gate", torch.tensor([1, 0], device="cuda"), (2,)),
        ("partition", labels, labels.shape),
    ]:
        model = split_model(name, CFG).cuda()
        out = model(x, y)
        assert out["logits"].shape == shape and out["labels"] is y
        out["loss"].backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.eval()(x)["loss"] is None
