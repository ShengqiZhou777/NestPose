import os

import pytest
import torch
from heads import DirectionPartition, InterfaceEvidence, costs
from labels import RECIPE, labels_for


def test_labels_reject_nontraining_before_read():
    with pytest.raises(ValueError):
        labels_for({"split": "val"})


@pytest.mark.skipif(
    os.environ.get("NESTPOSE_GPU_TEST") != "1", reason="Explicit GPU test"
)
def test_signed_labels_and_direction_prototypes():
    net = DirectionPartition(RECIPE).cuda()
    x = torch.randn((4, 12, 64, 192), device="cuda")
    x[:, 6].zero_()
    x[:, 6, 8:56, 36:156] = 1
    anchor = net.anchors(x[:, 6])
    labels = anchor[torch.arange(4), torch.arange(4)].sign() * x[:, 6]
    assert costs(anchor, labels).argmin(1).tolist() == [0, 1, 2, 3]
    a = net(x, labels)
    b = net(x, -labels)
    torch.testing.assert_close(a["loss"], b["loss"])
    assert a["field"].shape == (4, 4, 64, 192)
    a["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    assert net(x)["loss"] is None


@pytest.mark.skipif(
    os.environ.get("NESTPOSE_GPU_TEST") != "1", reason="Explicit GPU test"
)
def test_interface_scoped_to_child_and_supervised_gradients():
    net = InterfaceEvidence(RECIPE).cuda()
    x = torch.rand((3, 12, 64, 192), device="cuda")
    x[:, 6].zero_()
    x[:2, 6, 16:48, 60:110] = 1
    target = torch.zeros_like(x[:, 0])
    target[0, 16:48, 84:87] = 1
    result = net(x, torch.tensor([1, 0, 0], device=x.device), target=target)
    assert result["field"][x[:, 6] == 0].max() == -30
    assert result["logits"][-1] == -30
    result["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    with pytest.raises(ValueError):
        net(x, torch.ones(3, device=x.device))
