import pytest
import torch

from nestpose import NestedFlowRefiner, containment_gate, weighted_fusion
from nestpose.alignment import d4


@pytest.mark.parametrize("mode", ["full", "safe", "gate_only"])
def test_refiner_exact_initial_static_identity(mode):
    torch.manual_seed(3)
    flows = torch.randn(1, 2, 2, 3, 12, 15)
    gray = torch.randn(1, 1, 12, 15)
    prior = (0.85, 0.7)
    model = NestedFlowRefiner(prior, mode=mode)
    out = model(flows, gray)
    expected = torch.stack(
        [
            a * plane[:, 0] + (1 - a) * plane[:, 1]
            for a, plane in zip(prior, flows.unbind(1), strict=True)
        ],
        dim=1,
    )
    assert torch.equal(out.fields, expected)
    assert torch.count_nonzero(out.residuals) == 0
    assert model.encoder[0].body[0].in_channels == 20


def test_safe_logit_residual_is_zero_after_head_changes():
    model = NestedFlowRefiner(mode="safe")
    with torch.no_grad():
        for head in model.refine:
            head[-1].bias.fill_(3)
    out = model(torch.randn(1, 2, 2, 3, 8, 10), torch.zeros(1, 1, 8, 10))
    assert torch.count_nonzero(out.residuals[:, :, 2]) == 0
    assert out.residuals[:, :, :2].min() > 0


def test_gate_only_target_independence():
    model = NestedFlowRefiner(mode="gate_only")
    with torch.no_grad():
        model.gate.weight.normal_()
    input = torch.randn(1, 2, 2, 3, 10, 10)
    gray = torch.ones(1, 1, 10, 10)
    expected = model(input, gray).fields[:, 0]
    input[:, 1] += 10
    assert torch.equal(expected, model(input, gray).fields[:, 0])


def test_containment_gate_exact_interior_and_exterior_monotonicity():
    parent = torch.tensor([2.0, 0.5, -1.0, -4.0])
    child = torch.tensor([6.0, -2.0, 1.0, 4.0])
    assert containment_gate(parent, child, parent_threshold=0.5, gamma=0) is child
    mild = containment_gate(parent, child, parent_threshold=0.5, gamma=0.5)
    strong = containment_gate(parent, child, parent_threshold=0.5, gamma=2.0)
    assert torch.equal(strong[:2], child[:2])
    assert torch.all(strong[2:] < mild[2:])
    assert torch.equal(strong, child - 2 * (0.5 - parent).relu())


def test_weighted_fusion_exact_identity_and_veto_immunity():
    dino = torch.tensor([1.0, 0.0, 1.0]).reshape(3, 1, 1)
    sam = torch.tensor([-1.0, 0.0, -5.0]).reshape(3, 1, 1)
    assert weighted_fusion(dino, sam, 0) is sam
    assert weighted_fusion(dino, sam, 1) is dino
    fused = weighted_fusion(dino, sam, 0.8)
    assert 0.8 * dino[2] + 0.2 * sam[2] < 0
    assert fused[2].item() == pytest.approx(0.3482, abs=5e-5)
    assert fused[0].item() == pytest.approx(0.9644, abs=2e-4)


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("mirror", [False, True])
def test_weighted_fusion_exact_d4_equivariance(turns, mirror):
    generator = torch.Generator().manual_seed(11)
    a, b = [torch.randn(2, 3, 21, 31, generator=generator) for _ in range(2)]
    fuse_then_transform = d4(weighted_fusion(a, b, 0.43), turns, mirror, flow=True)
    transform_then_fuse = weighted_fusion(
        d4(a, turns, mirror, flow=True), d4(b, turns, mirror, flow=True), 0.43
    )
    assert torch.equal(fuse_then_transform, transform_then_fuse)


def test_weighted_fusion_extreme_logits_finite_bf16():
    inputs = torch.tensor(
        [[[2.0, -2.0]], [[1.0, 1.0]], [[-10000.0, 10000.0]]], dtype=torch.bfloat16
    )
    assert torch.isfinite(weighted_fusion(inputs, inputs, 0.4)).all()
