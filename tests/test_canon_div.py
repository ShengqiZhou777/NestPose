import numpy as np
import torch

from nestpose.models import CanonDivEncoder, CanonDivHead
from nestpose.phenotypes import CanonicalROI, mother_views, phenotype_rows


def test_canonical_spindle_is_horizontal_with_deterministic_sign():
    y, x = np.indices((91, 91))
    mask = ((x + y - 90) / 50) ** 2 + ((x - y) / 8) ** 2 < 1
    fit = CanonicalROI.fit(mask, (slice(None), slice(None)))
    canonical = fit.forward(mask.astype(float), order=0)
    assert canonical.shape == (64, 192)
    assert fit.basis[1, 1] > 0
    assert canonical.any(0).sum() > canonical.any(1).sum() * 2
    assert (fit.inverse(canonical, mask) > 0).sum() >= 0.96 * mask.sum()


def test_canon_div_forward_frozen_encoder_and_morphometrics():
    parents = np.zeros((36, 45), np.uint32)
    parents[8:26, 5:40] = 2**30
    children = np.zeros_like(parents)
    children[6:12, 9:16] = 7
    row = next(phenotype_rows(parents, children, pixel_size=0.4))
    assert row["child_ids"] == "7"
    assert row["leakage_flag"]
    ((_, crop),) = mother_views(
        parents, np.ones((3, *parents.shape)), np.zeros(parents.shape)
    )
    inputs = torch.from_numpy(crop)[None]
    encoder = CanonDivEncoder(tiny=True)
    head = CanonDivHead(encoder.channels)
    logits = head(encoder(inputs[:, :3]), inputs[:, 3:4])
    assert logits.shape == (1,) and torch.isfinite(logits).all()
    logits.backward()
    assert all(parameter.grad is None for parameter in encoder.parameters())
