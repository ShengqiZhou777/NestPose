"""Paired bootstrap, signed-rank tests and Holm correction."""

import numpy as np
from scipy.stats import wilcoxon


def paired_difference(left, right, *, seed=1707, replicates=10000, groups=None):
    """Report bootstrap and signed-rank statistics on paired independent units."""
    if len(left) != len(right) or (groups is not None and len(groups) != len(left)):
        raise ValueError("Expected equal-length paired image sequences")
    units = range(len(left)) if groups is None else groups
    by_unit = {}
    for unit, a, b in zip(units, left, right, strict=True):
        if a is not None and b is not None:
            by_unit.setdefault(unit, []).append(a - b)
    differences = np.asarray(
        [np.mean(values) for values in by_unit.values()], dtype=np.float64
    )
    if not len(differences):
        return {"n": 0, "delta": None, "ci95": None, "wilcoxon_p": None}
    rng = np.random.default_rng(seed)
    samples = rng.choice(differences, (replicates, len(differences)), replace=True)
    signed_ranks = differences.round(12)
    p = (
        float(wilcoxon(signed_ranks, alternative="two-sided").pvalue)
        if signed_ranks.any()
        else 1.0
    )
    return {
        "n": len(differences),
        "delta": float(differences.mean()),
        "ci95": np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist(),
        "wilcoxon_p": p,
    }


def holm(p_values):
    """Holm step-down adjustment for one family of paired comparisons."""
    result = dict.fromkeys(p_values)
    ordered = sorted((p, key) for key, p in p_values.items() if p is not None)
    adjusted = 0.0
    for rank, (p, key) in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered) - rank) * p))
        result[key] = adjusted
    return result
