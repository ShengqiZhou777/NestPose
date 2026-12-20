"""Shared read-only access and statistical checks for Figures 2, 4 and 5."""
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "docs/paper"
ASSETS = ROOT / "assets"
assert __debug__ and Path.cwd() == ROOT
assert sys.executable == "/mnt/ssd0/sqzhou/envs/nestpose-s8-sota/bin/python"
assert os.environ["PYTHONPATH"] == f"{ROOT}/src:{ROOT}/outputs/runtime/pydeps"
cv2.setNumThreads(1)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path, expected=None):
    with Path(path).open("rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if expected is not None:
        assert got == expected, path
    return got


def locked_files(directory, key, names):
    inventory = read(directory / "verification.json")[key]
    return {str(directory / n): digest(directory / n, inventory[n]) for n in names}


def frame(path):
    return pd.read_csv(path, float_precision="round_trip")


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)


def draws(strata):
    """Reproduce both locked 10k field/well bootstraps in their native row order."""
    groups = {}
    for j, key in enumerate(strata):
        groups.setdefault(key, []).append(j)
    rng = np.random.default_rng(20261214)
    return np.hstack([rng.choice(g, (10000, len(g))) for _, g in sorted(groups.items())])


def signed(differences):
    d = np.round(np.asarray(differences), 12)
    assert np.isfinite(d).all()
    nonzero = d[d != 0]
    r = wilcoxon(nonzero, alternative="two-sided", method="auto") if len(nonzero) else None
    return dict(n=len(d), positive=int((d > 0).sum()), negative=int((d < 0).sum()),
                ties=int((d == 0).sum()), W=float(r.statistic) if r else 0.,
                p=float(r.pvalue) if r else 1.)


def write(path, data):
    def convert(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        raise TypeError(type(v))
    payload = json.dumps(data, default=convert, indent=2, ensure_ascii=False, allow_nan=False)
    assert not any(part in payload for part in ('"/', '/mnt/', '/home/', '/tmp/'))
    path.write_text(payload + "\n")
    assert read(path) == json.loads(payload)
    print(path.relative_to(ROOT), digest(path))


def p1_results(kind, order, groups, sources):
    """Verify P1-A/B controls and compute pointwise intervals in the locked resample order."""
    root = Path("outputs/p1_ablations")
    receipt = read(root / "verification.json")
    assert receipt["verified"] and receipt["full_parity"][kind]["exact"]
    for k in ("all_locked", "full_parity"):
        path = root / f"{k}.json"
        sources[str(path)] = digest(path, receipt[k+"_sha256"])
    if kind == "diatom":
        directory = root / "p1a_selector_control"
        names = ["diatom_43oof.csv", "diatom_per_image.csv", "diatom_contrasts.csv"]
        full, refs = "CanonVerify-Full", ["Tuned-Heur-CProb", "Tuned-Heur-AreaCProb"]
        policy = "exclusive"
    else:
        directory = root / "p1b_anchor_control"
        names = ["ablation_100oof.csv", "per_well.csv", "contrasts_100oof.csv"]
        full, refs = "NativeAnchor Full", ["DirectUnwarp"]
        policy = "amodal"
    tables = []
    for name in names:
        path = directory / name
        sources[str(path)] = digest(path, receipt["outputs"][str(path)])
        tables.append(frame(path).query("gt == @policy and prediction == @policy"))
    summary, per_image, contrasts = tables
    summary = summary.set_index("method")
    idx = draws(groups)
    arms, metrics, comparisons = {}, {}, {}
    for arm in [full, *refs]:
        a = summary.loc[arm]
        rows = per_image[per_image.method == arm].set_index("image_id").loc[order]
        assert list(zip(rows.fold, rows.stratum)) == groups and a.images == len(order)
        check([rows[k].sum() for k in ("n_gt", "n_pred", "tp50", "fp", "fn", "cross_n", "cross_hits")],
              [a.n_gt, a.n_pred, a.tp50, a.fp, a.fn, a.cross_n, a.cross_hits])
        assert a.n_pred-a.tp50 == a.fp and a.n_gt-a.tp50 == a.fn
        info = dict(fp=int(a.fp), fn=int(a.fn), tp50=int(a.tp50), cross_hits=int(a.cross_hits))
        for key, num, den in [("pq", rows.pq*(rows.n_gt+rows.n_pred), rows.n_gt+rows.n_pred),
                              ("cross_r75", rows.cross_hits, rows.cross_n),
                              ("ap75", rows.ap75, np.ones(len(order)))]:
            num, den = np.asarray(num), np.asarray(den)
            check(num.sum()/den.sum(), a[key])
            boot = num[idx].sum(1) / den[idx].sum(1)
            info[key] = dict(value=100*a[key], ci95=100*np.quantile(boot, [.025, .975]))
            metrics[arm, key] = (rows[key], boot)
        info["fp_ci95"] = np.quantile(rows.fp.to_numpy()[idx].sum(1), [.025, .975])
        arms[arm] = info
    for ref in refs:
        comparisons[ref] = {}
        for key in ["pq", "cross_r75", "ap75"]:
            row = contrasts.query("method == @full and reference == @ref and metric == @key").iloc[0]
            a, b = metrics[full, key]
            c, d = metrics[ref, key]
            test = signed(100*(a-c).dropna())
            check([test["n"], test["positive"], test["negative"], test["ties"], test["p"]],
                  [row.n_paired, row.wins, row.losses, row.ties, row.wilcoxon_p])
            check([arms[full][key]["value"], arms[ref][key]["value"], row.estimate-row.comparator],
                  [row.estimate, row.comparator, row.delta])
            check(100*np.quantile(b-d, [.025, .975]), [row.ci_low, row.ci_high])
            comparisons[ref][key] = dict(delta_pp=row.delta, ci95_pp=[row.ci_low, row.ci_high],
                                         wins=int(row.wins), losses=int(row.losses), ties=int(row.ties),
                                         p=row.wilcoxon_p, p_holm=row.holm_primary if row.primary else None)
    return dict(arms=arms, full_minus_reference=comparisons)
