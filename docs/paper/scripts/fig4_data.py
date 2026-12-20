"""Rebuild Fig. 4 from locked 43-OOF results and native RGB/label images.

Run from the NestPose root with PYTHONDONTWRITEBYTECODE=1 and
PYTHONPATH="$PWD/src:$PWD/outputs/runtime/pydeps" /mnt/ssd0/sqzhou/envs/nestpose-s8-sota/bin/python docs/paper/scripts/fig4_data.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from oof_sources import PAPER, check, digest, draws, frame, locked_files, p1_results, read, signed, write

P = Path("outputs/nestpose_v2_4fold")
T = P / "two_module"
PT = Path("/mnt/ssd0/sqzhou/datasets/phaeodactylum_master")
OUT = PAPER / "fig4_downstream_metrics.json"
ARMS = ["C0", "Flow0", "PCA", "Heuristic", "Full"]
NAMES = ["C0", "Flow0", "CanonInst 1:1", "Heuristic NMS", "Two-module full"]
MEASURES = ["blue_OD", "saturation", "area", "blue_OD_floor1_sensitivity", "blue_OD_offset1_sensitivity"]


def summarize(x):
    return dict(mean=np.mean(x), median=np.median(x), sd=np.std(x, ddof=1))


def cells(ids, fields):
    paired = frame(T / "paired_fields.csv").set_index(["method", "field"])
    ablation = frame(T / "ablation.csv").query("fields == 43").set_index("method")
    desc = frame(T / "descriptives.csv").query("fields == 43 and metric == 'pq'").set_index("method")
    contrasts = frame(T / "contrasts.csv").query(
        "fields == 43 and method == 'Full' and metric == 'pq'").set_index("reference")
    lengths = frame(T / "matched_lengths.csv")
    assert lengths.iou.min() >= .5 and len(paired) == len(ids) * len(ARMS)
    common = lengths.pivot(index=["field", "gt_id", "border", "crossing"],
                           columns="method", values="delta_L").dropna().reset_index()
    assert len(common) == 8616 and common.crossing.sum() == 1072
    crossed = common[common.crossing == 1]
    means = common.groupby("field")[ARMS].mean().loc[ids]
    idx = draws((r.fold, r.reactor) for r in paired.loc["C0"].loc[ids].itertuples())
    stats, arms, pq = {}, {}, {}
    for fid, g in common.groupby("field"):
        fields[fid].update(common_cells=len(g), crossing_cells=g.crossing.sum(),
                           border_cells=g.border.sum(), cell_methods={})
    for arm, label in zip(ARMS, NAMES):
        a = ablation.loc[arm]
        expected = read(T / "summary.json")["43"]["results"][arm]
        for name, value in a.items():
            check(value, expected[name])
        r = paired.loc[arm].loc[ids]
        assert len(r) == 43 and r.n_gt.sum() == 8962
        assert all(r.loc[f, "fold"] == fields[f]["fold"] for f in ids)
        check(lengths[lengths.method == arm].groupby("field").delta_L.mean().loc[ids], r.bias)
        den = (r.n_gt + r.n_pred).to_numpy()
        pq[arm] = r.pq.to_numpy()
        num = pq[arm] * den
        fp = (r.n_pred - r.tp50).to_numpy()
        check([num.sum()/den.sum(), fp.sum(), desc.at[arm, "estimate"]], [a.pq, a.fp, a.pq])
        ci = desc.loc[arm, ["ci_low", "ci_high"]].to_numpy(float)
        check(np.quantile(num[idx].sum(1) / den[idx].sum(1), [.025, .975]), ci)
        arms[arm] = dict(label=label, pq_pct=a.pq*100, pq_ci95_pct=ci*100, fp=int(a.fp), fn=int(a.fn), tp50=int(a.tp50),
                         recall_pct=100*a.tp50/a.n_gt, cross_r75_pct=100*a.cross_r75,
                         fp_ci95=np.quantile(fp[idx].sum(1), [.025, .975]))
        for j, fid in enumerate(ids):
            fields[fid]["cell_methods"][arm] = dict(pq_pct=pq[arm][j]*100, fp=fp[j],
                                                    signed_bias_common_px=means.at[fid, arm])
        if arm in ("C0", "Full"):
            x = common[arm]
            vals = [len(x), len(crossed), x.mean(), (x < -20).mean(), crossed[arm].abs().median()]
            check(vals, [a.common_n, a.common_cross_n, a.common_bias, a.common_severe,
                         a.common_cross_median_abs])
            check(x.abs().mean(), a.common_mae)
            stats[arm] = dict(overshoot_pct=100*(x>20).mean(), overshoot_n=(x>20).sum(),
                              overall_mae_px=x.abs().mean(), crossing_mae_px=crossed[arm].abs().mean(),
                              noncrossing_mae_px=x[common.crossing == 0].abs().mean(),
                              crossing_bias_px=crossed[arm].mean(), noncrossing_bias_px=x[common.crossing == 0].mean(),
                              pooled_bias_px=vals[2], severe_pct=100*vals[3], severe_n=(x < -20).sum(),
                              crossing_median_absolute_px=vals[4], field_bias_px=summarize(means[arm]))
    tests = {}
    for ref in ["C0", "Heuristic"]:
        c = contrasts.loc[ref]
        test = signed(pq["Full"] - pq[ref])
        check([test["positive"], test["negative"], test["p"], c.delta],
              [c.wins, c.losses, c.p, arms["Full"]["pq_pct"]-arms[ref]["pq_pct"]])
        tests[ref] = dict(delta_pp=c.delta, ci95_pp=[c.ci_low, c.ci_high], wins=int(c.wins),
                          losses=int(c.losses), ties=int(c.ties), p=c.p, p_holm=c.holm_primary)
    result = dict(noncrossing_n=len(common)-len(crossed), excluded_n=int(ablation.loc["Full"].n_gt-len(common)),
                  excluded_crossing_n=int(ablation.loc["Full"].cross_n-len(crossed)),
                  mae_reduction_pct=100*(1-common.Full.abs().mean()/common.C0.abs().mean()),
                  common_n=len(common), crossing_n=len(crossed), border_n=common.border.sum(),
                  methods=stats, reduction_pct=100*(1-abs(common.Full.mean()/common.C0.mean())),
                  signed_field_shift=signed(means.Full - means.C0),
                  absolute_field_bias_change=signed(means.Full.abs() - means.C0.abs()))
    return result, dict(arms=arms, full_minus_reference=tests)


def chloroplast(job):
    fid, fold, row, matches = job
    folder = P / f"fold-{fold}"
    receipt = folder / "inference" / f"{fid}.json"
    digest(receipt, read(folder / "inferred.json")["receipts"][fid])
    rec = read(receipt)
    assert rec["field"] == fid and rec["fold"] == fold and rec["target_passes"] == [1, 1]
    assert rec["lock"] == read(P / "verification.json")["lock"]
    assert rec["image"] == row["work_image_sha256"] == row["image_sha256"]
    assert Path(row["image"]) == PT / "images" / f"{fid}.png"
    paths = {"raw": row["image"], "gt": row["masks"]["chloroplast"]}
    hashes = {"raw": rec["image"], "gt": row["mask_sha256"]["chloroplast"]}
    for k in ("C0", "Rim"):
        name = f"{fid}.{k}.chloroplast.png"
        paths[k] = str(folder / "predictions" / name)
        hashes[k] = rec["masks"][name]
    for k, path in paths.items():
        digest(path, hashes[k])
    raw, gt, c0, rim = [cv2.imread(path, cv2.IMREAD_UNCHANGED) for path in paths.values()]
    assert raw.shape == (1824, 2720, 3) and raw.dtype == np.uint8
    assert all(m.shape == raw.shape[:2] and m.dtype == np.uint16 for m in (gt, c0, rim))
    n_gt = np.count_nonzero(np.bincount(gt.ravel())[1:])
    assert n_gt == row["gt_chloroplast_instances"]
    border = np.unique(np.r_[gt[0], gt[-1], gt[:, 0], gt[:, -1]])
    left, right = [matches[matches.stream == "chloroplast." + k].set_index("gt_id")
                   for k in ("C0", "Rim")]
    both = left.index.intersection(right.index).sort_values()
    ids = both[~both.isin(border)].to_numpy()
    # Validate the complete pair roster, including excluded edge instances.
    for m, df in [(c0, left), (rim, right)]:
        i, j = df.index.to_numpy(), df.pred_id.to_numpy()
        assert df.index.is_unique and df.pred_id.is_unique
        assert np.array_equal(np.isin(i, border), df.border.to_numpy(bool))
        size0, size1 = np.bincount(gt.ravel())[i], np.bincount(m.ravel())[j]
        check(size1 / size0, df.area_ratio)
        lookup = np.zeros(int(gt.max())+1, dtype=int)
        lookup[i] = j
        fg = gt > 0
        inter = np.bincount(gt[fg], weights=(lookup[gt[fg]] == m[fg]), minlength=len(lookup))[i]
        assert np.all(inter / (size0 + size1 - inter) >= .5)

    support = (gt > 0) | (c0 > 0) | (rim > 0)
    # OpenCV reads BGR. Reference illumination uses the entire native field.
    ref = float(np.percentile(raw[:, :, 0], 90))
    pixels = raw[support].astype(float)
    b = pixels[:, 0]
    hi = pixels.max(1)
    sat = (hi - pixels.min(1)) / np.maximum(hi, 1.)
    od = -np.log10(np.clip((b / 255.) / max(ref / 255., 1e-4), 1e-3, 1.5))
    offset = np.log((ref + 1.) / (b + 1.))
    alternative = np.log(ref / np.maximum(b, 1.))

    def values(mask, labels):
        lab = mask[support]
        area = np.bincount(lab)[labels]
        def integrate(v):
            return np.bincount(lab, weights=v)[labels]
        return np.stack([integrate(od), integrate(sat)/area, area, integrate(alternative), integrate(offset)])

    truth = values(gt, ids)
    assert np.all(truth > 0)
    metrics = {}
    for name, mask, df in [("C0", c0, left), ("ChromaRim", rim, right)]:
        pred = values(mask, df.loc[ids, "pred_id"].to_numpy())
        errors = np.abs(pred / truth - 1)*100
        check(errors[2], np.abs(df.loc[ids, "area_ratio"]-1)*100)
        metrics[name] = dict(zip(MEASURES, np.median(errors, axis=1)))
    for key in ["raw", "gt"]:
        paths[key] = str(Path(paths[key]).relative_to(PT))
    return fid, dict(gt_chloroplasts=n_gt, both_matched=len(both), nonborder_n=len(ids),
                     blue_p90=ref, median_absolute_relative_error_pct=metrics,
                     paths=paths, sha256=hashes)


def build():
    provenance = locked_files(T, "report_sha256", ["summary.json", "ablation.csv", "matched_lengths.csv",
                             "paired_fields.csv", "contrasts.csv", "descriptives.csv"])
    provenance.update(locked_files(P, "artifacts", ["matched_morphology.csv", "master_43.csv"]))
    split = read(P / "locks/splits.json")
    ids = read(T / "summary.json")["43"]["ids"]
    assert len(set(ids)) == len(ids) == 43
    morphology = frame(P / "matched_morphology.csv")
    groups = morphology[morphology.stream.isin(["chloroplast.C0", "chloroplast.Rim"])].groupby("field")
    fields, jobs = {}, []
    for fold, spec in split.items():
        manifest = P.parent / f"clean_benchmark/folds/fold-{fold}.json"
        provenance[str(manifest)] = digest(manifest, spec["sha256"])
        masks = {r["id"]: r for r in read(manifest)["fields"] if r["split"] == "test"}
        assert set(masks) == set(spec["test"])
        for fid in spec["test"]:
            assert fid not in fields and fid not in spec["train"] + spec["val"]
            fields[fid] = dict(fold=int(fold), reactor=masks[fid]["reactor"],
                               prior_fold1_validation=fid in split["1"]["val"])
            jobs.append((fid, int(fold), masks[fid], groups.get_group(fid)))
    assert set(fields) == set(ids)
    lengths, ablation = cells(ids, fields)
    selectors = p1_results("diatom", ids, [(fields[f]["fold"], fields[f]["reactor"]) for f in ids], provenance)
    full = selectors["arms"]["CanonVerify-Full"]
    old = ablation["arms"]["Full"]
    check([full["pq"]["value"], full["fp"], full["fn"]], [old["pq_pct"], old["fp"], old["fn"]])
    check(full["pq"]["ci95"], old["pq_ci95_pct"])
    master = frame(P / "master_43.csv").set_index("method")
    recognition = {}
    for key in ("C0", "Rim"):
        r = master.loc[key]
        check(2*r.chl_tp50/(r.chl_n_gt+r.chl_n_pred), r.chl_rq)
        recognition[key] = dict(rq_pct=100*r.chl_rq, tp50=int(r.chl_tp50), fn=int(r.chl_n_gt-r.chl_tp50))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, (fid, r) in enumerate(pool.map(chloroplast, jobs), start=1):
            fields[fid]["chloroplast"] = r
            if j % 10 == 0 or j == len(ids):
                print(j, "verified fields", flush=True)
    chl = [fields[f]["chloroplast"] for f in ids]
    total = sum(r["gt_chloroplasts"] for r in chl)
    use = sum(r["nonborder_n"] for r in chl)
    assert total == 9049 and use == 7462
    analysis = {}
    for key in MEASURES:
        x, y = np.array([[r["median_absolute_relative_error_pct"][k][key] for r in chl]
                         for k in ("C0", "ChromaRim")])
        test = signed(x - y)
        analysis[key] = dict(C0=summarize(x), ChromaRim=summarize(y),
                             reduction_pct=100*(1-y.mean()/x.mean()), wins=test["positive"],
                             losses=test["negative"], ties=test["ties"], p=test["p"], W=test["W"])
        print(key, x.mean(), y.mean(), analysis[key]["reduction_pct"], test)
    return dict(p1a_selector=selectors, chloroplast_recognition=recognition,
                dataset="phaeodactylum_master", cohort=dict(fields=len(fields), cells=sum(job[2]["gt_cell_instances"] for job in jobs),
                            chloroplasts=total, common_nonborder_chloroplasts=use),
                sources_sha256=provenance, methods=dict(
                    design="Supervised four-fold OOF on two reactors. Raw and GT paths relative to dataset. Predictions relative to repository. Each field is held out in its own fold. Six were used as earlier Fold 1 validation fields.",
                    length="Predicted minus GT major-axis length, px. IoU >= 0.5 in all five original arms before adding P1-A, including border cells. Both tails are strict. Signed-rank tests on paired field means and their absolute values. MAE is mean absolute error in major-axis extent, not centerline length.",
                    ablation="Pooled PQ and total FP at IoU >= 0.5. PCA denotes CanonInst 1:1. PQ intervals and contrasts from locked tables. FP intervals recomputed with the same 10,000 fold x reactor bootstrap draws (seed 20261214). Pointwise CIs use 43 resampled fields. Original contrasts adjust six primary tests. P1-A independently tunes heuristic cutoffs and suppression on validation, with Holm over seven PQ contrasts. Deltas use unrounded estimates.",
                    chloroplast="Same nonborder GT IDs matched at IoU >= 0.5 to both methods. Median of 100 * abs(prediction / GT - 1) per field, then unweighted mean over 43 fields. Relative reductions use unrounded values.",
                    blue_OD="Author-specified Beer-Lambert proxy. Sum -log10(clip((B/255.0) / max(P90/255.0, 1e-4), 1e-3, 1.5)) over each mask. Whole-field blue percentile, native uint8 intensities. Mask-derived integrated blue optical-density proxy (same-image agreement).",
                    blue_OD_offset1_sensitivity="Sum ln[(P90(B) + 1) / (B + 1)] as an offset sensitivity check.",
                    blue_OD_floor1_sensitivity="Sum ln[P90(B) / max(B, 1)] as an offset sensitivity check.",
                    saturation="Mean pixel HSV saturation (max RGB - min RGB) / max RGB, black set to 0.",
                    area="Number of mask pixels.",
                    inference="Paired two-sided Wilcoxon signed-rank test, round differences to 12 decimals and omit zeros. Unadjusted except where marked Holm. Fields can share reactors and fold models."),
                cell_length=lengths, ablation=ablation, chloroplast=analysis, fields=fields)


if __name__ == "__main__":
    data = build()
    assert data["cohort"]["cells"] == 8962
    write(OUT, data)
