"""Rebuild Fig. 5 summary and verify the selected full-well matches against raw masks.

Run from the NestPose root with PYTHONDONTWRITEBYTECODE=1 and
PYTHONPATH="$PWD/src:$PWD/outputs/runtime/pydeps" /mnt/ssd0/sqzhou/envs/nestpose-s8-sota/bin/python docs/paper/scripts/fig5_data.py
"""
from pathlib import Path

import cv2
import numpy as np
import tifffile

from oof_sources import PAPER, check, digest, draws, frame, locked_files, p1_results, read, signed, write
from nestpose.metrics import _matching

B = Path("outputs/bbbc010_generalization")
W = B / "two_module"
OUT = PAPER / "fig5_bbbc010_roi_meta.json"
SAM, C0, FULL = "cpsam_v2_3k", "cpdino_3k", "two_amodal"
ARMS = [SAM, C0, "flow0", "canon_amodal", "two_exclusive", FULL]
NAMES = ["Cellpose-SAM v2 · 3k", "C0 · flow 0.4", "C0 · flow 0.0", "CanonInst 1:1",
         "Two-module exclusive", "Two-module amodal"]
ENDPOINTS = ["pq", "ap75", "cross10_r75", "cross10_length_mae_px", "cross10_area_mae_px"]
# Explicit post-hoc examples. Each target is entirely inside the crop.
CHOICES = [("C16", [2, 9], [262, 346, 432, 482]), ("A11", [2, 8], [424, 213, 544, 309])]


def tables():
    sources = locked_files(W, "sha256", ["summary_100oof.json", "ablation_100oof.csv",
                                        "contrasts_100oof.csv", "lock_timestamps.json"])
    for name in ["descriptives.csv", "per_well.csv", "matched_morphology.csv", "worm_transitions.csv"]:
        sources[str(W/name)] = digest(W/name)
    src = read(W / "summary_100oof.json")["models"]
    a = frame(W / "ablation_100oof.csv").query("gt == 'amodal'").set_index("model")
    c = frame(W / "contrasts_100oof.csv").query(
        "gt == 'amodal' and method == @FULL and reference == @C0").set_index("metric")
    desc = frame(W / "descriptives.csv").query("gt == 'amodal'").set_index(["method", "metric"])
    wells = frame(W / "per_well.csv").query("gt == 'amodal'").set_index(["method", "well"])
    matches = frame(W / "matched_morphology.csv").query("gt == 'amodal'")
    splits = read(B / "splits_4fold.json")
    roster = {w: f["fold"] for f in splits["folds"] for w in f["well_ids"]["test"]}
    assert len(roster) == 100 and len(wells) == 600 and set(a.index) == set(ARMS)
    assert (a[["wells", "n_gt", "cross1_n_gt", "cross10_n_gt"]].values == [100, 1407, 453, 367]).all()
    # Re-pool each bootstrap draw from the hash-verified per-well numerators.
    order = sorted(roster)
    ref = src[C0]["amodal"]["fields"]
    idx = draws((ref[w]["fold"], ref[w]["control"]) for w in order)
    arms, boot = {}, {}
    for arm, label in zip(ARMS, NAMES):
        s, r = src[arm]["amodal"], a.loc[arm]
        assert {w: v["fold"] for w, v in s["fields"].items()} == roster
        assert wells.loc[arm].fold.to_dict() == roster
        m = matches[(matches.method == arm) & (matches.overlap >= 10)]
        check([s["pq"], s["ap75"], s["subsets"]["cross10"]["r75"], len(m),
               (m.pred_length-m.gt_length).abs().mean(), (m.pred_area-m.gt_area).abs().mean()],
              [r.pq, r.ap75, r.cross10_r75, r.cross10_n, r.cross10_length_mae_px, r.cross10_area_mae_px])
        arms[arm] = dict(label=label, matched_cross10=int(r.cross10_n), hits75=int(r.cross10_tp75))
        parts = []
        for w in order:
            well = s["fields"][w]
            all_gt, cross = [well["subsets"][group] for group in ("all", "cross10")]
            count = all_gt["n_gt"] + well["n_pred"]
            matched = [v for v in well["all_morph"].values() if v[-1] >= 10]
            errors = [sum(abs(v[j] - v[j+2]) for v in matched) for j in (0, 1)]
            parts.append([(2*all_gt["iou50_sum"], count),
                          (all_gt["tp75"]/(count-all_gt["tp75"]), 1),
                          (cross["tp75"], cross["n_gt"]),
                          (errors[0], len(matched)), (errors[1], len(matched))])
        for j, k in enumerate(ENDPOINTS):
            u, v = np.asarray(parts)[:, j, :].T
            row = desc.loc[(arm, k)]
            check(row.estimate, r[k])
            scale = 100 if k in ENDPOINTS[:3] else 1
            boot[arm, k] = scale * u[idx].sum(1) / v[idx].sum(1)
            check(np.quantile(boot[arm, k], [.025, .975]), scale*np.array([row.ci_low, row.ci_high]))
            arms[arm][k] = dict(value=scale*r[k], ci95=[scale*row.ci_low, scale*row.ci_high])
    contrasts = {}
    for k in ENDPOINTS:
        r = c.loc[k]
        a0, a1 = [arms[m][k]["value"] for m in (C0, FULL)]
        check([a0, a1, a1-a0], [r.comparator, r.estimate, r.delta])
        d = (wells.loc[FULL, :][k] - wells.loc[C0, :][k]).dropna()
        check(np.quantile(boot[FULL, k]-boot[C0, k], [.025, .975]), [r.ci_low, r.ci_high])
        if k in ENDPOINTS[:3]:
            d = 100*d
        test = signed(d if r.direction == "higher" else -d)
        check([test["n"], test["p"], test["positive"], test["negative"], test["ties"]],
              [r.n_wells, r.wilcoxon_p, r.wins, r.losses, r.ties])
        contrasts[k] = dict(unit=r.unit, delta=r.delta, ci95=[r.ci_low, r.ci_high],
                            wells=int(r.n_wells), wins=int(r.wins), losses=int(r.losses),
                            ties=int(r.ties), p=r.wilcoxon_p)
        if k in ENDPOINTS[3:]:
            contrasts[k]["reduction_pct"] = 100*(1-a1/a0)
        if k == "pq":
            contrasts[k]["p_holm"] = r.holm_primary
    anchor = p1_results("bbbc010", order, [(ref[w]["fold"], ref[w]["control"]) for w in order], sources)
    for k, v in [("pq", "pq"), ("ap75", "ap75"), ("cross_r75", "cross10_r75")]:
        for field in ("value", "ci95"):
            check(anchor["arms"]["NativeAnchor Full"][k][field], arms[FULL][v][field])
    common = common_morphology(matches, c, order, idx)
    return dict(sources_sha256=sources, arms=arms, amodal_minus_c0=contrasts,
                p1b_anchor=anchor, common_crossing=common,
                cohort=dict(wells=len(roster), worms=int(a.n_gt.iloc[0]),
                            crossing_any=int(a.cross1_n_gt.iloc[0]), crossing_ge10=int(a.cross10_n_gt.iloc[0])))


def common_morphology(matches, contrasts, order, idx):
    """Pair on GT worm identity, not on prediction index or unpaired well means."""
    def matched(arm):
        t = matches[(matches.method == arm) & (matches.overlap >= 10)]
        assert t.iou.min() >= .5
        result = t.set_index(["well", "label"])
        assert result.index.is_unique
        return result
    pairs = matched(C0).add_suffix("_c0").join(matched(FULL).add_suffix("_full"), how="inner")
    for k in ("gt_length", "gt_area", "overlap", "fold"):
        check(pairs[k+"_c0"], pairs[k+"_full"])
    n = pairs.groupby(level=0).size().reindex(order, fill_value=0)
    assert n.sum() == 302 and (n > 0).sum() == 85
    out = dict(worms=len(pairs), wells=int((n > 0).sum()), by_well={w: dict(n=int(n[w])) for w in order if n[w]})
    counts = n.to_numpy()
    for measurement in ("length", "area"):
        row = contrasts.loc["cross10_common_"+measurement+"_mae_px"]
        check([row.denominator, row.reference_denominator], [len(pairs)]*2)
        avg, boot, per = [], [], []
        for arm in ("c0", "full"):
            err = (pairs["gt_"+measurement+"_c0"] - pairs["pred_"+measurement+"_"+arm]).abs()
            sums = err.groupby(level=0).sum().reindex(order, fill_value=0)
            avg.append(err.mean())
            boot.append(sums.to_numpy()[idx].sum(1)/counts[idx].sum(1))
            per.append((sums/n).dropna())
            for well, value in per[-1].items():
                out["by_well"][well][arm+"_"+measurement+"_mae"] = value
        test = signed(per[0]-per[1])
        check(avg, [row.comparator, row.estimate])
        check([test["positive"], test["negative"], test["ties"], test["n"], test["p"], avg[1]-avg[0]],
              [row.wins, row.losses, row.ties, row.n_wells, row.wilcoxon_p, row.delta])
        check(np.quantile(boot[1]-boot[0], [.025, .975]), [row.ci_low, row.ci_high])
        out[measurement] = dict(c0=avg[0], full=avg[1], reduction_pct=100*(1-avg[1]/avg[0]),
                                delta=row.delta, ci95=[row.ci_low, row.ci_high], unit=row.unit,
                                wins=int(row.wins), losses=int(row.losses), ties=int(row.ties), p=row.wilcoxon_p)
    return out


def load_well(well):
    """Return separate full-resolution mask stacks, preserving every amodal intersection."""
    s = read(B / "splits_4fold.json")
    [f] = [r for r in s["folds"] if well in r["well_ids"]["test"]]
    assert well not in f["well_ids"]["train"] + f["well_ids"]["val"]
    fold = f["fold"]
    root = Path(s["image_root"])
    raw_path = root / f["test"][f["well_ids"]["test"].index(well)]
    assert f"_{well}_w2_" in raw_path.name
    gt = sorted((root.parent / "BBBC010_v1_foreground_eachworm").glob(f"{well}_*.png"))
    archives = read(B / "archives.json")
    hashes = {}
    for path in [raw_path, *gt]:
        k = path.parent.name
        hashes[str(path.relative_to(root.parent))] = digest(path, archives[k]["uncompressed_sha256"][f"{k}/{path.name}"])
    raw = tifffile.imread(raw_path)
    assert raw.shape == (520, 696) and raw.dtype == np.uint16 and raw.max() <= 4095
    stacks = {"GT": np.stack([cv2.imread(str(path), -1) > 0 for path in gt])}
    base = B / f"fold-{fold}"
    inf = read(base / "inference.json")
    assert digest(B / "splits_4fold.json") == inf["split_sha256"]
    rec = read(base / "receipts" / f"{well}.json")
    assert rec["part"] == "test" and rec["mode"] == "exact"
    paths = dict(raw=str(raw_path.relative_to(root.parent)), GT=[str(p.relative_to(root.parent)) for p in gt])
    for arm in (SAM, C0):
        lab = inf["predictions"][arm][well]
        assert rec["labels"][arm] == lab
        path = base / lab["file"]
        hashes[str(path)] = digest(path, lab["sha256"])
        labels = cv2.imread(str(path), -1)
        assert np.array_equal(np.unique(labels), np.arange(labels.max()+1))
        stacks[arm] = labels[None] == np.arange(1, labels.max()+1)[:, None, None]
        paths[arm] = str(path)
    lock = read(W / "lock_timestamps.json")
    folder = W / f"fold-{fold}"
    digest(folder / "predicted.json", lock["prediction_receipts"][str(fold)]["sha256"])
    pred = read(folder / "predicted.json")
    assert pred["start"]["lock"] == lock["all_locked_sha"] == digest(W / "all_locked.json")
    assert lock["all_locked"] < pred["start"]["utc"] < pred["done"]
    assert list(pred["wells"]) == f["well_ids"]["test"]
    path = folder / f"{well}.npz"
    paths[FULL] = str(path)
    record = pred["wells"][well]
    hashes[str(path)] = digest(path, record["sha256"])
    with np.load(path, allow_pickle=False) as z:
        assert (z["kept"]+1).tolist() == record["kept"]
        stacks[FULL] = np.unpackbits(z["completed"][z["kept"]], axis=2, count=raw.shape[1]).astype(bool)
        assert np.array_equal(stacks[FULL].any(0), z["exclusive"] > 0)
    for m in stacks.values():
        assert m.shape[1:] == raw.shape and m.any((1, 2)).all()
    return raw, stacks, dict(well=well, fold=fold, control="mostly_live" if int(well[1:]) <= 12
                             else "mostly_dead", paths=paths, sha256=hashes)


def pair_metrics(gt, pred, targets, rows, archived):
    inter = np.stack([pred[:, mask].sum(1) for mask in gt])
    union = gt.sum((1, 2))[:, None] + pred.sum((1, 2)) - inter
    iou = inter / union
    i, j = _matching(iou, .5)
    assert dict(zip(i+1, j+1)) == rows.pred.to_dict()
    check(iou[i, j], rows.loc[i+1, "iou"])
    scores = np.zeros(len(gt))
    scores[i] = iou[i, j]
    check(scores, archived)
    mapping = dict(zip(i, j))
    entries = []
    for label in targets:
        g = label-1
        p = mapping.get(g)
        best = int(iou[g].argmax())
        entries.append(dict(gt_id=label, pred_id=None if p is None else int(p+1),
                            iou50=scores[g], best_pred_id=best+1, best_iou=iou[g, best],
                            intersection_px=0 if p is None else inter[g, p],
                            union_px=None if p is None else union[g, p]))
    return dict(worms=entries, pair_mean_iou50=np.mean([r["iou50"] for r in entries]))


def example(well, targets, box):
    raw, stacks, meta = load_well(well)
    x0, y0, x1, y1 = box
    sl = np.s_[y0:y1, x0:x1]
    gt = stacks["GT"]
    pair = gt[np.array(targets)-1]
    ov = (pair[0] & pair[1]).sum()
    assert ov >= 10 and pair[:, sl[0], sl[1]].sum() == pair.sum()
    assert not any(np.any(m[[0, -1]]) or np.any(m[:, [0, -1]]) for m in pair[:, sl[0], sl[1]])
    results, visible = {}, {}
    matches = frame(W / "matched_morphology.csv").query("gt == 'amodal' and well == @well")
    transition = frame(W / "worm_transitions.csv").query("well == @well").sort_values("gt_id")
    check(transition.shared, gt[:, gt.sum(0)>1].sum(1))
    for k, m in stacks.items():
        visible[k] = (np.flatnonzero(m[:, sl[0], sl[1]].any((1, 2)))+1).tolist()
        if k == "GT":
            continue
        results[k] = pair_metrics(gt, m, targets, matches[matches.method == k].set_index("label"),
                                  transition[k+"_iou50"])
    assert min(v["iou50"] for v in results[C0]["worms"]) < .70
    assert min(v["iou50"] for v in results[FULL]["worms"]) > .85
    for arm in (SAM, C0, FULL):
        for row in results[arm]["worms"]:
            if row["pred_id"] is not None:
                assert row["pred_id"] in visible[arm]
    recovered = stacks[FULL][[v["pred_id"]-1 for v in results[FULL]["worms"]]]
    overlap_pred = (recovered[0] & recovered[1]).sum()
    assert overlap_pred > 0 and recovered[:, sl[0], sl[1]].sum() == recovered.sum()
    assert all(cv2.connectedComponents(m.astype("uint8"))[0] == 2 for m in recovered)
    assert raw[sl].max() <= 2800
    meta.update(display_limits=[0, 2800], scale_bar_px=20, gt_ids=targets, crop_xyxy=box, crop_wh=[x1-x0, y1-y0], gt_pair_overlap_px=ov,
                amodal_pair_overlap_px=overlap_pred, visible_ids=visible, methods=results,
                native_intensity_range=[raw[sl].min(), raw[sl].max()])
    print(well, "target IoUs", {k: [v["iou50"] for v in r["worms"]] for k, r in results.items()})
    return meta


def build():
    d = tables()
    d["methods"] = dict(
        design="Four-fold supervised OOF on one BBBC010 plate. Amodal GT for six original arms and the P1-B DirectUnwarp control. Two-module amodal is NativeAnchor Full.",
        scales="PQ, crossing R75 and overall AP75 in percent. AP75 is mean per-well TP/(TP+FP+FN). R75 on worms sharing >=10 pixels. Any overlap defines prevalence only.",
        morphology="Crossing MAE for C0 and NativeAnchor on their own matches at IoU >= 0.50 and on 302 shared GT IDs in 85 wells. Principal-axis length in px, area in px^2. The P1-B comparison against DirectUnwarp is separate.",
        inference="Two-sided paired Wilcoxon on nonzero well differences. Separate Holm families for the original and P1-B comparisons across amodal PQ/RQ/SQ. Other displayed p values are nominal. 95% percentile CIs from 10,000 fold x control bootstrap samples, seed 20261214.",
        selection="Post-hoc illustrative crossing pairs with at least 10 shared pixels, C0 below 0.70 or missing on at least one, and two distinct intact amodal predictions above 0.85. Both targets must fit fully.",
        scoring="Full-well one-to-one matching at IoU >= 0.50, as in worm_transitions.csv. Pair mean includes zero for an unmatched target. Best IoU without assignment is separately recorded.",
        coordinates="Dataset files relative to BBBC010 raw root, predictions relative to repository. Zero-based [x0,y0,x1,y1), native w2, upper left origin. GT numbering follows sorted eachworm PNGs. Amodal IDs are one-based positions after indexing completed by kept.",
        rendering="Same raw w2 crop per row, fixed linear intensity scale for all panels. All visible labels drawn from that column's own masks. Colors identify the two target matches, with other labels in slate.")
    d["examples"] = [example(*choice) for choice in CHOICES]
    return d


if __name__ == "__main__":
    write(OUT, build())
