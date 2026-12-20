"""Native OOF crops and full-field scores. Run at the project root with the NestPose Python."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects
from skimage.measure import find_contours

from oof_sources import ASSETS, PAPER, check, digest, frame, locked_files, read, write
from figure_style import BLUE, GREEN, INK, LIGHT, ORANGE, SLATE, TEXT, Plate
from nestpose.metrics import _matching

P = Path("outputs/nestpose_v2_4fold")
T = P / "two_module"
SAM = Path("outputs/overlap50_audit/folds")
DATA = Path("/mnt/ssd0/sqzhou/datasets/phaeodactylum_master")
OUT = PAPER / "fig2_qualitative_meta.json"
PNG = "qualitative_comparison.png"
METHODS = ["Ground truth", "Cellpose-SAM v2", "CPDINO 3k C0", "NestPose"]
LEFTS = [64 + 618*i for i in range(5)]
W, H = 600, 390
BARS = 50


def failure(roster, scores):
    """Highest C0 IoU among Full misses with a 10-pixel margin, outside the pilot."""
    subset = scores[scores.field.isin(roster) & scores.Full.isna() & scores.C0.notna()]
    for r in subset.sort_values(["C0", "field", "gt_id"], ascending=[False, True, True]).itertuples():
        path = DATA / "cell" / (r.field + ".png")
        digest(path, roster[r.field]["mask_sha256"]["cell"])
        mask = cv2.imread(str(path), -1)
        box = find_objects(mask)[r.gt_id-1]
        if all(s.start >= 10 and s.stop <= n-10 for s, n in zip(box, mask.shape)):
            x, y = [(s.start+s.stop)//2 for s in reversed(box)]
            return r.field, [r.gt_id], [x-170, y-110, 340, 221]
    raise ValueError("No eligible Full miss")


def sources(fold, fid, row, target):
    base, new, audit = P / f"fold-{fold}", T / f"fold-{fold}", SAM / f"fold-{fold}"
    hashes = {}
    def receipt(path, expected):
        hashes[str(path)] = digest(path, expected)
        return read(path)
    old = receipt(base / f"inference/{fid}.json", read(base / "inferred.json")["receipts"][fid])
    full = receipt(new / f"{fid}.receipt.json", read(new / "inferred.json")["receipts"][fid])
    info = read(audit / "inference.json")
    sam = receipt(audit / f"fields/{fid}.json", info["fields_sha256"][fid])
    assert sam["selection_sha256"] == info["selection_sha256"] == digest(audit / "selection.json")
    assert old["lock"] == digest(P / "locks/campaign.json") == read(P / "verification.json")["lock"]
    assert full["lock"] == digest(T / "all_locked.json") == read(T / "verification.json")["lock"]
    assert full["field"] == old["field"] == fid and full["fold"] == old["fold"] == fold
    assert full["image"] == old["image"] == row["work_image_sha256"] == row["image_sha256"]
    assert full["c0_exact"] and full["target_passes"] == 1 and old["target_passes"] == [1, 1]
    grid = info["tiles"][f"sam_half/{target}/50"]
    assert (grid["side"], grid["stride"], grid["tiles"]) == (256, 128, 70)
    branch = "Full" if target == "cell" else "Rim"
    folder, rec = (new, full) if target == "cell" else (base, old)
    c0, nest = f"{fid}.C0.{target}.png", f"{fid}.{branch}.{target}.png"
    specs = [
        (Path(row["image"]), old["image"]),
        (Path(row["masks"][target]), row["mask_sha256"][target]),
        (audit / f"predictions/sam/{fid}.{target}.png", sam["masks_sha256"]["sam"][target]),
        (base / "predictions" / c0, old["masks"][c0]),
        (folder / "predictions" / nest, rec["masks"][nest]),
    ]
    arrays, paths = [], {}
    for name, (path, expected) in zip(["raw", *METHODS], specs):
        rel = str(path.relative_to(DATA) if path.is_absolute() else path)
        paths[name] = rel
        hashes[rel] = digest(path, expected)
        with Image.open(path) as im:
            assert im.size == (2720, 1824) and im.mode == ("RGB" if name == "raw" else "I;16")
            arrays.append(np.array(im))
    return arrays[0], arrays[1:], dict(branch=branch, paths=paths, sha256=hashes)


def compare(gt, pred, ids, crop):
    # Intersections are calculated before cropping. Match once across all instances.
    ng, npred = int(gt.max())+1, int(pred.max())+1
    fg = gt > 0
    z = gt[fg].astype(np.int64)*npred + pred[fg]
    inter = np.bincount(z, minlength=ng*npred).reshape(ng, npred)[1:, 1:]
    areas = np.bincount(pred.ravel())[1:]
    union = np.bincount(gt.ravel())[1:, None]+areas-inter
    mat = np.divide(inter, union, where=union>0, out=np.zeros_like(inter, float))
    i, j = _matching(mat, .50)
    mapping = dict(zip(i+1, j+1))
    records = []
    for label in ids:
        g = label-1
        best = mat[g].argmax()
        k = mapping.get(label)
        r = dict(gt_id=label, pred_id=k, best_iou=mat[g, best], best_pred_id=best+1 if mat[g, best] else None,
                 iou50=mat[g, k-1] if k else 0., intersection_px=inter[g, k-1] if k else 0,
                 union_px=union[g, k-1] if k else None,
                 predicted_pixels_outside_crop=areas[k-1]-(pred[crop]==k).sum() if k else None)
        if k:
            assert k == best+1 and (pred[crop] == k).any()
        records.append(r)
    return dict(targets=records, mean_iou50=np.mean([r["iou50"] for r in records]),
                visible_ids=np.setdiff1d(np.unique(pred[crop]), [0]).tolist())


def panel(raw, labels, target_ids, bar):
    """Only this column's labels provide pixels. All other visible instances remain in slate."""
    img = cv2.resize(raw, (W, H), interpolation=cv2.INTER_LINEAR)
    colors = dict(zip(target_ids, [BLUE, ORANGE]))
    if labels is not None:
        visible = np.setdiff1d(np.unique(labels), [0])
        contours = []
        for k in sorted(visible, key=lambda k: k in colors):
            m = labels == k
            rgb = np.array(list(bytes.fromhex(colors.get(k, SLATE)[1:])))
            focus = k in colors
            alpha = .54 if focus else .16
            cover = cv2.resize(m.astype("uint8"), (W, H), interpolation=cv2.INTER_NEAREST_EXACT)>0
            img[cover] = np.rint(img[cover]*(1-alpha)+rgb*alpha)
            for points in find_contours(m, .5, fully_connected="high"):
                xy = (points[:, ::-1]+.5)*[W/m.shape[1], H/m.shape[0]]-.5
                contours.append((np.rint(xy*16).astype("int32"), rgb.tolist(), focus))
        for pts, color, focus in contours:
            closed = np.array_equal(pts[0], pts[-1])
            if focus:
                cv2.polylines(img, [pts], closed, (255, 255, 255), 7, cv2.LINE_AA, shift=4)
            cv2.polylines(img, [pts], closed, color, 4 if focus else 2, cv2.LINE_AA, shift=4)
    right, y = W-20, H-23
    n = bar*W/raw.shape[1]
    left = right-int(n)
    img[y-6:y+6, left-3:right+2] = (23, 37, 55)
    img[y-4:y+4, left:right] = 255
    img[y-4:y+4, left-1] = np.rint(np.array([23, 37, 55])+(n % 1)*np.array([232, 218, 200]))
    return img


def make_row(letter, fid, ids, xywh, roster, scores):
    row = roster[fid]
    fold = row["fold"]
    target = "chloroplast" if letter == "C" else "cell"
    rgb, masks, meta = sources(fold, fid, row, target)
    x, y, w, h = xywh
    crop = np.s_[y:y+h, x:x+w]
    assert w*H == h*W and rgb[crop].shape[:2] == (h, w)
    gt = masks[0]
    parts = {}
    for label in ids:
        assert np.count_nonzero(gt == label) == np.count_nonzero(gt[crop] == label)
        parts[str(label)] = sorted(cv2.connectedComponentsWithStats(
            np.uint8(gt[crop] == label))[2][1:, 4].tolist(), reverse=True)
    if letter in "AB":
        assert len(parts[str(ids[0])]) >= 2
    methods, panels = {}, [panel(rgb[crop], None, [], BARS)]
    for name, mask in zip(METHODS, masks):
        r = compare(gt, mask, ids, crop)
        methods[name] = r
        panels.append(panel(rgb[crop], mask[crop], [item["pred_id"] for item in r["targets"]], BARS))
    if target == "cell":
        for name, key in zip(METHODS[2:], ["C0", "Full"]):
            for item in methods[name]["targets"]:
                sel = scores[(scores.field == fid) & (scores.gt_id == item["gt_id"])]
                assert len(sel) == 1 and sel.cross.item() == (len(parts[str(item["gt_id"])]) >= 2)
                check(item["iou50"], sel[key].fillna(0).item())
    sam, c0, full = [methods[k]["mean_iou50"] for k in METHODS[1:]]
    if letter == "D":
        assert full == 0 and sam >= .5 and c0 >= .5
    else:
        assert full > max(sam, c0)
    if letter == "C":
        assert np.round([sam, c0, full], 3).tolist() == [.660, .769, .882]
    meta.update(row=letter, field=fid, fold=fold, target_type=target, gt_ids=ids,
                gt_component_areas_px=parts, crop_xyxy=[x, y, x+w, y+h], bar_px=BARS, methods=methods)
    print(letter, fid, ids, [float(v) for v in (sam, c0, full)])
    return meta, panels


def render():
    hashes = locked_files(T, "report_sha256", ["matched_iou_by_gt.csv"])
    scores = frame(T / "matched_iou_by_gt.csv")
    split = read(P / "locks/splits.json")
    roster = {}
    for f, spec in split.items():
        path = P.parent / f"clean_benchmark/folds/fold-{f}.json"
        hashes[str(path)] = digest(path, spec["sha256"])
        for row in read(path)["fields"]:
            if row["split"] == "test" and row["id"] not in split["1"]["val"]:
                fid = row["id"]
                assert fid in spec["test"] and fid not in spec["train"]+spec["val"] and fid not in roster
                roster[fid] = dict(row, fold=int(f))
    assert len(roster) == 37
    choices = [("40T-3-17", [183, 135], [788, 1499, 340, 221]),
               ("40T-3-6", [243], [1535, 518, 340, 221]),
               ("40T-2-30", [41], [185, 40, 180, 117]),
               failure(roster, scores)]
    data = dict(dataset="phaeodactylum_master", sources_sha256=hashes,
                coordinates="Zero-based native xyxy with exclusive upper bounds. Raw and GT paths relative to dataset, prediction and receipt paths relative to repository.",
                design="Post hoc OOF examples outside six Fold 1 pilot validation fields. A-C show successes. D shows a Full miss.",
                selection=dict(A="Illustrative shape correction of a two-cell crossing. Only 183 is disconnected. Both baselines have two separate matches.",
                               B="Crowded crossing with shortened C0 and SAM predictions and Full IoU above 0.75.",
                               C="Preidentified rim example for chloroplast 41.",
                               D="Among C0 matches with no Full match at 0.50 and >=10 pixels from every field edge, take highest C0 IoU. Break ties by field, then GT ID."),
                scoring="Full-field one-to-one IoU >= 0.50. Unmatched scored zero. Also retain unthresholded best IoU. A averages both target IoUs.",
                display="Native RGB, linear interpolation. Independent label maps per column. Nearest-neighbor fills, native 0.5 contours. First target blue, second orange, other instances slate. 50% tile overlap.",
                rows=[])
    p = Plate(3200, 2390)
    p.text(64, 65, r"$\it{P.\ tricornutum}$", 12, INK, True)
    p.text(3136, 65, "Post hoc selected OOF examples (Rows A–C successes, Row D failure/trade-off)",
           10.2, INK, True, "right")
    p.line(64, 121, 3136, 121, LIGHT)
    heads = [("Raw brightfield", "Native RGB"), ("Ground truth", "Reference instances"),
             ("Cellpose-SAM v2", "50% overlap"), ("CPDINO 3k · C0", "50% overlap"),
             ("NestPose · 50%", "Two-module Full + ChromaRim")]
    for j, (x, (name, sub)) in enumerate(zip(LEFTS, heads)):
        p.text(x+W/2, 185, name, 11, GREEN if j==4 else INK, True, "center")
        p.text(x+W/2, 242, sub, 8.65 if j==4 else 9.15, TEXT, False, "center")
    images = []
    for i, (letter, name, spec) in enumerate(zip("ABCD", ["Crossing pair", "Truncated crossing", "Chloroplast rim", "Missed by Full"], choices)):
        meta, panels = make_row(letter, *spec, roster, scores)
        data["rows"].append(meta)
        top = 371 + i*494
        y = top - 53
        p.text(64, y, letter, 13, ORANGE if i==3 else INK, True)
        p.text(141, y, name, 10.3, INK, True)
        p.text(LEFTS[1]+W/2, y, meta["field"]+"   ·   ID "+" + ".join(map(str, meta["gt_ids"])),
               9.2, TEXT, False, "center")
        for j, (x, panel_data) in enumerate(zip(LEFTS, panels)):
            p.fig.figimage(panel_data, xo=x, yo=p.h-top-H, origin="upper")
            images.append((x, top, panel_data))
            if j < 2:
                continue
            rec = meta["methods"][METHODS[j-1]]
            score = rec["mean_iou50"]
            label = ("Mean IoU  " if i == 0 else "IoU  ") + f"{score:.3f}"
            if score == 0:
                label = f'Miss  ·  best IoU {rec["targets"][0]["best_iou"]:.3f}'
            p.text(x+W/2, y, label, 9.9, (GREEN if score else ORANGE) if j==4 else TEXT,
                   j==4, "center")
    p.line(64, 2280, 3136, 2280, LIGHT)
    p.text(64, 2337, "IoUs computed on full-field masks   ·   50 px scale bars", 9.1, INK)
    p.text(3136, 2337, "Blue and orange mark target matches. Slate marks other instances.", 9.1, TEXT, False, "right")
    write(OUT, data)
    p.save(PNG, OUT)
    with Image.open(ASSETS / PNG) as im:
        png = np.asarray(im.convert("RGB"))
        assert all(np.array_equal(png[y:y+H, x:x+W], pixels) for x, y, pixels in images)
    print("20/20 registered PNG crops verified")


if __name__ == "__main__":
    render()
