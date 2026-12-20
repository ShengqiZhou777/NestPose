"""Replace only the split direction, leaving previous automatic parent selection fixed."""

import cv2
import pandas as pd
from crops import image
from evaluate import Field
from fit import check_gpu
from geometry import apply_plan, parents
from inputs import development, masks
from rank_features import ROOT
from suggest import lines_for, propose
from survey import OUT

from nestpose.cli import _save_mask
from nestpose.data import sha256, write_json


def main():
    check_gpu()
    cv2.setNumThreads(1)
    out = ROOT / "automatic"
    out.mkdir(exist_ok=False)
    details = []
    for source in ("d4", "full119"):
        selected = pd.read_csv(OUT / f"scores_val_{source}/events.csv")
        selected = selected[
            (selected.method == "adaptive") & (selected.action == "split")
        ][["field", "parent"]]
        for r in development("val"):
            parent, child = masks(r, source)
            mids = set(selected.loc[selected.field == r["id"], "parent"])
            items = [c for c in parents(parent, child) if c.candidate.parent_id in mids]
            assert len(items) == len(mids)
            rgb = image(r)
            if source == "d4" and r["id"] == "40T-3-30":
                propose(
                    rgb, parent, child, {134, 166, 243}, OUT, ROOT / "review_example"
                )
            options = {c.candidate.parent_id: lines_for(c, rgb, OUT) for c in items}
            candidates = {}
            for mode in ("conditioned", "balanced"):
                cuts = {mid: d[mode][1] for mid, d in options.items() if mode in d}
                proposed = apply_plan(child, items, cuts, set())
                _save_mask(out / f"{source}.{r['id']}.{mode}.png", proposed, "png")
                candidates[mode] = (proposed, cuts)
            field = Field(r, parent, child)
            _, original = field.match(child)
            for mode, (proposal, cuts) in candidates.items():
                report, correct = field.match(proposal)
                details.append(
                    {
                        **report,
                        "source": source,
                        "method": mode,
                        "edits": len(cuts),
                        "gain": len(correct - original),
                        "loss": len(original - correct),
                    }
                )
            print(source, r["id"], len(mids), flush=True)
    d = pd.DataFrame(details)
    d.to_csv(out / "scores.csv", index=False)
    table = d.groupby(["source", "method"]).sum(numeric_only=True)
    table["f1"] = (
        200
        * table.strict_multi_tp
        / (table.gt_multi_parents + table.pred_multi_parents)
    )
    table["pq"] = 200 * table.child_sum / table.child_n
    table["pair_f1"] = 200 * table.pairing_tp / (table.gt_pairs + table.pred_pairs)
    keys = ["edits", "gain", "loss", "strict_multi_tp", "f1", "pq", "pair_f1"]
    table[keys].to_csv(out / "summary.csv")
    write_json(
        out / "receipt.json",
        {"files": {fp.name: sha256(fp) for fp in out.glob("*.png")}},
    )
    print(table[keys].to_string())


if __name__ == "__main__":
    main()
