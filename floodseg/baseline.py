"""Fixed VH backscatter threshold: choose the cutoff on the validation event, save it."""
import argparse, json
import numpy as np
from data import read_tile


def select_cutoff(root, val_tiles, lo=-35.0, hi=-5.0, step=0.25):
    cuts = np.arange(lo, hi + step / 2, step)
    vh_flood, vh_non = [], []
    for t in val_tiles:
        d = read_tile(root, t)
        vh, v, f = d["s1"][1], d["valid"], d["flood"]
        vh_flood.append(vh[v & f])
        vh_non.append(vh[v & ~f])
    vf, vn = np.sort(np.concatenate(vh_flood)), np.sort(np.concatenate(vh_non))
    tp = np.searchsorted(vf, cuts, side="right")   # pixels with VH <= cutoff
    fp = np.searchsorted(vn, cuts, side="right")
    fn = len(vf) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    best = int(np.argmax(iou))                      # first max -> deterministic
    return float(cuts[best]), float(iou[best]), cuts.tolist(), iou.tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/HandLabeled")
    ap.add_argument("--split", default="outputs/split.json")
    ap.add_argument("--out", default="outputs/baseline.json")
    a = ap.parse_args()
    split = json.load(open(a.split))
    c, i, cuts, ious = select_cutoff(a.root, split["val"])
    json.dump({"cutoff_db": c, "val_iou": i, "cutoffs_tested": cuts, "val_iou_curve": ious}, open(a.out, "w"), indent=1)
    print(f"Selected VH cutoff = {c:.2f} dB, validation flood IoU = {i:.4f}")

