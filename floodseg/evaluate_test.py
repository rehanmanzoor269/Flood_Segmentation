"""One-shot Bolivia test: fixed VH cutoff vs a selected U-Net checkpoint on the same valid pixels.
Run once per pre-chosen model:  python evaluate_test.py --tag best"""
import argparse, json
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import read_tile, prepare
from metrics import Counts
from model import build_model, predict_prob_x
from train_unet import get_device


def overlay(pred, d):
    """grey = valid, blue = flood hit, orange = missed flood, red = false flood on permanent water, yellow = other FP."""
    img = np.full(pred.shape + (3,), 0.85, np.float32)
    p, ref, pw, v = pred & d["valid"], d["flood"], d["perm_wet"], d["valid"]
    img[~v] = 0.0
    img[p & ref] = (0.1, 0.4, 0.9)
    img[~p & ref] = (1.0, 0.6, 0.1)
    img[p & ~ref & ~pw & v] = (0.95, 0.9, 0.2)
    img[p & pw] = (0.9, 0.1, 0.1)
    return img


def pack(c, per_tile):
    return dict(vars(c), flood_iou_pct=100 * c.iou, pw_fpr_pct=100 * c.pw_fpr, mean_tile_iou_pct=100 * np.nanmean(per_tile))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/HandLabeled")
    ap.add_argument("--split", default="outputs/split.json")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tag", default="best")
    ap.add_argument("--thr", type=float, default=None, help="default: threshold stored in the checkpoint (chosen on validation)")
    ap.add_argument("--tile", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    suffix = "" if a.tag == "best" else f"_{a.tag}"
    split = json.load(open(a.split))
    cutoff = json.load(open(out / "baseline.json"))["cutoff_db"]
    dev = get_device()
    ck = torch.load(out / f"unet_{a.tag}.pt", map_location=dev)
    norm, jrc, thr = ck.get("norm", "fixed"), ck.get("jrc", False), a.thr if a.thr is not None else ck.get("thr", 0.5)
    net = build_model(ck.get("arch", "unet"), 3 if jrc else 2, ck["base"], pretrained=False).to(dev); net.load_state_dict(ck["model"]); net.eval()

    cs = {k: Counts() for k in ("baseline", "baseline_masked", "unet")}
    pt = {k: [] for k in cs}
    tiles = {}
    for t in split["test"]:
        d = read_tile(a.root, t)
        preds = {"baseline": d["s1"][1] <= cutoff,
                 "unet": predict_prob_x(net, prepare(d, norm, jrc), dev) >= thr}
        preds["baseline_masked"] = preds["baseline"] & ~d["perm"]
        for k, p in preds.items():
            cs[k].update(p, d)
            c = Counts(); c.update(p, d); pt[k].append(c.iou if d["flood"].any() else np.nan)
        tiles[t] = int(d["perm_wet"].sum())

    res = {"n_test_tiles": len(split["test"]), "vh_cutoff_db": cutoff, "unet_epoch": ck["epoch"],
           "unet_settings": {"norm": norm, "jrc_input": jrc, "threshold": thr}}
    for k in cs: res[k] = pack(cs[k], pt[k])
    res["difference_pp"] = {"flood_iou": res["unet"]["flood_iou_pct"] - res["baseline"]["flood_iou_pct"],
                            "pw_fpr": res["unet"]["pw_fpr_pct"] - res["baseline"]["pw_fpr_pct"]}
    json.dump(res, open(out / f"results{suffix}.json", "w"), indent=1)
    names = {"baseline": "Fixed VH threshold", "unet": f"U-Net [{a.tag}: norm={norm}, jrc={jrc}, thr={thr:.2f}]",
             "baseline_masked": "(ref) Fixed VH + JRC mask"}
    print(f"\n{'Method':<52}{'Flood IoU %':>12}{'PW-FPR %':>10}{'(mean tile IoU %)':>20}")
    for k in ("baseline", "unet", "baseline_masked"):
        r = res[k]; print(f"{names[k]:<52}{r['flood_iou_pct']:>12.2f}{r['pw_fpr_pct']:>10.2f}{r['mean_tile_iou_pct']:>20.2f}")
    print(f"{'Difference U-Net - baseline (pp)':<52}{res['difference_pp']['flood_iou']:>12.2f}{res['difference_pp']['pw_fpr']:>10.2f}")

    t = a.tile or max(tiles, key=lambda k: (tiles[k], k))
    d = read_tile(a.root, t)
    ref = np.zeros(d["valid"].shape + (3,), np.float32) + 0.85; ref[~d["valid"]] = 0
    ref[d["flood"]] = (0.1, 0.4, 0.9); ref[d["perm_wet"]] = (0.0, 0.7, 0.7)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.8))
    panels = [("A. Sentinel-1 VH", np.clip(d["s1"][1], -30, 0), "gray"), ("B. Reference (blue flood, teal wet perm. water)", ref, None),
              (f"C. Fixed VH <= {cutoff:.2f} dB", overlay(d["s1"][1] <= cutoff, d), None),
              (f"D. U-Net [{a.tag}]", overlay(predict_prob_x(net, prepare(d, norm, jrc), dev) >= thr, d), None)]
    for x, (title, im, cm) in zip(ax, panels):
        x.imshow(im, cmap=cm); x.set_title(title, fontsize=9); x.axis("off")
    fig.suptitle(f"{t} | red = false flood over permanent water, yellow = other FP, orange = missed flood", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"bolivia_comparison{suffix}.png", dpi=150)
    print("figure:", out / f"bolivia_comparison{suffix}.png", "| tile:", t)

