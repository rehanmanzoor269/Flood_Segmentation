"""Train the U-Net on training events; keep the checkpoint with best flood IoU on the validation event.
Defaults reproduce the original experiment. Optional improvements (all chosen on validation only):
  --norm tile   per-tile standardisation        --tune_thr  tune the probability threshold on validation
  --jrc         EXTENSION: add JRC permanent-water map as input (not SAR-only any more)"""
import argparse, json, random
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from data import read_tile, prepare
from metrics import Counts
from model import build_model, TileDataset, masked_loss, predict_prob_x


def get_device():
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"


def load_cache(root, tiles, norm, jrc):
    out = []
    for t in tiles:
        d = read_tile(root, t)
        out.append((prepare(d, norm, jrc), {k: d[k] for k in ("valid", "flood", "perm_wet")}))
    return out


def val_probs(model, cache, dev):
    model.eval()
    return [predict_prob_x(model, x, dev) for x, _ in cache]


def score(probs, cache, thr):
    c = Counts()
    for p, (_, d) in zip(probs, cache):
        c.update(p >= thr, d)
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/HandLabeled")
    ap.add_argument("--split", default="outputs/split.json")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tag", default="best", help="name of this run -> unet_<tag>.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--arch", default="unet", help="unet = from scratch; resnet34 = transfer learning (ImageNet encoder)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--norm", choices=["fixed", "tile"], default="fixed")
    ap.add_argument("--jrc", action="store_true")
    ap.add_argument("--tune_thr", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    split = json.load(open(a.split))
    dev = get_device()
    print(f"device: {dev} | train {len(split['train'])} | val {len(split['val'])} (Bolivia NOT touched) | norm={a.norm} jrc={a.jrc} arch={a.arch}")
    cache = load_cache(a.root, split["val"], a.norm, a.jrc)

    dl = DataLoader(TileDataset(a.root, split["train"], a.crop, True, a.repeat, a.norm, a.jrc), batch_size=a.bs,
                    shuffle=True, num_workers=a.workers, drop_last=True)
    model = build_model(a.arch, 3 if a.jrc else 2, a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ckpath = out / f"unet_{a.tag}.pt"
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0
        for x, y, m in dl:
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            opt.zero_grad(); loss = masked_loss(model(x), y, m); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        c = score(val_probs(model, cache, dev), cache, 0.5)
        hist.append(dict(epoch=ep, train_loss=tot / len(dl), val_iou=c.iou, val_pw_fpr=c.pw_fpr))
        flag = ""
        if c.iou > best:
            best = c.iou; flag = "  <- best"
            torch.save({"model": model.state_dict(), "epoch": ep, "val_iou": best, "base": a.base,
                        "norm": a.norm, "jrc": a.jrc, "thr": 0.5, "arch": a.arch}, ckpath)
        print(f"ep {ep:3d}  loss {tot/len(dl):.4f}  val IoU {c.iou:.4f}{flag}")

    ck = torch.load(ckpath, map_location=dev)
    thr, v_at_thr = 0.5, best
    if a.tune_thr:
        model.load_state_dict(ck["model"])
        probs = val_probs(model, cache, dev)
        grid = np.arange(0.05, 0.951, 0.05)
        ious = [score(probs, cache, t).iou for t in grid]
        thr, v_at_thr = float(grid[int(np.argmax(ious))]), float(np.max(ious))
        ck["thr"] = thr; torch.save(ck, ckpath)
        print(f"tuned threshold on validation: {thr:.2f} (val IoU {best:.4f} -> {v_at_thr:.4f})")
    json.dump({"args": vars(a), "history": hist, "best_epoch": ck["epoch"], "best_val_iou_at_0.5": best,
               "thr": thr, "val_iou_at_thr": v_at_thr}, open(out / f"train_log_{a.tag}.json", "w"), indent=1)
    print(f"saved {ckpath} | val IoU = {v_at_thr:.4f}")

