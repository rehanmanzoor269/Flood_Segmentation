"""Sen1Floods11 hand-labelled subset: tile reading, reference maps, event-level split."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio

TEST_EVENT = "Bolivia"


def list_tiles(root):
    if not (Path(root) / "S1Hand").is_dir():
        raise FileNotFoundError(f"{Path(root).resolve()}/S1Hand not found. Run `python download_data.py` first.")
    return sorted(p.name[: -len("_S1Hand.tif")] for p in (Path(root) / "S1Hand").glob("*_S1Hand.tif"))


def event_of(tile_id):
    return tile_id.split("_")[0]


def read_tile(root, tid):
    """Returns s1 (2,H,W) in dB [VV,VH] plus boolean maps.
    valid     : label is not -1 and S1 is finite
    flood     : labelled wet AND not JRC permanent water   (reference flood)
    perm_wet  : labelled wet AND JRC permanent water        (wet permanent water)
    """
    root = Path(root)
    with rasterio.open(root / "S1Hand" / f"{tid}_S1Hand.tif") as f:
        s1 = f.read().astype(np.float32)
    with rasterio.open(root / "LabelHand" / f"{tid}_LabelHand.tif") as f:
        label = f.read(1)
    with rasterio.open(root / "JRCWaterHand" / f"{tid}_JRCWaterHand.tif") as f:
        jrc = f.read(1)
    valid = (label != -1) & np.isfinite(s1).all(axis=0)
    wet, perm = label == 1, jrc == 1
    return {
        "s1": np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0),
        "valid": valid,
        "perm": perm,
        "flood": wet & ~perm & valid,
        "perm_wet": wet & perm & valid,
    }


def prepare(d, norm="fixed", jrc=False):
    """Network input (C,H,W). norm='fixed': fixed dB scaling. norm='tile': each band standardised with this
    tile's own median/std over valid pixels (helps when events differ in brightness).
    jrc=True adds the JRC permanent-water map as a 3rd channel (EXTENSION: no longer SAR-only)."""
    x = np.clip(d["s1"], -40, 10).astype(np.float32)
    v = d["valid"]
    if norm == "tile" and v.sum() > 100:
        for b in range(x.shape[0]):
            vals = x[b][v]
            x[b] = (x[b] - np.median(vals)) / (vals.std() + 1e-3)
    else:
        x = (x + 15.0) / 15.0
    if jrc:
        p = d.get("perm", np.zeros(x.shape[1:], bool))
        x = np.concatenate([x, p[None].astype(np.float32)], 0)
    return x


def make_split(root, out_path="outputs/split.json"):
    """Bolivia = test. Validation event = non-Bolivia event with the most eligible tiles, where a tile is
    eligible if it has valid pixels containing BOTH reference flood and wet permanent water.
    Ties -> alphabetical by event ID. All remaining events = training."""
    stats = defaultdict(lambda: dict(tiles=[], eligible=0, valid_px=0, flood_px=0, perm_wet_px=0))
    for t in list_tiles(root):
        d = read_tile(root, t)
        s = stats[event_of(t)]
        s["tiles"].append(t)
        s["valid_px"] += int(d["valid"].sum())
        s["flood_px"] += int(d["flood"].sum())
        s["perm_wet_px"] += int(d["perm_wet"].sum())
        if d["flood"].any() and d["perm_wet"].any():
            s["eligible"] += 1
    if not stats:
        raise RuntimeError(f"No *_S1Hand.tif tiles found in {root}/S1Hand.")
    cands = [e for e, s in stats.items() if e != TEST_EVENT and s["eligible"] > 0]
    if not cands:
        raise RuntimeError("No validation event has tiles with both flood and wet permanent water.")
    val_event = sorted(cands, key=lambda e: (-stats[e]["eligible"], e))[0]
    split = {
        "test_event": TEST_EVENT,
        "val_event": val_event,
        "train": [t for e, s in sorted(stats.items()) if e not in (TEST_EVENT, val_event) for t in s["tiles"]],
        "val": stats[val_event]["tiles"],
        "test": stats[TEST_EVENT]["tiles"],
        "event_stats": {e: {k: v for k, v in s.items() if k != "tiles"} | {"n_tiles": len(s["tiles"])}
                        for e, s in sorted(stats.items())},
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(split, open(out_path, "w"), indent=1)
    print(f"{'event':<10}{'tiles':>6}{'eligible':>9}{'valid_px':>12}{'flood_px':>11}{'perm_wet_px':>12}   (Appendix A)")
    for e, s in split["event_stats"].items():
        tag = " <- TEST" if e == TEST_EVENT else " <- VAL" if e == val_event else ""
        print(f"{e:<10}{s['n_tiles']:>6}{s['eligible']:>9}{s['valid_px']:>12}{s['flood_px']:>11}{s['perm_wet_px']:>12}{tag}")
    print(f"train={len(split['train'])} val={len(split['val'])} test={len(split['test'])} tiles")
    return split


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/HandLabeled")
    ap.add_argument("--out", default="outputs/split.json")
    a = ap.parse_args()
    make_split(a.root, a.out)

