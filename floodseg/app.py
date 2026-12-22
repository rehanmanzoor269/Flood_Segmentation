"""Web front end.  Run:  python -m streamlit run app.py
Needs in ./outputs : unet_<tag>.pt (one or more), baseline.json ; optional results*.json and bolivia_comparison*.png.
Optional ./data/HandLabeled for the Bolivia sample tiles (otherwise use upload)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import streamlit as st
import torch

from data import read_tile, prepare
from evaluate_test import overlay
from metrics import Counts
from model import build_model, predict_prob_x

OUT, ROOT = Path("outputs"), Path("data/HandLabeled")
st.set_page_config(page_title="Flood mapping from Sentinel-1 radar", layout="wide")
st.title("Flood mapping from satellite radar")
st.caption("Group 16 | U-Net vs a fixed VH threshold, tested on the unseen Bolivia flood (Sen1Floods11)")

LABELS = {"best": "Original U-Net (SAR only)", "v2": "Improved U-Net v2 (SAR only)",
          "v2jrc": "Extension v2+JRC (adds permanent-water map)",
          "tl": "Transfer learning (ResNet-34 encoder, ImageNet)"}
tags = sorted(p.stem[5:] for p in OUT.glob("unet_*.pt"))


@st.cache_resource
def load_model(tag):
    ck = torch.load(OUT / f"unet_{tag}.pt", map_location="cpu")
    jrc = ck.get("jrc", False)
    m = build_model(ck.get("arch", "unet"), 3 if jrc else 2, ck["base"], pretrained=False); m.load_state_dict(ck["model"]); m.eval()
    return m, ck.get("norm", "fixed"), jrc, float(ck.get("thr", 0.5))


def gray(vh):
    return (np.clip(vh, -30, 0) + 30) / 30


base_cut = json.load(open(OUT / "baseline.json"))["cutoff_db"] if (OUT / "baseline.json").exists() else -24.5
tab1, tab2, tab3 = st.tabs(["Try it", "Results", "About"])

with tab1:
    if not tags:
        st.warning("No trained model found. Put `unet_best.pt` (and `baseline.json`) in the `outputs` folder.")
        st.stop()
    c1, c2, c3, c4 = st.columns(4)
    tag = c1.selectbox("U-Net model", tags, format_func=lambda t: LABELS.get(t, t))
    model, norm, jrc, thr0 = load_model(tag)
    cut = c2.slider("Baseline: VH cutoff (dB)", -35.0, -5.0, float(base_cut), 0.25)
    thr = c3.slider("U-Net: probability threshold", 0.05, 0.95, float(round(thr0 * 20) / 20), 0.05)
    src = c4.radio("Image source", ["Bolivia test tile", "Upload my own GeoTIFF"])

    d = None
    if src == "Bolivia test tile":
        tiles = sorted(p.name[:-len("_S1Hand.tif")] for p in (ROOT / "S1Hand").glob("Bolivia_*_S1Hand.tif")) if ROOT.exists() else []
        if not tiles:
            st.info("Bolivia tiles not found in data/HandLabeled. Use 'Upload my own GeoTIFF', or download the data.")
        else:
            d = read_tile(ROOT, st.selectbox("Tile", tiles))
    else:
        up = st.file_uploader("Sentinel-1 GeoTIFF with 2 bands (VV, VH) in dB", type=["tif", "tiff"])
        if up:
            with rasterio.MemoryFile(up.read()) as mf, mf.open() as f:
                s1 = np.nan_to_num(f.read().astype(np.float32))
            d = {"s1": s1, "valid": np.ones(s1.shape[1:], bool)}
            if jrc:
                st.warning("This model expects a permanent-water map, which an uploaded image does not have. Results may be poor.")

    if d is not None:
        pb = d["s1"][1] <= cut
        pu = predict_prob_x(model, prepare(d, norm, jrc), "cpu") >= thr
        labelled = "flood" in d
        cols = st.columns(4 if labelled else 3)
        cols[0].image(gray(d["s1"][1]), caption="Radar image (VH)", use_container_width=True)
        if labelled:
            ref = np.zeros(pb.shape + (3,), np.float32) + 0.85
            ref[~d["valid"]] = 0; ref[d["flood"]] = (0.1, 0.4, 0.9); ref[d["perm_wet"]] = (0.0, 0.7, 0.7)
            cols[1].image(ref, caption="True flood (blue) / permanent water (teal)", use_container_width=True)
            cols[2].image(overlay(pb, d), caption="Fixed VH threshold", use_container_width=True)
            cols[3].image(overlay(pu, d), caption=LABELS.get(tag, tag), use_container_width=True)
            st.caption("Blue = correct flood, orange = missed flood, yellow = other false flood, red = false flood over permanent water, black = no data")
            m1, m2 = st.columns(2)
            for col, name, p in ((m1, "Fixed threshold", pb), (m2, "U-Net", pu)):
                c = Counts(); c.update(p, d)
                col.metric(f"{name}: flood IoU (this tile)", "n/a" if np.isnan(c.iou) else f"{100 * c.iou:.1f}%")
                col.metric(f"{name}: permanent-water false positives",
                           "n/a (none in tile)" if not c.pw_total else f"{100 * c.pw_fpr:.1f}%")
        else:
            cols[1].image(pb.astype(float), caption="Fixed VH threshold (white = flood)", use_container_width=True)
            cols[2].image(pu.astype(float), caption="U-Net (white = flood)", use_container_width=True)

with tab2:
    files = sorted(OUT.glob("results*.json"))
    if not files:
        st.info("Run evaluate_test.py first to create outputs/results.json.")
    else:
        rows = []
        for i, fp in enumerate(files):
            r = json.load(open(fp)); t = fp.stem[8:] or "best"
            if i == 0:
                rows.append(("Fixed VH threshold", r["baseline"]))
            rows.append((LABELS.get(t, t), r["unet"]))
            if "baseline_masked" in r and i == 0:
                rows.append(("(reference) Fixed VH + permanent-water mask", r["baseline_masked"]))
        st.subheader("Bolivia test event (15 tiles, unseen during training and validation)")
        st.dataframe(pd.DataFrame({
            "Method": [n for n, _ in rows],
            "Flood IoU (%)": [round(x["flood_iou_pct"], 2) for _, x in rows],
            "Permanent-water false positives (%)": [round(x["pw_fpr_pct"], 2) for _, x in rows]}), hide_index=True)
        for img in sorted(OUT.glob("bolivia_comparison*.png")):
            st.image(str(img), caption=img.stem, use_container_width=True)

with tab3:
    st.markdown("""
**Question:** does a neural network (U-Net) map floods from radar images better than one simple brightness cutoff when tested on a flood it never saw?

- **Data:** Sen1Floods11 hand-labelled tiles (Sentinel-1 radar, 11 flood events). Bolivia is the test event, USA is the validation event.
- **Flood IoU:** overlap between predicted and true flood (higher is better).
- **Permanent-water false positives:** how often normal rivers and lakes are wrongly called flood (lower is better).
- Water appears dark in radar, which is why a simple cutoff on the VH band works as a baseline.
- The **extension** model also gets a permanent-water map as input, so it is not a SAR-only method.
- **Limits:** one test event, small training set (362 tiles).

Data: Bonafilia et al. (2020), Sen1Floods11, https://github.com/cloudtostreet/Sen1Floods11
""")
