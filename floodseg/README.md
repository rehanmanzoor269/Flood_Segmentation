# Flood segmentation on an unseen event (SAR U-Net vs fixed VH threshold)

```
pip install -r requirements.txt
python download_data.py            # Sen1Floods11 hand-labelled subset -> data/HandLabeled
python data.py                     # event split + dataset stats  -> outputs/split.json (Appendix A)
python baseline.py                 # VH cutoff selected on validation event -> outputs/baseline.json
python train_unet.py               # trains on train events, best ckpt by validation flood IoU
python evaluate_test.py            # ONE run on Bolivia -> results.json, Table 2 numbers, Table 3 figure
```
Bolivia is only read by `evaluate_test.py`. Run it once, after the cutoff and checkpoint are fixed.

Definitions (from the proposal)
- valid pixel: label != -1 and Sentinel-1 finite
- reference flood: label == 1 and JRC permanent water == 0
- wet permanent water: label == 1 and JRC == 1
- Flood IoU = TP / (TP + FP + FN), pooled over all valid Bolivia pixels
- Permanent-water FPR = (wet-permanent-water pixels predicted flood) / (all wet-permanent-water pixels), predictions NOT masked
