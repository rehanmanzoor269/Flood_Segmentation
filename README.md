# Flood segmentation on an unseen event: CNN vs fixed VH threshold

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)]([https://doi.org/10.5281/zenodo.XXXXXXX](https://zenodo.org/records/25538259?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6Ijk4OWRhYmVlLTE0MzQtNDhiZi05ZDc1LTFkM2E2M2FiYTY2ZiIsImRhdGEiOnt9LCJyYW5kb20iOiJiYmI3MTQwMWI0YWYzYzRkNDk2NjM0NjZjMDY0Y2I4NCJ9.BvS_fPK2rpyuqxmowEyZClQ9Y33q7MEaMNSAAYTaNQPaPOeyhtYKEmgVw07XfPertrv3rGp0XjpvdiVh2oC0oQ))

Pattern Recognition project (Phase 2), Group 16: Rehan Manzoor, Usman Iqbal.
We map floods in Sentinel-1 radar images and compare a fixed-threshold baseline, a CNN trained from scratch and a transfer-learning CNN. Every method is tested on a whole flood event (Bolivia) that was never used for training or tuning.

## Research questions
1. How does the flood IoU of a CNN compare with a fixed VH backscatter threshold on the held-out Bolivia event?
2. How often does each method label permanent rivers and lakes (wet during the event) as flood?

## Dataset
**Sen1Floods11**, hand-labelled subset (Bonafilia et al., 2020). Link: https://github.com/cloudtostreet/Sen1Floods11 (data bucket `gs://sen1floods11`, downloaded automatically by `download_data.py`).

| Item | Value |
|---|---|
| Images (tiles) | 446, each 512 x 512 pixels |
| Image type | Sentinel-1 radar, 2 bands (VV, VH) in dB |
| Flood events | 11 (Bolivia, Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka, USA) |
| Classes (pixel level) | flood / not flood; permanent water (JRC map) is kept separate for evaluation |
| Class distribution | flood is about 13% of valid pixels overall (about 15% in Bolivia), so classes are imbalanced |
| Split (by event) | test: Bolivia, 15 tiles; validation: USA, 69 tiles; training: 9 other events, 362 tiles |

Per-event statistics are written to `outputs/split.json`. The dataset is not stored in this repository.

## Methods
- **Baseline:** one fixed VH cutoff (-24.5 dB) chosen on the validation event.
- **CNN from scratch:** U-Net with VV+VH input, masked BCE + Dice loss, random crops, flips and rotations.
- **Transfer learning:** the same U-Net with an ImageNet-pretrained ResNet-34 encoder (fine-tuned).
- **Preprocessing:** tiles are already 512x512 (no resizing); fixed dB normalisation; no-data pixels are ignored.
- **Evaluation (Bolivia, valid pixels only):** flood IoU, precision, recall, F1, accuracy, ROC AUC, permanent-water false-positive rate, confusion matrices.
- Model and cutoff choices use the validation event only. Bolivia is evaluated once, after training.

## Results (Bolivia test event)
| Model | Flood IoU % | Flood precision | Flood recall | Flood F1 | Accuracy | ROC AUC | Permanent-water FPR % |
|---|---|---|---|---|---|---|---|
| Fixed VH threshold (-24.5 dB) | 43.33 | 0.822 | 0.478 | 0.605 | 0.9065 | 0.952 | 53.32 |
| U-Net (from scratch) | 25.39 | 0.710 | 0.283 | 0.405 | 0.8756 | 0.932 | 65.44 |
| Transfer learning (ResNet-34) | 51.30 | 0.795 | 0.591 | 0.678 | 0.9162 | 0.952 | 64.34 |

Figures (confusion matrices, ROC, training curves, error-analysis maps) are in `outputs/figures/` and `outputs/`.

**Summary:** the transfer-learning CNN found the most flood (highest IoU and recall). The CNN trained from scratch did worst. All methods mislabel a large share of permanent water as flood, and the simple threshold did so least.
**Caution:** these are single training runs. In earlier runs the same from-scratch code gave very different scores (18.5% to 36.4% IoU), so small differences between models are weak evidence. Training device and settings: see the output of notebook 02 (without a GPU the notebooks use a smaller setting).

## How to run
```bash
pip install -r requirements.txt
```
Open the notebooks in the project folder and run them in order:
1. `01_data_preprocessing.ipynb`: writes the code files, downloads the data, split, data figures
2. `02_baseline_and_cnn.ipynb`: VH threshold baseline and CNN from scratch
3. `03_transfer_learning.ipynb`: transfer-learning model
4. `04_evaluation.ipynb`: Bolivia test, confusion matrices, classification reports, ROC, curves

Front end (needs `outputs/unet_best.pt`, `outputs/unet_tl.pt` and `outputs/baseline.json`; Bolivia tiles in `data/` for the sample option):
```bash
python -m streamlit run app.py
```

## Repository structure
```
01_..04_*.ipynb        notebooks (run in order)
data.py metrics.py model.py baseline.py train_unet.py evaluate_test.py report.py download_data.py   code
app.py                 Streamlit front end
outputs/               results, figures, trained models
```

## Limitations
One test event (results apply to Bolivia), small training set (362 tiles), single training runs.

## References
- Bonafilia, Tellman, Anderson, Issenberg (2020). Sen1Floods11. CVPR Workshops.
- Ronneberger, Fischer, Brox (2015). U-Net. MICCAI.
- Bereczky et al. (2022). Sentinel-1-based water and flood mapping: benchmarking CNNs against an operational rule-based processing chain. IEEE JSTARS 15, 2023-2036.
- Pekel et al. (2016). High-resolution mapping of global surface water and its long-term changes. Nature 540, 418-422.

