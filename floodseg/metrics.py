"""Flood IoU, permanent-water false-positive rate, confusion matrix, classification report, ROC (all pooled over valid pixels)."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    pw_total: int = 0  # valid pixels that are permanent water AND wet during the event
    pw_fp: int = 0     # ...of which predicted as flood
    tn: int = 0

    def update(self, pred, d):
        """pred: bool (H,W) raw prediction, NOT permanent-water masked. d: dict from data.read_tile."""
        p = pred & d["valid"]
        ref = d["flood"]
        self.tp += int((p & ref).sum())
        self.fp += int((p & ~ref & d["valid"]).sum())
        self.fn += int((~p & ref).sum())
        self.tn += int((~p & ~ref & d["valid"]).sum())
        self.pw_total += int(d["perm_wet"].sum())
        self.pw_fp += int((p & d["perm_wet"]).sum())

    @property
    def iou(self):
        den = self.tp + self.fp + self.fn
        return self.tp / den if den else float("nan")

    @property
    def pw_fpr(self):
        return self.pw_fp / self.pw_total if self.pw_total else float("nan")


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def class_report(tp, fp, fn, tn):
    """Per-class precision/recall/F1 for 'not flood' and 'flood', plus accuracy and averages."""
    pf, rf, ff = _prf(tp, fp, fn)
    pn, rn, fn_ = _prf(tn, fn, fp)
    sn, sf = tn + fp, tp + fn
    tot = sn + sf
    rows = {"not flood": (pn, rn, fn_, sn), "flood": (pf, rf, ff, sf)}
    rows["macro avg"] = tuple(np.mean([rows["not flood"][i], rows["flood"][i]]) for i in range(3)) + (tot,)
    rows["weighted avg"] = tuple((rows["not flood"][i] * sn + rows["flood"][i] * sf) / tot for i in range(3)) + (tot,)
    return rows, (tp + tn) / tot


def format_report(rows, acc):
    s = f"{'':<14}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>12}\n"
    for k, (p, r, f, n) in rows.items():
        s += f"{k:<14}{p:>10.3f}{r:>10.3f}{f:>10.3f}{int(n):>12,}\n"
    return s + f"\naccuracy {acc:.4f}  (inflated by class imbalance: most pixels are not flood)\n"


def roc_from_hist(pos_hist, neg_hist):
    """ROC from score histograms (bins ordered low->high score). Returns fpr, tpr, auc."""
    tp, fp = np.cumsum(pos_hist[::-1]), np.cumsum(neg_hist[::-1])
    tpr = np.r_[0.0, tp / max(tp[-1], 1)]
    fpr = np.r_[0.0, fp / max(fp[-1], 1)]
    return fpr, tpr, float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))

