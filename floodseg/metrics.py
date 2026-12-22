"""Flood IoU and permanent-water false-positive rate, pooled over valid pixels."""
from dataclasses import dataclass


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    pw_total: int = 0  # valid pixels that are permanent water AND wet during the event
    pw_fp: int = 0     # ...of which predicted as flood

    def update(self, pred, d):
        """pred: bool (H,H) raw prediction, NOT permanent-water masked. d: dict from data.read_tile."""
        p = pred & d["valid"]
        ref = d["flood"]
        self.tp += int((p & ref).sum())
        self.fp += int((p & ~ref & d["valid"]).sum())
        self.fn += int((~p & ref).sum())
        self.pw_total += int(d["perm_wet"].sum())
        self.pw_fp += int((p & d["perm_wet"]).sum())

    @property
    def iou(self):
        den = self.tp + self.fp + self.fn
        return self.tp / den if den else float("nan")

    @property
    def pw_fpr(self):
        return self.pw_fp / self.pw_total if self.pw_total else float("nan")
