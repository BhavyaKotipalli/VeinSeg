"""Hard (thresholded) segmentation metrics.

Per-image definitions (TP/FP/FN counted on binary masks):
    Dice = 2TP / (2TP+FP+FN)      IoU = TP / (TP+FP+FN)
    Precision = TP / (TP+FP)      Recall = TP / (TP+FN)
    F1 = 2PR/(P+R)  -> for binary pixel masks this is algebraically identical to Dice;
                       it is reported separately only because it was requested.
Empty-mask conventions:
    GT empty & prediction empty  -> Dice = IoU = P = R = F1 = 1 (correct "no vessel")
    GT empty & prediction not    -> Dice = IoU = P = 0, R = 1 (nothing to miss)
    GT present & prediction empty-> Dice = IoU = R = 0, P = 1 (no false positives) -> F1 0
Aggregation:
    macro  = mean (and std/median) over images      -> what a user sees per frame
    micro  = metrics on pixels pooled over all images -> dominated by large vessels
    per-group = mean over each recording first        -> no single long video dominates
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe(num, den, empty_value):
    return num / den if den > 0 else empty_value


def confusion(pred: np.ndarray, gt: np.ndarray):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    return tp, fp, fn


def scores_from_counts(tp: int, fp: int, fn: int) -> dict:
    gt_empty, pred_empty = (tp + fn) == 0, (tp + fp) == 0
    both_empty = gt_empty and pred_empty
    dice = 1.0 if both_empty else 2 * tp / (2 * tp + fp + fn)
    iou = 1.0 if both_empty else tp / (tp + fp + fn)
    precision = _safe(tp, tp + fp, 1.0)   # no positive predictions -> no false positives
    recall = _safe(tp, tp + fn, 1.0)      # nothing to find -> nothing missed
    f1 = 1.0 if both_empty else _safe(2 * precision * recall, precision + recall, 0.0)
    return dict(dice=dice, iou=iou, precision=precision, recall=recall, f1=f1)


def per_image(pred: np.ndarray, gt: np.ndarray) -> dict:
    tp, fp, fn = confusion(pred, gt)
    d = scores_from_counts(tp, fp, fn)
    d.update(tp=tp, fp=fp, fn=fn, gt_area=tp + fn, pred_area=tp + fp,
             gt_empty=(tp + fn) == 0, pred_empty=(tp + fp) == 0)
    return d


def aggregate(df: pd.DataFrame, group_col: str | None = "group") -> pd.DataFrame:
    keys = ["dice", "iou", "precision", "recall", "f1"]
    rows = {
        "macro_mean": df[keys].mean(),
        "macro_std": df[keys].std(ddof=0),
        "macro_median": df[keys].median(),
        "micro_pooled": pd.Series(scores_from_counts(int(df.tp.sum()), int(df.fp.sum()),
                                                     int(df.fn.sum()))),
    }
    if group_col and group_col in df:
        rows["per_group_mean"] = df.groupby(group_col)[keys].mean().mean()
    out = pd.DataFrame(rows).T[keys]
    out.attrs["n_images"] = len(df)
    out.attrs["n_empty_gt"] = int(df.gt_empty.sum())
    return out
