"""Image-level (ROC-AUC, Accuracy, FPR) and Pixel-level (IoU, F1) evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_image_metrics(
    y_true: list[int] | np.ndarray,
    y_scores: list[float] | np.ndarray,
    threshold: float = 0.45,
) -> dict[str, float]:
    """Compute image-level ROC-AUC, Accuracy, and False Positive Rate."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_scores, dtype=np.float32)
    preds = (ys >= threshold).astype(np.int32)

    acc = float(np.mean(preds == yt)) if yt.size > 0 else 0.0
    neg = yt == 0
    fpr = float(np.mean(preds[neg] == 1)) if np.any(neg) else 0.0

    if len(np.unique(yt)) >= 2:
        auc = float(roc_auc_score(yt, ys))
    else:
        auc = float("nan")

    return {
        "roc_auc": round(auc, 4) if not np.isnan(auc) else 0.0,
        "accuracy": round(acc, 4),
        "fpr": round(fpr, 4),
    }


def compute_pixel_metrics(
    gt_masks: list[np.ndarray],
    pred_heatmaps: list[np.ndarray],
    threshold: float = 0.35,
) -> dict[str, float]:
    """Compute micro Pixel-level IoU and F1-score over tampered samples."""
    tp = fp = fn = 0
    for gt, pred in zip(gt_masks, pred_heatmaps):
        gt_bin = np.asarray(gt, dtype=np.float32) > 0.5
        if not np.any(gt_bin):
            # Pixel localization metrics are evaluated on tampered masks
            continue
        pr_bin = np.asarray(pred, dtype=np.float32) >= threshold
        tp += int(np.sum(gt_bin & pr_bin))
        fp += int(np.sum((~gt_bin) & pr_bin))
        fn += int(np.sum(gt_bin & (~pr_bin)))

    iou = tp / float(tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {"iou": round(iou, 4), "f1": round(f1, 4)}
