"""
Comprehensive Segmentation Evaluation Metrics.
Computes Dice, IoU, Precision, Recall, F1, and BraTS sub-regions (WT, TC, ET).
Does NOT rely on background-dominated raw pixel accuracy.
"""

from typing import Dict, List, Optional
import numpy as np


def compute_dice_per_class(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 4,
    smooth: float = 1e-6
) -> np.ndarray:
    """
    Computes per-class Dice coefficient.
    Dice = 2 * |A intersect B| / (|A| + |B|)
    """
    p_flat = preds.ravel()
    t_flat = targets.ravel()
    dice_scores = np.zeros(num_classes, dtype=np.float64)

    for c in range(num_classes):
        p_c = (p_flat == c).astype(np.float64)
        t_c = (t_flat == c).astype(np.float64)
        intersection = np.sum(p_c * t_c)
        cardinality = np.sum(p_c) + np.sum(t_c)
        if cardinality == 0:
            dice_scores[c] = 1.0  # Both empty -> perfect agreement
        else:
            dice_scores[c] = (2.0 * intersection + smooth) / (cardinality + smooth)

    return dice_scores


def compute_iou_per_class(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 4,
    smooth: float = 1e-6
) -> np.ndarray:
    """
    Computes per-class Intersection over Union (Jaccard Index).
    IoU = |A intersect B| / |A union B|
    """
    p_flat = preds.ravel()
    t_flat = targets.ravel()
    iou_scores = np.zeros(num_classes, dtype=np.float64)

    for c in range(num_classes):
        p_c = (p_flat == c).astype(np.float64)
        t_c = (t_flat == c).astype(np.float64)
        intersection = np.sum(p_c * t_c)
        union = np.sum(p_c) + np.sum(t_c) - intersection
        if union == 0:
            iou_scores[c] = 1.0
        else:
            iou_scores[c] = (intersection + smooth) / (union + smooth)

    return iou_scores


def compute_brats_subregion_dice(
    preds: np.ndarray,
    targets: np.ndarray,
    smooth: float = 1e-6
) -> Dict[str, float]:
    """
    Computes standard clinical BraTS sub-region Dice scores:
      WT (Whole Tumor)     : NCR/NET (1) + Edema (2) + ET (3)
      TC (Tumor Core)      : NCR/NET (1) + ET (3)
      ET (Enhancing Tumor) : ET (3)
    """
    p_flat = preds.ravel()
    t_flat = targets.ravel()

    # Whole Tumor (labels 1, 2, 3)
    p_wt = (p_flat == 1) | (p_flat == 2) | (p_flat == 3)
    t_wt = (t_flat == 1) | (t_flat == 2) | (t_flat == 3)
    card_wt = np.sum(p_wt) + np.sum(t_wt)
    dice_wt = 1.0 if card_wt == 0 else (2.0 * np.sum(p_wt & t_wt) + smooth) / (card_wt + smooth)

    # Tumor Core (labels 1, 3)
    p_tc = (p_flat == 1) | (p_flat == 3)
    t_tc = (t_flat == 1) | (t_flat == 3)
    card_tc = np.sum(p_tc) + np.sum(t_tc)
    dice_tc = 1.0 if card_tc == 0 else (2.0 * np.sum(p_tc & t_tc) + smooth) / (card_tc + smooth)

    # Enhancing Tumor (label 3)
    p_et = (p_flat == 3)
    t_et = (t_flat == 3)
    card_et = np.sum(p_et) + np.sum(t_et)
    dice_et = 1.0 if card_et == 0 else (2.0 * np.sum(p_et & t_et) + smooth) / (card_et + smooth)

    return {
        "dice_wt": float(dice_wt),
        "dice_tc": float(dice_tc),
        "dice_et": float(dice_et),
    }


def compute_slice_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 4
) -> Dict[str, float]:
    """
    Calculates full metric suite for a single 2D slice or flat array.
    """
    dice_classes = compute_dice_per_class(pred, target, num_classes)
    iou_classes = compute_iou_per_class(pred, target, num_classes)
    subregion = compute_brats_subregion_dice(pred, target)

    # Mean Dice over tumor classes (1=NCR, 2=ED, 3=ET) excluding background
    mean_dice_tumor = float(np.mean(dice_classes[1:]))
    mean_iou_tumor = float(np.mean(iou_classes[1:]))

    # Pixel confusion for macro metrics
    p_flat = pred.ravel()
    t_flat = target.ravel()
    tp = np.sum((p_flat > 0) & (t_flat > 0))
    fp = np.sum((p_flat > 0) & (t_flat == 0))
    fn = np.sum((p_flat == 0) & (t_flat > 0))

    precision = float(tp / (tp + fp + 1e-8))
    recall = float(tp / (tp + fn + 1e-8))
    f1 = float(2 * precision * recall / (precision + recall + 1e-8))

    return {
        "mean_dice": mean_dice_tumor,
        "mean_iou": mean_iou_tumor,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dice_bg": float(dice_classes[0]),
        "dice_ncr": float(dice_classes[1]),
        "dice_ed": float(dice_classes[2]),
        "dice_et": float(dice_classes[3]),
        "iou_ncr": float(iou_classes[1]),
        "iou_ed": float(iou_classes[2]),
        "iou_et": float(iou_classes[3]),
        **subregion,
    }
