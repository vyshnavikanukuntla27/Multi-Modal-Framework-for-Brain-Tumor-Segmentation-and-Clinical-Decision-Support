"""
Predictive Uncertainty and Confidence Estimation.
Provides entropy maps, margin confidence, and boundary uncertainty metrics.
"""

from typing import Dict, Tuple
import numpy as np
from scipy.ndimage import binary_dilation


def compute_entropy_map(probs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Computes Shannon entropy across class probabilities.
    probs: (C, H, W) or (H, W, C)
    Returns: (H, W) entropy map
    """
    if probs.shape[0] in [1, 3, 4]:
        p = np.transpose(probs, (1, 2, 0))
    else:
        p = probs

    p = np.clip(p, eps, 1.0)
    entropy = -np.sum(p * np.log(p), axis=-1)
    return entropy.astype(np.float32)


def compute_margin_map(probs: np.ndarray) -> np.ndarray:
    """
    Computes confidence margin (difference between top-1 and top-2 probabilities).
    Higher margin -> higher confidence, lower ambiguity.
    """
    if probs.shape[0] in [1, 3, 4]:
        p = np.transpose(probs, (1, 2, 0))
    else:
        p = probs

    sorted_p = np.sort(p, axis=-1)
    top1 = sorted_p[..., -1]
    top2 = sorted_p[..., -2]
    margin = top1 - top2
    return margin.astype(np.float32)


def compute_uncertainty_profile(
    probs: np.ndarray,
    pred_mask: np.ndarray
) -> Dict[str, float]:
    """
    Computes summary uncertainty features for a predicted slice.
    """
    entropy_map = compute_entropy_map(probs)
    margin_map = compute_margin_map(probs)

    fg_mask = (pred_mask > 0)
    has_fg = np.any(fg_mask)

    # Foreground entropy and margin
    fg_entropy = float(np.mean(entropy_map[fg_mask])) if has_fg else 0.0
    fg_margin = float(np.mean(margin_map[fg_mask])) if has_fg else 1.0
    fg_confidence = float(np.mean(np.max(probs, axis=0)[fg_mask])) if has_fg else 1.0

    # Boundary uncertainty
    if has_fg:
        from src.evaluation.boundary_metrics import extract_mask_boundary
        b_mask = extract_mask_boundary(fg_mask, thickness=2)
        boundary_entropy = float(np.mean(entropy_map[b_mask])) if np.any(b_mask) else fg_entropy
    else:
        boundary_entropy = 0.0

    return {
        "fg_entropy": fg_entropy,
        "fg_margin": fg_margin,
        "fg_confidence": fg_confidence,
        "boundary_entropy": boundary_entropy,
        "mean_entropy_all": float(np.mean(entropy_map)),
    }
