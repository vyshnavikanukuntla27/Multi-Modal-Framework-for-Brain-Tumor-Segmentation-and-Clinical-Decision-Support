"""
Case-wise Reliability Feature Extractor for Brain Tumor Segmentation.
Constructs a calibrated multi-dimensional feature vector quantifying the trustworthiness
of each model prediction for an individual MRI case.
"""

from typing import Dict, Any, Optional
import numpy as np

from src.evaluation.boundary_metrics import (
    compute_boundary_gradient_alignment,
    extract_mask_boundary,
)
from src.evaluation.uncertainty import compute_uncertainty_profile
from src.decision_engine.quality_assessment import (
    compute_shape_compactness,
    compute_connected_components,
    evaluate_anatomical_consistency,
)


def extract_reliability_features(
    pred_mask: np.ndarray,
    probs: np.ndarray,
    mri_slice: np.ndarray,
    consensus_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Extracts a comprehensive set of reliability features for a single model's prediction.

    Args:
        pred_mask: (H, W) integer label map (0: BG, 1: NCR/NET, 2: ED, 3: ET)
        probs: (4, H, W) float32 class probabilities
        mri_slice: (4, H, W) normalized MRI slice [FLAIR, T1, T1ce, T2]
        consensus_mask: optional (H, W) soft consensus mask across models for agreement calculation

    Returns:
        Dict[str, float]: calibrated reliability features
    """
    fg_mask = (pred_mask > 0)
    has_tumor = bool(np.any(fg_mask))

    # 1. Uncertainty & Confidence Features
    unc_prof = compute_uncertainty_profile(probs, pred_mask)

    # 2. Boundary Alignment with Multi-Modal MRI Gradients
    # Channel 0: FLAIR (edema/whole tumor), Channel 2: T1ce (enhancing tumor core)
    bgas_flair = compute_boundary_gradient_alignment(pred_mask, mri_slice, modality_idx=0)
    bgas_t1ce = compute_boundary_gradient_alignment(pred_mask, mri_slice, modality_idx=2)
    mean_boundary_alignment = float(0.5 * (bgas_flair + bgas_t1ce))

    # 3. Geometric & Anatomical Quality
    compactness = compute_shape_compactness(fg_mask)
    n_components, largest_ratio = compute_connected_components(fg_mask)
    anatomical_score = evaluate_anatomical_consistency(pred_mask)

    # Fragmentation penalty: penalize > 5 fragmented clusters
    if n_components <= 3:
        fragmentation_penalty = 0.0
    elif n_components <= 7:
        fragmentation_penalty = 0.15
    else:
        fragmentation_penalty = min(0.40, (n_components - 3) * 0.04)

    # 4. Model Agreement / Consensus Overlap
    consensus_dice = 1.0
    if consensus_mask is not None and has_tumor:
        c_fg = (consensus_mask > 0)
        inter = np.sum(fg_mask & c_fg)
        card = np.sum(fg_mask) + np.sum(c_fg)
        consensus_dice = float((2.0 * inter + 1e-6) / (card + 1e-6)) if card > 0 else 1.0

    features = {
        "fg_confidence": unc_prof["fg_confidence"],
        "fg_entropy": unc_prof["fg_entropy"],
        "fg_margin": unc_prof["fg_margin"],
        "boundary_entropy": unc_prof["boundary_entropy"],
        "bgas_flair": bgas_flair,
        "bgas_t1ce": bgas_t1ce,
        "mean_boundary_alignment": mean_boundary_alignment,
        "compactness": compactness,
        "num_components": float(n_components),
        "largest_component_ratio": largest_ratio,
        "anatomical_consistency": anatomical_score,
        "fragmentation_penalty": fragmentation_penalty,
        "consensus_agreement": consensus_dice,
        "has_tumor": 1.0 if has_tumor else 0.0,
        "tumor_area_px": float(np.sum(fg_mask)),
    }

    return features
