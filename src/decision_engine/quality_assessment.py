"""
Quality Assessment & Anatomical Sanity Checking for Brain Tumor Predictions.
Evaluates component fragmentation, compactness, and hierarchical anatomical plausibility.
"""

from typing import Dict, Tuple
import numpy as np
from scipy.ndimage import label, binary_dilation


def compute_shape_compactness(binary_mask: np.ndarray) -> float:
    """
    Isoperimetric compactness: 4 * pi * Area / (Perimeter^2).
    A smooth round tumor has compactness close to 1.0.
    Heavily fragmented, scattered speckle noise has compactness close to 0.0.
    """
    area = float(np.sum(binary_mask))
    if area == 0:
        return 0.0

    from src.evaluation.boundary_metrics import extract_mask_boundary
    boundary = extract_mask_boundary(binary_mask, thickness=1)
    perimeter = float(np.sum(boundary))

    if perimeter == 0:
        return 0.0

    compactness = (4.0 * np.pi * area) / (perimeter ** 2)
    return float(min(compactness, 1.0))


def compute_connected_components(binary_mask: np.ndarray) -> Tuple[int, float]:
    """
    Returns (num_components, largest_component_ratio).
    A realistic brain tumor typically consists of 1 to 3 primary masses.
    Predictions with 20+ isolated tiny clusters suffer from artifactual noise.
    """
    if not np.any(binary_mask):
        return 0, 0.0

    labeled_array, num_features = label(binary_mask)
    if num_features == 0:
        return 0, 0.0

    component_sizes = [np.sum(labeled_array == i) for i in range(1, num_features + 1)]
    total_area = float(np.sum(binary_mask))
    largest_ratio = float(max(component_sizes) / (total_area + 1e-8))

    return int(num_features), largest_ratio


def evaluate_anatomical_consistency(pred_mask: np.ndarray) -> float:
    """
    BraTS anatomical hierarchy:
    Enhancing Tumor (label 3) must logically reside within or adjacent to
    the Tumor Core / Necrotic region (label 1) and Edema (label 2).
    An isolated ET island appearing completely detached in healthy brain tissue
    is anatomically implausible.

    Returns:
        float score in [0.0, 1.0], where 1.0 indicates perfect anatomical adherence.
    """
    et_mask = (pred_mask == 3)
    other_tumor = (pred_mask == 1) | (pred_mask == 2)

    if not np.any(et_mask):
        return 1.0  # Non-enhancing case is anatomically valid

    if not np.any(other_tumor):
        # ET exists without any necrotic core or edema (rare in glioblastoma)
        return 0.5

    # Dilate other tumor regions slightly (3 pixels) to check adjacency
    dilated_other = binary_dilation(other_tumor, iterations=3)
    et_contiguous = et_mask & dilated_other

    consistency_score = float(np.sum(et_contiguous) / (np.sum(et_mask) + 1e-8))
    return consistency_score
