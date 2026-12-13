"""
Evaluation package for segmentation metrics, boundary alignment, and uncertainty.
"""
from src.evaluation.metrics import (
    compute_dice_per_class,
    compute_iou_per_class,
    compute_brats_subregion_dice,
    compute_slice_metrics,
)
from src.evaluation.boundary_metrics import (
    compute_hd95,
    extract_mask_boundary,
    compute_boundary_gradient_alignment,
)
from src.evaluation.uncertainty import (
    compute_entropy_map,
    compute_margin_map,
    compute_uncertainty_profile,
)

__all__ = [
    "compute_dice_per_class",
    "compute_iou_per_class",
    "compute_brats_subregion_dice",
    "compute_slice_metrics",
    "compute_hd95",
    "extract_mask_boundary",
    "compute_boundary_gradient_alignment",
    "compute_entropy_map",
    "compute_margin_map",
    "compute_uncertainty_profile",
]
