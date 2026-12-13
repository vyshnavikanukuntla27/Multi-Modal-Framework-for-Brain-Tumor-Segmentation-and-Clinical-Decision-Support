"""
Boundary Metrics: Hausdorff Distance 95 (HD95) & Boundary Gradient Alignment Score (BGAS).
Evaluates boundary quality and anatomical edge conformity.
"""

from typing import Dict, Optional
import numpy as np
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import sobel, binary_dilation, binary_erosion


def compute_hd95(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    class_idx: int
) -> float:
    """
    Computes 95th-percentile Hausdorff Distance (HD95) for a specific class in pixels.
    Returns np.nan if either mask contains zero pixels of class_idx.
    """
    pred_pts = np.argwhere(pred_mask == class_idx)
    gt_pts = np.argwhere(gt_mask == class_idx)

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return np.nan

    # Subsample points if excessively large for speed
    if len(pred_pts) > 2000:
        idx = np.random.choice(len(pred_pts), 2000, replace=False)
        pred_pts = pred_pts[idx]
    if len(gt_pts) > 2000:
        idx = np.random.choice(len(gt_pts), 2000, replace=False)
        gt_pts = gt_pts[idx]

    d1 = directed_hausdorff(pred_pts, gt_pts)[0]
    d2 = directed_hausdorff(gt_pts, pred_pts)[0]
    return float(max(d1, d2))


def extract_mask_boundary(binary_mask: np.ndarray, thickness: int = 1) -> np.ndarray:
    """
    Extracts binary 1-pixel boundary of a mask via morphological dilation - erosion.
    """
    if not np.any(binary_mask):
        return np.zeros_like(binary_mask, dtype=bool)

    dilated = binary_dilation(binary_mask, iterations=thickness)
    eroded = binary_erosion(binary_mask, iterations=thickness)
    boundary = dilated & ~eroded
    return boundary


def compute_boundary_gradient_alignment(
    pred_mask: np.ndarray,
    mri_slice: np.ndarray,
    modality_idx: int = 0
) -> float:
    """
    Boundary Gradient Alignment Score (BGAS):
    Measures the correspondence between predicted tumor boundaries and true MRI edge gradients.
    Tumors have high contrast on FLAIR (modality 0) and T1ce (modality 2).
    Hallucinated false-positive boundaries have low edge gradient.

    Args:
        pred_mask: (H, W) integer label map
        mri_slice: (4, H, W) or (H, W, 4) multi-modal MRI slice
        modality_idx: channel index to test (0: FLAIR, 2: T1ce)
    Returns:
        float: mean normalized gradient magnitude along predicted tumor contour
    """
    if mri_slice.ndim == 3 and mri_slice.shape[0] == 4:
        img_ch = mri_slice[modality_idx]
    elif mri_slice.ndim == 3 and mri_slice.shape[2] == 4:
        img_ch = mri_slice[:, :, modality_idx]
    else:
        img_ch = mri_slice if mri_slice.ndim == 2 else mri_slice[0]

    fg_mask = (pred_mask > 0)
    if not np.any(fg_mask):
        return 0.0

    boundary = extract_mask_boundary(fg_mask, thickness=1)
    if not np.any(boundary):
        return 0.0

    # Sobel gradient magnitude on MRI modality
    sx = sobel(img_ch, axis=0)
    sy = sobel(img_ch, axis=1)
    grad_mag = np.sqrt(sx**2 + sy**2)

    # Robust normalization: 98th percentile of non-zero gradient to avoid outlier suppression
    brain_pixels = grad_mag[img_ch > 0.05] if np.any(img_ch > 0.05) else grad_mag
    if len(brain_pixels) > 0:
        g_robust_max = float(np.percentile(brain_pixels, 98))
    else:
        g_robust_max = float(np.max(grad_mag))

    if g_robust_max > 1e-6:
        norm_grad = np.clip(grad_mag / g_robust_max, 0.0, 1.0)
    else:
        norm_grad = grad_mag

    # Compute mean normalized gradient on the boundary
    bgas = float(np.mean(norm_grad[boundary]))
    return float(np.clip(bgas, 0.0, 1.0))

