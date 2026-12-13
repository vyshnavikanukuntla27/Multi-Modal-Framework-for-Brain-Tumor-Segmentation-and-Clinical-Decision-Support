"""
Tumor Quantification Module.
Extracts clinical quantitative measurements from the final selected segmentation mask.
"""

from typing import Dict, Any, Optional
import numpy as np


def compute_tumor_quantification(
    mask: np.ndarray,
    voxel_spacing_mm: Optional[tuple] = None
) -> Dict[str, Any]:
    """
    Computes volumetric and areal measurements for brain tumor regions.
    Labels:
      0: Background
      1: NCR/NET (necrotic / non-enhancing core)
      2: Edema (peritumoral edema)
      3: ET (enhancing tumor)

    Args:
        mask: (H, W) or (D, H, W) integer label map
        voxel_spacing_mm: optional tuple of physical dimensions (dx, dy) in mm
    """
    total_slice_pixels = float(mask.size)

    # Pixel counts per sub-region
    bg_px = int(np.sum(mask == 0))
    ncr_px = int(np.sum(mask == 1))
    ed_px = int(np.sum(mask == 2))
    et_px = int(np.sum(mask == 3))

    # Clinical BraTS unions
    wt_px = ncr_px + ed_px + et_px  # Whole Tumor
    tc_px = ncr_px + et_px          # Tumor Core

    # Proportions of the total slice
    wt_burden_pct = (wt_px / total_slice_pixels) * 100.0
    tc_burden_pct = (tc_px / total_slice_pixels) * 100.0
    et_burden_pct = (et_px / total_slice_pixels) * 100.0
    ed_burden_pct = (ed_px / total_slice_pixels) * 100.0
    ncr_burden_pct = (ncr_px / total_slice_pixels) * 100.0

    # Internal composition ratios
    et_to_wt_ratio = float(et_px / (wt_px + 1e-8)) if wt_px > 0 else 0.0
    edema_to_core_ratio = float(ed_px / (tc_px + 1e-8)) if tc_px > 0 else 0.0

    quant = {
        "whole_tumor_pixels": wt_px,
        "tumor_core_pixels": tc_px,
        "enhancing_tumor_pixels": et_px,
        "edema_pixels": ed_px,
        "necrotic_core_pixels": ncr_px,
        "whole_tumor_burden_pct": round(wt_burden_pct, 3),
        "tumor_core_burden_pct": round(tc_burden_pct, 3),
        "enhancing_tumor_burden_pct": round(et_burden_pct, 3),
        "edema_burden_pct": round(ed_burden_pct, 3),
        "necrotic_core_burden_pct": round(ncr_burden_pct, 3),
        "et_to_wt_ratio": round(et_to_wt_ratio, 3),
        "edema_to_core_ratio": round(edema_to_core_ratio, 3),
    }

    # Physical area in mm^2 if voxel spacing is provided
    if voxel_spacing_mm is not None and len(voxel_spacing_mm) >= 2:
        pixel_area_mm2 = float(voxel_spacing_mm[0] * voxel_spacing_mm[1])
        quant["whole_tumor_area_mm2"] = round(wt_px * pixel_area_mm2, 2)
        quant["tumor_core_area_mm2"] = round(tc_px * pixel_area_mm2, 2)
        quant["enhancing_tumor_area_mm2"] = round(et_px * pixel_area_mm2, 2)

    return quant
