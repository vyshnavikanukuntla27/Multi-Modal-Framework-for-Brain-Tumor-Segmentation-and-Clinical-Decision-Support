"""
Reproducible Preprocessing Pipeline for Multi-Modal Brain MRI.
Handles intensity normalization, multi-channel alignment, and spatial transformations.
"""

from typing import Tuple, Optional, Dict
import numpy as np
from PIL import Image as PILImage


def mask_channels_to_labelmap(mask_3ch: np.ndarray) -> np.ndarray:
    """
    Converts (H, W, 3) disjoint binary mask to (H, W) integer label map.
    BraTS 2020 layout:
      Channel 0 -> 1: NCR/NET (necrotic / non-enhancing core)
      Channel 1 -> 2: Edema (peritumoral edema)
      Channel 2 -> 3: Enhancing Tumor (ET)
      All zeros -> 0: Background
    """
    label_map = np.zeros(mask_3ch.shape[:2], dtype=np.int64)
    label_map[mask_3ch[:, :, 0] > 0] = 1
    label_map[mask_3ch[:, :, 1] > 0] = 2
    label_map[mask_3ch[:, :, 2] > 0] = 3
    return label_map


def labelmap_to_onehot(labelmap: np.ndarray, num_classes: int = 4) -> np.ndarray:
    """
    Converts (H, W) integer label map to (H, W, num_classes) one-hot float32.
    """
    h, w = labelmap.shape
    onehot = np.zeros((h, w, num_classes), dtype=np.float32)
    for c in range(num_classes):
        onehot[:, :, c] = (labelmap == c).astype(np.float32)
    return onehot


def compute_tumor_subregions(labelmap: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Computes standard clinical BraTS sub-regions:
      WT (Whole Tumor)     = NCR/NET (1) + Edema (2) + ET (3)
      TC (Tumor Core)      = NCR/NET (1) + ET (3)
      ET (Enhancing Tumor) = ET (3)
    """
    wt = (labelmap == 1) | (labelmap == 2) | (labelmap == 3)
    tc = (labelmap == 1) | (labelmap == 3)
    et = (labelmap == 3)
    return {"WT": wt, "TC": tc, "ET": et}


def normalize_mri(
    image: np.ndarray,
    nonzero_only: bool = True,
    clip_percentiles: Optional[Tuple[float, float]] = (1.0, 99.0)
) -> np.ndarray:
    """
    Per-channel z-score intensity normalization.
    Args:
        image: (C, H, W) or (H, W, C) float array
        nonzero_only: if True, calculate mean and std only over brain tissue (> 0)
        clip_percentiles: optional (low, high) percentiles to clip extreme intensity outliers
    Returns:
        normalized_image with same shape and float32 dtype
    """
    is_channels_first = (image.ndim == 3 and image.shape[0] in [1, 3, 4] and image.shape[0] < image.shape[1])
    if not is_channels_first:
        # Permute (H, W, C) -> (C, H, W)
        work_img = np.transpose(image, (2, 0, 1)).astype(np.float32)
    else:
        work_img = image.astype(np.float32).copy()

    out = np.zeros_like(work_img, dtype=np.float32)
    num_channels = work_img.shape[0]

    for c in range(num_channels):
        channel = work_img[c]
        mask = (channel > 0) if nonzero_only else np.ones_like(channel, dtype=bool)

        if np.any(mask):
            values = channel[mask]
            if clip_percentiles is not None:
                p_low, p_high = np.percentile(values, clip_percentiles)
                channel = np.clip(channel, p_low, p_high)
                values = channel[mask]

            mean = float(np.mean(values))
            std = float(np.std(values)) + 1e-8
            out[c] = np.where(mask, (channel - mean) / std, 0.0)
        else:
            out[c] = channel

    if not is_channels_first:
        return np.transpose(out, (1, 2, 0))
    return out


def resize_slice(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    target_size: Tuple[int, int] = (128, 128)
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Resize image (bilinear) and mask (nearest-neighbor).
    Accepts image in (C, H, W) format, mask in (H, W) integer format.
    """
    tw, th = target_size
    c, h, w = image.shape

    resized_img = np.zeros((c, th, tw), dtype=np.float32)
    for i in range(c):
        pil_ch = PILImage.fromarray(image[i]).resize((tw, th), PILImage.BILINEAR)
        resized_img[i] = np.array(pil_ch, dtype=np.float32)

    resized_mask = None
    if mask is not None:
        pil_mask = PILImage.fromarray(mask.astype(np.uint8)).resize((tw, th), PILImage.NEAREST)
        resized_mask = np.array(pil_mask, dtype=np.int64)

    return resized_img, resized_mask
