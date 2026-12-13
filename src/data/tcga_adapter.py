"""
TCGA-LGG MRI Segmentation Dataset Adapter (Buda et al.).
Multi-center clinical cohort with 110 lower-grade glioma patients.
"""

import os
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from src.data.base_adapter import DatasetAdapter
from src.data.preprocessing import normalize_mri, resize_slice


class TCGASliceDataset(Dataset):
    """
    PyTorch Dataset yielding axial MRI slices from TCGA-LGG cohort.
    Canonicalizes (256, 256, 3) TIFF to (4, 128, 128) multi-channel tensors.
    """

    def __init__(
        self,
        slice_pairs: List[Tuple[str, str]],
        img_size: int = 128,
        augment: bool = False,
        phase: str = "test",
    ):
        self.slice_pairs = slice_pairs  # (image_path, mask_path)
        self.img_size = img_size
        self.augment = augment
        self.phase = phase

    def __len__(self) -> int:
        return len(self.slice_pairs)

    def _load_raw(self, img_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
        raw_img = np.array(Image.open(img_path)).astype(np.float32)  # (256, 256, 3)
        raw_mask = np.array(Image.open(mask_path)).astype(np.float32) # (256, 256)
        
        # Binary mask (0: Background, 1: Tumor / WT)
        mask = (raw_mask > 0).astype(np.int64)

        # Transpose image to (C, H, W) -> (3, H, W)
        img_ch = np.transpose(raw_img, (2, 0, 1))

        # Canonicalize 3 channels to 4 channels [Ch0, Ch1, Ch2, Ch0] for model compatibility
        if img_ch.shape[0] == 3:
            ch4 = np.zeros((4, img_ch.shape[1], img_ch.shape[2]), dtype=np.float32)
            ch4[:3, :, :] = img_ch
            ch4[3, :, :] = img_ch[0, :, :]  # Synthetic T2 approximation
            image = ch4
        else:
            image = img_ch

        return image, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        img_path, mask_path = self.slice_pairs[idx]
        image, mask = self._load_raw(img_path, mask_path)

        # Intensity Normalization
        norm_img = normalize_mri(image, nonzero_only=True)

        # Spatial Resizing to target size
        resized_img, resized_mask = resize_slice(
            norm_img, mask, target_size=(self.img_size, self.img_size)
        )

        # Extract patient ID and slice index
        fname = os.path.basename(img_path)
        m = re.match(r"(TCGA_[A-Z0-9_]+)_(\d+)\.tif", fname)
        patient_id = m.group(1) if m else os.path.basename(os.path.dirname(img_path))
        slice_idx = int(m.group(2)) if m else idx

        meta = {
            "dataset": "TCGA-LGG",
            "file_path": img_path,
            "patient_id": patient_id,
            "volume_id": patient_id,
            "slice_idx": slice_idx,
            "has_tumor": bool(np.any(resized_mask > 0)),
            "tumor_type": "Lower-Grade Glioma (LGG)",
            "original_shape": (256, 256),
            "target_shape": (self.img_size, self.img_size),
        }

        return (
            torch.from_numpy(resized_img).float(),
            torch.from_numpy(resized_mask).long(),
            meta,
        )


class TCGALGGAdapter(DatasetAdapter):
    """
    Concrete adapter for TCGA-LGG MRI Segmentation Dataset.
    Enforces strict patient-level splitting across 110 clinical cases.
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        # Search for patient folders either directly or inside kaggle_3m
        if (self.data_dir / "kaggle_3m").exists():
            self.search_root = self.data_dir / "kaggle_3m"
        else:
            self.search_root = self.data_dir

        self.patient_dict = self._group_by_patient()
        self.patient_ids = sorted(list(self.patient_dict.keys()))

    def get_dataset_name(self) -> str:
        return "TCGA-LGG Clinical MRI"

    def get_modalities(self) -> List[str]:
        return ["FLAIR", "Pre-Contrast T1", "Post-Contrast T1", "Composite T2"]

    def get_class_names(self) -> List[str]:
        return ["Background", "Whole Tumor (WT)"]

    def _group_by_patient(self) -> Dict[str, List[Tuple[str, str]]]:
        p_dict = defaultdict(list)
        if not self.search_root.exists():
            return dict(p_dict)

        # Scan all patient subdirectories
        for p_dir in self.search_root.iterdir():
            if p_dir.is_dir() and not p_dir.name.startswith("."):
                img_files = sorted(list(p_dir.glob("*.tif")))
                for f in img_files:
                    if not f.name.endswith("_mask.tif"):
                        mask_name = f.stem + "_mask.tif"
                        mask_path = p_dir / mask_name
                        if mask_path.exists():
                            p_dict[p_dir.name].append((str(f), str(mask_path)))

        return dict(p_dict)

    def get_patient_splits(
        self,
        train_r: float = 0.70,
        val_r: float = 0.15,
        test_r: float = 0.15,
        seed: int = 42,
    ) -> Tuple[List[str], List[str], List[str]]:
        """Strict patient-level split (Zero slice leakage)."""
        train_pts, temp_pts = train_test_split(
            self.patient_ids, test_size=(val_r + test_r), random_state=seed, shuffle=True
        )
        val_share = val_r / (val_r + test_r)
        val_pts, test_pts = train_test_split(
            temp_pts, train_size=val_share, random_state=seed, shuffle=True
        )
        return train_pts, val_pts, test_pts

    def load_slice(self, slice_identifier: Tuple[str, str]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        img_path, mask_path = slice_identifier
        raw_img = np.array(Image.open(img_path)).astype(np.float32)
        raw_mask = np.array(Image.open(mask_path)).astype(np.int64)
        return raw_img, raw_mask, {"file_path": img_path}

    def preprocess(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        target_size: Tuple[int, int] = (128, 128),
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        norm_img = normalize_mri(image, nonzero_only=True)
        return resize_slice(norm_img, mask, target_size=target_size)
