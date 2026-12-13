"""
BraTS 2020 Dataset Adapter & PyTorch Slice Loader.
Guarantees patient/volume-level splitting with zero slice leakage.
"""

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from src.data.base_adapter import DatasetAdapter
from src.data.preprocessing import (
    mask_channels_to_labelmap,
    normalize_mri,
    resize_slice,
)


class BraTSSliceDataset(Dataset):
    """
    PyTorch Dataset yielding 2D axial multi-modal MRI slices.
    """

    def __init__(
        self,
        slice_paths: List[str],
        img_size: int = 128,
        augment: bool = False,
        phase: str = "train",
    ):
        self.slice_paths = slice_paths
        self.img_size = img_size
        self.augment = augment
        self.phase = phase

    def __len__(self) -> int:
        return len(self.slice_paths)

    def _load_raw(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        with h5py.File(path, "r") as hf:
            raw_img = hf["image"][()].astype(np.float32)  # (240, 240, 4)
            raw_mask = hf["mask"][()]                     # (240, 240, 3)

        # Transpose image to (C, H, W)
        image = np.transpose(raw_img, (2, 0, 1))
        mask = mask_channels_to_labelmap(raw_mask)
        return image, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        path = self.slice_paths[idx]
        image, mask = self._load_raw(path)

        # Normalization
        norm_img = normalize_mri(image, nonzero_only=True)

        # Spatial Resizing
        resized_img, resized_mask = resize_slice(
            norm_img, mask, target_size=(self.img_size, self.img_size)
        )

        # Optional Training Augmentation (flips / rot90)
        if self.augment and self.phase == "train":
            if np.random.rand() > 0.5:
                resized_img = np.flip(resized_img, axis=2).copy()
                resized_mask = np.flip(resized_mask, axis=1).copy()
            k = np.random.choice([0, 1, 2, 3])
            if k > 0:
                resized_img = np.rot90(resized_img, k=k, axes=(1, 2)).copy()
                resized_mask = np.rot90(resized_mask, k=k, axes=(0, 1)).copy()

        # Metadata extraction
        fname = os.path.basename(path)
        m = re.match(r"(volume_\d+)_slice_(\d+)\.h5", fname)
        vol_id = m.group(1) if m else "unknown"
        slice_idx = int(m.group(2)) if m else -1

        meta = {
            "file_path": path,
            "volume_id": vol_id,
            "slice_idx": slice_idx,
            "original_shape": (240, 240),
            "target_shape": (self.img_size, self.img_size),
        }

        return (
            torch.from_numpy(resized_img).float(),
            torch.from_numpy(resized_mask).long(),
            meta,
        )


class BraTS2020Adapter(DatasetAdapter):
    """
    Concrete adapter for BraTS 2020 HDF5 dataset.
    """

    def __init__(self, data_dir: str):
        self.data_dir = str(data_dir)
        self.volume_dict = self._group_by_volume()
        self.volume_ids = sorted(list(self.volume_dict.keys()))

    def get_dataset_name(self) -> str:
        return "BraTS 2020"

    def get_modalities(self) -> List[str]:
        return ["FLAIR", "T1", "T1ce", "T2"]

    def get_class_names(self) -> List[str]:
        return ["Background", "NCR/NET", "Edema", "Enhancing Tumor"]

    def _group_by_volume(self) -> Dict[str, List[str]]:
        if not os.path.isdir(self.data_dir):
            return {}
        all_files = [f for f in os.listdir(self.data_dir) if f.endswith(".h5")]
        v_dict = defaultdict(list)
        pattern = re.compile(r"^(volume_\d+)_slice_(\d+)\.h5$")

        for f in all_files:
            m = pattern.match(f)
            if m:
                vol_name = m.group(1)
                s_idx = int(m.group(2))
                v_dict[vol_name].append((s_idx, os.path.join(self.data_dir, f)))

        for v in v_dict:
            v_dict[v].sort(key=lambda x: x[0])
            v_dict[v] = [p for _, p in v_dict[v]]

        return dict(v_dict)

    def get_patient_splits(
        self,
        train_r: float = 0.70,
        val_r: float = 0.15,
        test_r: float = 0.15,
        seed: int = 42,
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Splits unique volumes across train, val, and test to prevent slice leakage.
        """
        train_vols, temp_vols = train_test_split(
            self.volume_ids, test_size=(val_r + test_r), random_state=seed, shuffle=True
        )
        val_share = val_r / (val_r + test_r)
        val_vols, test_vols = train_test_split(
            temp_vols, train_size=val_share, random_state=seed, shuffle=True
        )

        train_paths = [p for v in train_vols for p in self.volume_dict[v]]
        val_paths = [p for v in val_vols for p in self.volume_dict[v]]
        test_paths = [p for v in test_vols for p in self.volume_dict[v]]

        return train_paths, val_paths, test_paths

    def load_slice(self, slice_identifier: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        with h5py.File(slice_identifier, "r") as hf:
            raw_img = hf["image"][()].astype(np.float32)
            raw_mask = hf["mask"][()]

        image = np.transpose(raw_img, (2, 0, 1))
        mask = mask_channels_to_labelmap(raw_mask)
        meta = {"file_path": slice_identifier}
        return image, mask, meta

    def preprocess(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        target_size: Tuple[int, int] = (128, 128),
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        norm_img = normalize_mri(image, nonzero_only=True)
        return resize_slice(norm_img, mask, target_size=target_size)

    def get_dataloaders(
        self,
        img_size: int = 128,
        batch_size: int = 8,
        num_workers: int = 0,
        seed: int = 42,
    ) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], List[str], List[str]]:
        train_paths, val_paths, test_paths = self.get_patient_splits(seed=seed)

        train_ds = BraTSSliceDataset(train_paths, img_size=img_size, augment=True, phase="train")
        val_ds = BraTSSliceDataset(val_paths, img_size=img_size, augment=False, phase="val")
        test_ds = BraTSSliceDataset(test_paths, img_size=img_size, augment=False, phase="test")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        return train_loader, val_loader, test_loader, train_paths, val_paths, test_paths
