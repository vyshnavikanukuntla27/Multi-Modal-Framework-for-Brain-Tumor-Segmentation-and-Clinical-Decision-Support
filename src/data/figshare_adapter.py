"""
Figshare Multi-Pathology Brain Tumor Dataset Adapter (Jun Cheng et al.).
Includes 3,064 T1-weighted contrast-enhanced slices across 233 patients
with three tumor pathologies: Meningioma, Glioma, Pituitary tumor.
"""

import os
import h5py
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from src.data.base_adapter import DatasetAdapter
from src.data.preprocessing import normalize_mri, resize_slice


PATHOLOGY_MAP = {
    1: "Meningioma",
    2: "Glioma",
    3: "Pituitary Tumor",
}


class FigshareSliceDataset(Dataset):
    """
    PyTorch Dataset yielding T1ce axial slices from Figshare cohort.
    Canonicalizes (512, 512) 1-channel T1ce into (4, 128, 128) multi-channel tensors.
    """

    def __init__(
        self,
        mat_paths: List[str],
        img_size: int = 128,
        augment: bool = False,
        phase: str = "test",
    ):
        self.mat_paths = mat_paths
        self.img_size = img_size
        self.augment = augment
        self.phase = phase

    def __len__(self) -> int:
        return len(self.mat_paths)

    def _load_raw(self, mat_path: str) -> Tuple[np.ndarray, np.ndarray, int, str]:
        with h5py.File(mat_path, "r") as f:
            cj = f["cjdata"]
            label = int(np.array(cj["label"])[0, 0])
            
            # Extract PID
            pid_raw = np.array(cj["PID"])
            if pid_raw.ndim == 2:
                pid = "".join([chr(c[0]) for c in pid_raw if c[0] != 0])
            else:
                pid = str(pid_raw)

            raw_img = np.array(cj["image"]).astype(np.float32)       # (512, 512)
            raw_mask = np.array(cj["tumorMask"]).astype(np.int64)    # (512, 512)

        # Transpose/orient properly (Matlab arrays are Fortran-contiguous)
        if raw_img.shape[0] != 512:
            raw_img = np.transpose(raw_img)
        if raw_mask.shape[0] != 512:
            raw_mask = np.transpose(raw_mask)

        # Binary mask (0: Background, 1: Tumor / WT)
        mask = (raw_mask > 0).astype(np.int64)

        # Canonicalize 1-channel T1ce to 4-channel [T1ce, T1ce, T1ce, T1ce] for deep model inputs
        h, w = raw_img.shape
        img_4ch = np.zeros((4, h, w), dtype=np.float32)
        for c in range(4):
            img_4ch[c, :, :] = raw_img

        return img_4ch, mask, label, pid

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        mat_path = self.mat_paths[idx]
        image, mask, label_code, pid = self._load_raw(mat_path)

        # Intensity Normalization
        norm_img = normalize_mri(image, nonzero_only=True)

        # Spatial Resizing
        resized_img, resized_mask = resize_slice(
            norm_img, mask, target_size=(self.img_size, self.img_size)
        )

        pathology_name = PATHOLOGY_MAP.get(label_code, "Brain Tumor")
        fname = os.path.basename(mat_path)
        slice_num = int(Path(fname).stem) if Path(fname).stem.isdigit() else idx

        meta = {
            "dataset": "Figshare",
            "file_path": mat_path,
            "patient_id": f"Patient_{pid}",
            "volume_id": f"Patient_{pid}",
            "slice_idx": slice_num,
            "pathology_code": label_code,
            "pathology_name": pathology_name,
            "tumor_type": pathology_name,
            "has_tumor": bool(np.any(resized_mask > 0)),
            "original_shape": (512, 512),
            "target_shape": (self.img_size, self.img_size),
        }

        return (
            torch.from_numpy(resized_img).float(),
            torch.from_numpy(resized_mask).long(),
            meta,
        )


class FigshareAdapter(DatasetAdapter):
    """
    Concrete adapter for Figshare Multi-Class Brain Tumor Dataset.
    Enforces strict patient-level splitting across 233 patients.
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        if (self.data_dir / "data").exists():
            self.mat_root = self.data_dir / "data"
        else:
            self.mat_root = self.data_dir

        self.patient_dict = self._group_by_patient()
        self.patient_ids = sorted(list(self.patient_dict.keys()))

    def get_dataset_name(self) -> str:
        return "Figshare Multi-Pathology"

    def get_modalities(self) -> List[str]:
        return ["T1ce (Contrast)", "T1ce (Mirror 1)", "T1ce (Mirror 2)", "T1ce (Mirror 3)"]

    def get_class_names(self) -> List[str]:
        return ["Background", "Tumor Lesion"]

    def _group_by_patient(self) -> Dict[str, List[str]]:
        p_dict = defaultdict(list)
        if not self.mat_root.exists():
            return dict(p_dict)
        mat_files = sorted(list(self.mat_root.glob("*.mat")))
        
        for f in mat_files:
            try:
                with h5py.File(f, "r") as hf:
                    pid_raw = np.array(hf["cjdata"]["PID"])
                    if pid_raw.ndim == 2:
                        pid = "".join([chr(c[0]) for c in pid_raw if c[0] != 0])
                    else:
                        pid = str(pid_raw)
                    p_key = f"Patient_{pid}"
                    p_dict[p_key].append(str(f))
            except Exception:
                # Fallback to single file grouping if corrupted
                p_dict[f"File_{f.stem}"].append(str(f))

        return dict(p_dict)

    def get_patient_splits(
        self,
        train_r: float = 0.70,
        val_r: float = 0.15,
        test_r: float = 0.15,
        seed: int = 42,
    ) -> Tuple[List[str], List[str], List[str]]:
        """Strict patient-level split."""
        train_pts, temp_pts = train_test_split(
            self.patient_ids, test_size=(val_r + test_r), random_state=seed, shuffle=True
        )
        val_share = val_r / (val_r + test_r)
        val_pts, test_pts = train_test_split(
            temp_pts, train_size=val_share, random_state=seed, shuffle=True
        )
        return train_pts, val_pts, test_pts

    def load_slice(self, slice_identifier: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        with h5py.File(slice_identifier, "r") as f:
            raw_img = np.array(f["cjdata"]["image"]).astype(np.float32)
            raw_mask = np.array(f["cjdata"]["tumorMask"]).astype(np.int64)
        return raw_img, raw_mask, {"file_path": slice_identifier}

    def preprocess(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        target_size: Tuple[int, int] = (128, 128),
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        norm_img = normalize_mri(image, nonzero_only=True)
        return resize_slice(norm_img, mask, target_size=target_size)
