"""
Abstract DatasetAdapter interface for multi-dataset extensibility.
Supports BraTS 2020 (Phase 1) and BRISC / external datasets (Phase 2).
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import numpy as np


class DatasetAdapter(ABC):
    """
    Common interface for heterogeneous brain MRI datasets.
    """

    @abstractmethod
    def get_dataset_name(self) -> str:
        """Return dataset name."""
        pass

    @abstractmethod
    def get_modalities(self) -> List[str]:
        """Return list of available MRI modality names."""
        pass

    @abstractmethod
    def get_class_names(self) -> List[str]:
        """Return list of segmentation class names."""
        pass

    @abstractmethod
    def get_patient_splits(
        self,
        train_r: float = 0.70,
        val_r: float = 0.15,
        test_r: float = 0.15,
        seed: int = 42
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Partition dataset strictly at patient/volume level.
        Returns: (train_ids, val_ids, test_ids)
        """
        pass

    @abstractmethod
    def load_slice(self, slice_identifier: Any) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Load a single slice.
        Returns: (image [H, W, C], mask [H, W], metadata_dict)
        """
        pass

    @abstractmethod
    def preprocess(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        target_size: Tuple[int, int] = (128, 128)
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply dataset-appropriate intensity normalization and spatial resampling.
        """
        pass
