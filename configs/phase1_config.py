"""
Phase 1 Configuration: Multi-Model Brain Tumor Segmentation and Adaptive Decision Engine
Multi-Dataset Architecture: BraTS 2020, TCGA-LGG, and Figshare Brain Tumor Cohorts.
"""

import os
from pathlib import Path

def _resolve_dataset_dir(env_var: str, primary: Path, sample_fallback: Path) -> Path:
    """Use env override, full local cohort if present, else bundled sample_data."""
    override = os.environ.get(env_var)
    if override and Path(override).exists():
        return Path(override)
    if primary.exists() and any(primary.iterdir()):
        return primary
    return sample_fallback


# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase1"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORTS_DIR = OUTPUT_DIR / "case_decisions"
ABLATION_DIR = OUTPUT_DIR / "ablation"

# 3 Heterogeneous Datasets (auto-fallback to bundled sample_data for Docker/cloud)
DATA_DIR_BRATS = _resolve_dataset_dir(
    "NEUROVISION_DATA_DIR_BRATS",
    PROJECT_ROOT / "BraTS2020_training_data" / "content" / "data",
    SAMPLE_DATA_DIR / "brats2020",
)
DATA_DIR_TCGA = _resolve_dataset_dir(
    "NEUROVISION_DATA_DIR_TCGA",
    PROJECT_ROOT / "dataset2" / "kaggle_3m",
    SAMPLE_DATA_DIR / "tcga_lgg",
)
DATA_DIR_FIGSHARE = _resolve_dataset_dir(
    "NEUROVISION_DATA_DIR_FIGSHARE",
    PROJECT_ROOT / "dataset3" / "data",
    SAMPLE_DATA_DIR / "figshare",
)

# Backward compatibility alias
DATA_DIR = DATA_DIR_BRATS

for d in [OUTPUT_DIR, METRICS_DIR, PLOTS_DIR, REPORTS_DIR, ABLATION_DIR]:
    os.makedirs(d, exist_ok=True)

# Default Multi-Modal Dataset specifications (BraTS standard)
MODALITIES = ["FLAIR", "T1", "T1ce", "T2"]  # Channels 0, 1, 2, 3
NUM_CHANNELS = 4
NUM_CLASSES = 4  # 0: BG, 1: NCR/NET, 2: ED, 3: ET
CLASS_NAMES = ["Background", "NCR/NET", "Edema", "Enhancing Tumor"]
CLASS_COLORS = ["#1a1a1a", "#FF4444", "#44CC44", "#FFFF00"]

# Dataset Registry
DATASET_REGISTRY = {
    "brats2020": {
        "name": "BraTS 2020 (3D Multi-Modal Glioma)",
        "path": str(DATA_DIR_BRATS),
        "modalities": ["FLAIR", "T1", "T1ce", "T2"],
        "num_classes": 4,
        "classes": ["Background", "NCR/NET", "Edema", "Enhancing Tumor"],
        "colors": ["#1a1a1a", "#FF4444", "#44CC44", "#FFFF00"],
    },
    "tcga_lgg": {
        "name": "TCGA-LGG (Clinical Multi-Center Cohort)",
        "path": str(DATA_DIR_TCGA),
        "modalities": ["FLAIR", "Pre-Contrast T1", "Post-Contrast T1", "Composite T2"],
        "num_classes": 2,
        "classes": ["Background", "Whole Tumor"],
        "colors": ["#1a1a1a", "#38bdf8"],
    },
    "figshare": {
        "name": "Figshare (Multi-Pathology: Glioma / Meningioma / Pituitary)",
        "path": str(DATA_DIR_FIGSHARE),
        "modalities": ["T1ce (Gd Contrast)", "Channel 2 (Copy)", "Channel 3 (Copy)", "Channel 4 (Copy)"],
        "num_classes": 2,
        "classes": ["Background", "Tumor Lesion"],
        "colors": ["#1a1a1a", "#c084fc"],
    }
}

# Spatial specifications
IMG_SIZE = 128       # Standard model spatial dimension
NATIVE_SIZE = 240    # Original BraTS slice dimension
BATCH_SIZE = 8

# Split Ratios (Volume/Patient level)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Checkpoint mappings
CHECKPOINTS = {
    "swin_unet": str(CHECKPOINT_DIR / "swin_unet_best.pth"),
    "medsam": str(CHECKPOINT_DIR / "medsam_best.pth"),
    "vlm": str(CHECKPOINT_DIR / "vlm_best.pth"),
}
