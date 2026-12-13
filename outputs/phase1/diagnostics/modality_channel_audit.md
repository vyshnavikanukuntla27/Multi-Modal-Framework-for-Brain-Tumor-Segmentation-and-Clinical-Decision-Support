# Forensic Modality Channel Audit: BraTS 2020 HDF5 Dataset

**Date**: September 2026  
**Dataset Reference**: BraTS 2020 HDF5 Mirror (`awsaf49/brats2020-training-data`, Kaggle)  
**File Inspection Scope**: `BraTS2020_training_data/content/data/*.h5`  

---

## 1. Executive Summary & Core Conclusion
A forensic investigation was conducted to determine the exact ordering of the 4 MRI modalities stored across the 57,195 `.h5` slice files, and to verify whether any permutation mismatch occurred between the minor project baseline models and the major project data adapter.

**Confirmed Definitive Channel Mapping**:
- **Channel 0**: **FLAIR** (Fluid-Attenuated Inversion Recovery)
- **Channel 1**: **T1** (Native T1-weighted structural anatomy)
- **Channel 2**: **T1ce** (T1 post-gadolinium contrast-enhanced)
- **Channel 3**: **T2** (T2-weighted fluid-sensitive)

**Consistency Verification**:
Both the baseline minor project (`f:\CV PROJECT\CV\BRAIN TUMOR PROJECT\section2_dataset.py`) and the Phase 1 major project adapter (`src/data/brats_adapter.py`) perform the identical tensor transformation:
$$\text{image} = \mathbf{x} \in \mathbb{R}^{240 \times 240 \times 4} \xrightarrow{\text{transpose}(2, 0, 1)} \mathbf{x}' \in \mathbb{R}^{4 \times 240 \times 240}$$
**No channel permutation was introduced at any stage.** The trained model weights in `checkpoints/` receive channels in the exact order on which they were originally trained.

---

## 2. Empirical Radiological Contrast Audit
Because the HDF5 mirror lacks explicit internal metadata keys per channel, empirical verification was conducted across multi-region glioblastoma slices using the ground-truth segmentation masks.

### Measured Mean Intensity per Region (10 Sample Volumes)
| Channel | Healthy Brain Parenchyma | Necrotic Core (NCR/NET) | Peritumoral Edema (ED) | Enhancing Tumor (ET) | ET / Healthy Contrast Ratio | ED / Healthy Contrast Ratio | Radiological Identification |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0** | 1.40 | 2.68 | **3.71** | 3.13 | 2.23 | **2.64** | **FLAIR** (Edema markedly hyperintense) |
| **1** | 1.84 | 1.40 | 1.96 | 1.79 | **0.98** | 1.07 | **T1** (ET isointense to brain before contrast) |
| **2** | 1.75 | 1.29 | 1.56 | **3.21** | **1.83** | 0.89 | **T1ce** (Strong gadolinium enhancement in active tumor) |
| **3** | 1.59 | 2.21 | 2.38 | 2.03 | 1.28 | 1.50 | **T2** (Intermediate fluid hyperintensity) |

### Physiological and Physics Rationale:
1. **Channel 0 (FLAIR)**: The ratio $\text{Mean(Edema)} / \text{Mean(Healthy Brain)} = 2.64$, which is the highest hyperintensity of all channels. In brain MRI, peritumoral vasogenic edema is characterized by free water in white matter tracts, which produces profound signal hyperintensity on inversion recovery FLAIR sequences.
2. **Channel 1 (Native T1)**: The ratio $\text{Mean(Enhancing Tumor)} / \text{Mean(Healthy Brain)} = 0.98 \approx 1.00$. Prior to gadolinium injection, tumor parenchyma is isointense to gray/white matter. Furthermore, necrotic tissue is hypointense (1.40 vs 1.84), which matches native T1 relaxation physics.
3. **Channel 2 (T1ce)**: Enhancing tumor jumps to $3.21$ with an enhancement contrast ratio of $1.83$, while peritumoral edema remains hypointense ($1.56$, ratio $0.89$). This selective ring/nodular hyperintensity occurs exclusively on post-contrast T1-Gd imaging due to blood-brain barrier disruption.
4. **Channel 3 (T2)**: Demonstrates diffuse hyperintensity across both necrotic fluid and edema without the selective rim-enhancement of T1ce.

---

## 3. End-to-End Code Trace

```
Raw NIfTI (BraTS 2020)
  ├── *_flair.nii.gz ──> Stored as HDF5 'image' channel 0
  ├── *_t1.nii.gz    ──> Stored as HDF5 'image' channel 1
  ├── *_t1ce.nii.gz  ──> Stored as HDF5 'image' channel 2
  └── *_t2.nii.gz    ──> Stored as HDF5 'image' channel 3
           ↓
Kaggle Mirror (awsaf49/brats2020-training-data)
  Dataset key: 'image' shape (240, 240, 4)
           ↓
Baseline Minor Project (section2_dataset.py)
  image = f["image"][()]  # (240, 240, 4)
  image = np.transpose(image, (2, 0, 1))  # (4, 240, 240)
  Channel 0: FLAIR, 1: T1, 2: T1ce, 3: T2
           ↓
Checkpoint Training (section6_training.py)
  SwinUNet, MedSAM, VLM trained with input tensor (B, 4, 128, 128)
           ↓
Major Project Phase 1 Adapter (src/data/brats_adapter.py)
  image = np.transpose(raw_img, (2, 0, 1))  # (4, 240, 240)
  Normalized via z-score per channel
  Fed directly to model_registry.py forward passes
```

## 4. Audit Finding & Action Required
- **Result**: PASSED.
- **Action**: No code changes needed for channel ordering. The adapter indexing is completely aligned with the checkpoint weights.
