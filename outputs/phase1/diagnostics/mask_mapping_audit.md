# Forensic Mask Mapping & Sub-Region Audit: BraTS 2020

**Date**: September 2026  
**File Inspection Scope**: `BraTS2020_training_data/content/data/*.h5`  
**Output Target**: Verification of integer mapping, model logits, and clinical sub-regions  

---

## 1. Executive Summary & Verification Result
The ground-truth segmentation masks in the BraTS 2020 HDF5 dataset are stored as 3-channel binary arrays under key `'mask'`:
$$\mathbf{M} \in \{0, 1\}^{240 \times 240 \times 3}$$

**Integrity Checks**:
1. **Disjoint Property**: Every voxel belongs to at most one mask channel:
   $$\sum_{c=0}^2 \mathbf{M}(x, y, c) \in \{0, 1\} \quad \forall (x, y)$$
   No overlapping active channels exist in any slice.
2. **Channel Mapping**:
   - `mask[:, :, 0]`: **NCR/NET** (Necrotic and non-enhancing tumor core) $\to$ Label **1**
   - `mask[:, :, 1]`: **ED** (Peritumoral edema) $\to$ Label **2**
   - `mask[:, :, 2]`: **ET** (Enhancing tumor, originally label 4 in BraTS) $\to$ Label **3**
   - Unlabeled voxels: **Background** $\to$ Label **0**

---

## 2. Model Representation & Loss Function Compatibility

The model architectures (`SwinUNet`, `MedSAM`, `VLMSegModel`) output logits of shape:
$$\hat{\mathbf{Y}} \in \mathbb{R}^{B \times 4 \times H \times W}$$
where index $c \in \{0, 1, 2, 3\}$ strictly corresponds to:
- $c = 0$: Background
- $c = 1$: NCR/NET
- $c = 2$: Edema
- $c = 3$: Enhancing Tumor

### Argmax Decoding:
$$\hat{y}(x, y) = \arg\max_{c \in \{0, 1, 2, 3\}} \hat{\mathbf{Y}}(b, c, x, y)$$
This yields integer predictions $\hat{y} \in \{0, 1, 2, 3\}$ directly comparable to the ground truth label map.

---

## 3. Clinical Tumor Sub-Region Definitions

In clinical neuro-oncology and the official BraTS benchmark, metrics are reported for nested tumor compartments:

| Clinical Compartment | Abbreviation | Constituent Classes | Mathematical Definition | Clinical Relevance |
|---|---|---|---|---|
| **Whole Tumor** | **WT** | NCR/NET + ED + ET | $\mathbf{1}_{\{y = 1\}} \cup \mathbf{1}_{\{y = 2\}} \cup \mathbf{1}_{\{y = 3\}}$ | Total disease volume including infiltrative vasogenic edema |
| **Tumor Core** | **TC** | NCR/NET + ET | $\mathbf{1}_{\{y = 1\}} \cup \mathbf{1}_{\{y = 3\}}$ | Surgical resection target (gross total resection) |
| **Enhancing Tumor** | **ET** | ET | $\mathbf{1}_{\{y = 3\}}$ | Active vascularized tumor tissue with compromised BBB |

### Code Verification:
In `src/data/preprocessing.py` and `src/evaluation/metrics.py`:
```python
p_wt = (p_flat == 1) | (p_flat == 2) | (p_flat == 3)
t_wt = (t_flat == 1) | (t_flat == 2) | (t_flat == 3)

p_tc = (p_flat == 1) | (p_flat == 3)
t_tc = (t_flat == 1) | (t_flat == 3)

p_et = (p_flat == 3)
t_et = (t_flat == 3)
```
This matches the BraTS challenge definition and the minor project implementation.

---

## 4. Audit Finding
- **Result**: PASSED.
- **Action**: All mask transformations, integer encodings, and clinical sub-region definitions are mathematically identical across baseline and major project codebases.
