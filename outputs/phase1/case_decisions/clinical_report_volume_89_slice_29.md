# Clinical Decision Support Report: volume_89_slice_29

> **IMPORTANT NOTICE**: This system is designed solely as an AI-assisted *Clinical Decision Support* tool for research and validation. It is not an autonomous diagnostic device and does not replace certified radiological evaluation.

## 1. Case Summary & Dataset Configuration
- **Case Identifier**: `volume_89_slice_29`
- **Dataset**: BraTS 2020 Multi-Modal Glioma Benchmark
- **MRI Sequences Assessed**: T1, T1ce (contrast-enhanced), T2, FLAIR
- **Image Dimensions**: (240, 240) native

## 2. Multi-Model Reliability Assessment & Engine Selection
The Adaptive Decision Engine analyzed predictions from all three candidate architectures:

| Candidate Model | Composite Reliability | Confidence Sub-score | Boundary Alignment | Anatomical Sanity | Consensus Agreement |
|---|---|---|---|---|---|
| **MEDSAM** **(SELECTED)** | `1.000` | `1.00` | `1.00` | `1.00` | `1.00` |
| **SWIN_UNET** | `0.293` | `0.57` | `0.10` | `0.70` | `0.00` |
| **VLM** | `1.000` | `1.00` | `1.00` | `1.00` | `1.00` |

### Decision Engine Rationale
> Selected MEDSAM (reliability score: 1.000). Key justification: superior boundary alignment with MRI contrast gradients (score: 1.00), lowest predictive uncertainty within tumor regions (entropy: 0.00), lower artifactual fragmentation (0 connected component(s)), strong anatomical hierarchy consistency (100%).

## 3. Quantitative Tumor Region Measurements
Measurements derived from the selected `MEDSAM` segmentation mask:

- **Whole Tumor (WT)**: 0 pixels (0.0% of slice area)
- **Tumor Core (TC = NCR + ET)**: 0 pixels (0.0% of slice area)
- **Enhancing Tumor (ET)**: 0 pixels (0.0% of slice area)
- **Peritumoral Edema (ED)**: 0 pixels (0.0% of slice area)
- **Necrotic / Non-enhancing Core (NCR)**: 0 pixels (0.0% of slice area)
- **Active Enhancing Fraction (ET / WT)**: `0.00`
- **Edema to Tumor Core Ratio**: `0.00`

## 4. Model Agreement & Boundary Fidelity
- **Consensus Overlap**: `100.0%` agreement with soft multi-model ensemble
- **Contrast Boundary Alignment Score**: `1.00` (normalized FLAIR/T1ce gradient adherence)

---
*Report automatically compiled by Multi-Model Brain Tumor Segmentation & Clinical Decision Support Engine.*