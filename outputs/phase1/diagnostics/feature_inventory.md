# Definitive Reliability Feature Inventory

This inventory resolves terminology conflicts across the documentation and codebase. It specifies the 11 active scoring features and 3 diagnostic indicators evaluated in the Phase 1 pipeline.

| Feature ID | Feature Name | Category | Definition | Input | Raw Range | Normalized Range | Used in Decision Engine? |
|:---:|---|---|---|---|:---:|:---:|:---:|
| **F01** | `fg_confidence` | Uncertainty & Confidence | Mean predicted class probability across foreground voxels | Softmax probabilities & predicted mask | [0.25, 1.0] | [0.0, 1.0] | **YES** |
| **F02** | `fg_entropy` | Uncertainty & Confidence | Mean Shannon entropy across predicted tumor voxels | Class probabilities (4 channels) | [0.0, 1.386] | [0.0, 1.0] | **YES** |
| **F03** | `fg_margin` | Uncertainty & Confidence | Mean difference between top-1 and top-2 class probabilities in tumor | Sorted class probabilities | [0.0, 1.0] | [0.0, 1.0] | **YES** |
| **F04** | `boundary_entropy` | Uncertainty & Confidence | Mean predictive entropy along 2-pixel band of predicted tumor boundary | Entropy map & morphological contour | [0.0, 1.386] | [0.0, 1.0] | **YES** |
| **F05** | `bgas_flair` | Boundary & Contrast | Boundary Gradient Alignment Score along FLAIR edge contours | FLAIR modality & mask contour | [0.0, 1.0] | [0.0, 1.0] | **YES** |
| **F06** | `bgas_t1ce` | Boundary & Contrast | Boundary Gradient Alignment Score along T1ce contrast edge contours | T1ce modality & mask contour | [0.0, 1.0] | [0.0, 1.0] | **YES** |
| **F07** | `mean_boundary_alignment` | Boundary & Contrast | Unweighted average of bgas_flair and bgas_t1ce | bgas_flair, bgas_t1ce | [0.0, 1.0] | [0.0, 1.0] | **YES** |
| **F08** | `compactness` | Geometry & Anatomy | Isoperimetric quotient: 4 * pi * Area / Perimeter^2 | Binary tumor mask | [0.0, 1.0] | [0.0, 1.0] | **YES** |
| **F09** | `num_components` | Geometry & Anatomy | Count of connected tumor components (converted to fragmentation penalty) | Connected component labeling | [0, inf) | [0.0, 0.40] | **YES** |
| **F10** | `anatomical_consistency` | Geometry & Anatomy | Fraction of Enhancing Tumor contiguous to or nested within Tumor Core/Edema | Multiclass label map | [0.0, 1.0] | [0.0, 1.0] | **YES** |
| **F11** | `consensus_agreement` | Consensus & Ensemble | Dice overlap of candidate mask with soft multi-model ensemble consensus | Candidate mask & ensemble consensus | [0.0, 1.0] | [0.0, 1.0] | **YES** |
| **I01** | `largest_component_ratio` | Diagnostic Indicator | Proportion of tumor voxels in the single largest connected mass | Connected component labeling | [0.0, 1.0] | [0.0, 1.0] | **NO** (Diagnostic) |
| **I02** | `has_tumor` | Diagnostic Indicator | Binary indicator of whether foreground tumor voxels exist | Predicted label map | {0, 1} | {0, 1} | **NO** (Gating) |
| **I03** | `mean_entropy_all` | Diagnostic Indicator | Global Shannon entropy across all voxels including background | Entropy map | [0.0, 1.386] | [0.0, 1.0] | **NO** (Diagnostic) |

**Terminology Resolution**:
- The "8 features" previously referenced corresponded to the condensed scoring dimensions (Confidence, Entropy, Margin, Boundary Alignment, Compactness, Component Penalty, Anatomical Hierarchy, Consensus Overlap).
- The "14 indicators" included the separate modality gradient breakdowns (`bgas_flair`, `bgas_t1ce`, `boundary_entropy`), plus the diagnostic indicators (`largest_component_ratio`, `has_tumor`, `mean_entropy_all`).
- All subsequent documents, code, and tables now strictly adhere to this 11-active + 3-diagnostic inventory.
