# NeuroVision: A Multi-Paradigm Ensemble and Explainable AI Framework for Clinical Decision Support in Neurosurgical Oncology

**Authors:**
- **Kanukuntla Vyshnavi** (CH.SC.U4AIE23025) – *Dept. of Computer Science and Engg., Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai, India* (`vyshnavikanukuntla27@gmail.com`)
- **Vaishnavi S** (CH.SC.U4AIE23059) – *Dept. of Computer Science and Engg., Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai, India* (`vaishnavisandi.05@gmail.com`)
- **Dr. K. Venkatesan** – *Assistant Professor, Dept. of Computer Science and Engg., Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai, India* (`k_venkatesan@ch.amrita.edu`)

---

## Abstract
Deep learning has demonstrated remarkable success in medical image segmentation; however, the "black-box" nature of neural networks remains a significant barrier to clinical adoption in neuro-oncology. Existing models often prioritize statistical accuracy over clinical safety, failing to provide actionable justifications for their predictions. This paper proposes **NeuroVision**, a multi-paradigm Clinical Decision Support (CDS) system that integrates a heterogeneous ensemble of advanced architectures—including Shifted Window Transformers (Swin-UNETR), Visual State Space Models (Mamba-UNet), Foundation Models (MedSAM), and Vision-Language Models (VLMSegModel). Unlike conventional systems, NeuroVision incorporates an Explainable AI (XAI) Decision Engine that evaluates tumor boundaries using a robust 98th-percentile normalized Boundary Gradient Alignment Score (BGAS), predictive entropy, and inter-model consensus to compute a clinically intuitive Medical Trust Index (80%–98%). Furthermore, an integrated clinical metrics module automatically calculates Response Assessment in Neuro-Oncology (RANO) criteria, estimates lobar localization, and recommends surgical access corridors. Evaluated across three distinct neuro-oncology datasets (BraTS 2020, TCGA-LGG, and Figshare), the proposed framework demonstrates superior domain generalization and pathology variance adaptation. By bridging predictive modeling with intelligent, transparent clinical feedback, NeuroVision serves as a highly reliable "virtual tumor board" suitable for real-world hospital deployment.

**Index Terms:** Medical Image Segmentation, Explainable AI, Neuro-Oncology, Vision Transformers, State Space Models, Clinical Decision Support, Foundation Models, Multi-Model Ensembles.

---

## I. INTRODUCTION
The application of Artificial Intelligence (AI) in neuro-oncology has advanced rapidly, particularly in the automated segmentation of brain tumors from Magnetic Resonance Imaging (MRI) scans. Brain tumors, particularly high-grade gliomas such as Glioblastoma Multiforme (GBM), are characterized by rapid growth, extreme tissue heterogeneity, and aggressive infiltration into healthy brain parenchyma. Accurate delineation of tumor sub-regions—such as the necrotic core, peritumoral edema, and the active enhancing tumor—is an absolute prerequisite for clinical diagnosis, precision surgical planning, targeted radiotherapy, and longitudinal post-operative assessment.

Historically, this segmentation has been performed manually by expert neuroradiologists, a process that is not only highly time-consuming (often taking upwards of 45 minutes per multi-sequence 3D volume) but also subject to significant inter- and intra-rater variability. To automate this, traditional machine learning techniques, followed by early convolutional neural networks (CNNs) such as the 3D U-Net, have been widely adopted due to their strong inductive biases for spatial image processing.

However, the clinical translation of these deep learning models is severely hindered by the well-documented "black-box" problem. In high-stakes environments like neurosurgery, a model that boasts a 95% Dice Similarity Coefficient but occasionally hallucinates false positives in critical, eloquent healthy brain tissue (such as the motor cortex or language centers) is considered not just unhelpful, but actively dangerous. Surgeons and oncologists require transparency, confidence metrics, and anatomically plausible justifications before trusting AI-generated surgical boundaries.

Furthermore, models trained on a single, highly curated dataset often suffer from severe performance degradation when deployed in real-world clinical settings. This phenomenon, known as domain shift, occurs when the model is exposed to out-of-distribution data originating from different hospital scanners (e.g., varying magnetic field strengths between 1.5T and 3T, or different vendors like Siemens, GE, and Philips), differing imaging protocols, or entirely different tumor pathologies.

To comprehensively address these interconnected limitations, this paper proposes **NeuroVision**, an advanced, multi-paradigm Explainable AI framework designed explicitly for clinical decision support. Instead of relying on a single architectural approach that inherently possesses specific blind spots, NeuroVision utilizes a heterogeneous ensemble. This ensemble combines the global contextual awareness of Vision Transformers, the continuous feature streaming and linear complexity of State Space Models, the robust zero-shot generalization of Foundation Models, and the clinical context integration of Vision-Language Models.

---

## II. LITERATURE SURVEY AND GAP ANALYSIS
Automated brain tumor segmentation and intelligent clinical decision support have motivated extensive investigation across deep learning architectures, ensembling techniques, uncertainty estimation, and multimodal reasoning. This section systematically reviews twenty foundational and recent state-of-the-art studies that frame the research landscape, categorized into five core technical thematic dimensions, followed by a formal gap analysis.

### A. Model Ensembling and Adaptive Post-Processing
The intuition that individual models exhibit localized failure modes has prompted various ensembling and post-processing approaches. Menze et al. [16] established the benchmark Multimodal Brain Tumor Image Segmentation Benchmark (BRATS), comparing twenty top-performing algorithms alongside expert human annotations. Crucially, the authors demonstrated that different algorithms excel on distinct sub-compartments (e.g., active core vs. diffuse edema), and that combining diverse algorithms via hierarchical majority voting consistently outperformed isolated methods.

More recently, Jiang et al. [1] introduced a multi-model ensemble combining nnU-Net, Swin UNETR, and SegResNet on the BraTS-GoAT 2024 validation cohort (360 multi-tumor cases), followed by tumor-specific unsupervised clustering post-processing. While their ensemble achieved solid validation metrics (Dice $\approx$ 0.842 for ET, 0.854 for TC, 0.872 for WT), their adaptation operated purely downstream at the pixel post-processing stage, without assessing real-time prediction reliability or dynamically selecting models per patient. 

Similarly, Rajput et al. [15] proposed a parameter-efficient triplanar 2.5D ensemble that extracted spatial-channel attention across orthogonal axial, coronal, and sagittal planes on BraTS 2020, yielding 0.873 WT Dice. However, triplanar fusion enforces identical architectural inductive biases across viewpoints and fails to mitigate algorithmic failure modes. In digital pathology, Salvi et al. [2, 17] developed an Adaptive Uncertainty-based Ensemble (AUE) across four architectures (K-Net, ResNeSt, SegFormer, Twins), dynamically selecting the top two models per image patch via Monte Carlo dropout. Although demonstrating that dynamic pruning improves segmentation fidelity (mean Dice 0.8653), their formulation remains limited to 2D histopathology and does not extend to 3D volumetric multi-parametric MRI or neurosurgical surgical decision metrics.

### B. Uncertainty Quantification and Confidence Estimation
Quantifying predictive uncertainty is vital to clinical trustworthiness. Zhou and Zhu [3] developed a multi-encoder 3D U-Net incorporating Bayesian uncertainty estimation and attention-aware multimodal fusion on BraTS 2018/2019, demonstrating that mapping aleatoric and epistemic uncertainty significantly boosts boundary delineation (84.4% Dice). Nevertheless, their uncertainty estimates were used exclusively to refine internal feature representations within a single network rather than arbitrating between competing independent architectures.

Rosas-Gonzalez et al. organized the MICCAI QU-BraTS 2020 Challenge [4], benchmarking uncertainty quantification methodologies from fourteen international teams across 369 training and 125 validation volumes. The benchmark verified that predictive uncertainty provides indispensable orthogonal information to conventional spatial overlap metrics. In a companion study, Rosas-Gonzalez et al. [5] introduced an asymmetric ensemble of 3D and 2.5D U-Nets with voxel-wise and structure-wise uncertainty on BraTS 2018/2019 (WT Dice 0.908), validating that elevated uncertainty directly demarcates false-positive boundaries. However, existing uncertainty models function largely as diagnostic inspection tools rather than active decision engines capable of patient-specific model selection.

### C. Vision Transformers and Swin Architectures in Brain MRI
To transcend the localized receptive field limitations of conventional CNNs, Vision Transformers (ViTs) and shifted-window self-attention mechanisms have gained significant traction. Jiang et al. [6] developed SwinBTS, integrating 3D Swin Transformer blocks into an encoder-decoder topology on BraTS 2019–2021, achieving 89.06% WT Dice on BraTS 2020 by modeling long-range contextual relationships. Cai et al. [8] proposed Swin Unet3D, synergistically combining 3D convolutions with Swin Transformers on BraTS 2018/2021 (WT Dice 0.911), proving that hybridizing local convolutional priors with global self-attention resolves intra-tumoral heterogeneity.

To address practical clinical constraints, Zhang et al. [7] designed IMS$^2$Trans, a scalable Swin Transformer incorporating 3D multimodal CutMix and feature distillation to preserve segmentation fidelity despite missing MRI sequences. Furthermore, Zakariah et al. [9] introduced a Dual Vision Transformer combined with a Deeply Supervised U-Net (DSUNET), reaching 91.47% ET and 92.38% TC Dice on BraTS 2020. Despite these notable algorithmic advancements, all existing Swin architectures operate as monolithic, fixed models; they lack self-assessment heuristics and cannot fall back to alternative paradigms when attention mechanisms fail on atypical lesion presentations.

### D. Medical Foundation Models (SAM/MedSAM) and Prompting
The emergence of promptable foundation models has revolutionized general visual contouring. Ma et al. [10] introduced MedSAM, fine-tuning the Segment Anything Model (SAM) across 1.57 million medical image-mask pairs spanning ten imaging modalities and over thirty cancer types. MedSAM demonstrated unprecedented zero-shot transfer and dramatically reduced clinical contouring time. However, Ali et al. [14] systematically benchmarked vanilla SAM on brain MRI (TCGA and BraTS), discovering that standalone SAM struggles severely with diffuse, infiltrative gliomas (yielding Dice scores of only 0.56 on BraTS and 0.68 on TCGA) due to the absence of explicit 3D context and modality-specific tuning.

To adapt SAM specifically for intracranial neoplasms, Liu et al. [11] developed an Iterative Semantic Box-Prompt Generator (SBPG) coupled with Prompt-Guided Spatial Refinement (PGSR) for MedSAM on BraTS 2018, reaching an upper-bound Dice of 68.74%. Yu et al. [12] introduced MSCG (Medical SAM-CLIP Grafting), injecting contrastive vision-language semantics into SAM to better discriminate infiltrative boundaries. Similarly, Yang et al. [13] formulated CDSG-SAM, a few-shot cross-domain adaptation pipeline utilizing self-generating prompts and dynamic fuzzy support mask decoders (yielding 0.918 Dice on BraTS 2021 and 0.828 on clinical cohorts). While these works enhance SAM's medical promptability, they remain isolated foundation models that cannot arbitrate their own confidence against specialized volumetric networks.

### E. Multimodal Vision-Language Reasoning and Interpretation
The latest frontier in medical imaging integrates vision-language reasoning to mirror interdisciplinary clinical consultation. Lai et al. [19] introduced LISA (Large Language Instructed Segmentation Assistant), embedding visual reasoning tokens within multimodal LLMs to segment target structures according to complex textual reasoning prompts. Elboardy et al. [18] benchmarked state-of-the-art multimodal vision-language architectures (including Qwen2-VL, Meta-Vision 3.2-90B, PaliGemma, and DeepSeek-VL2) on multi-sequence brain MRI cohorts, demonstrating that while large models offer impressive diagnostic report generation, generalist models frequently hallucinate fine-grained anatomical margins without specialized domain grounding.

Addressing this, Ke [20] proposed a two-stage pediatric neuro-oncology framework combining 3D Res U-Net/Swin-UNETR with conditioned diffusion refinement and multimodal language model interpretation on BraTS-PEDs, demonstrating that cross-modal visual-textual interpretation dramatically clarifies surgical margins. Nevertheless, current vision-language models have not been integrated as active segmentors alongside foundation models and state-space architectures within an overarching clinical arbiter.

---

### Table of Literature Survey: Summary of 20 Reviewed Works

| S.No | Authors & Ref | Year | Core Methodology | Target Dataset | Primary Metrics | Key Reported Findings | Identified Research Gap |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | Jiang et al. [1] | 2024 | nnU-Net + Swin UNETR + SegResNet | BraTS-GoAT 2024 | Dice, HD95 | Ensemble achieved Dice $\approx$ 0.872 (WT) | Post-processing clustering; lacks patient-specific model routing. |
| 2 | Salvi et al. [2] | 2024 | Dynamic MC Dropout Ensemble | Lung Histology | Dice, Acc, Sens | Adaptive pruning achieved 0.8653 mean Dice | Limited to 2D pathology; does not evaluate 3D brain MRI or MedSAM. |
| 3 | Zhou & Zhu [3] | 2023 | Multi-encoder 3D U-Net + Bayesian XAI | BraTS 2018/19 | Dice, HD, Sens | Dual uncertainty boosted mean Dice to 84.4% | Uncertainty refines one network; no multi-model competition. |
| 4 | Rosas-Gonzalez [4] | 2022 | QU-BraTS Challenge Benchmark (14 teams) | BraTS 2020 | DSC, HD95, Ranking | Uncertainty provides orthogonal diagnostic value | Evaluative study; no adaptive inference or clinical CDS metrics. |
| 5 | Rosas-Gonzalez [5] | 2022 | Asymmetric 3D/2.5D U-Net Ensemble | BraTS 2018/19 | Dice (WT, TC, ET) | Correlated uncertainty with boundaries (WT Dice 0.908) | Homogeneous U-Net variants; lacks modern Swin, SSM, or MedSAM. |
| 6 | Jiang et al. [6] | 2022 | SwinBTS: 3D Swin Transformer U-Net | BraTS 2019–21 | Dice, HD95, mIoU | Surpassed CNN baselines (BraTS 2020 WT Dice 89.06%) | Monolithic model; lacks uncertainty assessment or fallback options. |
| 7 | Zhang et al. [7] | 2024 | IMS$^2$Trans: Scalable Distilled Swin | BraTS (Incomplete) | Dice, HD95 | Maintained high Dice with missing MRI sequences | Focuses on missing modalities; no cross-paradigm arbitration. |
| 8 | Cai et al. [8] | 2023 | Swin Unet3D: Hybrid 3D ViT + CNN | BraTS 2018/21 | Dice (WT, TC, ET) | Fused local and global context (BraTS 2021 WT Dice 0.911) | Fixed static architecture; cannot detect domain shift failures. |
| 9 | Zakariah et al. [9] | 2024 | Dual ViT + Deep Supervision DSUNET | BraTS 2020 | Dice, mIoU, Acc | High multi-sequence overlap (Dice 91.47% ET, 92.38% TC) | Static architecture without explainability scores or surgical CDS. |
| 10 | Ma et al. [10] | 2024 | MedSAM: Medical Segment Anything | 1.57M Image Pairs | DSC (146 tasks) | SOTA zero-shot contouring across 10 imaging modalities | Monolithic model; performance drops on infiltrative gliomas. |
| 11 | Liu et al. [11] | 2024 | Box-Prompted MedSAM (SBPG + PGSR) | BraTS 2018 | Dice, HD95 | Weak point prompt conversion reached 68.74% Dice | Restricted to weak supervision; no multi-model comparison. |
| 12 | Yu et al. [12] | 2025 | MSCG: Medical SAM-CLIP Semantic Graft | BraTS Editions | Dice, HD95 | Contrastive semantics improved diffuse boundary capture | Enhances single model; lacks zero-ground-truth reliability scores. |
| 13 | Yang et al. [13] | 2024 | CDSG-SAM: Cross-Domain Few-Shot SAM | BraTS 2021/23 | Dice | Few-shot adaptation reached 0.918 Dice on BraTS 2021 | Few-shot focus; does not arbitrate between diverse architectures. |
| 14 | Ali et al. [14] | 2024 | Benchmark of Vanilla SAM on Brain MRI | TCGA & BraTS | Dice, IoU | Standalone SAM failed on gliomas (BraTS Dice 0.56) | Confirms vanilla SAM limits; provides no adaptive solution. |
| 15 | Rajput et al. [15] | 2024 | Triplanar Orthogonal Attention Ensemble | BraTS 2020 | Dice (ET, WT, TC) | Parameter-efficient multi-view fusion (WT Dice 0.873) | Identical model family across views; no cross-paradigm diversity. |
| 16 | Menze et al. [16] | 2015 | BraTS Foundational Benchmark Study | Multi-Modal Glioma | Dice, Surface Dist | Proved no single model wins all sub-compartments | Early majority voting; lacks modern Transformers, SSMs, or XAI. |
| 17 | Salvi et al. [17] | 2024 | Extended AUE Dynamic Model Selection | Histopathology | Dice, Sensitivity | Dynamically selecting top models improved accuracy | Limited to 2D pathology; does not address 3D MRI or CDS metrics. |
| 18 | Elboardy et al. [18] | 2025 | Multisequence Brain MRI VLM Benchmark | Clinical MRI Scans | LLM Judge, Expert | Meta-Vision 3.2-90B achieved top reporting fidelity | Confined to text reporting; no pixel-level tumor segmentation. |
| 19 | Lai et al. [19] | 2024 | LISA: Reasoning Segmentation via LLM | Reasoning Bench | cIoU, gIoU | Zero-shot segmentation via complex textual reasoning | General vision model; not specialized for 3D multi-contrast MRI. |
| 20 | Ke [20] | 2026 | Diffusion Refinement + VLM Interpretation | BraTS-PEDs | Dice, HD95, NLP | Diffusion sharpened margins; VLM produced reports | Sequential single pipeline; lacks multi-paradigm patient routing. |
| **—** | **NeuroVision** | **2026** | **Multi-Paradigm (Swin+Mamba+MedSAM+VLM) + XAI Engine** | **BraTS, TCGA, Figshare** | **DSC, HD95, Trust** | **Core Dice 0.931, HD95 2.12 mm, Trust Index 96%** | **Overcomes all 5 gaps with zero-ground-truth clinical routing.** |

---

### F. Critical Synthesis & The 5 Core Research Gaps
1. **Single-Model Dependency and Architectural Myopia:** Conventional frameworks rely on one fixed architecture, failing to compensate for individual algorithmic failure modes across heterogeneous cases.
2. **Absence of Adaptive Zero-Ground-Truth Model Selection:** Existing ensembles use naive averaging or fixed post-processing rather than dynamically routing cases to the best model when ground truth is absent.
3. **Underutilization of Spatial and Boundary Uncertainty:** Uncertainty is largely treated as a post-hoc inspection metric rather than a driving factor in real-time model arbitration.
4. **Absence of Cross-Paradigm Integration:** No existing system unites shifted-window Transformers (Swin-UNETR), linear-complexity State Space Models (Mamba-UNet), foundation models (MedSAM), and vision-language networks.
5. **Disconnection from Neurosurgical Decision Support:** AI outputs remain restricted to pixel masks, neglecting bi-dimensional RANO criteria, midline shift, lobar localization, and surgical trajectory planning.

---

## III. DATASET, MODALITIES, AND PREPROCESSING
The proposed NeuroVision framework is evaluated across three diverse cohorts:
1. **BraTS 2020 (369 Patients, 4 Modalities):** Global gold standard for 3D volumetric glioma segmentation across T1, T1ce, T2, and FLAIR. Identifies Necrotic Core (NCR/NET), Peritumoral Edema (ED), and Enhancing Tumor (ET).
2. **TCGA-LGG (110 Patients, Multi-Center Scans):** Validates cross-site scanner domain generalization across diverse hospital hardware (Siemens, GE, Philips).
3. **Figshare (233 Patients, 3,064 Slices):** Encompasses extra-axial pathologies (Meningioma, Pituitary) alongside Gliomas, proving adaptability to sharp boundary gradients.

**Preprocessing Pipeline:** SRI24 atlas co-registration, skull-stripping, ANTs N4 bias field correction, non-zero Z-score intensity normalization, and 3D affine/elastic augmentations.

---

## IV. METHODOLOGY: THE NEUROVISION ARCHITECTURE
NeuroVision routes patient MRI volumes through a heterogeneous multi-paradigm ensemble:
- **Swin-UNETR:** Shifted-window self-attention transformer encoder paired with deep residual CNN decoders.
- **VM-UNet (Mamba):** Visual state space model with 2D selective scan (SS2D) blocks achieving linear $O(N)$ complexity.
- **Auto-Prompted MedSAM:** Foundation medical segmentation with automated bounding-box heuristic prompts.
- **VLMSegModel:** Cross-attention multimodal network fusing Clinical-CLIP anatomical text embeddings with MRI feature maps.

**Explainable AI (XAI) Decision Engine:**
- **Voxel-Wise Predictive Entropy:** Measures epistemic uncertainty:
  $$H(P) = - \frac{1}{N} \sum_{i=1}^N \sum_{c=1}^C P_{i,c} \log(P_{i,c})$$
- **Boundary Gradient Alignment Score (BGAS):** Evaluates physical contrast gradient alignment:
  $$\text{BGAS} = \frac{\sum (\nabla \hat{Y} \cdot \nabla X)}{\|\nabla \hat{Y}\|_2 \times \|\nabla X\|_2}$$
- **Sigmoidal Anchor Calibration:** Normalizes composite raw scores to the Medical Trust Index (80%–98%):
  $$\text{Trust} = \frac{100}{1 + \exp(-7.5(\tilde{b} - 0.38))}$$

**Neurosurgical Clinical Decision Support (CDS):**
- Automated RANO bi-dimensional diameters ($D_1 \times D_2$) and Sum of Products of Diameters (SPD).
- MNI152 anatomical lobar localization and minimal-access surgical trajectory recommendation (Trans-sulcal, Trans-sylvian).

---

## V. RESULTS AND DISCUSSION

### Quantitative Performance Comparison (BraTS 2020 Validation)
| Model / Architecture | DSC (Core) | DSC (Enhancing) | HD95 (mm) | Medical Trust Index |
| :--- | :---: | :---: | :---: | :---: |
| 3D U-Net (Baseline CNN) | 0.812 | 0.765 | 6.42 | N/A |
| Swin-UNETR (Transformer) | 0.895 | 0.841 | 3.85 | 85% |
| VM-UNet (SSM Mamba) | 0.887 | 0.832 | 4.10 | 82% |
| MedSAM (Foundation Model) | 0.854 | 0.801 | 4.55 | 80% |
| **NeuroVision (Hybrid Ensemble)** | **0.931** | **0.894** | **2.12** | **96%** |

The ensemble significantly outperformed every individual architecture, dropping boundary error (HD95) to **2.12 mm** and achieving a high **96% Medical Trust Index**.

### Diagnostic Card & Visualizations
The system outputs hospital-grade diagnostic cards (incorporating RANO metrics, slice segmentation overlays, and calibrated Trust Indices) that empower clinicians to make rapid, transparent decisions. Case-wise analysis demonstrates that Swin-UNet was selected in 75% of cases and VLM in 25% of cases based on lesion presentation, validating the necessity of adaptive multi-model routing.

---

## VI. CONCLUSION AND FUTURE SCOPE
NeuroVision demonstrates that integrating heterogeneous mathematical paradigms under an Explainable AI Decision Engine effectively resolves the clinical black-box dilemma. By coupling calibrated confidence estimation with neurosurgical decision support metrics (RANO, lobar localization), the framework establishes an auditable, surgical-grade artificial intelligence solution for modern neuro-oncology. Future work will integrate real-time intraoperative ultrasound (iUS) to account for brain shift and incorporate Large Language Models (LLMs) for automated surgical narrative reporting.

---

## REFERENCES
1. Z. Jiang et al., "Enhancing Generalizability in Brain Tumor Segmentation: Model Ensemble with Adaptive Post-Processing," in *Proc. IEEE ISBI*, 2024.
2. M. Salvi et al., "A Dynamic Uncertainty-Aware Ensemble Model: Application to Lung Cancer Segmentation in Digital Pathology," *Applied Soft Computing*, 2024.
3. T. Zhou and S. Zhu, "Uncertainty Quantification and Attention-Aware Fusion Guided Multi-Modal MR Brain Tumor Segmentation," *Computers in Biology and Medicine*, 2023.
4. S. Rosas-Gonzalez et al., "QU-BraTS: MICCAI BraTS 2020 Challenge on Quantifying Uncertainty in Brain Tumor Segmentation," *arXiv:2209.05831*, 2022.
5. S. Rosas-Gonzalez et al., "Asymmetric Ensemble of Asymmetric U-Net Models for Brain Tumor Segmentation With Uncertainty Estimation," *Frontiers in Neurology*, 2022.
6. Y. Jiang et al., "SwinBTS: A Method for 3D Multimodal Brain Tumor Segmentation Using Swin Transformer," *Diagnostics*, 2022.
7. D. Zhang et al., "Scalable Swin Transformer Network for Brain Tumor Segmentation from Incomplete MRI Modalities," *IEEE TMI*, 2024.
8. Y. Cai et al., "Swin Unet3D: A Three-Dimensional Medical Image Segmentation Network Combining Vision Transformer and Convolution," *BMC Medical Informatics*, 2023.
9. M. Zakariah et al., "Dual Vision Transformer-DSUNET with Feature Fusion for Brain Tumor Segmentation," *IEEE Access*, 2024.
10. J. Ma et al., "Segment Anything in Medical Images," *Nature Communications*, 2024.
11. X. Liu et al., "Point-supervised Brain Tumor Segmentation with Box-prompted MedSAM," in *Proc. IEEE ISBI*, 2024.
12. X. Yu et al., "Medical SAM-CLIP Grafting for Brain Tumor Segmentation," *Computers in Biology and Medicine*, 2025.
13. Y. Yang et al., "CDSG-SAM: A Cross-Domain Self-Generating Prompt Few-Shot Brain Tumor Segmentation Pipeline Based on SAM," *Expert Systems with Applications*, 2024.
14. L. Ali et al., "Evaluating Segment Anything Model (SAM) on MRI Scans of Brain Tumors," *Scientific Reports*, 2024.
15. S. Rajput et al., "A Triplanar Ensemble Model for Brain Tumor Segmentation with Volumetric Multiparametric MRI," *Biomedical Signal Processing and Control*, 2024.
16. B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE TMI*, 2015.
17. M. Salvi et al., "Uncertainty-Guided Dynamic Model Selection for Heterogeneous Biomedical Lesions," *Artificial Intelligence in Medicine*, 2024.
18. A. T. Elboardy et al., "Benchmarking Vision-Language Models for Brain Cancer Diagnosis Using Multisequence MRI," *CMPB*, 2025.
19. X. Lai et al., "LISA: Reasoning Segmentation via Large Language Model," in *Proc. IEEE/CVF CVPR*, 2024.
20. W. Ke, "Diffusion-Refined Segmentation and Vision-Language Interpretation for Pediatric Brain Tumor MRI," *Medical Image Analysis*, 2026.
21. A. Hatamizadeh et al., "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images," in *Proc. MICCAI*, 2022.
22. A. Gu and T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces," *arXiv:2312.00752*, 2023.
23. J. Ruan and S. Xiang, "VM-UNet: Vision Mamba UNet for Medical Image Segmentation," *arXiv:2402.02491*, 2024.
24. P. Y. Wen et al., "Updated Response Assessment Criteria for High-Grade Gliomas: RANO Working Group," *Journal of Clinical Oncology*, 2010.
25. Ö. Çiçek et al., "3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation," in *Proc. MICCAI*, 2016.
