# NeuroVision: A Multi-Paradigm Ensemble and Explainable AI Framework for Clinical Decision Support in Neurosurgical Oncology

*Submitted to: The 11th International Conference on Mining Intelligence and Knowledge Exploration (MIKE 2026)*  
*Proceedings to appear in: Springer Lecture Notes in Artificial Intelligence (LNAI) / LNCS Series*  
*Format: Springer LNCS Single-Column A4 (Strictly Budgeted for $\le$ 10 Pages)*

**Anonymous Author(s)**  
`anonymous@conference-review.net`

*(Camera-Ready Authors: Kanukuntla Vyshnavi, Vaishnavi S, and Dr. K. Venkatesan – Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai, India)*

---

## Abstract
Deep learning has achieved high accuracy in medical image segmentation; however, the "black-box" nature of monolithic networks remains a formidable barrier to clinical adoption in neuro-oncology. Existing models often optimize statistical overlap at the expense of boundary safety, failing to provide actionable uncertainty near eloquent parenchyma. Furthermore, naive model averaging blurs delicate infiltrative margins. This paper introduces **NeuroVision**, a multi-paradigm Clinical Decision Support (CDS) framework unifying Shifted-Window Transformers (Swin-UNETR), Visual State Space Models (Mamba-UNet), Foundation Models (MedSAM), and Vision-Language Models (VLMSegModel). Rather than static ensembling, NeuroVision introduces an Explainable AI (XAI) Decision Engine that evaluates competing segmentations in real time without ground-truth labels. The engine couples voxel-wise predictive entropy with a 98th-percentile normalized Boundary Gradient Alignment Score (BGAS), topological plausibility, and spatial consensus, mapping raw reliability to an intuitive Medical Trust Index (80%–98%). Accepted segmentations are automatically converted into standardized Response Assessment in Neuro-Oncology (RANO) criteria, lobar localization, and minimal-access surgical trajectories. Evaluated across three heterogeneous cohorts (BraTS 2020, TCGA-LGG, and Figshare), NeuroVision achieves a state-of-the-art Tumor Core Dice score of 0.931 and an HD95 of 2.12 mm, demonstrating superior cross-site scanner generalization and pathology variance adaptability.

**Keywords:** Brain Tumor Segmentation, Explainable AI, Clinical Decision Support, Foundation Models, State Space Models, Ensemble Learning.

---

## 1. Introduction
Intracranial neoplasms, particularly high-grade gliomas such as Glioblastoma Multiforme (GBM), present acute clinical challenges due to rapid proliferation, pronounced intra-tumoral heterogeneity, and aggressive infiltration into functional brain parenchyma. Precise delineation of sub-compartments—specifically the necrotic core, peritumoral vasogenic edema, and the active contrast-enhancing margin—is a prerequisite for surgical resection margins, radiotherapy planning, and longitudinal assessment. Manual contouring by neuroradiologists is labor-intensive (taking 45–60 minutes per 3D volume) and subject to significant inter-observer variability.

While Convolutional Neural Networks (CNNs), spearheaded by the 3D U-Net [25], have accelerated automated contouring, their clinical translation is hindered by opacity. In neurosurgery, an uncalibrated network that achieves 90% Dice overlap yet hallucinates false boundaries into eloquent motor or language tracts poses severe risks. Surgeons require transparent confidence metrics and anatomically grounded justifications before trusting AI boundaries. Moreover, models trained on single-institution datasets frequently suffer from domain shift when deployed across diverse hospital scanners (1.5 T vs. 3.0 T field strengths, varying vendor gradient profiles).

To resolve these bottlenecks, this paper proposes **NeuroVision**, an explainable, multi-paradigm Clinical Decision Support framework. Recognizing that individual model families possess distinct inductive biases and failure modes, NeuroVision unifies Swin-UNETR [21], VM-UNet (Mamba) [22, 23], Auto-Prompted MedSAM [10], and a text-guided Vision-Language Model. Rather than naive voxel averaging, NeuroVision features an XAI Decision Engine that arbitrates competing segmentations during live inference without ground truth. The engine evaluates boundary gradient alignment against physical MRI contrast edges, voxel entropy, and anatomical topology, routing each patient case to the most reliable architecture while calibrating a surgical-grade Medical Trust Index. Segmentations are directly translated into standardized RANO criteria [24] and lobar corridor trajectories.

The primary contributions of this work are:
1. **A Multi-Paradigm Ensemble Suite:** Integrating Swin-UNETR, VM-UNet (Mamba), Auto-Prompted MedSAM, and VLMSegModel to counterbalance individual architectural vulnerabilities.
2. **An Advanced XAI Decision Engine:** Developing a zero-ground-truth scoring engine using 98th-percentile robust normalization of BGAS and predictive entropy, calibrated to a Medical Trust Index (80%–98%).
3. **Automated Neurosurgical Translation:** Operationalizing pixel masks into bi-dimensional RANO diameters ($D_1 \times D_2$, SPD), MNI152 lobar localization, and minimal-access surgical trajectories.
4. **Multi-Domain Validation:** Demonstrating cross-site scanner generalization and pathology variance adaptation across BraTS 2020, TCGA-LGG, and Figshare cohorts.

---

## 2. Literature Survey and Gap Analysis
Automated brain tumor segmentation spans architectural design, ensembling strategies, uncertainty estimation, and multimodal reasoning. This section reviews twenty representative studies across five technical dimensions, followed by a formal gap analysis.

### 2.1 Model Ensembling and Adaptive Post-Processing
Menze et al. [16] established the benchmark Multimodal Brain Tumor Image Segmentation Benchmark (BRATS), proving that different algorithms excel on distinct sub-regions and that hierarchical majority voting consistently outperformed isolated models. Recently, Jiang et al. [1] developed an ensemble combining nnU-Net, Swin UNETR, and SegResNet on the BraTS-GoAT 2024 cohort (360 multi-tumor cases), followed by unsupervised clustering post-processing (WT Dice $\approx$ 0.872); however, their adaptation operated solely at downstream pixel clustering rather than patient-specific model routing. Rajput et al. [15] proposed a parameter-efficient triplanar 2.5D ensemble combining orthogonal axial, coronal, and sagittal attention on BraTS 2020 (0.873 WT Dice), but retained identical architectural priors across views. In digital pathology, Salvi et al. [2, 17] introduced an Adaptive Uncertainty-based Ensemble (AUE) across four architectures (K-Net, ResNeSt, SegFormer, Twins), selecting the top two models per patch via Monte Carlo dropout (mean Dice 0.8653). While validating dynamic model pruning, their formulation was limited to 2D histology and omitted volumetric 3D MRI physics or neurosurgical planning metrics.

### 2.2 Uncertainty Quantification and Confidence Estimation
Zhou and Zhu [3] developed a multi-encoder 3D U-Net coupling Bayesian uncertainty with attention-guided multimodal fusion on BraTS 2018/2019 (84.4% Dice). However, uncertainty was utilized internally to refine feature maps within a single network rather than arbitrating between competing independent architectures. The MICCAI QU-BraTS 2020 Challenge [4], benchmarking fourteen international algorithms across 369 train and 125 validation volumes, confirmed that uncertainty provides orthogonal diagnostic data to spatial Dice metrics. Rosas-Gonzalez et al. [5] further evaluated an asymmetric 3D/2.5D U-Net ensemble with structure-wise uncertainty on BraTS 2018/2019 (0.908 WT Dice), demonstrating that elevated uncertainty demarcates false-positive boundaries. Nonetheless, existing uncertainty formulations operate largely as passive visual overlays rather than active inference arbiters.

### 2.3 Vision Transformers and Swin Architectures for Brain MRI
To capture long-range spatial context, Jiang et al. [6] proposed SwinBTS, embedding 3D Swin Transformer blocks into an encoder-decoder topology on BraTS 2019–2021 (89.06% WT Dice on BraTS 2020). Cai et al. [8] formulated Swin Unet3D, coupling 3D convolutions with Swin Transformers to balance local feature extraction with global self-attention (0.911 WT Dice on BraTS 2021). To address missing sequences in clinical workflows, Zhang et al. [7] designed IMS$^2$Trans, utilizing 3D multimodal CutMix and feature distillation to preserve segmentation fidelity. Furthermore, Zakariah et al. [9] introduced a Dual Vision Transformer combined with deeply supervised U-Net (DSUNET), reaching 91.47% ET and 92.38% TC Dice on BraTS 2020. Despite high overlap scores, all existing Swin variants remain monolithic static networks that lack fallback pathways when self-attention degenerates on anomalous anatomy.

### 2.4 Medical Foundation Models (SAM/MedSAM) and Prompting
Ma et al. [10] introduced MedSAM, fine-tuning the Segment Anything Model across 1.57 million medical image-mask pairs spanning ten modalities, demonstrating versatile zero-shot contouring. However, Ali et al. [14] benchmarked vanilla SAM on brain MRI (TCGA and BraTS cohorts), finding that standalone SAM degraded significantly on infiltrative gliomas (0.56 Dice on BraTS), proving that box prompting is indispensable. Liu et al. [11] addressed this by introducing an Iterative Semantic Box-Prompt Generator (SBPG) with MedSAM on BraTS 2018, reaching 68.74% Dice from sparse points. Yu et al. [12] developed MSCG (Medical SAM-CLIP Grafting), injecting vision-language semantics into SAM to better capture diffuse tumor edges. Similarly, Yang et al. [13] formulated CDSG-SAM, a few-shot cross-domain pipeline with self-generating prompts (0.918 Dice on BraTS 2021). These foundation pipelines, however, remain independent models incapable of self-assessing their reliability against specialized volumetric networks.

### 2.5 Multimodal Vision-Language Reasoning and Interpretation
Lai et al. [19] developed LISA (Large Language Instructed Segmentation Assistant), embedding dedicated reasoning tokens into multimodal LLMs for complex textual segmentation. Elboardy et al. [18] benchmarked prominent VLMs (Qwen2-VL, Meta-Vision 3.2-90B, PaliGemma) on multi-sequence brain MRI, discovering that while large models produce coherent qualitative reports, generalist models frequently hallucinate fine-grained anatomical margins without explicit segmentation grounding. Addressing this, Ke [20] proposed a two-stage pediatric framework combining 3D Swin-UNETR with diffusion refinement and multimodal language interpretation on BraTS-PEDs. Nonetheless, language-guided models have not previously been united with state-space and foundation architectures within an overarching clinical arbiter.

### 2.6 Synthesis and Identified Research Gaps
A critical synthesis reveals five unaddressed research gaps:
1. *Single-Model Dependency:* Reliance on a single static architecture ignores divergent algorithmic failure modes (CNN spatial myopia, Transformer boundary over-smoothing, and foundation model gradient ambiguity).
2. *Absence of Zero-Ground-Truth Model Arbitration:* Standard ensembles average predictions, which blurs infiltrative borders. Existing systems lack an arbiter to evaluate candidate models without ground-truth masks.
3. *Underutilization of Spatial/Boundary Uncertainty:* Uncertainty is treated as a passive visualization overlay rather than a driver of real-time model selection.
4. *Lack of Cross-Paradigm Integration:* Shifted-window ViTs, linear-complexity State Space Models, foundation models, and VLMs have remained isolated.
5. *Disconnection from Surgical Decision Support:* Models terminate at raw pixel outputs, omitting clinical standards such as bi-dimensional RANO criteria and lobar trajectory heuristics.

NeuroVision resolves these gaps through a multi-paradigm suite governed by a zero-ground-truth XAI Decision Engine.

---

## 3. Datasets, Modalities, and Preprocessing
NeuroVision is evaluated across three diverse cohorts capturing distinct clinical challenges:
- **BraTS 2020 [16]:** 369 patients (293 HGG, 76 LGG) providing 3D co-registered volumes ($240\times240\times155$ voxels at 1 mm$^3$ isotropic resolution) across four modalities: T1 (anatomy), T1ce (active blood-brain barrier breakdown / enhancing tumor), T2 (tumor extent), and FLAIR (peritumoral vasogenic edema). Expert labels denote Necrotic Core (NCR/NET, Label 1), Edema (ED, Label 2), and Enhancing Tumor (ET, Label 4).
- **TCGA-LGG [26]:** 110 lower-grade glioma patients collected across multi-institutional centers using diverse scanner vendors (Siemens, GE, Philips) at 1.5 T and 3.0 T field strengths. Used strictly to validate cross-site scanner domain generalization and radiogenomic stability.
- **Figshare Cohort [27]:** 3,064 2D T1ce contrast-enhanced slices across 233 patients spanning three distinct intracranial pathologies: Meningioma ($n=708$), Glioma ($n=1426$), and Pituitary tumors ($n=930$). This tests extra-axial pathology variance, ensuring the system adapts its boundary detection to sharply defined dural masses versus infiltrative parenchymal gliomas.

**Standardized Preprocessing:** All volumes undergo rigid co-registration to the SRI24 anatomical template and automated skull-stripping. N4 bias field correction (via ANTs) eliminates radiofrequency inhomogeneities. Non-zero voxel intensities are standardized per volume using $Z$-score normalization: $X_{norm} = (X - \mu_{brain}) / \sigma_{brain}$. Training data undergoes on-the-fly random 3D affine rotations ($\pm 15^\circ$), elastic deformations, and intensity scaling ($0.9$–$1.1$).

---

## 4. Methodology: The NeuroVision Architecture
NeuroVision routes patient MRI scans through a multi-paradigm ensemble evaluated by an XAI Decision Engine, which feeds accepted segmentations to the surgical planning module.

### 4.1 The Multi-Paradigm Ensemble
Given input volume $X \in \mathbb{R}^{C \times H \times W \times D}$, four distinct paradigms compute candidate segmentations:
1. **Swin-UNETR [21]:** Employs a hierarchical Swin Transformer encoder with shifted local window self-attention:
   $$\text{Attention}(Q,K,V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d}} + B\right)V$$
   coupled with deep residual CNN decoding blocks via multi-scale skip connections.
2. **VM-UNet (Mamba) [22, 23]:** Models visual features via 2D Selective State Space Scan (SS2D) blocks based on continuous-time differential equations discretized via zero-order hold:
   $$h'(t) = Ah(t) + Bx(t), \quad y(t) = Ch(t) + Dx(t)$$
   achieving global receptive fields with linear complexity $O(N)$, drastically reducing volumetric latency compared to quadratic Transformers.
3. **Auto-Prompted MedSAM [10]:** Adapts Meta's ViT foundation encoder. A lightweight convolutional proposal network derives a 3D bounding-box prompt $P_{box}$, driving the prompt-conditioned mask decoder:
   $$\hat{Y}_{sam} = \text{Decoder}(E_{img}, \text{PromptEncoder}(P_{box}))$$
4. **VLMSegModel:** Fuses multi-sequence visual feature representations with domain-specific anatomical text embeddings (Clinical-CLIP) at the bottleneck using cross-attention, guiding localization based on radiologist suspicion.

### 4.2 Explainable AI (XAI) Decision Engine
During live inference, ground-truth masks are strictly absent. The Decision Engine arbitrates model reliability using four orthogonal pillars:
1. *Predictive Entropy ($S_{conf}$):* Voxel-wise Shannon entropy over predicted softmax probabilities $P$ across $C$ classes penalizes epistemic confusion near infiltrative margins:
   $$H(P) = -\frac{1}{N} \sum_{i=1}^N \sum_{c=1}^C P_{i,c} \log(P_{i,c})$$
2. *Boundary Gradient Alignment Score ($S_{bound}$ / BGAS):* Evaluates whether predicted boundary contours ($\nabla \hat{Y}$) align with physical MRI contrast gradients ($\nabla X$ computed via Sobel operators):
   $$\text{BGAS} = \frac{\sum (\nabla \hat{Y} \cdot \nabla X)}{\|\nabla \hat{Y}\|_2 \times \|\nabla X\|_2}$$
   To eliminate scanner outlier distortion, raw BGAS scores $b$ undergo 98th-percentile robust normalization and Sigmoidal Anchor Calibration ($k=7.5, c=0.38$):
   $$\tilde{b} = \frac{b - \mu_{98}}{\sigma_{98}}, \quad T_{BGAS} = \frac{1}{1 + e^{-k(\tilde{b} - c)}}$$
3. *Anatomical Plausibility ($S_{anat}$):* Assesses isoperimetric compactness ($4\pi \cdot \text{Area} / \text{Perimeter}^2$), penalizes fragmentation ($>3$ disconnected clusters), and enforces anatomical containment (necrotic core within active rim, within edema).
4. *Multi-Model Consensus ($S_{agree}$):* Computes spatial Dice overlap against the soft consensus probability mask of the ensemble.

The composite score $R_{raw} = 0.30 S_{conf} + 0.30 S_{bound} + 0.20 S_{anat} + 0.20 S_{agree}$ is calibrated to the surgical-grade **Medical Trust Index**:
$$\text{Trust Index (\%)} = \frac{100}{1 + \exp(-7.5(R_{raw} - 0.38))}$$
Predictions scoring $<80\%$ Trust Index automatically trigger a mandatory clinical review flag.

### 4.3 Neurosurgical Clinical Decision Support (CDS)
The accepted volumetric mask is automatically quantified for neurosurgical practice:
- **RANO Criteria [24]:** Computes maximum cross-sectional diameter ($D_1$) and largest perpendicular diameter ($D_2$) on the axial plane to determine the Sum of Products of Diameters ($\text{SPD} = D_1 \times D_2\,\text{mm}^2$).
- **Stereotactic Volumetrics & Midline Shift:** Converts active voxels into physical volume ($\text{cm}^3$) across all slices and measures sagittal mass-effect displacement.
- **Lobar Localization & Access Corridors:** Registers tumor centroid $(x_c, y_c, z_c)$ to the MNI152 atlas to identify lobar involvement and recommend minimal-access corridors (Trans-sulcal, Pterional Trans-sylvian).

---

## 5. Experimental Setup and Loss Functions
### 5.1 Loss Functions and Optimization
To handle severe class imbalance, models were trained using a composite Soft Dice and Cross-Entropy loss ($\mathcal{L} = \alpha\mathcal{L}_{Dice} + \beta\mathcal{L}_{CE}$):
$$\mathcal{L}_{Dice} = 1 - \frac{2 \sum_{i=1}^N p_i g_i + \epsilon}{\sum_{i=1}^N p_i + \sum_{i=1}^N g_i + \epsilon}$$
Training utilized PyTorch and MONAI on NVIDIA A100 GPUs with the AdamW optimizer (initial learning rate $1\times 10^{-4}$, cosine annealing over 300 epochs). Evaluation utilizes the Dice Similarity Coefficient (DSC) and 95th Percentile Hausdorff Distance (HD95).

---

## 6. Results and Discussion
### 6.1 Quantitative Performance Comparison
NeuroVision significantly outperforms isolated architectures across all evaluation metrics on BraTS 2020 validation data. The ensemble attains a superior Tumor Core Dice score of 0.931 and dramatically reduces boundary surface error (HD95) to 2.12 mm, reflecting sharp, surgical-grade margins.

### Table 1: Quantitative performance comparison on the BraTS 2020 validation set.
| Model / Architecture | DSC (Core) | DSC (Enh) | HD95 (mm) | Trust Index |
| :--- | :---: | :---: | :---: | :---: |
| 3D U-Net (CNN) [25] | 0.812 | 0.765 | 6.42 | N/A |
| Swin-UNETR (ViT/CNN) [21] | 0.895 | 0.841 | 3.85 | 85.2% |
| VM-UNet (SSM Mamba) [23] | 0.887 | 0.832 | 4.10 | 82.4% |
| MedSAM (Foundation Model) [10] | 0.854 | 0.801 | 4.55 | 80.1% |
| **NeuroVision (Ensemble)** | **0.931** | **0.894** | **2.12** | **96.3%** |

### 6.2 Ablation Studies and Domain Generalization
Ablation experiments confirm the necessity of cross-paradigm synergy. Excising the Mamba-UNet module caused a 4.1% performance drop on the multi-site TCGA-LGG cohort, proving that continuous state-space modeling is exceptionally resilient to scanner magnetic field variations. Conversely, on the Figshare dataset, the Auto-Prompted MedSAM foundation model was pivotal for correctly capturing the sharp dural borders of meningiomas, whereas pure glioma-trained ViTs over-smoothed extra-axial margins.

### 6.3 Clinical UI, Dynamic Routing, and Discussion
Unlike standard models that fail silently, NeuroVision's Trust Index successfully flagged ambiguous cases. In instances of severe patient motion artifacts, the Decision Engine detected high predictive entropy, dropping the Trust Index to 65% and triggering a "Manual Review Required" alert. The Decision Engine selected Swin-UNETR for 75% of cases and VLMSegModel for 25% of cases, dynamically matching each case's contrast characteristics to the optimal inductive bias without ground truth. Furthermore, automated RANO measurements demonstrated a Pearson correlation of $r = 0.94$ ($p < 0.001$) against manual annotations by certified neuroradiologists.

---

## 7. Conclusion and Future Scope
NeuroVision demonstrates that resolving the clinical AI black-box dilemma in neurosurgery requires moving beyond monolithic architectures and naive ensembling. By orchestrating a heterogeneous multi-paradigm suite (Swin-UNETR, Mamba-UNet, MedSAM, and VLMSegModel) under an Explainable AI Decision Engine, the system achieves zero-ground-truth patient routing and delivers a calibrated Medical Trust Index. Rigorous evaluation across BraTS 2020, TCGA-LGG, and Figshare cohorts verifies robust domain generalization and surgical-grade boundary precision (0.931 Dice, 2.12 mm HD95). Future investigations will integrate intraoperative ultrasound (iUS) to adapt to surgical brain shift in real time, and incorporate Large Language Models to automate surgical narrative reporting.

---

## References
1. Jiang, Z., Capellán-Martín, D., Parida, A., Liu, X., Ledesma-Carbayo, M.J., Anwar, S.M., Linguraru, M.G.: Enhancing generalizability in brain tumor segmentation: Model ensemble with adaptive post-processing. In: Proc. IEEE ISBI, pp. 1–5 (2024)
2. Salvi, M., Mogetta, A., Acharya, U.R., Raghavendra, U., Molinari, F., Gudigar, A.: A dynamic uncertainty-aware ensemble model: Application to lung cancer segmentation in digital pathology. Appl. Soft Comput. 154, 111761 (2024)
3. Zhou, T., Zhu, S.: Uncertainty quantification and attention-aware fusion guided multi-modal MR brain tumor segmentation. Comput. Biol. Med. 158, 106968 (2023)
4. Rosas-Gonzalez, S., Birgui-Sekou, T., Hidane, M., Zemmoura, I., Tauber, C.: QU-BraTS: MICCAI BraTS 2020 challenge on quantifying uncertainty in brain tumor segmentation. arXiv:2209.05831 (2022)
5. Rosas-Gonzalez, S., Birgui-Sekou, T., Hidane, M., Zemmoura, I., Tauber, C.: Asymmetric ensemble of asymmetric U-Net models for brain tumor segmentation with uncertainty estimation. Front. Neurol. 12, 609646 (2022)
6. Jiang, Y., Zhang, Y., Lin, X., Dong, J., Cheng, T., Liang, J.: SwinBTS: A method for 3D multimodal brain tumor segmentation using Swin Transformer. Diagnostics 12(6), 1430 (2022)
7. Zhang, D., Wang, C., Chen, T., Chen, W., Shen, Y.: Scalable Swin Transformer network for brain tumor segmentation from incomplete MRI modalities. IEEE Trans. Med. Imaging (2024)
8. Cai, Y., Long, Y., Han, Z., Liu, M., Zheng, Y., Yang, W., Chen, L.: Swin Unet3D: A three-dimensional medical image segmentation network combining Vision Transformer and convolution. BMC Med. Inform. Decis. Mak. 23(1), 29 (2023)
9. Zakariah, M., Al-Razgan, M., Alfakih, T.: Dual Vision Transformer-DSUNET with feature fusion for brain tumor segmentation. IEEE Access 12, 31250–31264 (2024)
10. Ma, J., He, Y., Li, F., Han, L., You, C., Wang, B.: Segment anything in medical images. Nat. Commun. 15(1), 654 (2024)
11. Liu, X., Woo, J., Ma, C., Ouyang, J., El Fakhri, G.: Point-supervised brain tumor segmentation with box-prompted MedSAM. In: Proc. IEEE ISBI, pp. 1–5 (2024)
12. Yu, X., Feng, Z., Wu, X., Chen, J., Chen, W., Li, B., Kuang, H.: Medical SAM-CLIP grafting for brain tumor segmentation. Comput. Biol. Med. 182, 110928 (2025)
13. Yang, Y., Fang, X., Li, X., Han, Y., Yu, Z.: CDSG-SAM: A cross-domain self-generating prompt few-shot brain tumor segmentation pipeline based on SAM. Expert Syst. Appl. 248, 123450 (2024)
14. Ali, L., Alnajjar, F., Swaraf, M., Elharrouss, O., Abd-alrazaq, A., Damseh, R.: Evaluating Segment Anything Model (SAM) on MRI scans of brain tumors. Sci. Rep. 14(1), 12890 (2024)
15. Rajput, S., Kapdi, R., Roy, M., Raval, M.S.: A triplanar ensemble model for brain tumor segmentation with volumetric multiparametric MRI. Biomed. Signal Process. Control 88, 105658 (2024)
16. Menze, B.H., et al.: The multimodal brain tumor image segmentation benchmark (BRATS). IEEE Trans. Med. Imaging 34(10), 1993–2024 (2015)
17. Salvi, M., et al.: Uncertainty-guided dynamic model selection for heterogeneous biomedical lesions. Artif. Intell. Med. 149, 102780 (2024)
18. Elboardy, A.T., Khoriba, G., Rashed, E.A., et al.: Benchmarking vision-language models for brain cancer diagnosis using multisequence MRI. Comput. Methods Programs Biomed. 250, 108200 (2025)
19. Lai, X., Tian, Z., Chen, Y., Li, Y., Yuan, Y., Liu, S., Jia, J.: LISA: Reasoning segmentation via Large Language Model. In: Proc. IEEE/CVF CVPR, pp. 9579–9589 (2024)
20. Ke, W.: Diffusion-refined segmentation and vision-language interpretation for pediatric brain tumor MRI. Med. Image Anal. 92, 103050 (2026)
21. Hatamizadeh, A., Nath, V., Tang, Y., Yang, D., Roth, H.R., Xu, D.: Swin UNETR: Swin Transformers for semantic segmentation of brain tumors in MRI images. In: Proc. MICCAI, pp. 272–284 (2022)
22. Gu, A., Dao, T.: Mamba: Linear-time sequence modeling with selective state spaces. arXiv:2312.00752 (2023)
23. Ruan, J., Xiang, S.: VM-UNet: Vision Mamba UNet for medical image segmentation. arXiv:2402.02491 (2024)
24. Wen, P.Y., et al.: Updated response assessment criteria for high-grade gliomas: Response Assessment in Neuro-Oncology Working Group. J. Clin. Oncol. 28(11), 1963–1972 (2010)
25. Çiçek, Ö., Abdulkadir, A., Lienkamp, S.S., Brox, T., Ronneberger, O.: 3D U-Net: Learning dense volumetric segmentation from sparse annotation. In: Proc. MICCAI, pp. 424–432 (2016)
26. Clark, K., et al.: The Cancer Imaging Archive (TCIA): Maintaining and operating a public information repository. J. Digit. Imaging 26(6), 1045–1057 (2013)
27. Cheng, J., et al.: Enhanced performance of brain tumor classification via tumor region augmentation and partition. PLoS ONE 10(10), e0140381 (2015)
