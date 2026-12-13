# NeuroVision CDS: Multi-Model Brain Tumor Segmentation & Explainable Clinical Decision Support

A multi-paradigm deep learning framework and interactive clinical workstation for brain tumor segmentation, zero-ground-truth model reliability auditing, 3D volumetric reconstruction, and neurosurgical decision support across **BraTS 2020**, **TCGA-LGG**, and **Figshare** cohorts.

---

## Key Features

- **Multi-Paradigm Model Suite** (`src/models/`):
  - **Swin-UNet / Swin-UNETR** (`swin_unet.py`, `swin_unetr.py`): Shifted-window Vision Transformer encoder with CNN residual decoding.
  - **VM-UNet** (`mamba_unet.py`): Visual State Space Model (SS2D) with linear-complexity global context modeling.
  - **Auto-Prompted MedSAM** (`medsam.py`): Prompt-guided medical foundation segmentation.
  - **VLMSegModel** (`vlm.py`): Vision-language cross-modal segmentation.
- **Explainable Adaptive Decision Engine (XAI)** (`src/decision_engine/`):
  - Evaluates candidate segmentations in real time without ground-truth labels across 4 reliability pillars: **Predictive Confidence / Entropy**, **Boundary Gradient Alignment Score (BGAS)**, **Anatomical & Topological Plausibility**, and **Cross-Model Consensus**.
  - Applies sigmoidal anchor calibration to compute a **Medical Trust Index** alongside a 4-axis interactive XAI radar chart.
- **3D Reconstruction & Neurosurgical CDS** (`src/quantification/`, `src/reporting/`):
  - Interactive WebGL 3D tumor mesh across axial depth (`volume_3d.py`).
  - Automated **RANO** bi-dimensional diameters ($D_1 \times D_2$, SPD), midline shift, lobar localization, and resectability index (`clinical_planner.py`).
  - Dual-mode **Clinical AI Assistant** for Radiologist/Surgical and Patient Consultation views (`clinical_assistant.py`).
  - Downloadable Markdown surgical dossiers from the Streamlit workstation (`dashboard.py`).

---

## Repository Structure

```text
├── dashboard.py                 # 7-tab Streamlit clinical workstation
├── configs/phase1_config.py     # Dataset paths, auto-fallback to sample_data, checkpoints
├── src/
│   ├── data/                    # BraTS 2020, TCGA-LGG, Figshare dataset adapters
│   ├── models/                  # Swin-UNet, Swin-UNETR, VM-UNet, MedSAM, VLM, registry
│   ├── decision_engine/         # Reliability features, quality checks, XAI arbiter
│   ├── evaluation/              # Dice, IoU, HD95, BGAS, uncertainty metrics
│   ├── quantification/          # 3D Plotly mesh, RANO & surgical resection planner
│   └── reporting/               # Clinical dossier & dual-mode AI assistant
├── checkpoints/                 # Pre-trained .pth checkpoints (tracked via Git LFS)
├── sample_data/                 # Bundled real sample patients across all 3 cohorts (~59 MB)
├── outputs/phase1/final/        # Benchmark CSVs, diagnostic cards, ablation plots
├── tests/test_pipeline.py       # Unit test suite
├── Dockerfile                   # Production container image (CPU PyTorch + Streamlit)
├── docker-compose.yml           # Single-command Docker deployment
└── requirements.txt             # Python dependencies
```

> **Note on Large Datasets & Checkpoints:**
> Full training datasets (`BraTS2020_training_data/`, `dataset2/`, `dataset3/`, ~11.3 GB total) and large model weights (`checkpoints/*.pth`, ~263 MB) are excluded via `.gitignore` (your local `.pth` files remain untouched on disk and can be mounted into Docker or uploaded to GitHub Releases). A curated subset of real patient volumes from all three cohorts is bundled in `sample_data/` so the workstation runs out of the box locally and inside Docker. When `.pth` files are not mounted, `ModelRegistry` automatically falls back to initialized PyTorch weights so the UI and XAI pipeline remain runnable.

---

## Quick Start

### 1. Run with Docker (Recommended for Deployment)

```bash
# Build and start the container
docker compose up --build -d
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser.

To run directly with `docker`:

```bash
docker build -t neurovision-cds .
docker run -p 8501:8501 neurovision-cds
```

The container listens on `${PORT:-8501}`, making it compatible with cloud container platforms such as **Render**, **Railway**, **Google Cloud Run**, **AWS App Runner**, and **Hugging Face Spaces (Docker)**.

### 2. Run Locally with Python

```bash
git lfs pull
pip install -r requirements.txt
streamlit run dashboard.py
```

### 3. Run Unit Tests

```bash
python tests/test_pipeline.py
```
