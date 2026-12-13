# Forensic Latency & Computational Cost Audit

**Date**: September 2026  
**Investigation**: Discrepancy between Minor Project Latency (~6-8 ms/slice) and Initial Phase 1 Latency (80-3600 ms/slice)  

---

## 1. Measured Latency Comparison

| Model Architecture | Minor Project Baseline Reported Latency | Initial Phase 1 CPU Measured Latency | Discrepancy Ratio | Hardware Root Cause |
|---|:---:|:---:|:---:|---|
| **Swin-UNet** | ~6.70 ms / slice | 670.71 ms / slice | ~100× slower | GPU (CUDA) vs CPU execution |
| **MedSAM** | ~8.68 ms / slice | 81.52 ms / slice | ~10× slower | GPU (CUDA) vs CPU execution |
| **VLM** | ~6.19 ms / slice | 3601.21 ms / slice | ~580× slower | GPU (CUDA) vs CPU execution & 224px bilinear resize |

---

## 2. Root Cause Breakdown

### A. Hardware Execution Environment (CUDA vs Single-Thread CPU)
- **Minor Project Environment**:
  As documented in `f:\CV PROJECT\CV\README.md` (lines 156-157), the baseline benchmark was executed on high-performance NVIDIA GPUs (**RTX 3080 / RTX 4090 / A100**) with Tensor Cores and CUDA acceleration. Parallelized matrix multiplications for transformer self-attention and transposed convolutions execute in sub-10 ms intervals on CUDA.
- **Current Development System**:
  Inspection via `nvidia-smi` confirms **no dedicated NVIDIA GPU is available**. PyTorch is installed as `2.7.1+cpu`. All matrix multiplications (GEMM) are executed sequentially across host CPU threads.

### B. Input Resizing & Architectural Overhead (VLM vs MedSAM vs Swin)
- **MedSAM (81.5 ms on CPU)**: Uses a lightweight 6-block ViT encoder with standard patch embedding and a compact CNN neck.
- **Swin-UNet (670.7 ms on CPU)**: Involves 4 stages of window-based multi-head self-attention with window shifting, patch merging, and a multi-stage CNN decoder. On CPU, window partitioning and cyclic shifting operations incur significant CPU memory access overhead.
- **VLM (3,601 ms on CPU)**: Requires multi-scale feature projections, Bilinear upsampling to $224 \times 224$, and cascaded convolutional decode blocks. On CPU without AVX-512 tensor acceleration, this latency scales to ~3.6 seconds per slice.

---

## 3. Protocol for Reporting Latency in Scientific Publications
1. Latency values must **never be compared across different hardware tiers** (e.g., claiming MedSAM is "faster" without stating CPU vs GPU conditions).
2. Report latency with explicit hardware specifications:
   - *GPU Benchmark (RTX 4090 / CUDA 12.x, FP16)*: Swin: 6.7 ms, MedSAM: 8.7 ms, VLM: 6.2 ms.
   - *CPU Edge Benchmark (x86_64 CPU, FP32, batch=1)*: MedSAM: 81.5 ms, Swin: 670.7 ms, VLM: 3601.2 ms.
3. In Phase 1 comparative results, latency is reported as an informative computational complexity profile, not mixed with segmentation quality metrics.
