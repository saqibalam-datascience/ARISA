# ARISA: Adaptive Residual Image Sampling Architecture for UAV LiDAR Point Cloud Semantic Segmentation Using Multimodality

Official PyTorch implementation of **ARISA**, accepted for publication in **IEEE Geoscience and Remote Sensing Letters (GRSL)**.

**Authors:** Saqib Alam Ansari, Jaya Sreevalsan-Nair (Senior Member, IEEE), and Atef Abdrabou (Member, IEEE)

---

## Overview

Point clouds acquired by Unmanned Aerial Vehicles (UAVs) provide accurate 3D metric geometry but lack appearance information. While co-registered RGB images supply complementary visual cues, standard point-level fusion samples the image at a single calibrated projection coordinate. Near object boundaries, thin structures, and occlusion edges, this rigid projection often lands on an adjacent surface, attaching conflicting appearance evidence to the 3D point.

**ARISA** solves this problem through a lightweight, point-conditioned two-phase sampling mechanism:
1. **Phase 1 (Initial Fusion):** The LiDAR point reads visual features from a shared half-resolution image feature map $\mathbf{M} \in \mathbb{R}^{128 \times 128 \times 128}$ at its calibrated projection $\mathbf{q}_i$.
2. **Phase 2 (Offset Refinement):** Conditioned on the fused multimodal point representation, a point-wise predictor estimates a bounded 2D offset $\boldsymbol{\Delta}_i = \tau \tanh(g(\mathbf{F}_{1,i})) \in [-3, 3]\text{ pixels}$. Features are sampled a second time at $\mathbf{q}_i + \boldsymbol{\Delta}_i$ and integrated via a learned scalar-weighted residual block.

The visual feature map is computed **once per frame** and shared by all points. No 3D neighborhood search or heavy 2D decoder is used, yielding a model with only **0.48M parameters** that processes 4,096 points in **3.36 ms (297.4 FPS)** on an NVIDIA RTX 4000 Ada GPU.

<p align="center">
  <img src="assets/architecture.png" width="90%" alt="ARISA Architecture">
</p>

---

## Key Results

### 1. Main Benchmark Comparison (Table I in Paper)
Evaluated across all camera-visible test points on **UAVScenes** (3,285 frames, 71.9M points) and **SynDrone** (1,800 patches, 7.37M points):

| Method | Modality | Params (M) | Latency (ms) | UAVScenes mIoU (%) | UAVScenes OA (%) | SynDrone mIoU (%) | SynDrone OA (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PointNet++ | LiDAR | 0.97 | 319.28 | 26.56 | 70.89 | 61.99 | 92.05 |
| KPConv | LiDAR | 3.60 | 234.26 | 35.24 | 80.28 | 62.63 | 96.12 |
| PMNet | RGB+LiDAR | 0.80 | **2.53** | 57.52 | 89.29 | 61.07 | 94.78 |
| 2DPASS | RGB+LiDAR | 26.53 | 19.33 | 69.95 | 94.97 | 63.40 | 94.91 |
| IKD-Net | RGB+LiDAR | 27.08 | 14.13 | 74.88 | 94.17 | 65.66 | 95.13 |
| **ARISA (Ours)** | **RGB+LiDAR** | **0.48** | 3.36 | **78.42** | **95.64** | **70.50** | **96.37** |

*Note: Latency measured in FP32 on an NVIDIA RTX 4000 Ada GPU with batch size 1 and 4,096 points.*

### 2. Multi-Seed Ablation Study (Table III in Paper)
Evaluated over three random seeds (42, 43, 44, 50-epoch protocol on UAVScenes):

| Configuration | Parameters | Mean Offset (px) | mIoU (%) | OA (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Full Model (ARISA)** | **476,726** | **0.153 ± 0.004** | **77.65 ± 0.83** | **95.27 ± 0.03** |
| No Phase 2 (Phase 1 only) | 418,355 | -- | 77.16 ± 0.47 | 95.08 ± 0.07 |
| Rigid Read (Phase 2 at $\boldsymbol{\Delta}=0$) | 468,276 | -- | 77.28 ± 1.11 | 95.19 ± 0.06 |
| CE Only (No Lovasz, No Reg) | 476,726 | 3.043 ± 0.128 | 75.35 ± 1.21 | 95.42 ± 0.05 |
| No Offset Penalty ($\mathcal{L}_{\mathrm{reg}}=0$) | 476,726 | 3.164 ± 0.050 | 77.55 ± 0.61 | 95.26 ± 0.05 |
| *Test-Time:* Offsets Zeroed | 476,726 | 0 | 74.15 ± 0.64 | 94.99 ± 0.05 |
| *Test-Time:* Offsets Shuffled | 476,726 | 0.153 ± 0.004 | 73.70 ± 0.65 | 94.90 ± 0.05 |

### 3. Spatial Boundary Parallax Analysis
- **Boundary points ($d \le 2\text{ px}$):** When offsets are zeroed, boundary mIoU drops sharply by **4.74 percentage points** (from 69.00% to 64.26%), and shuffling drops it by **5.30 points** (to 63.70%).
- **Interior points ($d > 2\text{ px}$):** Zeroing causes only a **1.21-point drop** (from 80.65% to 79.44%).
- **Displacement Magnitude:** Predicted offsets are **4.01$\times$ larger** at boundaries ($0.390\text{ px}$) than on flat interior terrain ($0.097\text{ px}$).
- **Small-Object Sensitivity:** For the boundary-dominated category **Sedan**, IoU increases from 52.81% (without Phase 2) to **58.22%** in the full model (**+5.41 percentage points**, exceeding $4\times$ the multi-seed standard deviation).

---

## Qualitative Visualizations

Below are qualitative examples demonstrating points misclassified by Phase 1 alone that are successfully corrected by ARISA's Phase 2 offset refinement (marked in **blue**):

| Case 1: AMtown03 Frame 191 (139 Points Corrected) |
| :---: |
| <img src="assets/figures/case1_AMtown03_f191.jpg" width="100%"> |

| Case 2: AMtown03 Frame 418 (110 Points Corrected) |
| :---: |
| <img src="assets/figures/case4_AMtown03_f418.jpg" width="100%"> |

*(a) Input LiDAR Points; (b) Phase 1 Only; (c) Phase 1 + Phase 2 (Green = Correct, Red = Misclassified, Blue = Newly Corrected by Offset Refinement)*

---

## Repository Structure

```
ARISA/
├── README.md                           # Documentation & quick start guide
├── requirements.txt                    # Python dependencies
├── Arisa/                              # Core model package
│   ├── __init__.py                     # Module exports
│   ├── model.py                        # ARISA PyTorch architecture (0.48M params)
│   ├── loss.py                         # ARISALoss (Weighted CE + Lovasz + Offset Reg)
│   └── utils.py                        # Data processing, voxel sampling & evaluation metrics
├── datasets/                           # Dataset loaders
│   ├── __init__.py
│   ├── uavscenes.py                    # UAVScenes dataset loader & flight splits
│   └── syndrone.py                     # SynDrone CARLA dataset loader
├── checkpoints/                        # Trained model checkpoints
│   ├── arisa_uavscenes_100ep_best.pth      # UAVScenes trained weights (78.42% mIoU)
│   ├── arisa_syndrone_100ep_best.pth       # SynDrone trained weights (70.50% mIoU)
│   └── class_weights_uavscenes.npy         # Pre-computed log-median class weights
├── results/                            # Pre-computed evaluation JSONs matching paper
│   ├── uavscenes_100ep_benchmark.json
│   ├── syndrone_100ep_benchmark.json
│   ├── uavscenes_ablations_3seeds.json
│   └── boundary_vs_interior_analysis.json
├── assets/                             # Figures and schematics
│   ├── architecture.png
│   └── figures/                        # Compressed qualitative case studies
├── 01_arisa_uavscenes_pipeline.ipynb     # UAVScenes main training & evaluation pipeline
├── 02_arisa_syndrone_pipeline.ipynb      # SynDrone benchmark pipeline
└── 03_arisa_ablation_studies.ipynb       # Multi-seed ablation suite & boundary analysis
```

---

## Installation & Quick Start

### 1. Requirements
Clone the repository and install dependencies in a Python 3.9+ environment:
```bash
git clone https://github.com/saqibalam-datascience/ARISA.git
cd ARISA
pip install -r requirements.txt
```

### 2. Inspecting Results Without Re-Training
All three Jupyter notebooks are stored with **pre-rendered outputs** matching the official figures in the manuscript:
- Open `01_arisa_uavscenes_pipeline.ipynb` to view the full UAVScenes benchmark, per-class IoU breakdown, and latency profiling.
- Open `02_arisa_syndrone_pipeline.ipynb` to view the SynDrone 12-class benchmark results.
- Open `03_arisa_ablation_studies.ipynb` to inspect the 3-seed ablation tables, test-time zeroing/shuffling evaluations, and boundary parallax analysis.

### 3. Model Loading & Minimal Example
```python
import torch
from Arisa.model import build_arisa

# Initialize ARISA (18 foreground + 1 background = 19 classes)
model = build_arisa(
    num_classes=19,
    feature_num=3,       # Centered XYZ
    img_size=256,
    max_offset_px=3.0,   # tau = 3.0 pixels
    dc_mode="learned"
)

# Load pre-trained weights
ckpt = torch.load("checkpoints/arisa_uavscenes_100ep_best.pth", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
model.eval()

# Forward pass over B=1 frame with 4,096 points
dummy_pc = torch.randn(1, 4096, 3)          # Centered LiDAR coordinates
dummy_img = torch.randn(1, 3, 256, 256)     # Resized RGB image
dummy_proj = torch.zeros(1, 4096, 3)        # Projected (u, v) normalized coords

with torch.no_grad():
    output = model(dummy_pc, dummy_img, dummy_proj)

logits = output["pred"]           # Shape: (1, 19, 4096)
du, dv = output["offsets"]         # Predicted 2D displacements (du, dv), each (1, 4096)
print(f"Logits shape: {logits.shape}, Offset du shape: {du.shape}, dv shape: {dv.shape}")
```

---

## Citation

If you find ARISA useful for your research, please consider citing our letter:

```bibtex
@article{arisa2026grsl,
  author    = {Ansari, Saqib Alam and Sreevalsan-Nair, Jaya and Abdrabou, Atef},
  title     = {ARISA: Adaptive Residual Image Sampling Architecture for UAV LiDAR Point Cloud Semantic Segmentation Using Multimodality},
  journal   = {IEEE Geoscience and Remote Sensing Letters},
  year      = {2026},
  note      = {Accepted}
}
```

---

## License
This project is licensed under the Apache 2.0 License. See the `LICENSE` file for details.
