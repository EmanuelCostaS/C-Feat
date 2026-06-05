# C-Feat: A Compact Feature-Centric Network for Underwater Image Enhancement

> **ICPR 2026** — Emanuel C. Silva, Tatiana T. Schein, Jose D. G. Ramos, Felipe G. Oliveira, Paulo L. J. Drews-Jr
> Federal University of Rio Grande (FURG), Federal University of Amazonas (UFAM)

---

## Overview

Autonomous underwater robots rely on high-quality visual perception for navigation and inspection, yet the aquatic environment severely degrades image quality through light attenuation, backscattering, and wavelength-dependent colour distortion.

**C-Feat** is an unsupervised, physically-aware framework for underwater image enhancement designed for extreme efficiency. It achieves approximately **280 FPS** on a modern GPU and trains on the UIEB dataset in **under 30 minutes**, while outperforming state-of-the-art methods on key no-reference quality metrics (UICM, BRISQUE, CLIP-IQA).

This repository contains the complete source code, training pipeline, evaluation tools, and data-preparation scripts needed to fully reproduce the results reported in the paper. It is organised for the ICPR 2026 Reproducible Research in Pattern Recognition (RRPR) badge review.

**Reproducible elements (per paper):**
- Table 1 — Quantitative comparison on UIEB test set (PSNR, SSIM, UIQM, UICM, UISM, UIConM, NIQE, UCIQE, CLIP-IQA)
- Table 2 — Ablation study (No GRH, No CLAHE)
- Figure 3 — Visual comparison on UIEB test samples
- Training curves and checkpoint selection criteria

---

## Repository Structure

```
cfeat/
├── models/
│   ├── __init__.py
│   └── cfeat.py                  # C-Feat architecture (SpecialConv, GSAM, GRH)
├── data/
│   ├── __init__.py
│   └── dataset.py                # PairedDataset & LightningDataModule
├── losses/
│   ├── __init__.py
│   └── losses.py                 # L*a*b* colour-balance loss
├── train.py                      # Training entry point
├── evaluate.py                   # Inference & evaluation sweep
├── prepare_dataset.py            # Generates low + guide images from GT
├── improved_consistencyLAMBDA.py # Consistency training framework
├── metrics_v2.py                 # UIQM, NIQE, UCIQE implementations
├── requirements.txt              # Python dependencies (with versions)
└── README.md                     # This file
```

---

## Hardware and Software Requirements

### Hardware (used to obtain paper results)

| Component | Specification |
|---|---|
| OS | Linux (Ubuntu 22.04 LTS) |
| CPU | Intel Core i7-14700 or equivalent (8+ cores recommended) |
| RAM | 32 GB DDR5 (16 GB minimum) |
| GPU | NVIDIA GeForce RTX 5080 or equivalent (8+ GB VRAM) |
| CUDA | 11.8 or 12.1 |

**Estimated execution times on the above configuration:**
- Dataset preparation (`prepare_dataset.py`): ~5 minutes for 800 images
- Training (`train.py`): ~25 minutes for 500 epochs on UIEB
- Evaluation (`evaluate.py`): ~2 minutes for the full UIEB test set (90 images)
- End-to-end reproduction (prep + train + eval): ~35 minutes

### Software

| Requirement | Version |
|---|---|
| Python | >= 3.9, < 3.12 |
| PyTorch | >= 2.0.0 |
| CUDA Toolkit | 11.8 or 12.1 |
| Lightning | >= 2.0.0 |

---

## Environment Setup

Choose **one** of the following methods to create your Python environment.

### Option A: venv (Virtual Environment)

```bash
# 1. Create virtual environment
python3 -m venv cfeat_env

# 2. Activate it
source cfeat_env/bin/activate          # Linux/Mac
# cfeat_env\Scripts\activate           # Windows

# 3. Install PyTorch first (follow https://pytorch.org/get-started/locally/)
# Example for CUDA 11.8:
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# 4. Install remaining dependencies
pip install -r requirements.txt
```

### Option B: Conda (Recommended)

```bash
# 1. Create conda environment
conda create -n cfeat python=3.10 -y

# 2. Activate it
conda activate cfeat

# 3. Install PyTorch (adjust cuda version as needed)
conda install pytorch==2.0.1 torchvision==0.15.2 pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 4. Install remaining dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Expected output (CUDA version may differ):
```
PyTorch: 2.0.1+cu118
CUDA available: True
```

---

## Dataset Preparation

### Step 1: Download the UIEB Dataset

Download the **Underwater Image Enhancement Benchmark (UIEB)** dataset:

> **Official source:** https://li-chongyi.github.io/proj_benchmark.html

The dataset contains:
- **890** training image pairs (raw underwater + reference)
- **90** test image pairs (raw underwater + reference + challenge)

Place the dataset in a directory of your choice (e.g., `data/UIEB/`):

```
data/
└── UIEB/
    ├── Train/
    │   ├── trainA/          # 890 raw underwater images (input)
    │   └── trainB/          # 890 reference (enhanced) images
    └── Test/
        ├── testA/           # 90 raw underwater test images
        └── testB/           # 90 reference test images
```

**Alternative datasets:** C-Feat also supports SUIM and NUID. Adjust paths accordingly.

### Step 2: Generate Training Data

Run the preprocessing script to create the **low-quality** (degraded) and **guide** (colour-corrected) image pairs used during training:

```bash
python prepare_dataset.py \
    --input_dir    data/UIEB/Train/trainB \
    --output_dir   data/UIEB/processed_train \
    --size         256
```

This creates:
```
data/UIEB/processed_train/
├── low/        # synthetically darkened training inputs
└── guide/      # colour-corrected guide images (ColorCorrectionBlock)
```

Do the same for validation (using a subset of training data or a separate validation set):

```bash
python prepare_dataset.py \
    --input_dir    data/UIEB/Train/trainB_val_subset \
    --output_dir   data/UIEB/processed_val \
    --size         256
```

**Note:** The `prepare_dataset.py` script replaces the old `convert_to_low.py`. It now generates both the low-quality images (synthetic underwater degradation) and the guide images (deterministic colour correction from MSDC-Net Algorithm 1) in a single pass.

### Step 3: Prepare Test Data

For evaluation, you need three directories:

| Directory | Contents | Source |
|---|---|---|
| `TEST/low/` | Degraded test inputs (synthetic or real) | Run `prepare_dataset.py` on testB, or use testA directly |
| `TEST/original/` | Original unprocessed images | Copy of testB (reference) |
| `TEST/gt/` | Ground-truth for PSNR/SSIM | testB (reference) |

Example:
```bash
# Generate low + guide for test set (use guide as "original" for blending)
python prepare_dataset.py \
    --input_dir    data/UIEB/Test/testB \
    --output_dir   data/UIEB/processed_test \
    --size         256

# Organise for evaluation
mkdir -p data/UIEB/TEST
ln -s $(pwd)/data/UIEB/processed_test/low     data/UIEB/TEST/low
ln -s $(pwd)/data/UIEB/Test/testB             data/UIEB/TEST/original
ln -s $(pwd)/data/UIEB/Test/testB             data/UIEB/TEST/gt
```

---

## Training

### Full Training (reproduces paper results)

```bash
python train.py \
    --train_low   data/UIEB/processed_train/low \
    --train_gt    data/UIEB/processed_train/guide \
    --val_low     data/UIEB/processed_val/low \
    --val_gt      data/UIEB/processed_val/guide \
    --batch_size  16 \
    --max_epochs  500 \
    --lr          5e-5 \
    --run_dir     training_runs \
    --seed        42
```

### Quick Test (5 epochs, for CI/smoke testing)

```bash
python train.py \
    --train_low   data/UIEB/processed_train/low \
    --train_gt    data/UIEB/processed_train/guide \
    --val_low     data/UIEB/processed_val/low \
    --val_gt      data/UIEB/processed_val/guide \
    --batch_size  8 \
    --max_epochs  5 \
    --lr          5e-5 \
    --run_dir     training_runs_quick \
    --wandb_project "" \
    --seed        42
```

### Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `--train_low` | `data/SUIM/TRAIN/low` | Training degraded images directory |
| `--train_gt` | `data/SUIM/TRAIN/gt` | Training ground-truth/guide images directory |
| `--val_low` | `data/SUIM/VAL/low` | Validation degraded images directory |
| `--val_gt` | `data/SUIM/VAL/gt` | Validation ground-truth images directory |
| `--batch_size` | `16` | Samples per mini-batch |
| `--max_epochs` | `500` | Maximum training epochs |
| `--lr` | `5e-5` | Peak learning rate |
| `--run_dir` | `training_runs` | Root directory for checkpoints and logs |
| `--wandb_project` | `cfeat-uie` | W&B project (set `""` to disable) |
| `--wandb_entity` | `""` | W&B team/organisation |
| `--seed` | `42` | Global random seed |
| `--resume` | `None` | Path to `.ckpt` to resume from |

### Checkpoints

The following checkpoints are saved automatically during training:

| Checkpoint | Selection Criteria | Saved When |
|---|---|---|
| `best-overall-*.ckpt` | Best composite score (PSNR/30 + SSIM/0.95 + UIQM/3 + UIConM/1 - NIQE/4) | Every validation epoch (top 3) |
| `best-uiqm-*.ckpt` | Best UIQM (higher is better) | Every validation epoch (top 3) |
| `best-niqe-*.ckpt` | Best NIQE (lower is better) | Every validation epoch (top 3) |
| `epoch=NNN-step=SSSSS.ckpt` | Periodic | Every 50 epochs + last |

### Training Details

- **Framework:** Improved Consistency Training with EMA teacher
- **Loss:** `L = 1.00 * L_huber + 0.82 * L_LPIPS + 1.10 * L_lab`
- **Optimizer:** Adam (lr=5e-5, betas=(0.9, 0.995))
- **Scheduler:** Linear warm-up (10k steps, start_factor=1e-5)
- **Precision:** 16-bit mixed (accelerated training)
- **EMA decay:** 0.99993
- **Final timesteps:** 11 (consistency schedule)

---

## Evaluation

### Evaluate All Checkpoints (full sweep)

```bash
python evaluate.py \
    --checkpoints_dir  training_runs/YYYY-MM-DD_HH-MM-SS \
    --input_low        data/UIEB/TEST/low \
    --input_original   data/UIEB/TEST/original \
    --input_gt         data/UIEB/TEST/gt \
    --output_dir       results/uieb_test \
    --alpha            0.8 \
    --clahe
```

This evaluates every `.ckpt` file in the directory and produces a CSV report with all metrics.

### Evaluate a Single Checkpoint

```bash
python evaluate.py \
    --checkpoints_dir  training_runs/YYYY-MM-DD_HH-MM-SS/best-overall-epoch=N-score=X.XXX.ckpt \
    --input_low        data/UIEB/TEST/low \
    --input_original   data/UIEB/TEST/original \
    --input_gt         data/UIEB/TEST/gt \
    --output_dir       results/best_single \
    --alpha            0.8 \
    --clahe
```

### Alpha Sweep (ablation)

To reproduce the alpha-blending ablation from the paper:

```bash
python evaluate.py \
    --checkpoints_dir  training_runs/YYYY-MM-DD_HH-MM-SS/best-overall-*.ckpt \
    --input_low        data/UIEB/TEST/low \
    --input_original   data/UIEB/TEST/original \
    --input_gt         data/UIEB/TEST/gt \
    --output_dir       results/alpha_sweep \
    --alpha            0.0 0.2 0.4 0.6 0.8 1.0 \
    --clahe
```

### CLAHE Ablation

To reproduce the CLAHE ablation:

```bash
# With CLAHE (default)
python evaluate.py ... --clahe

# Without CLAHE
python evaluate.py ... --no_clahe
```

### Evaluation Metrics

The following metrics are computed and saved to `results.csv`:

| Metric | Type | Direction | Description |
|---|---|---|---|
| PSNR | Reference | Higher | Peak Signal-to-Noise Ratio (dB) |
| SSIM | Reference | Higher | Structural Similarity Index |
| UIQM | No-reference | Higher | Underwater Image Quality Measure |
| UICM | No-reference | Higher | Colourfulness component |
| UISM | No-reference | Higher | Sharpness component |
| UIConM | No-reference | Higher | Contrast component |
| NIQE | No-reference | Lower | Natural Image Quality Evaluator |
| UCIQE | No-reference | Higher | Underwater Colour Image Quality Evaluation |
| CLIP-IQA | No-reference | Higher | CLIP-based aesthetic quality |
| FPS | Efficiency | Higher | Inference throughput |
| GFLOPs | Efficiency | Lower | Computational cost |

---

## Reproducing Paper Results

To reproduce the full set of results from the paper, run the following in sequence:

```bash
# 1. Prepare data
python prepare_dataset.py --input_dir data/UIEB/Train/trainB --output_dir data/UIEB/processed_train --size 256
python prepare_dataset.py --input_dir data/UIEB/Train/trainB_val --output_dir data/UIEB/processed_val --size 256
python prepare_dataset.py --input_dir data/UIEB/Test/testB --output_dir data/UIEB/processed_test --size 256

# 2. Organise test data
mkdir -p data/UIEB/TEST
ln -s $(pwd)/data/UIEB/processed_test/low     data/UIEB/TEST/low
ln -s $(pwd)/data/UIEB/Test/testB             data/UIEB/TEST/original
ln -s $(pwd)/data/UIEB/Test/testB             data/UIEB/TEST/gt

# 3. Train (paper: 500 epochs, ~25 min on RTX 5080)
python train.py \
    --train_low   data/UIEB/processed_train/low \
    --train_gt    data/UIEB/processed_train/guide \
    --val_low     data/UIEB/processed_val/low \
    --val_gt      data/UIEB/processed_val/guide \
    --batch_size  16 \
    --max_epochs  500 \
    --lr          5e-5 \
    --seed        42

# 4. Evaluate best checkpoint
python evaluate.py \
    --checkpoints_dir  training_runs/YYYY-MM-DD_HH-MM-SS/best-overall-*.ckpt \
    --input_low        data/UIEB/TEST/low \
    --input_original   data/UIEB/TEST/original \
    --input_gt         data/UIEB/TEST/gt \
    --output_dir       results/paper_table1 \
    --alpha            0.8 \
    --clahe
```

**Expected results (UIEB test set, alpha=0.8, with CLAHE):**

| Method | UIQM | UICM | UICONM | CLIP-IQA | PSNR | SSIM |
|---|---|---|---|---|---|---|
| Original Input | 2.97 | 7.28 | 0.185 | — | — | — |
| **C-Feat (Ours)** | **3.28** | 7.04 | 0.311 | **0.562** | 17.16 | 0.706 |

---

## Architecture Summary

### Pre-processing (inference)

At test time, the input conditioning follows Eq. 1 from the paper:

```
x_in = alpha * l + (1 - alpha) * i
```

where `i` is the original image, `l` is the synthetically darkened variant, and `alpha = 0.8` is the optimal mixing coefficient.

### Model Components

| Component | Description |
|---|---|
| **SpecialConv** | Statistics-based dynamic feature modulation using global mean and std |
| **GSAM** | Global-Scale Attention Module — dual-pathway (GFA + SAFA) with 8-head attention |
| **GRH** | Gated Restoration Head — blends physics-based dehazing with residual enhancement |

### Loss Function

```
L = w_L1 * L_huber + w_LPIPS * L_LPIPS + w_lab * L_lab
```

| Term | Weight | Purpose |
|---|---|---|
| Pseudo-Huber (L1) | 1.00 | Pixel-level fidelity |
| LPIPS (AlexNet) | 0.82 | Perceptual sharpness |
| L*a*b* colour balance | 1.10 | Colour neutrality / anti-cast |

---

## License

This project is released under the MIT License for open research reproducibility.

```
MIT License

Copyright (c) 2025 Emanuel C. Silva, Tatiana T. Schein, Jose D. G. Ramos,
                   Felipe G. Oliveira, Paulo L. J. Drews-Jr

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Citation

If you use C-Feat in your research, please cite:

```bibtex
@inproceedings{silva2026cfeat,
  title     = {C-Feat: A Compact Feature-Centric Network Shattering Training
               and Inference Latency in Underwater Vision},
  author    = {Silva, Emanuel C. and Schein, Tatiana T. and Ramos, Jose D. G.
               and Oliveira, Felipe G. and Drews-Jr, Paulo L. J.},
  booktitle = {International Conference on Pattern Recognition (ICPR)},
  year      = {2026}
}
```

---

## Acknowledgements

This work was supported by the Center for Computational Science (C3) at the Federal University of Rio Grande (FURG) and the Institute of Exact Sciences and Technology (ICET) at the Federal University of Amazonas (UFAM).

C-Feat builds on prior work from AquaFeat (SIBGRAPI 2025) and incorporates the GSAM module inspired by AquaFeat+ (ICAR 2025).

---

## RRPR Submission — Issue Template

To confirm your application for the ICPR 2026 RRPR badge, fill in the following form at:
https://github.com/IAPR-TC22-RRL/ICPR-2026-Reproducible-Research-Label-submissions/issues/new?template=1-new-submission.yml

### Field-by-field guide

**1 — Submitted paper to ICPR'26**

| Field | Value to enter |
|---|---|
| Title | `C-Feat: A Compact Feature-Centric Network Shattering Training and Inference Latency in Underwater Vision` |
| Paper ID | *(your CMT paper ID number)* |
| Reproducible elements | `Table 1 (quantitative comparison on UIEB test set)`<br>`Table 2 (ablation study)`<br>`Figure 3 (visual comparisons)`<br>`Training pipeline and checkpoint selection`<br>`Evaluation metrics: PSNR, SSIM, UIQM, UICM, UISM, UIConM, NIQE, UCIQE, CLIP-IQA` |

**2 — Source code**

| Field | Value to enter |
|---|---|
| URL | `https://github.com/EmanuelCostaS/C-Feat` *(update with your actual repository URL)* |
| Language | `Python` |

**3 — Software and hardware configuration**

| Field | Value to enter |
|---|---|
| OS | `Linux` |
| Processor(s) | `Intel Core i7-14700 with 20 cores` *(update with your actual CPU)* |
| RAM | `32GB DDR5` *(update with your actual RAM)* |
| GPU | `NVIDIA GeForce RTX 5080` *(update with your actual GPU)* |
| Estimated execution time | `~35 minutes` (dataset prep: 5 min, training: 25 min, evaluation: 2 min) |
| Complementary informations | `Python 3.10, PyTorch 2.0.1, CUDA 11.8, Lightning 2.0+`<br>`Install dependencies: pip install -r requirements.txt`<br>`See README.md for step-by-step reproduction instructions` |

---

## Contact

Emanuel C. Silva — `emanuel_silva2004@hotmail.com`
