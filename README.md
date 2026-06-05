# C-Feat: A Compact Feature-Centric Network for Underwater Image Enhancement

> **ICPR 2026** — Emanuel C. Silva · Tatiana T. Schein · José D. G. Ramos · Felipe G. Oliveira · Paulo L. J. Drews-Jr  
> Federal University of Rio Grande (FURG) · Federal University of Amazonas (UFAM)

---

## Overview

Autonomous underwater robots rely on high-quality visual perception for navigation and inspection, yet the aquatic environment severely degrades image quality through **light attenuation**, **backscattering**, and **wavelength-dependent colour distortion**.

**C-Feat** is an unsupervised, physically-aware framework for underwater image enhancement designed for extreme efficiency. It achieves approximately **280 FPS** on a modern GPU and trains on the UIEB dataset in **under 30 minutes**, while outperforming state-of-the-art methods on key no-reference quality metrics (UICM, BRISQUE, CLIP-IQA).

<p align="center">
  <img src="images\C-Feat.png" alt="C-Feat Architecture" width="800"/>
</p>

---

## Key Contributions

- **Unsupervised training** — no paired ground-truth images required; learns from a self-supervised consistency objective.
- **SpecialConv** — a statistics-based dynamic feature modulation layer that amplifies salient structures before further processing.
- **Global-Scale Attention Module (GSAM)** — dual-pathway attention combining coordinate-aware spatial enhancement (GFA) with cross-scale feature aggregation (SAFA) via 8-head attention.
- **Gated Restoration Head (GRH)** — learned per-pixel gate that dynamically blends a physics-based dehazing branch with a residual enhancement branch, combining physical priors with data-driven flexibility.
- **Real-time capable** — ~280 FPS on GPU, making it suitable for embedded robotic systems.

---

## Results

### Quantitative (UIEB Test Set)

| Method | UIQM ↑ | UICM ↑ | UICONM ↑ | CLIP-IQA ↑ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|---|---|
| Original Input | 2.97 | 7.28 | 0.185 | — | — | — | 
| **C-Feat (Ours)** | **3.28** | 7.04 | 0.311 |**0.562** | 17.16 | 0.706 |
| No GRH (ablation) | 2.72 | 6.65 | 0.177 | 0.532 | 15.47 | 0.698 |
| No CLAHE (ablation) | 2.88 | 5.32 | 0.340 | 0.572 | 16.31 | 0.585 |

---

## Repository Structure

```
cfeat/
├── models/
│   ├── __init__.py
│   └── cfeat.py           # C-Feat architecture (SpecialConv, GSAM, GRH)
├── data/
│   ├── __init__.py
│   └── dataset.py         # PairedDataset & LightningDataModule
├── losses/
│   ├── __init__.py
│   └── losses.py          # L*a*b* colour-balance loss
├── assets/                # Figures and architecture diagrams
├── train.py               # Training entry point
├── evaluate.py            # Inference & evaluation sweep
├── requirements.txt
└── README.md
```

External files required in the project root (not included — see [Dependencies](#dependencies)):
- `improved_consistencyLAMBDA.py` — Consistency training framework.
- `metrics_v2.py` — UIQM / NIQE / UCIQE metric implementations.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/EmanuelCostaS/C-Feat.git
cd cfeat

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place the two required external files in the project root
#    improved_consistencyLAMBDA.py
#    metrics_v2.py
```

**Requirements:** Python ≥ 3.9 · PyTorch ≥ 2.0 · CUDA 11.8+ (recommended)

---

## Dataset Preparation

C-Feat is evaluated on three benchmarks. Organise your data as follows:

```
data/
├── UIEB/
│   ├── TRAIN/
│   │   ├── low/       # degraded images
│   │   └── gt/        # reference images
│   ├── VAL/
│   │   ├── low/
│   │   └── gt/
│   └── TEST/
│       ├── low/
│       ├── original/
│       └── gt/
├── SUIM/              # same structure
└── NUID/              # same structure
```

Datasets:
- **UIEB** — [Li et al., 2020](https://li-chongyi.github.io/proj_benchmark.html)
- **SUIM** — [Islam et al., IROS 2020](https://irvlab.cs.umn.edu/resources/suim-dataset)
- **NUID** — [Hou et al., 2023](https://ieeexplore.ieee.org/iel7/76/10422872/10167688.pdf?casa_token=j7dKbic0utwAAAAA:h3M8xWrWeiUofgf_OWTKUFqBid0U5caiCdKH_4vMAnuizdxYj99AWSXHnKU9iNOaIvuqhufF6p4N)

---

## Training

```bash
python train.py \
    --train_low  data/UIEB/TRAIN/low \
    --train_gt   data/UIEB/TRAIN/gt  \
    --val_low    data/UIEB/VAL/low   \
    --val_gt     data/UIEB/VAL/gt    \
    --batch_size 16 \
    --max_epochs 100 \
    --run_dir    training_runs \
    --wandb_project cfeat-uie
```

Key options:

| Flag | Default | Description |
|---|---|---|
| `--train_low` | `data/SUIM/TRAIN/low` | Training degraded images directory |
| `--train_gt` | `data/SUIM/TRAIN/gt` | Training ground-truth images directory |
| `--val_low` | `data/SUIM/VAL/low` | Validation degraded images directory |
| `--val_gt` | `data/SUIM/VAL/gt` | Validation ground-truth images directory |
| `--batch_size` | `16` | Samples per mini-batch |
| `--max_epochs` | `100` | Maximum training epochs |
| `--lr` | `5e-5` | Peak learning rate |
| `--run_dir` | `training_runs` | Root directory for checkpoints and logs |
| `--wandb_project` | `cfeat-uie` | W&B project name (set `""` to disable) |
| `--resume` | `None` | Path to a `.ckpt` to resume training |
| `--seed` | `42` | Global random seed |

Checkpoints are saved automatically:
- `best-overall-*.ckpt` — best overall composite score
- `best-uiqm-*.ckpt` — best UIQM (no-reference quality)
- `best-niqe-*.ckpt` — best NIQE (lower is better)
- `epoch=*-step=*.ckpt` — periodic (every 50 epochs) + last

Training progress is tracked via [Weights & Biases](https://wandb.ai).  
Set `--wandb_project ""` to train without W&B logging.

---

## Evaluation

```bash
python evaluate.py \
    --checkpoints_dir training_runs/train1 \
    --input_low       data/UIEB/TEST/low      \
    --input_original  data/UIEB/TEST/original \
    --input_gt        data/UIEB/TEST/gt       \
    --output_dir      results/uieb_test       \
    --alpha 0.8                                \
    --clahe
```

Key options:

| Flag | Default | Description |
|---|---|---|
| `--checkpoints_dir` | *(required)* | Directory with `.ckpt` files, or a single `.ckpt` path |
| `--input_low` | *(required)* | Degraded test images |
| `--input_original` | *(required)* | Original (unprocessed) test images |
| `--input_gt` | *(required)* | Ground-truth reference images for PSNR/SSIM |
| `--output_dir` | `results` | Where to save enhanced images and the CSV report |
| `--alpha` | `0.8` | Blending coefficient(s). Pass multiple values to sweep, e.g. `--alpha 0.6 0.8 1.0` |
| `--clahe` / `--no_clahe` | `--clahe` | Apply / skip CLAHE post-processing |
| `--csv_name` | `results.csv` | Output CSV filename |

The script evaluates every `.ckpt` × every `alpha` × (CLAHE / no-CLAHE) combination and writes a single CSV with all metrics: **PSNR, SSIM, UIQM, UICM, UISM, UIConM, NIQE, UCIQE, CLIP-IQA, FPS, GFLOPs**.

### Evaluate a Single Checkpoint

```bash
python evaluate.py \
    --checkpoints_dir path/to/best-overall.ckpt \
    --input_low       data/SUIM/TEST/low         \
    --input_original  data/SUIM/TEST/original    \
    --input_gt        data/SUIM/TEST/gt          \
    --output_dir      results/suim_best
```

---

## Architecture Details

### Pre-processing (inference)

At test time, the input conditioning follows Eq. 1 from the paper:

```
x_in = α · l + (1 − α) · i
```

where `i` is the original image, `l` is a synthetically darkened variant, and `α = 0.8` is the optimal mixing coefficient found empirically.

### Model Components

**SpecialConv** computes global channel statistics (mean `μ`, std `σ`) and uses them to gate the convolution output with two learned attention maps — one conditioned on `μ` alone and one on the concatenation of `μ` and `σ`. This provides content-adaptive contrast amplification before any encoder processing.

**GSAM (Global-Scale Attention Module)** runs two parallel streams:
1. *GFA* — pools features along H and W axes separately, then recalibrates each spatial position to model non-uniform underwater illumination.
2. *SAFA* — projects full- and quarter-resolution features into an 8-head attention space; cross-scale affinity weights guide structural restoration; bicubic upsampling avoids ringing.

**GRH (Gated Restoration Head)** contains three branches:
1. *Physics branch* — estimates a spatially-varying transmission map `t ∈ [0.1, 1.0]` and atmospheric light `A`, then applies the classic dehazing model `J = (I − A) / t + A`.
2. *Residual branch* — learns a colour residual added directly to the input.
3. *Gate* — a per-pixel sigmoid gate `g` blends the two branches: `output = g · J_physics + (1 − g) · J_residual`.

---

## Loss Function

Training minimises a weighted combination of three terms:

```
L = w_L1 · L_huber + w_LPIPS · L_LPIPS + w_lab · L_lab
```

| Term | Weight | Purpose |
|---|---|---|
| Pseudo-Huber (L1) | 1.00 | Pixel-level fidelity |
| LPIPS (AlexNet) | 0.82 | Perceptual sharpness |
| L*a*b* colour balance | 1.10 | Colour neutrality / anti-cast |

The L*a*b* term normalises the `a*` and `b*` channels by ÷128 before computing MSE so that all three terms share a compatible gradient scale.

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch`, `torchvision` | Core deep learning |
| `lightning` | Training loop, callbacks, checkpointing |
| `lpips` | Perceptual loss |
| `kornia` | L*a*b* colour conversion |
| `torchmetrics` | PSNR, SSIM metrics |
| `scikit-image` | Image I/O and SSIM |
| `opencv-python` | CLAHE, colour conversion |
| `wandb` | Experiment tracking |
| `thop` | GFLOPs calculation (optional) |

Additionally, place the following files in the project root:
- **`improved_consistencyLAMBDA.py`** — consistency training schedule and EMA update.
- **`metrics_v2.py`** — UIQM, UIConM, NIQE, and UCIQE implementations.

---

## Citation

If you use C-Feat in your research, please cite:

```bibtex
@inproceedings{silva2026cfeat,
  title     = {C-Feat: A Compact Feature-Centric Network Shattering Training
               and Inference Latency in Underwater Vision},
  author    = {Silva, Emanuel C. and Schein, Tatiana T. and Ramos, José D. G.
               and Oliveira, Felipe G. and Drews-Jr, Paulo L. J.},
  booktitle = {International Conference on Pattern Recognition (ICPR)},
  year      = {2026}
}
```

---

## Acknowledgements

This work was supported by the Center for Computational Science (C3) at the Federal University of Rio Grande (FURG) and the Institute of Exact Sciences and Technology (ICET) at the Federal University of Amazonas (UFAM).

C-Feat builds on prior work from [AquaFeat (SIBGRAPI 2025)](https://ieeexplore.ieee.org/iel8/11223285/11223275/11223382.pdf?casa_token=x8Flh5MdDqYAAAAA:udp0_XECumoIOSYJNBkHTnB8lLYTlD43pS5fV31FZdPuS3GHWIjV2rzYoJRi2mlyxuzawzKAr9Qf) and incorporates the GSAM module inspired by [AquaFeat+ (ICAR 2025)](https://ieeexplore.ieee.org/iel8/11223285/11223275/11223382.pdf?casa_token=x8Flh5MdDqYAAAAA:udp0_XECumoIOSYJNBkHTnB8lLYTlD43pS5fV31FZdPuS3GHWIjV2rzYoJRi2mlyxuzawzKAr9Qf).

---

## Contact

Emanuel C. Silva — `emanuel_silva2004@hotmail.com` 
