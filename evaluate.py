"""
evaluate.py
===========
Inference and evaluation script for C-Feat (ICPR 2026).

Performs a configurable sweep over:
  - One or more ``.ckpt`` checkpoints.
  - A range of alpha blending coefficients (degradation intensity).
  - Optional CLAHE post-processing.

For every combination the script:
  1. Runs inference and saves enhanced images.
  2. Computes a comprehensive set of IQA metrics:
       - Reference    : PSNR, SSIM
       - No-reference : UIQM, UICM, UISM, UIConM, NIQE, UCIQE, CLIP-IQA
       - Efficiency   : GFLOPs, FPS
  3. Appends results to a CSV file.

Usage
-----
    # Minimal (point to a checkpoint directory and your test images)
    python evaluate.py \\
        --checkpoints_dir runs/2026-01-01_00-00-00 \\
        --input_low      data/SUIM/TEST/low \\
        --input_original data/SUIM/TEST/original \\
        --input_gt       data/SUIM/TEST/gt \\
        --output_dir     results/suim_test

    # Evaluate a single checkpoint
    python evaluate.py \\
        --checkpoints_dir runs/2026-01-01_00-00-00/best-overall.ckpt \\
        ...

Dependencies
------------
    pip install -r requirements.txt
    # Also requires metrics_v2.py in the project root.
"""

import argparse
import csv
import glob
import math
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from skimage import img_as_float32
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm
from torchvision.transforms import functional as TF

# --- Optional heavy dependencies ---
try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None
    print("[evaluate] 'thop' not found; GFLOPs will not be calculated.")

try:
    from torchmetrics.multimodal import CLIPImageQualityAssessment
except ImportError:
    CLIPImageQualityAssessment = None
    print("[evaluate] CLIPImageQualityAssessment not available; CLIP-IQA will be NaN.")

try:
    from metrics_v2 import getUIQM, calculate_niqe, uciqe
except ImportError:
    print("CRITICAL: 'metrics_v2.py' not found in the project root.")
    raise

# --- Model import ---
from models.cfeat import CFeat


# ============================================================
# Pre/Post Processing
# ============================================================

def apply_clahe(img_rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Apply Contrast-Limited Adaptive Histogram Equalisation (CLAHE) to a
    uint8 RGB image.

    CLAHE is applied to the L (luminance) channel in L*a*b* colour space
    to avoid amplifying colour artefacts. Parameters (``clipLimit=2.0``,
    ``tileGridSize=(8, 8)``) are set to the values used in the paper.

    Args:
        img_rgb_uint8 : uint8 numpy array of shape (H, W, 3), RGB channel order.

    Returns:
        CLAHE-enhanced uint8 numpy array of shape (H, W, 3), RGB channel order.
    """
    img_lab = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(img_lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq    = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)


def blend_input(img_low: Image.Image, img_orig: Image.Image, alpha: float) -> torch.Tensor:
    """
    Blend the low-luminosity and original images according to the mixing
    coefficient ``alpha`` used at inference time (Eq. 1 in the paper):

        x_in = α · l + (1 − α) · i

    where ``l`` is the darkened/degraded image and ``i`` is the original.

    Args:
        img_low  : Degraded / low-luminosity PIL Image.
        img_orig : Original (unprocessed) PIL Image.
        alpha    : Mixing coefficient in ``[0, 1]``. α=1.0 uses only the
                   degraded image; α=0.8 is the value reported in the paper.

    Returns:
        Blended tensor of shape (1, 3, H, W) in ``[-1, 1]``, ready for the model.
    """
    t_low  = TF.to_tensor(img_low)  * 2 - 1   # [0,1] → [-1,1]
    t_orig = TF.to_tensor(img_orig) * 2 - 1
    blended = alpha * t_low + (1.0 - alpha) * t_orig
    return blended.unsqueeze(0)


# ============================================================
# Inference
# ============================================================

def run_inference(
    model:        torch.nn.Module,
    device:       torch.device,
    input_low:    str,
    input_orig:   str,
    output_dir:   str,
    alpha:        float,
    use_clahe:    bool,
) -> Dict[str, float]:
    """
    Run inference on all images in ``input_low`` and save results to ``output_dir``.

    Each image is paired with the identically-named file in ``input_orig``.
    Pairs that cannot be found or loaded are silently skipped.

    Args:
        model       : Loaded CFeat model (in eval mode).
        device      : Torch device.
        input_low   : Directory containing degraded input images.
        input_orig  : Directory containing original (unprocessed) images.
        output_dir  : Directory where enhanced images will be written.
        alpha       : Blending coefficient (see :func:`blend_input`).
        use_clahe   : Whether to apply CLAHE as a post-processing step.

    Returns:
        Dictionary with ``'AvgTime_ms'`` and ``'FPS'`` keys.
    """
    os.makedirs(output_dir, exist_ok=True)
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff"]
    img_paths = []
    for ext in exts:
        img_paths.extend(glob.glob(os.path.join(input_low, ext)))

    if not img_paths:
        print(f"  [run_inference] No images found in {input_low}.")
        return {"AvgTime_ms": 0.0, "FPS": 0.0}

    inference_times: List[float] = []

    with torch.no_grad():
        for path_low in img_paths:
            basename  = os.path.basename(path_low)
            path_orig = os.path.join(input_orig, basename)
            if not os.path.exists(path_orig):
                continue
            try:
                pil_low  = Image.open(path_low).convert("RGB")
                pil_orig = Image.open(path_orig).convert("RGB")
                if pil_low.size != pil_orig.size:
                    pil_orig = pil_orig.resize(pil_low.size, Image.BICUBIC)

                x_in = blend_input(pil_low, pil_orig, alpha).to(device)

                t0 = time.perf_counter()
                out = model(x_in)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                inference_times.append(time.perf_counter() - t0)

                # Convert output [-1,1] → uint8 RGB
                out_np = ((out.squeeze(0).clamp(-1, 1) + 1) / 2 * 255
                          ).permute(1, 2, 0).cpu().byte().numpy()

                if use_clahe:
                    out_np = apply_clahe(out_np)

                Image.fromarray(out_np).save(os.path.join(output_dir, basename))

            except Exception as exc:
                print(f"  [run_inference] Failed on {basename}: {exc}")

    avg_t = float(np.mean(inference_times)) if inference_times else 0.0
    fps   = 1.0 / avg_t if avg_t > 0 else 0.0
    return {"AvgTime_ms": avg_t * 1000, "FPS": fps}


# ============================================================
# Metric Calculation
# ============================================================

def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _read_float01(path: str) -> np.ndarray:
    """Load an image as float32 in [0,1] with shape (H, W, 3)."""
    img = img_as_float32(cv2.imread(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return img


def calculate_all_metrics(
    output_dir:     str,
    gt_dir:         str,
    clip_iqa_model: Optional[object],
    device:         torch.device,
) -> Dict[str, float]:
    """
    Calculate a full suite of IQA metrics for all images in ``output_dir``.

    Reference metrics (require ground-truth images in ``gt_dir``):
      - **PSNR** : Peak Signal-to-Noise Ratio (dB); higher is better.
      - **SSIM** : Structural Similarity Index; higher is better.

    No-reference / underwater-specific metrics:
      - **UIQM**   : Underwater Image Quality Measure (higher is better).
      - **UICM**   : Colour component of UIQM (higher is better).
      - **UISM**   : Sharpness component of UIQM (higher is better).
      - **UIConM** : Contrast component of UIQM (higher is better).
      - **NIQE**   : Natural Image Quality Evaluator (lower is better).
      - **UCIQE**  : Underwater Colour Image Quality Evaluation (higher is better).
      - **CLIP-IQA**: CLIP-based aesthetic quality score (higher is better).

    Args:
        output_dir     : Directory with enhanced result images.
        gt_dir         : Directory with ground-truth reference images.
        clip_iqa_model : Initialised CLIP-IQA model, or ``None`` to skip.
        device         : Torch device for CLIP-IQA.

    Returns:
        Dictionary mapping metric names (upper-case) to their mean values.
    """
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    res_files  = [f for f in os.listdir(output_dir) if f.lower().endswith(valid_exts)]
    gt_map     = {_stem(f): os.path.join(gt_dir, f)
                  for f in os.listdir(gt_dir) if f.lower().endswith(valid_exts)}

    if not res_files:
        return {}

    metrics: Dict[str, List] = {k: [] for k in
                                 ['psnr', 'ssim', 'uiqm', 'uicm', 'uism',
                                  'uiconm', 'niqe', 'uciqe', 'clip_iqa']}

    clip_transform = T.ToTensor() if clip_iqa_model else None

    for fname in res_files:
        res_path = os.path.join(output_dir, fname)
        key      = _stem(fname)

        # ---- Reference metrics ----
        if key in gt_map:
            try:
                res_f = _read_float01(res_path)
                gt_f  = _read_float01(gt_map[key])
                if res_f.shape[:2] != gt_f.shape[:2]:
                    h, w  = gt_f.shape[:2]
                    res_f = cv2.resize(res_f, (w, h), interpolation=cv2.INTER_LINEAR)
                metrics['psnr'].append(peak_signal_noise_ratio(gt_f, res_f, data_range=1.0))
                metrics['ssim'].append(structural_similarity(gt_f, res_f, channel_axis=-1, data_range=1.0))
            except Exception as exc:
                print(f"  [metrics] PSNR/SSIM error on {fname}: {exc}")

        # ---- No-reference metrics ----
        try:
            pil_img  = Image.open(res_path).convert("RGB")
            img_np   = np.array(pil_img)
            img_bgr  = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            uiqm_v, uicm_v, uism_v, uiconm_v = getUIQM(img_np.astype(np.float32))
            metrics['uiqm'].append(uiqm_v)
            metrics['uicm'].append(uicm_v)
            metrics['uism'].append(uism_v)
            metrics['uiconm'].append(uiconm_v)

            try:
                metrics['niqe'].append(float(calculate_niqe(img_bgr, crop_border=0).item()))
            except Exception:
                metrics['niqe'].append(np.nan)

            try:
                metrics['uciqe'].append(float(uciqe(1, res_path).item()))
            except Exception:
                metrics['uciqe'].append(np.nan)

            if clip_iqa_model and clip_transform is not None:
                try:
                    img_t = clip_transform(pil_img).unsqueeze(0).to(device)
                    metrics['clip_iqa'].append(clip_iqa_model(img_t).item())
                except Exception:
                    metrics['clip_iqa'].append(np.nan)

        except Exception as exc:
            print(f"  [metrics] No-ref error on {fname}: {exc}")

    # Average valid values per metric
    avg: Dict[str, float] = {}
    for k, vals in metrics.items():
        valid = [v for v in vals if not math.isnan(v)]
        avg[k.upper()] = float(np.mean(valid)) if valid else 0.0

    return avg


# ============================================================
# Checkpoint Loading
# ============================================================

def load_model_from_ckpt(ckpt_path: str, device: torch.device) -> Optional[CFeat]:
    """
    Load a CFeat model from a PyTorch Lightning checkpoint.

    The function handles two common checkpoint structures:
      1. Lightning ``state_dict`` with ``model.aqua_feat_plus.*`` / ``model.cfeat.*`` keys.
      2. A bare ``state_dict`` (i.e. saved directly from ``model.state_dict()``).

    Args:
        ckpt_path : Path to the ``.ckpt`` or ``.pt`` file.
        device    : Target device.

    Returns:
        A :class:`CFeat` instance with weights loaded, or ``None`` on failure.
    """
    model = CFeat(dropout_p=0.0)
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt.get('state_dict', ckpt)

        # Strip Lightning / wrapper prefixes
        weights = {}
        for k, v in state.items():
            for prefix in ('model.cfeat.', 'model.aqua_feat_plus.',
                           'ema_model.cfeat.', 'ema_model.aqua_feat_plus.'):
                if k.startswith(prefix):
                    weights[k[len(prefix):]] = v
                    break
            else:
                weights[k] = v   # Keep as-is (bare state_dict)

        model.load_state_dict(weights, strict=True)
    except Exception as exc:
        print(f"  [load_model] Failed to load {ckpt_path}: {exc}")
        return None

    return model.to(device).eval()


# ============================================================
# Main Sweep
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="C-Feat inference & evaluation sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoints_dir", required=True,
                        help="Directory containing .ckpt files (or a single .ckpt path).")
    parser.add_argument("--input_low",      required=True,
                        help="Directory with degraded / low-quality test images.")
    parser.add_argument("--input_original", required=True,
                        help="Directory with original (unprocessed) test images.")
    parser.add_argument("--input_gt",       required=True,
                        help="Directory with ground-truth reference images (for PSNR/SSIM).")
    parser.add_argument("--output_dir",     default="results",
                        help="Root directory for saving enhanced images and the CSV report.")
    parser.add_argument("--alpha",           type=float, nargs="+", default=[0.8],
                        help="Alpha blending value(s) to sweep. Paper default: 0.8.")
    parser.add_argument("--clahe",           action="store_true", default=True,
                        help="Apply CLAHE post-processing (default: True).")
    parser.add_argument("--no_clahe",        dest="clahe", action="store_false",
                        help="Disable CLAHE post-processing.")
    parser.add_argument("--csv_name",        default="results.csv",
                        help="Name of the output CSV file.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[evaluate] Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Collect checkpoint paths
    if os.path.isfile(args.checkpoints_dir):
        ckpt_paths = [args.checkpoints_dir]
    else:
        ckpt_paths = sorted(glob.glob(os.path.join(args.checkpoints_dir, "*.ckpt")))
    if not ckpt_paths:
        print(f"[evaluate] No .ckpt files found in {args.checkpoints_dir}. Exiting.")
        return

    # Initialise CLIP-IQA once
    clip_iqa = None
    if CLIPImageQualityAssessment:
        try:
            print("[evaluate] Loading CLIP-IQA model…")
            clip_iqa = CLIPImageQualityAssessment(
                model_name_or_path="openai/clip-vit-base-patch32"
            ).to(device).eval()
        except Exception as exc:
            print(f"[evaluate] CLIP-IQA init failed: {exc}")

    all_results: List[Dict] = []
    clahe_options = [True, False] if not args.clahe else [True]
    # If user explicitly passed --no_clahe
    if not args.clahe:
        clahe_options = [False]

    for ckpt_path in tqdm(ckpt_paths, desc="Checkpoints"):
        ckpt_name = _stem(ckpt_path)

        model = load_model_from_ckpt(ckpt_path, device)
        if model is None:
            continue

        # GFLOPs
        gflops = 0.0
        if thop_profile is not None:
            try:
                dummy = torch.randn(1, 3, 256, 256, device=device)
                macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
                gflops = macs * 2 / 1e9
            except Exception:
                pass

        for alpha in tqdm(args.alpha, desc="Alpha", leave=False):
            for use_clahe in clahe_options:
                clahe_str = "CLAHE" if use_clahe else "NoCLAHE"
                run_name  = f"{ckpt_name}_a{alpha:.2f}_{clahe_str}"
                out_dir   = os.path.join(args.output_dir, run_name)

                print(f"\n[evaluate] {run_name}")

                # --- Inference ---
                perf = run_inference(
                    model=model,
                    device=device,
                    input_low=args.input_low,
                    input_orig=args.input_original,
                    output_dir=out_dir,
                    alpha=alpha,
                    use_clahe=use_clahe,
                )

                # --- Metrics ---
                quality = calculate_all_metrics(out_dir, args.input_gt, clip_iqa, device)
                print(f"  PSNR={quality.get('PSNR', 0):.2f}  "
                      f"SSIM={quality.get('SSIM', 0):.4f}  "
                      f"UIQM={quality.get('UIQM', 0):.4f}  "
                      f"NIQE={quality.get('NIQE', 0):.4f}")

                row = {
                    "RunName":    run_name,
                    "Checkpoint": ckpt_name,
                    "Alpha":      f"{alpha:.2f}",
                    "CLAHE":      use_clahe,
                    "GFLOPs":     round(gflops, 3),
                }
                row.update(perf)
                row.update(quality)
                all_results.append(row)

    # --- Write CSV ---
    if not all_results:
        print("[evaluate] No results generated.")
        return

    csv_path = os.path.join(args.output_dir, args.csv_name)
    headers  = list(all_results[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n[evaluate] Done. Results saved to {csv_path}")


if __name__ == "__main__":
    main()
