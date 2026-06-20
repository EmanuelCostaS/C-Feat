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
"""

import argparse
import csv
import glob
import math
import os
import sys
import time
import logging
import warnings
from typing import Dict, List, Optional

logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*Unused or unrecognized kwargs.*")
warnings.filterwarnings("ignore", message=".*already rescaled images.*")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from skimage import io, img_as_float32
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm
from torchvision.transforms import functional as TF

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
    import metrics_v2
    from metrics_v2 import getUIQM, calculate_niqe, uciqe
except ImportError:
    print("CRITICAL: 'metrics_v2.py' not found in the project root.")
    raise

from models.cfeat import CFeat

# ============================================================
# Runtime Initialization
# ============================================================

def get_niqe_params_dir():
    search_roots = [
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__)),
    ]
    if 'metrics_v2' in sys.modules and hasattr(metrics_v2, '__file__'):
        search_roots.append(os.path.dirname(os.path.abspath(metrics_v2.__file__)))
    
    expanded_roots = []
    for r in search_roots:
        curr = r
        for _ in range(6):
            if curr not in expanded_roots:
                expanded_roots.append(curr)
            parent = os.path.dirname(curr)
            if parent == curr: break
            curr = parent
            
    for d in expanded_roots:
        if os.path.isfile(os.path.join(d, 'niqe_pris_params.npz')):
            return d
            
    for d in expanded_roots:
        try:
            for root, dirs, files in os.walk(d):
                if root.count(os.sep) - d.count(os.sep) > 3:
                    del dirs[:]
                if 'niqe_pris_params.npz' in files:
                    return root
        except Exception:
            pass
    return None

global_npz_dir = get_niqe_params_dir()

# ============================================================
# Pre/Post Processing
# ============================================================

def apply_clahe(img_rgb_uint8: np.ndarray) -> np.ndarray:
    img_lab = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(img_lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq    = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)

def blend_input(img_low: Image.Image, img_orig: Image.Image, alpha: float) -> torch.Tensor:
    t_low  = TF.to_tensor(img_low)  * 2 - 1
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

                out_tensor = (out.squeeze(0).clamp(-1, 1) + 1) / 2.0
                out_np = (out_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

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
    img = io.imread(path)
    img = img_as_float32(img)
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

        try:
            pil_img  = Image.open(res_path).convert("RGB")
            img_np   = np.array(pil_img)
            img_bgr  = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            try:
                uiqm_v, uicm_v, uism_v, uiconm_v = getUIQM(img_np.astype(np.float32))
                metrics['uiqm'].append(uiqm_v)
                metrics['uicm'].append(uicm_v)
                metrics['uism'].append(uism_v)
                metrics['uiconm'].append(uiconm_v)
            except Exception as exc:
                print(f"  [metrics] UIQM error on {fname}: {exc}")
                metrics['uiqm'].append(np.nan)

            orig_cwd = os.getcwd()
            try:
                if global_npz_dir:
                    os.chdir(global_npz_dir)
                niqe_res = calculate_niqe(img_bgr, crop_border=0)
                niqe_v = float(niqe_res[0] if isinstance(niqe_res, (tuple, list)) else (niqe_res.item() if hasattr(niqe_res, 'item') else niqe_res))
                metrics['niqe'].append(niqe_v)
            except Exception as exc:
                print(f"  [metrics] NIQE error on {fname}: {exc}")
                metrics['niqe'].append(np.nan)
            finally:
                os.chdir(orig_cwd)

            try:
                uciqe_v = uciqe(1, res_path)
                metrics['uciqe'].append(float(uciqe_v.item() if hasattr(uciqe_v, 'item') else uciqe_v))
            except Exception as exc:
                print(f"  [metrics] UCIQE error on {fname}: {exc}")
                metrics['uciqe'].append(np.nan)

            if clip_iqa_model and clip_transform is not None:
                try:
                    img_t = clip_transform(pil_img).unsqueeze(0).to(device)
                    metrics['clip_iqa'].append(clip_iqa_model(img_t).item())
                except Exception as exc:
                    print(f"  [metrics] CLIP-IQA error on {fname}: {exc}")
                    metrics['clip_iqa'].append(np.nan)

        except Exception as exc:
            print(f"  [metrics] General No-ref error on {fname}: {exc}")

    avg: Dict[str, float] = {}
    for k, vals in metrics.items():
        valid = [v for v in vals if not math.isnan(v)]
        avg[k.upper()] = float(np.mean(valid)) if valid else 0.0

    return avg

# ============================================================
# Checkpoint Loading
# ============================================================

def load_model_from_ckpt(ckpt_path: str, device: torch.device) -> Optional[nn.Module]:
    model = CFeat(dropout_p=0.0)
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt.get('state_dict', ckpt)
        
        model_state = model.state_dict()
        new_state = {}
        
        ema_state = {k: v for k, v in state.items() if 'ema_model' in k}
        src_state = ema_state if ema_state else state
        
        for mk, mv in model_state.items():
            mk_suffix = '.' + mk
            for ck, cv in src_state.items():
                if ck == mk or ck.endswith(mk_suffix):
                    if cv.shape == mv.shape:
                        new_state[mk] = cv
                        break
                        
        if not new_state:
            print(f"  [load_model] CRITICAL ERROR: Unmapped topology in {ckpt_path}.")
        else:
            print(f"  [load_model] Bound {len(new_state)}/{len(model_state)} parameter matrices from {'EMA' if ema_state else 'Online'} model.")
        
        model.load_state_dict(new_state, strict=True)
    except Exception as exc:
        print(f"  [load_model] Failed: {exc}")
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
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[evaluate] Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    if os.path.isfile(args.checkpoints_dir):
        ckpt_paths = [args.checkpoints_dir]
    else:
        ckpt_paths = sorted(glob.glob(os.path.join(args.checkpoints_dir, "*.ckpt")))
    if not ckpt_paths:
        print(f"[evaluate] No .ckpt files found in {args.checkpoints_dir}. Exiting.")
        return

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
    if not args.clahe:
        clahe_options = [False]

    for ckpt_path in tqdm(ckpt_paths, desc="Checkpoints"):
        ckpt_name = _stem(ckpt_path)

        model = load_model_from_ckpt(ckpt_path, device)
        if model is None:
            continue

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

                perf = run_inference(
                    model=model,
                    device=device,
                    input_low=args.input_low,
                    input_orig=args.input_original,
                    output_dir=out_dir,
                    alpha=alpha,
                    use_clahe=use_clahe,
                )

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

    if not all_results:
        print("[evaluate] No results generated.")
        return

    csv_path = os.path.join(args.output_dir, "evaluation_results.csv")
    headers  = list(all_results[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n[evaluate] Done. Results saved to {csv_path}")


if __name__ == "__main__":
    main()