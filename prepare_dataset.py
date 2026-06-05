"""
prepare_dataset.py
==================
Dataset preprocessing script for C-Feat (ICPR 2026).

This script prepares the training/validation data by generating two outputs
from each input ground-truth image:

1. **Low-quality (low/) image** — synthetically darkened via brightness
   scaling based on image statistics, simulating underwater light attenuation.
2. **Guide (guide/) image** — deterministic colour-corrected version produced
   by the ColorCorrectionBlock (Algorithm 1 from MSDC-Net), used as a
   guidance signal during training.

Usage
-----
    # Process a folder of GT images into ``low`` and ``guide`` sub-folders
    python prepare_dataset.py \\
        --input_dir   /path/to/original/gt/images \\
        --output_dir  /path/to/output \\
        --size        256

The script creates the following structure under ``output_dir``:

    output_dir/
    ├── low/       # darkened / degraded images
    └── guide/     # colour-corrected guide images

Note:
    Only the ground-truth (GT) images are needed as input.  The ``low`` and
    ``guide`` directories are generated deterministically, so the same script
    can be re-run to reproduce the exact training data.
"""

import argparse
import glob
import os
from typing import Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


# ---------------------------------------------------------------------------
# ColorCorrectionBlock — deterministic pre-processing (MSDC-Net Algorithm 1)
# ---------------------------------------------------------------------------

class ColorCorrectionBlock(nn.Module):
    """
    A deterministic color correction block inspired by Algorithm 1 in MSDC-Net.

    This is not a trainable layer but a pre-processing step run on the GPU to
    standardize color distributions by shifting channel intensities based on
    their means.
    """

    def __init__(self) -> None:
        super().__init__()

    @torch.no_grad()  # This operation does not require gradients
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies deterministic color correction to a batch of images.

        Args:
            x: Batch of images, shape (B, C, H, W), normalized to [0, 1].

        Returns:
            Batch of color-corrected images, also in [0, 1].
        """
        x_out = []
        # Process each image in the batch individually
        for img in x:
            # Split channels
            r, g, b = img[0], img[1], img[2]

            # Calculate mean of each channel
            means = {
                "r": torch.mean(r),
                "g": torch.mean(g),
                "b": torch.mean(b),
            }

            # Sort means to find lowest, middle, and highest
            sorted_means = sorted(means.items(), key=lambda item: item[1])
            ch_low, mu_low = sorted_means[0]
            ch_mid, mu_mid = sorted_means[1]
            ch_high, mu_high = sorted_means[2]

            # Apply the color shift based on the paper's algorithm
            adjusted_channels = {}
            for ch_name, ch_tensor in {"r": r, "g": g, "b": b}.items():
                if ch_name == ch_low:
                    adjusted_channels[ch_name] = ch_tensor + (mu_mid - mu_low)
                elif ch_name == ch_high:
                    adjusted_channels[ch_name] = ch_tensor - (mu_high - mu_mid)
                else:  # Middle channel remains unchanged as the pivot
                    adjusted_channels[ch_name] = ch_tensor

            # Recombine channels and clamp to valid [0, 1] range
            corrected_img = torch.stack(
                [
                    torch.clamp(adjusted_channels["r"], 0, 1),
                    torch.clamp(adjusted_channels["g"], 0, 1),
                    torch.clamp(adjusted_channels["b"], 0, 1),
                ],
                dim=0,
            )
            x_out.append(corrected_img)

        return torch.stack(x_out, dim=0)


# ---------------------------------------------------------------------------
# Brightness adjustment helpers
# ---------------------------------------------------------------------------

def _low_light_adjust(mean: float) -> float:
    """Return a brightness reduction factor based on image mean luminance.

    Args:
        mean: Mean pixel intensity normalized to [0, 1].

    Returns:
        Multiplicative factor in (0, 1] to darken the image.
    """
    import random

    if mean <= 0.4:
        factor = random.uniform(0.6, 0.8)
    elif mean <= 0.5:
        factor = random.uniform(0.5, 0.7)
    elif mean <= 0.6:
        factor = random.uniform(0.4, 0.6)
    else:
        factor = random.uniform(0.3, 0.5)
    return factor


# ---------------------------------------------------------------------------
# Per-image processing
# ---------------------------------------------------------------------------

def process_image(
    input_path: str,
    output_dir_low: str,
    output_dir_guide: str,
    size: int,
    color_corrector: ColorCorrectionBlock,
    device: torch.device,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Generate the low-quality and guide versions of a single image.

    Args:
        input_path: Path to the source (GT) image.
        output_dir_low: Directory where the darkened image will be saved.
        output_dir_guide: Directory where the colour-corrected guide will be saved.
        size: Target spatial resolution (square, e.g. 256).
        color_corrector: Instance of ``ColorCorrectionBlock`` (on *device*).
        device: PyTorch device for GPU acceleration of colour correction.

    Returns:
        Tuple of ``(low_img, guide_img)`` as uint8 RGB arrays, or ``None``
        on failure.
    """
    import random

    # --- Load image ---------------------------------------------------------
    image = cv2.imread(input_path)
    if image is None:
        print(f"[prepare_dataset] Failed to read: {input_path}")
        return None

    # BGR → RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # --- Compute statistics -------------------------------------------------
    mean = np.mean(image) / 255.0

    # --- Generate LOW image (synthetic degradation) -------------------------
    factor = _low_light_adjust(mean)
    low_img = (image.astype(np.float32) * factor).clip(0, 255).astype(np.uint8)

    # --- Generate GUIDE image (deterministic colour correction) -------------
    # Resize first (to match training resolution), then correct
    if size > 0:
        resize_transform = A.Compose([A.Resize(height=size, width=size)])
        low_img_resized = resize_transform(image=low_img)["image"]
        image_resized = resize_transform(image=image)["image"]
    else:
        low_img_resized = low_img
        image_resized = image

    # Convert to tensor [0, 1] on GPU
    img_tensor = (
        torch.from_numpy(image_resized.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )

    guide_tensor = color_corrector(img_tensor)  # (1, 3, H, W) in [0, 1]
    guide_img = (
        guide_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255
    ).clip(0, 255).astype(np.uint8)

    # --- Save outputs -------------------------------------------------------
    filename = os.path.basename(input_path)

    cv2.imwrite(
        os.path.join(output_dir_low, filename),
        cv2.cvtColor(low_img_resized, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        os.path.join(output_dir_guide, filename),
        cv2.cvtColor(guide_img, cv2.COLOR_RGB2BGR),
    )

    return low_img_resized, guide_img


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_folder(
    input_dir: str,
    output_dir: str,
    size: int = 256,
    seed: int = 42,
) -> None:
    """Process all images in *input_dir*, writing ``low/`` and ``guide/``
    sub-directories under *output_dir*.

    Args:
        input_dir: Source directory containing GT images.
        output_dir: Root directory for outputs (will contain ``low/`` and ``guide/``).
        size: Target resolution (square). Use ``0`` to keep original size.
        seed: Random seed for reproducible brightness factors.
    """
    import random

    random.seed(seed)

    # --- Output directories -------------------------------------------------
    out_low = os.path.join(output_dir, "low")
    out_guide = os.path.join(output_dir, "guide")
    os.makedirs(out_low, exist_ok=True)
    os.makedirs(out_guide, exist_ok=True)

    # --- Device setup -------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    color_corrector = ColorCorrectionBlock().to(device).eval()
    print(f"[prepare_dataset] Using device: {device}")

    # --- Enumerate inputs ---------------------------------------------------
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff")
    img_paths = []
    for ext in exts:
        img_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        img_paths.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    img_paths = sorted(set(img_paths))

    if not img_paths:
        print(f"[prepare_dataset] No images found in {input_dir}")
        return

    print(f"[prepare_dataset] {len(img_paths)} images → {output_dir}")

    # --- Process ------------------------------------------------------------
    for path in tqdm(img_paths, desc="Processing"):
        process_image(path, out_low, out_guide, size, color_corrector, device)

    print(f"[prepare_dataset] Done.")
    print(f"  Low images:    {out_low}")
    print(f"  Guide images:  {out_guide}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare low-quality and guide-image pairs for C-Feat training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing source (GT / original) images.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Root output directory (will create low/ and guide/ sub-folders).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=256,
        help="Target square resolution. Set to 0 to keep original sizes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible synthetic degradation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_folder(args.input_dir, args.output_dir, args.size, args.seed)


if __name__ == "__main__":
    main()