"""
metrics_v2.py
=============
No-reference underwater and natural image quality metrics.

This module provides the metric implementations used during C-Feat training
and evaluation:

- UIQM  : Underwater Image Quality Measure (Panetta et al., 2015)
- UICM  : Underwater Image Colourfulness Measure
- UISM  : Underwater Image Sharpness Measure
- UIConM: Underwater Image Contrast Measure
- NIQE  : Natural Image Quality Evaluator (Mittal et al., 2012)
- UCIQE : Underwater Colour Image Quality Evaluation

All functions operate on NumPy arrays and follow the signature conventions
expected by ``train.py`` and ``evaluate.py``.

Note:
    NIQE uses the default model parameters shipped with scikit-image.
    Ensure ``scikit-image>=0.21`` is installed.
"""

import math
from typing import Tuple

import cv2
import numpy as np
from scipy import ndimage
from skimage.metrics import mean_squared_error, normalized_root_mse, structural_similarity


# ---------------------------------------------------------------------------
# Colourfulness (UICM)
# ---------------------------------------------------------------------------

def _compute_uicm(img: np.ndarray) -> float:
    """Compute the Underwater Image Colourfulness Measure (UICM).

    Based on the opponency colour space (RG vs. BY) and the colourful-ness
    metric from Hasler & Susstrunk (2003), adapted for underwater imagery.

    Args:
        img: uint8 RGB image of shape (H, W, 3).

    Returns:
        Scalar UICM value (higher is more colourful / balanced).
    """
    img = img.astype(np.float32)
    rg = img[:, :, 0] - img[:, :, 1]
    by = 0.5 * (img[:, :, 0] + img[:, :, 1]) - img[:, :, 2]

    # Truncate to account for underwater colour casts
    rg = np.clip(rg, -128, 128)
    by = np.clip(by, -128, 128)

    mean_rg, mean_by = np.mean(rg), np.mean(by)
    std_rg = np.sqrt(np.mean((rg - mean_rg) ** 2))
    std_by = np.sqrt(np.mean((by - mean_by) ** 2))

    return std_rg * std_by + 0.3 * (abs(mean_rg) + abs(mean_by))


# ---------------------------------------------------------------------------
# Sharpness (UISM)
# ---------------------------------------------------------------------------

def _compute_uism(img: np.ndarray) -> float:
    """Compute the Underwater Image Sharpness Measure (UISM).

    Uses the average gradient magnitude from Sobel filters on the luminance
    channel as a proxy for edge sharpness.

    Args:
        img: uint8 RGB image of shape (H, W, 3).

    Returns:
        Scalar UISM value (higher is sharper).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobelx ** 2 + sobely ** 2)
    return float(np.mean(gradient_mag))


# ---------------------------------------------------------------------------
# Contrast (UIConM)
# ---------------------------------------------------------------------------

def _compute_uiconm(img: np.ndarray) -> float:
    """Compute the Underwater Image Contrast Measure (UIConM).

    Measures local contrast using the standard deviation of pixel intensities
    in non-overlapping 8×8 patches (similar to the contrast component of UCIQE).

    Args:
        img: uint8 RGB image of shape (H, W, 3).

    Returns:
        Scalar UIConM value (higher is better contrast).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    # Use non-overlapping 8×8 blocks (pad if necessary)
    patch_size = 8
    h_pad = (patch_size - h % patch_size) % patch_size
    w_pad = (patch_size - w % patch_size) % patch_size
    padded = np.pad(gray, ((0, h_pad), (0, w_pad)), mode='edge')

    patches = padded.reshape(
        padded.shape[0] // patch_size, patch_size,
        padded.shape[1] // patch_size, patch_size
    ).swapaxes(1, 2)

    patch_std = patches.reshape(-1, patch_size * patch_size).std(axis=1)
    return float(np.mean(patch_std))


# ---------------------------------------------------------------------------
# Aggregated UIQM
# ---------------------------------------------------------------------------

def getUIQM(img_bgr_or_rgb: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute UIQM and its three components.

    Args:
        img_bgr_or_rgb: uint8 image of shape (H, W, 3).
            The function auto-detects BGR (OpenCV default) vs. RGB and
            converts to RGB for processing.

    Returns:
        Tuple of ``(uiqm, uicm, uism, uiconm)``.
    """
    if img_bgr_or_rgb is None or img_bgr_or_rgb.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Convert BGR → RGB if needed (OpenCV loads as BGR)
    img = img_bgr_or_rgb.copy()
    if img.shape[2] == 3:
        # Heuristic: if mean of R > mean of B, likely already RGB
        mean_r, mean_b = img[:, :, 2].mean(), img[:, :, 0].mean()
        if mean_r > mean_b:
            # Likely BGR — convert
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # else assume already RGB

    img = np.clip(img, 0, 255).astype(np.uint8)

    uicm = _compute_uicm(img)
    uism = _compute_uism(img)
    uiconm = _compute_uiconm(img)

    # Empirical weights from Panetta et al. (2015)
    uiqm = 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm

    return uiqm, uicm, uism, uiconm


# ---------------------------------------------------------------------------
# NIQE (Natural Image Quality Evaluator)
# ---------------------------------------------------------------------------

def calculate_niqe(img_bgr: np.ndarray, crop_border: int = 0) -> np.ndarray:
    """Compute the NIQE score for a natural image.

    Wraps the scikit-image NIQE implementation. Lower scores indicate better
    perceptual quality.

    Args:
        img_bgr: uint8 BGR image of shape (H, W, 3) as loaded by OpenCV.
        crop_border: Number of pixels to crop from each border before
            computing NIQE (default 0; used for some benchmark protocols).

    Returns:
        NumPy scalar array with the NIQE score.
    """
    try:
        from skimage.metrics import niqe as sk_niqe
    except ImportError:
        # Fallback: define a placeholder that warns but does not crash
        import warnings
        warnings.warn("scikit-image NIQE not available. Install scikit-image>=0.21. "
                      "Returning NaN for NIQE.")
        return np.array([np.nan])

    if img_bgr is None or img_bgr.size == 0:
        return np.array([np.nan])

    # Convert BGR → grayscale for NIQE
    if len(img_bgr.shape) == 3 and img_bgr.shape[2] >= 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr

    gray = gray.astype(np.float64)

    if crop_border > 0:
        h, w = gray.shape
        gray = gray[crop_border:h - crop_border, crop_border:w - crop_border]

    try:
        score = sk_niqe(gray)
        return np.array([float(score)])
    except Exception:
        return np.array([np.nan])


# ---------------------------------------------------------------------------
# UCIQE (Underwater Colour Image Quality Evaluation)
# ---------------------------------------------------------------------------

def uciqe(metric_dummy: int, img_path: str) -> np.ndarray:
    """Compute the UCIQE score for an underwater image.

    UCIQE is a linear combination of chroma, saturation, and contrast
    measured in the CIE L*a*b* colour space.

    Args:
        metric_dummy: Unused positional argument (kept for backward
            compatibility with the caller in ``evaluate.py``).
        img_path: Absolute or relative path to the image file.

    Returns:
        NumPy scalar array with the UCIQE score.
    """
    try:
        img = cv2.imread(img_path)
        if img is None:
            return np.array([np.nan])

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)

        l = lab[:, :, 0] * (100.0 / 255.0)   # Scale L to [0, 100]
        a = lab[:, :, 1] - 128.0
        b = lab[:, :, 2] - 128.0

        # Chroma
        chroma = np.sqrt(a ** 2 + b ** 2)
        mean_chroma = np.mean(chroma)

        # Saturation (as ratio of chroma to luminance)
        saturation = chroma / (l + 1e-6)
        mean_sat = np.mean(saturation)

        # Contrast (standard deviation of luminance)
        contrast = np.std(l)

        # Empirical coefficients from Yang & Sowmya (2015)
        score = 0.4680 * mean_chroma + 0.2745 * contrast + 0.2575 * mean_sat
        return np.array([float(score)])

    except Exception:
        return np.array([np.nan])
