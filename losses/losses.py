"""
losses.py
=========
Loss functions used during C-Feat training.

Functions
---------
- lab_color_balance_loss : L*a*b* colour-cast penalty for colour neutrality.

All other losses (Pseudo-Huber / L1, LPIPS) are accessed via the
``improved_consistencyLAMBDA`` and ``lpips`` packages respectively.
"""

import torch
from torch import Tensor


def lab_color_balance_loss(img: Tensor) -> Tensor:
    """
    Colour-cast penalty computed in the CIE L*a*b* colour space.

    Underwater images commonly exhibit strong greenish or bluish colour
    casts due to wavelength-dependent light attenuation.  This loss
    penalises non-neutral chrominance by computing the mean squared values
    of the normalised ``a*`` (red-green) and ``b*`` (blue-yellow) channels,
    encouraging the network to produce colour-balanced outputs.

    Normalisation
    -------------
    ``a*`` and ``b*`` lie in approximately ``[-128, 127]``.  They are
    divided by 128 before the MSE so that their gradient scale matches the
    L1 / Huber and LPIPS losses, preventing this term from dominating.

    Args:
        img : Predicted image tensor of shape ``(B, 3, H, W)`` in ``[-1, 1]``.

    Returns:
        Scalar loss tensor ``loss_a + loss_b``.

    Note:
        Requires the ``kornia`` package (``pip install kornia``).
    """
    try:
        import kornia
    except ImportError as exc:
        raise ImportError("kornia is required for lab_color_balance_loss. "
                          "Install it with: pip install kornia") from exc

    # Convert [-1,1] → [0,1] and clamp away exact zero (undefined in L*a*b*)
    img_01 = torch.clamp((img + 1.0) / 2.0, min=1e-6)

    try:
        img_lab = kornia.color.rgb_to_lab(img_01)
    except Exception as exc:
        print(f"[lab_color_balance_loss] L*a*b* conversion failed: {exc}")
        return torch.tensor(0.0, device=img.device)

    _, img_a, img_b = torch.chunk(img_lab, 3, dim=1)

    # Normalise to [-1, 1] before computing MSE
    img_a_norm = img_a / 128.0
    img_b_norm = img_b / 128.0

    loss = torch.mean(img_a_norm ** 2) + torch.mean(img_b_norm ** 2)
    return torch.nan_to_num(loss)
