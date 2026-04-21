"""
cfeat.py
========
C-Feat: A Compact Feature-Centric Network for Underwater Image Enhancement.

Published at ICPR 2026.
Authors: Emanuel C. Silva, Tatiana T. Schein, José D. G. Ramos,
         Felipe G. Oliveira, Paulo L. J. Drews-Jr.

This module defines the full C-Feat architecture, comprising:
  - conv_reflect         : Reflection-padded convolution helper.
  - SpecialConv          : Statistics-based dynamic feature modulation (SpecialConv).
  - ScaleAwareFeatureAggregation (GSAM) : Global-Scale Attention Module.
  - CFeat                : Main lightweight enhancement network.
  - CFeatForConsistency  : Consistency-training wrapper with save/load utilities.
  - CFeatConfig          : Dataclass for model hyper-parameters.
"""

import json
import os
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def conv_reflect(in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, bias: bool = True) -> nn.Sequential:
    """
    A standard convolution preceded by ReflectionPad2d so that spatial
    dimensions are preserved (same-padding) without introducing zero-border
    artifacts at image boundaries.

    Args:
        in_ch       : Number of input channels.
        out_ch      : Number of output channels.
        kernel_size : Convolution kernel size (default 3).
        stride      : Convolution stride (default 1).
        bias        : Whether to add a learnable bias (default True).

    Returns:
        nn.Sequential with (ReflectionPad2d → Conv2d).
    """
    pad = kernel_size // 2
    return nn.Sequential(
        nn.ReflectionPad2d(pad),
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=0, bias=bias)
    )


# ---------------------------------------------------------------------------
# SpecialConv — Statistics-Based Dynamic Feature Modulation
# ---------------------------------------------------------------------------

class SpecialConv(nn.Module):
    """
    A content-aware convolutional layer that dynamically modulates feature maps
    using global channel statistics (mean and standard deviation).

    Behaviour
    ---------
    For an input tensor ``x``:
      1. A standard reflection-padded convolution extracts ``features``.
      2. The global mean (``μ``) and standard deviation (``σ``) of ``x``
         are computed per channel across all spatial positions.
      3. Two attention gates are derived:
           - ``attn1``: from ``μ`` only (captures overall activation level).
           - ``attn2``: from the concatenation of ``μ`` and ``σ``
             (captures both mean and variability).
      4. The output is ``features ⊙ attn1 ⊙ attn2``.

    This design boosts salient local structures by conditioning on the
    holistic channel statistics before further processing, which is
    particularly effective in low-contrast underwater scenes.

    Args:
        in_channels  : Number of input channels.
        out_channels : Number of output channels.
        kernel_size  : Spatial kernel size (default 3).
        stride       : Convolution stride (default 1).
        padding      : ReflectionPad amount (default 1).
        bias         : Learnable bias flag (default True).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()

        self.conv = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=bias),
        )
        # Gate from mean only
        self.attn_mean = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0),
            nn.Sigmoid(),
        )
        # Gate from mean + std concatenated
        self.attn_mean_std = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 1, 1, 0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)

        b, c, h, w = x.shape
        mean = x.view(b, c, -1).mean(dim=2).view(b, c, 1, 1)
        std  = x.view(b, c, -1).std(dim=2).view(b, c, 1, 1)

        attn1 = self.attn_mean(mean)
        attn2 = self.attn_mean_std(torch.cat([mean, std], dim=1))

        return features * attn1 * attn2


# ---------------------------------------------------------------------------
# GSAM — Global-Scale Attention Module
# ---------------------------------------------------------------------------

class ScaleAwareFeatureAggregation(nn.Module):
    """
    Global-Scale Attention Module (GSAM) — dual-pathway attention for
    underwater feature enhancement.

    Pathway 1 — Coordinate-Aware Spatial Enhancement (GFA)
    -------------------------------------------------------
    Applies adaptive average pooling along the H and W axes independently,
    then learns channel-wise recalibration factors for each spatial position.
    This models the anisotropic light gradients common in underwater scenes.

    Pathway 2 — Scale-Aware Feature Aggregation (SAFA)
    ---------------------------------------------------
    Projects the full-resolution feature map (``x``) and a quarter-resolution
    context map (``quarter_scale_x``) into a shared 8-head attention space.
    Cross-scale affinity weights are computed, the aggregated feature is
    bicubic-upsampled back to the original resolution, and added to the
    spatially attended features.

    Output
    ------
    A tripartite residual summation:

        F_out = F_in + (F_GFA + F_SAFA)

    ensuring that base color information is preserved while enriched by
    spatially-refined and scale-consistent details.

    Args:
        channels : Number of feature channels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mult_scale_heads = 8

        # SAFA cross-scale projections
        self.query_conv1 = nn.Conv2d(channels, channels, kernel_size=7, stride=4)
        self.query_conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=2)
        self.key_conv    = nn.Conv2d(channels, channels, kernel_size=3, stride=2)

        # GFA spatial pooling arms
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.context_processor = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(channels // 8, channels, 1, bias=False)
        self.conv_w = nn.Conv2d(channels // 8, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, quarter_scale_x: torch.Tensor) -> torch.Tensor:
        orig_x = x

        # ---- Pathway 1: Coordinate-Aware Spatial Enhancement (GFA) ----
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        hw_cat      = torch.cat([x_h, x_w], dim=2)
        processed   = self.context_processor(hw_cat)
        x_h_p, x_w_p = torch.split(processed, [x_h.size(2), x_w.size(2)], dim=2)
        x_w_p       = x_w_p.permute(0, 1, 3, 2)
        attn_h      = self.sigmoid(self.conv_h(x_h_p))
        attn_w      = self.sigmoid(self.conv_w(x_w_p))
        gfa_out     = orig_x * attn_h * attn_w

        # ---- Pathway 2: Scale-Aware Feature Aggregation (SAFA) ----
        x_q = self.query_conv2(self.query_conv1(x))
        x_k = self.key_conv(quarter_scale_x)

        B, C, roi_h, roi_w = x_q.size()
        x_cat   = torch.cat([x_q[:, None], x_k[:, None]], dim=1)           # (B, 2, C, h, w)
        x_embed = x_cat.view(B, 2, self.mult_scale_heads, -1, roi_h, roi_w)

        target  = x_embed[:, [1]]
        scale   = (C / self.mult_scale_heads) ** 0.5
        weights = (x_embed * target).sum(dim=3, keepdim=True) / scale
        weights = weights.expand(-1, -1, -1, int(C / self.mult_scale_heads), -1, -1).contiguous()
        weights = weights.view(B, 2, C, roi_h, roi_w).softmax(dim=1)

        safa_out = (x_cat * weights).sum(dim=1)
        safa_out = F.interpolate(safa_out, size=orig_x.shape[-2:], mode='bicubic', align_corners=False)

        return orig_x + gfa_out + safa_out


# ---------------------------------------------------------------------------
# CFeat — Main Network
# ---------------------------------------------------------------------------

class CFeat(nn.Module):
    """
    C-Feat: Compact Feature-Centric Network for Underwater Image Enhancement.

    Architecture overview
    ---------------------
    Input image ``x`` is processed at three scales:
      - Full resolution
      - Quarter resolution  (stride-4 convolution)
      - Eighth resolution   (stride-2 convolution on the quarter)

    Each scale passes through a **shared** 7-layer encoder (U-FEN) with
    dense skip connections, producing scale-invariant multi-resolution
    features. The full- and quarter-scale features are fused by the GSAM,
    and the eighth-scale features are concatenated and decoded.

    The final feature tensor is fed to three parallel heads:
      1. **Physics (Dehazing) Head** — estimates a transmission map ``t``
         and atmospheric light ``A``, then applies the physical dehazing
         model:  ``J = (I − A) / t + A``.
      2. **Residual Enhancement Head** — predicts an additive colour residual.
      3. **Gating Head** — learns a per-pixel gate ``g ∈ [0,1]`` to blend
         the two reconstructions adaptively (Gated Restoration Head, GRH):
         ``output = g · J_dehaze + (1 − g) · J_residual``.

    Args:
        in_channels : Number of input image channels (default 3 for RGB).
        dropout_p   : Dropout probability applied before the output heads
                      (default 0.05; set to 0.0 at inference).
    """

    def __init__(self, in_channels: int = 3, dropout_p: float = 0.05) -> None:
        super().__init__()

        INT_CH, OUT_CH = 32, 24
        self.relu = nn.ReLU(inplace=True)

        # ---- Shared encoder (U-FEN) ----
        self.e_conv1 = SpecialConv(in_channels, INT_CH, 3, 1, 1)
        self.e_conv2 = conv_reflect(INT_CH,       INT_CH)
        self.e_conv3 = conv_reflect(INT_CH,       INT_CH)
        self.e_conv4 = conv_reflect(INT_CH,       INT_CH)
        self.e_conv5 = conv_reflect(INT_CH * 2,   INT_CH)   # dense cat from layers 3+4
        self.e_conv6 = conv_reflect(INT_CH * 2,   INT_CH)   # dense cat from layers 2+5
        self.e_conv7 = conv_reflect(INT_CH * 2,   OUT_CH)   # dense cat from layers 1+6

        # Decoder fusion (full + eighth scale)
        self.ue_conv8 = conv_reflect(OUT_CH * 2, INT_CH)

        # ---- Multi-scale downsampling ----
        self.quarter_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, in_channels, 7, stride=4, padding=0),
        )
        self.hexa_conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=0),
        )

        # ---- GSAM ----
        self.gsam = ScaleAwareFeatureAggregation(channels=OUT_CH)

        # ---- Final feature refinement ----
        self.final_special_conv = SpecialConv(INT_CH, INT_CH, 3, 1, 1)
        self.dropout = nn.Dropout(dropout_p)

        # Transmission and dehazing limits
        self.min_transmission = 0.1
        self.max_transmission = 1.0

        # ---- Head 1: Physics Dehazing ----
        self.dehaze_t_head = nn.Sequential(
            nn.Conv2d(INT_CH, 1, 3, 1, 1),
            nn.Sigmoid(),
        )
        self.dehaze_A_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(INT_CH, INT_CH, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(INT_CH, 3, 1),
            nn.Tanh(),
        )

        # ---- Head 2: Residual Enhancement ----
        self.residual_head = nn.Sequential(
            nn.Conv2d(INT_CH, 3, 3, 1, 1),
            nn.Tanh(),
        )

        # ---- Head 3: Adaptive Gating (GRH) ----
        self.gating_head_conv    = nn.Conv2d(INT_CH, 1, 3, 1, 1)
        self.gating_head_sigmoid = nn.Sigmoid()

    # ------------------------------------------------------------------
    def _encode(self, x: torch.Tensor):
        """Run the shared 7-layer encoder (U-FEN) with dense skip connections."""
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        x7 = self.relu(self.e_conv7(torch.cat([x1, x6], dim=1)))
        return x7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : Input image tensor of shape (B, 3, H, W) in [-1, 1].

        Returns:
            Enhanced image tensor of shape (B, 3, H, W), clamped to [-1, 1].
        """
        original_x = x

        # Multi-scale inputs
        quarter_x = self.quarter_conv(x)
        hexa_x    = self.hexa_conv(quarter_x)

        # Encode all three scales with shared weights
        x7 = self._encode(x)
        q7 = self._encode(quarter_x)
        h7 = self._encode(hexa_x)

        # GSAM fuses full- and quarter-scale features
        x7 = self.gsam(x7, q7)

        # Align eighth-scale features to full resolution
        if h7.shape[-2:] != x7.shape[-2:]:
            h7 = F.interpolate(h7, size=x7.shape[-2:], mode='bicubic', align_corners=False)

        # Decoder
        x8       = self.relu(self.ue_conv8(torch.cat([x7, h7], dim=1)))
        features = self.dropout(self.relu(self.final_special_conv(x8)))

        # ---- Head 1: Physics Dehazing ----
        t_raw = self.dehaze_t_head(features)
        t     = self.min_transmission + t_raw * (self.max_transmission - self.min_transmission)
        A     = self.dehaze_A_head(features)
        dehazed = (original_x - A) / (t + 1e-6) + A

        # ---- Head 2: Residual Enhancement ----
        residual         = self.residual_head(features)
        residual_enhanced = original_x + residual

        # ---- Head 3: Gated Restoration Head (GRH) ----
        gate   = self.gating_head_sigmoid(self.gating_head_conv(features))
        output = gate * dehazed + (1 - gate) * residual_enhanced

        return torch.clamp(output, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Consistency-Training Wrapper
# ---------------------------------------------------------------------------

@dataclass
class CFeatConfig:
    """
    Hyper-parameters for the CFeat model.

    Attributes:
        channels   : Number of input/output image channels (default 3).
        dropout_p  : Dropout probability (default 0.05; use 0.0 at inference).
    """
    channels:   int   = 3
    dropout_p:  float = 0.05


class CFeatForConsistency(nn.Module):
    """
    Thin wrapper around CFeat that provides:
      - A forward signature compatible with the ``ImprovedConsistencyTraining``
        framework (accepting ``x``, ``noise_level``, ``v``, and ``light_emb``).
      - ``save_pretrained`` / ``from_pretrained`` utilities for checkpoint
        serialization.

    Note: During training, only the conditional image ``v`` (the synthesized
    low-light input) is passed into CFeat.  The other arguments (``x``,
    ``noise_level``, ``light_emb``) are framework artefacts kept for API
    compatibility.

    Args:
        config : A :class:`CFeatConfig` instance.
    """

    def __init__(self, config: CFeatConfig) -> None:
        super().__init__()
        self.config = config
        self.cfeat  = CFeat(
            in_channels=config.channels,
            dropout_p=config.dropout_p,
        )

    def forward(
        self,
        x:           torch.Tensor,
        noise_level: torch.Tensor,
        v:           torch.Tensor,
        light_emb:   torch.Tensor,
    ) -> torch.Tensor:
        """Consistency-training forward: enhances the conditional image ``v``."""
        return self.cfeat(v)

    def save_pretrained(self, save_path: str) -> None:
        """
        Save model weights and config to ``save_path``.

        Creates the directory if it does not exist and writes:
          - ``config.json`` — serialized :class:`CFeatConfig`.
          - ``model.pt``    — ``state_dict`` of this module.

        Args:
            save_path : Target directory.
        """
        os.makedirs(save_path, exist_ok=True)
        config_path = os.path.join(save_path, "config.json")
        weights_path = os.path.join(save_path, "model.pt")
        with open(config_path, "w") as f:
            json.dump(asdict(self.config), f, indent=2)
        torch.save(self.state_dict(), weights_path)
        print(f"Model saved to {save_path}")

    @classmethod
    def from_pretrained(cls, load_path: str) -> "CFeatForConsistency":
        """
        Load a model from a directory created by ``save_pretrained``.

        Args:
            load_path : Directory containing ``config.json`` and ``model.pt``.

        Returns:
            A :class:`CFeatForConsistency` with weights loaded on CPU.
        """
        config_path  = os.path.join(load_path, "config.json")
        weights_path = os.path.join(load_path, "model.pt")
        with open(config_path) as f:
            config = CFeatConfig(**json.load(f))
        model = cls(config)
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
        print(f"Model loaded from {load_path}")
        return model
