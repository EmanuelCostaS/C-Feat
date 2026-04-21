"""
train.py
========
Training entry point for C-Feat (ICPR 2026).

This script instantiates the model, data module, and Lightning trainer,
and launches training.  All key hyper-parameters are grouped into
structured dataclasses for clarity and reproducibility.

Usage
-----
    python train.py

To resume from a checkpoint:
    python train.py --resume path/to/checkpoint.ckpt

Dependencies
------------
    pip install -r requirements.txt
"""

import argparse
import math
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torchmetrics
import wandb
from lightning import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch import Tensor

import lpips

# --- Local imports ---
from data.dataset import ImageDataModuleConfig, NUIDDataModule
from losses.losses import lab_color_balance_loss
from models.cfeat import CFeatConfig, CFeatForConsistency

# Consistency training framework (must be in the project root or installed)
from improved_consistencyLAMBDA import (
    ImprovedConsistencyTraining,
    pseudo_huber_loss,
    update_ema_model_,
)

# Non-reference metrics (metrics_v2.py must be in the project root)
from metrics_v2 import getUIQM, calculate_niqe


# ============================================================
# Configuration Dataclasses
# ============================================================

@dataclass
class TrainingLossConfig:
    """
    Weights for the three training loss components.

    Attributes:
        w_l1        : Weight for the Pseudo-Huber (L1) fidelity loss.
        w_lpips     : Weight for the LPIPS perceptual sharpness loss.
        w_lab       : Weight for the L*a*b* colour-balance loss.
        ema_decay   : Exponential moving average decay for the EMA model.
        lr          : Peak learning rate.
        betas       : Adam optimiser beta parameters.
        lr_warmup_start_factor : Starting LR factor for linear warm-up.
        lr_warmup_iters        : Number of warm-up steps.
    """
    w_l1:                   float              = 1.00
    w_lpips:                float              = 0.82
    w_lab:                  float              = 1.10
    ema_decay:              float              = 0.99993
    lr:                     float              = 5e-5
    betas:                  Tuple[float, float] = (0.9, 0.995)
    lr_warmup_start_factor: float              = 1e-5
    lr_warmup_iters:        int                = 10_000


@dataclass
class TrainingConfig:
    """
    Top-level training configuration bundling all sub-configs.

    Attributes:
        data          : Dataset and DataLoader configuration.
        model         : Model architecture configuration.
        loss          : Loss weights and optimiser configuration.
        max_epochs    : Maximum number of training epochs.
        precision     : PyTorch Lightning precision string (e.g. '16-mixed').
        log_every_n   : Log every N training steps.
        val_every_n   : Run validation every N epochs.
        seed          : Global random seed for reproducibility.
        run_dir       : Root directory for saving checkpoints and logs.
        wandb_project : W&B project name (set to '' to disable W&B).
        wandb_entity  : W&B entity / organisation name.
    """
    data:          ImageDataModuleConfig = None  # type: ignore[assignment]
    model:         CFeatConfig           = None  # type: ignore[assignment]
    loss:          TrainingLossConfig    = None  # type: ignore[assignment]
    max_epochs:    int                   = 500
    precision:     str                   = "16-mixed"
    log_every_n:   int                   = 20
    val_every_n:   int                   = 1
    seed:          int                   = 42
    run_dir:       str                   = "training_runs"
    wandb_project: str                   = "cfeat-uie"
    wandb_entity:  str                   = ""

    def __post_init__(self) -> None:
        if self.data  is None: self.data  = ImageDataModuleConfig()
        if self.model is None: self.model = CFeatConfig()
        if self.loss  is None: self.loss  = TrainingLossConfig()


# ============================================================
# Lightning Module
# ============================================================

class LitCFeat(LightningModule):
    """
    PyTorch Lightning module for C-Feat consistency training.

    Training Loss
    -------------
    Three complementary terms are combined at each step:

    1. **Pseudo-Huber (L1) loss** — pixel-level fidelity between the
       predicted and target images.
    2. **LPIPS perceptual loss** — sharpness / high-frequency detail
       preservation via AlexNet features.
    3. **L*a*b* colour-balance loss** — penalises chrominance casts
       by minimising the mean squared a* and b* channel values.

    Validation Metrics
    ------------------
    - PSNR and SSIM (reference-based, via torchmetrics)
    - UIQM and UIConM (no-reference underwater quality, via metrics_v2)
    - NIQE (no-reference natural image quality, via metrics_v2)
    - Overall Score = (PSNR/30 + SSIM/0.95 + UIQM/3 + UIConM/1) − NIQE/4

    Args:
        consistency_training : An ``ImprovedConsistencyTraining`` instance.
        model                : The online CFeat model.
        ema_model            : The EMA (teacher) CFeat model.
        config               : A :class:`TrainingLossConfig` instance.
    """

    def __init__(
        self,
        consistency_training: ImprovedConsistencyTraining,
        model:     CFeatForConsistency,
        ema_model: CFeatForConsistency,
        config:    TrainingLossConfig,
    ) -> None:
        super().__init__()
        self.consistency_training = consistency_training
        self.model     = model
        self.ema_model = ema_model
        self.cfg       = config

        # Freeze EMA model
        for p in self.ema_model.parameters():
            p.requires_grad = False
        self.ema_model.eval()

        # LPIPS loss (AlexNet backbone)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.lpips_fn = lpips.LPIPS(net='alex').to(device)
        except Exception as exc:
            print(f"[LitCFeat] Warning: LPIPS could not be initialised: {exc}")
            self.lpips_fn = None

        # Validation metrics (data_range=1.0 because we convert to [0,1] first)
        self.val_psnr = torchmetrics.image.PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.val_ssim = torchmetrics.image.StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(
        self,
        batch: Union[Tensor, List[Tensor]],
        batch_idx: int,
    ) -> Optional[Tensor]:
        if not batch:
            return None

        low_imgs, gt_imgs = batch
        low_imgs = low_imgs.to(self.device)
        gt_imgs  = gt_imgs.to(self.device)

        # Estimate total steps for the consistency schedule
        total_steps = getattr(self.trainer, 'max_steps', None) or \
                      getattr(self.trainer, 'estimated_stepping_batches', 100_000) or 100_000

        try:
            output = self.consistency_training(
                model=self.model,
                x=gt_imgs,
                v=low_imgs,
                current_training_step=self.global_step,
                total_training_steps=total_steps,
            )
        except Exception as exc:
            print(f"[LitCFeat] Forward error: {exc}")
            return None

        # ---- Loss components ----
        loss_l1   = (pseudo_huber_loss(output.predicted, output.target) * output.loss_weights).mean()
        loss_lpips = torch.tensor(0.0, device=self.device)
        if self.lpips_fn is not None:
            loss_lpips = (self.lpips_fn(output.predicted, output.target) * output.loss_weights).mean()
        loss_lab  = lab_color_balance_loss(output.predicted) * output.loss_weights.mean()

        loss = (self.cfg.w_l1 * loss_l1
                + self.cfg.w_lpips * loss_lpips
                + self.cfg.w_lab   * loss_lab)

        if not math.isfinite(loss.item()):
            print(f"[LitCFeat] Non-finite loss ({loss.item()}); skipping step.")
            return None

        self.log_dict({
            "train/loss":       loss.item(),
            "train/loss_l1":    loss_l1.item(),
            "train/loss_lpips": loss_lpips.item(),
            "train/loss_lab":   loss_lab.item(),
            "train/num_timesteps": float(output.num_timesteps),
        }, prog_bar=True)

        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        """Update EMA model after each valid training step."""
        if outputs is not None and isinstance(outputs, Tensor) and torch.isfinite(outputs):
            update_ema_model_(self.model, self.ema_model, self.cfg.ema_decay)

    def configure_optimizers(self):
        opt = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.lr,
            betas=self.cfg.betas,
        )
        sched = torch.optim.lr_scheduler.LinearLR(
            opt,
            start_factor=self.cfg.lr_warmup_start_factor,
            total_iters=self.cfg.lr_warmup_iters,
        )
        return [opt], [{"scheduler": sched, "interval": "step"}]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validation_step(
        self,
        batch: Union[Tensor, List[Tensor]],
        batch_idx: int,
    ) -> Optional[Tensor]:
        if not batch:
            return None

        low_imgs, gt_imgs = batch
        low_imgs = low_imgs.to(self.device)
        gt_imgs  = gt_imgs.to(self.device)

        with torch.no_grad():
            predicted = self.model(x=None, noise_level=None, v=low_imgs, light_emb=None)
            pred_01   = (predicted.clamp(-1, 1) + 1) / 2   # → [0, 1]
            gt_01     = (gt_imgs.clamp(-1, 1)  + 1) / 2

        # ---- Reference metrics ----
        try:
            psnr = self.val_psnr(pred_01, gt_01).item()
        except Exception:
            psnr = 0.0
        try:
            ssim = self.val_ssim(pred_01, gt_01).item()
        except Exception:
            ssim = 0.0

        # ---- No-reference metrics ----
        uiqm_vals, uiconm_vals, niqe_vals = [], [], []
        for img_t in pred_01:
            img_np  = img_t.detach().cpu().permute(1, 2, 0).numpy()
            img_bgr = cv2.cvtColor((img_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            try:
                uiqm_v, _, _, uiconm_v = getUIQM(img_bgr)
            except Exception:
                uiqm_v, uiconm_v = np.nan, np.nan
            try:
                niqe_v = float(calculate_niqe(img_bgr, crop_border=0)[0])
            except Exception:
                niqe_v = np.nan
            uiqm_vals.append(uiqm_v)
            uiconm_vals.append(uiconm_v)
            niqe_vals.append(niqe_v)

        def _safe_mean(vals):
            valid = [v for v in vals if math.isfinite(v)]
            return float(np.mean(valid)) if valid else 0.0

        uiqm   = _safe_mean(uiqm_vals)
        uiconm = _safe_mean(uiconm_vals)
        niqe   = _safe_mean(niqe_vals)

        # ---- Overall composite score ----
        try:
            overall = (psnr / 30.0 + ssim / 0.95 + uiqm / 3.0 + uiconm / 1.0) - niqe / 4.0
            if not math.isfinite(overall):
                overall = -1.0
        except Exception:
            overall = -1.0

        log_kw = dict(prog_bar=True, sync_dist=True, on_step=False, on_epoch=True)
        self.log_dict({
            "val/psnr":          psnr,
            "val/ssim":          ssim,
            "val/uiqm":          uiqm,
            "val/uiconm":        uiconm,
            "val/niqe":          niqe,
            "val/overall_score": overall,
        }, **log_kw)

        return torch.tensor(overall)


# ============================================================
# Training Runner
# ============================================================

def build_trainer(config: TrainingConfig, run_dir: str, logger) -> Trainer:
    """Build a Lightning Trainer with standard C-Feat checkpointing callbacks."""
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        # Save every 50 epochs + last
        ModelCheckpoint(
            dirpath=run_dir,
            filename="epoch={epoch}-step={step}",
            save_top_k=-1,
            every_n_epochs=50,
            save_last=True,
        ),
        # Best UIQM
        ModelCheckpoint(
            dirpath=run_dir,
            filename="best-uiqm-{epoch}-{val/uiqm:.4f}",
            monitor="val/uiqm",
            mode="max",
            save_top_k=3,
        ),
        # Best NIQE (lower is better)
        ModelCheckpoint(
            dirpath=run_dir,
            filename="best-niqe-{epoch}-{val/niqe:.4f}",
            monitor="val/niqe",
            mode="min",
            save_top_k=3,
        ),
        # Best Overall Score
        ModelCheckpoint(
            dirpath=run_dir,
            filename="best-overall-{epoch}-score={val/overall_score:.3f}",
            monitor="val/overall_score",
            mode="max",
            save_top_k=3,
            auto_insert_metric_name=False,
        ),
    ]

    return Trainer(
        max_epochs=config.max_epochs,
        precision=config.precision,
        log_every_n_steps=config.log_every_n,
        check_val_every_n_epoch=config.val_every_n,
        logger=logger,
        callbacks=callbacks,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
    )


def run_training(config: TrainingConfig, resume_ckpt: Optional[str] = None) -> None:
    """
    Instantiate all components and launch training.

    Args:
        config      : A fully populated :class:`TrainingConfig`.
        resume_ckpt : Optional path to a ``.ckpt`` file to resume from.
    """
    seed_everything(config.seed)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir   = os.path.join(config.run_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    print(f"[C-Feat] Run directory: {run_dir}")

    # Logger
    logger = None
    if config.wandb_project:
        wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity or None,
            name=f"cfeat_{timestamp}",
        )
        logger = WandbLogger(project=config.wandb_project, save_dir=run_dir, log_model=False)

    # Model
    model     = CFeatForConsistency(config.model)
    ema_model = CFeatForConsistency(config.model)
    ema_model.load_state_dict(model.state_dict())

    lit_model = LitCFeat(
        consistency_training=ImprovedConsistencyTraining(final_timesteps=11),
        model=model,
        ema_model=ema_model,
        config=config.loss,
    )

    # Data
    dm = NUIDDataModule(config.data)

    # Trainer
    trainer = build_trainer(config, run_dir, logger)

    # Train
    try:
        trainer.fit(lit_model, datamodule=dm, ckpt_path=resume_ckpt)
    except Exception as exc:
        import traceback
        print(f"[C-Feat] Training error: {exc}")
        traceback.print_exc()

    # Save final weights
    if trainer.is_global_zero:
        final_path = os.path.join(run_dir, "cfeat_final")
        lit_model.model.save_pretrained(final_path)
        print(f"[C-Feat] Final model saved to {final_path}")

    if config.wandb_project:
        wandb.finish()


# ============================================================
# Entry Point
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train C-Feat for Underwater Image Enhancement.")
    parser.add_argument("--resume",        type=str, default=None,            help="Path to checkpoint to resume from.")
    parser.add_argument("--train_low",     type=str, default="data/SUIM/TRAIN/low",  help="Training low-quality images directory.")
    parser.add_argument("--train_gt",      type=str, default="data/SUIM/TRAIN/gt",   help="Training ground-truth images directory.")
    parser.add_argument("--val_low",       type=str, default="data/SUIM/VAL/low",    help="Validation low-quality images directory.")
    parser.add_argument("--val_gt",        type=str, default="data/SUIM/VAL/gt",     help="Validation ground-truth images directory.")
    parser.add_argument("--batch_size",    type=int, default=16)
    parser.add_argument("--max_epochs",    type=int, default=500)
    parser.add_argument("--lr",            type=float, default=5e-5)
    parser.add_argument("--run_dir",       type=str, default="training_runs",  help="Root directory for outputs.")
    parser.add_argument("--wandb_project", type=str, default="cfeat-uie",      help="W&B project name. Set to '' to disable.")
    parser.add_argument("--wandb_entity",  type=str, default="",               help="W&B entity/organisation.")
    parser.add_argument("--seed",          type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = TrainingConfig(
        data=ImageDataModuleConfig(
            train_low_dir=args.train_low,
            train_gt_dir=args.train_gt,
            val_low_dir=args.val_low,
            val_gt_dir=args.val_gt,
            batch_size=args.batch_size,
        ),
        model=CFeatConfig(dropout_p=0.05),
        loss=TrainingLossConfig(lr=args.lr),
        max_epochs=args.max_epochs,
        seed=args.seed,
        run_dir=args.run_dir,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )

    run_training(config, resume_ckpt=args.resume)


if __name__ == "__main__":
    main()
