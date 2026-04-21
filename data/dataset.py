"""
dataset.py
==========
PyTorch Dataset and Lightning DataModule for C-Feat training.

Classes
-------
- PairedDataset    : Loads paired low-quality / ground-truth image directories.
- NUIDDataModule   : LightningDataModule wrapping PairedDataset for train/val.
- ImageDataModuleConfig : Dataclass for all data-loading hyper-parameters.
"""

import os
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import torch
import torchvision.transforms as T
from lightning import LightningDataModule
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset as TorchDataset
from torchvision.transforms import functional as TF


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PairedDataset(TorchDataset):
    """
    Paired image dataset for supervised underwater image enhancement training.

    Loads image pairs from two directories — a degraded (``low``) input
    directory and a reference (``gt``) ground-truth directory — and applies
    consistent spatial augmentations (random horizontal flip, random crop)
    so that both images remain aligned.

    Args:
        low_dir   : Path to the directory with degraded / low-quality images.
        gt_dir    : Path to the directory with ground-truth / reference images.
        transform : Optional torchvision transform applied to both images after
                    cropping (e.g., ToTensor + normalisation).
        crop_size : ``(H, W)`` crop size applied during training (default 256×256).

    Notes:
        - Files are matched by their sorted order; ensure filenames align.
        - Mismatched counts are handled by truncating to the shorter list.
        - Pairs that fail to load or crop are silently skipped via the
          custom ``collate_fn`` in the DataLoader.
    """

    def __init__(
        self,
        low_dir:   str,
        gt_dir:    str,
        transform: Optional[Callable] = None,
        crop_size: Tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        self.low_dir  = low_dir
        self.gt_dir   = gt_dir
        self.transform = transform
        self.crop_size = crop_size

        exts = ('.png', '.jpg', '.jpeg')
        try:
            low_files = sorted([f for f in os.listdir(low_dir) if f.lower().endswith(exts)])
            gt_files  = sorted([f for f in os.listdir(gt_dir)  if f.lower().endswith(exts)])
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Dataset directory not found: {exc}") from exc

        if len(low_files) != len(gt_files):
            n = min(len(low_files), len(gt_files))
            print(f"[PairedDataset] Warning: directory counts differ; using {n} pairs.")
            low_files = low_files[:n]
            gt_files  = gt_files[:n]

        if not low_files:
            raise ValueError(f"No images found in {low_dir}")

        self.low_files = low_files
        self.gt_files  = gt_files

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.low_files)

    def __getitem__(self, idx: int) -> Optional[Tuple[Tensor, Tensor]]:
        """
        Returns:
            Tuple of ``(low_tensor, gt_tensor)`` after augmentation and
            transform, or ``None`` if the pair cannot be loaded / cropped.
        """
        try:
            low_img = Image.open(os.path.join(self.low_dir, self.low_files[idx])).convert("RGB")
            gt_img  = Image.open(os.path.join(self.gt_dir,  self.gt_files[idx])).convert("RGB")
        except Exception as exc:
            print(f"[PairedDataset] Could not load pair {idx}: {exc}")
            return None

        # Align sizes if necessary
        if low_img.size != gt_img.size:
            try:
                low_img = low_img.resize(gt_img.size, Image.BICUBIC)
            except Exception:
                return None

        # Random horizontal flip (consistent across both images)
        if torch.rand(1).item() > 0.5:
            low_img = TF.hflip(low_img)
            gt_img  = TF.hflip(gt_img)

        # Random crop (resize first if image is smaller than target)
        w, h   = low_img.size
        ch, cw = self.crop_size
        if w < cw or h < ch:
            low_img = TF.resize(low_img, self.crop_size, interpolation=T.InterpolationMode.BICUBIC)
            gt_img  = TF.resize(gt_img,  self.crop_size, interpolation=T.InterpolationMode.BICUBIC)
            i, j, rh, rw = 0, 0, ch, cw
        else:
            i, j, rh, rw = T.RandomCrop.get_params(low_img, output_size=self.crop_size)

        try:
            low_img = TF.crop(low_img, i, j, rh, rw)
            gt_img  = TF.crop(gt_img,  i, j, rh, rw)
        except Exception:
            return None

        if self.transform:
            low_img = self.transform(low_img)
            gt_img  = self.transform(gt_img)

        return low_img, gt_img


# ---------------------------------------------------------------------------
# DataModule Config
# ---------------------------------------------------------------------------

@dataclass
class ImageDataModuleConfig:
    """
    Configuration for the NUID / SUIM data module.

    Attributes:
        train_low_dir          : Path to the training degraded images.
        train_gt_dir           : Path to the training ground-truth images.
        val_low_dir            : Path to the validation degraded images.
        val_gt_dir             : Path to the validation ground-truth images.
        image_size_crop        : ``(H, W)`` random crop size (default 256×256).
        batch_size             : Samples per mini-batch (default 16).
        num_workers            : DataLoader worker processes (default 8).
        pin_memory             : Pin CPU memory for faster GPU transfer (default True).
        persistent_workers     : Keep workers alive between epochs (default True).
    """
    train_low_dir:       str              = "data/SUIM/TRAIN/low"
    train_gt_dir:        str              = "data/SUIM/TRAIN/gt"
    val_low_dir:         str              = "data/SUIM/VAL/low"
    val_gt_dir:          str              = "data/SUIM/VAL/gt"
    image_size_crop:     Tuple[int, int]  = (256, 256)
    batch_size:          int              = 16
    num_workers:         int              = 8
    pin_memory:          bool             = True
    persistent_workers:  bool             = True


# ---------------------------------------------------------------------------
# LightningDataModule
# ---------------------------------------------------------------------------

def _skip_none_collate(batch):
    """Collate function that silently drops ``None`` items from the batch."""
    valid = [item for item in batch if item is not None]
    if not valid:
        return None
    return torch.utils.data.dataloader.default_collate(valid)


class NUIDDataModule(LightningDataModule):
    """
    LightningDataModule for paired underwater image datasets (NUID / SUIM).

    Wraps :class:`PairedDataset` for both training and validation splits.
    Images are scaled from ``[0, 1]`` to ``[-1, 1]`` during setup.

    Args:
        config : An :class:`ImageDataModuleConfig` instance.
    """

    def __init__(self, config: ImageDataModuleConfig) -> None:
        super().__init__()
        self.config = config
        self._train_ds: Optional[PairedDataset] = None
        self._val_ds:   Optional[PairedDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if self._train_ds is not None:
            return  # Already set up

        transform = T.Compose([
            T.ToTensor(),
            T.Lambda(lambda x: x * 2.0 - 1.0),   # Scale [0,1] → [-1,1]
        ])

        cfg = self.config
        for d in [cfg.train_low_dir, cfg.train_gt_dir]:
            if not os.path.isdir(d):
                raise FileNotFoundError(f"Required directory not found: {d}")

        self._train_ds = PairedDataset(
            low_dir=cfg.train_low_dir,
            gt_dir=cfg.train_gt_dir,
            transform=transform,
            crop_size=cfg.image_size_crop,
        )
        print(f"[DataModule] Training set: {len(self._train_ds)} pairs.")

        if os.path.isdir(cfg.val_low_dir) and os.path.isdir(cfg.val_gt_dir):
            self._val_ds = PairedDataset(
                low_dir=cfg.val_low_dir,
                gt_dir=cfg.val_gt_dir,
                transform=transform,
                crop_size=cfg.image_size_crop,
            )
            print(f"[DataModule] Validation set: {len(self._val_ds)} pairs.")
        else:
            print("[DataModule] Validation directories not found; skipping validation.")

    def _make_loader(self, dataset: TorchDataset, shuffle: bool) -> DataLoader:
        cfg = self.config
        return DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
            collate_fn=_skip_none_collate,
        )

    def train_dataloader(self) -> DataLoader:
        if self._train_ds is None:
            self.setup()
        return self._make_loader(self._train_ds, shuffle=True)

    def val_dataloader(self) -> Optional[DataLoader]:
        if self._train_ds is None:
            self.setup()
        if self._val_ds is None or len(self._val_ds) == 0:
            return DataLoader([], batch_size=self.config.batch_size)
        return self._make_loader(self._val_ds, shuffle=False)
