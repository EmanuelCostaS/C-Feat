"""
train.py
========
Training entry point for C-Feat (ICPR 2026).
"""

import argparse
import json
import os
import sys
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable, List, Optional, Tuple, Union
import math

import cv2
import numpy as np
from PIL import Image
from torch import Tensor

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF
import torchvision.transforms as T
from lightning import LightningDataModule, LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader, Dataset as TorchDataset
import lpips
import wandb
import torchmetrics
import kornia

from improved_consistencyLAMBDA import (
    ImprovedConsistencyTraining,
    pseudo_huber_loss,
    update_ema_model_,
)

try:
    import metrics_v2
    from metrics_v2 import getUIQM, calculate_niqe
except ImportError:
    print("CRITICAL: 'metrics_v2.py' not found in the project root.")
    raise

# ============================================================
# Runtime Initialization
# ============================================================

def setup_niqe_params():
    target_file = 'niqe_pris_params.npz'
    if os.path.exists(target_file):
        return
    
    search_roots = [os.path.dirname(os.path.abspath(__file__))]
    if 'metrics_v2' in sys.modules and hasattr(metrics_v2, '__file__'):
        search_roots.append(os.path.dirname(os.path.abspath(metrics_v2.__file__)))
    
    for r in search_roots:
        curr = r
        for _ in range(5):
            potential_path = os.path.join(curr, target_file)
            if os.path.exists(potential_path):
                try:
                    shutil.copy2(potential_path, target_file)
                    return
                except Exception:
                    pass
            parent = os.path.dirname(curr)
            if parent == curr: break
            curr = parent

setup_niqe_params()

# ===================================================================
# PART 1: AQUAFEATPLUS MODEL DEFINITION (CORRECTED)
# ===================================================================

def conv_reflect(in_ch, out_ch, kernel_size=3, stride=1, bias=True):
    pad = kernel_size // 2
    return nn.Sequential(
        nn.ReflectionPad2d(pad),
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=0, bias=bias)
    )

class SpecialConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, bias=True):
        super(SpecialConv, self).__init__()
        
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=bias)
        )
        
        self.attn_mean = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, 1, 0), nn.Sigmoid())
        self.attn_mean_std = nn.Sequential(nn.Conv2d(in_channels * 2, out_channels, 1, 1, 0), nn.Sigmoid())

    def forward(self, x):
        features = self.conv(x)
        b, c, h, w = x.shape
        mean = torch.mean(x.view(b, c, -1), dim=2).view(b, c, 1, 1)
        std = torch.std(x.view(b, c, -1), dim=2).view(b, c, 1, 1)
            
        attn1 = self.attn_mean(mean)
        mean_std_cat = torch.cat([mean, std], dim=1)
        attn2 = self.attn_mean_std(mean_std_cat)
        
        enhanced_features = features * attn1 * attn2
        return enhanced_features

class ScaleAwareFeatureAggregation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mult_scale_heads = 8
        self.query_conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=7, stride=4)
        self.query_conv2 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, stride=2)
        self.key_conv = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, stride=2)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.context_processor = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1, padding=0, bias=False),
            nn.ReLU(inplace=True))
        self.conv_h = nn.Conv2d(channels // 8, channels, 1, bias=False)
        self.conv_w = nn.Conv2d(channels // 8, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, quarter_scale_x):
        orig_x = x

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        hw_cat = torch.cat([x_h, x_w], dim=2)
        processed_hw = self.context_processor(hw_cat)
        x_h_processed, x_w_processed = torch.split(processed_hw, [x_h.size(2), x_w.size(2)], dim=2)
        x_w_processed = x_w_processed.permute(0, 1, 3, 2)
        attention_h = self.sigmoid(self.conv_h(x_h_processed))
        attention_w = self.sigmoid(self.conv_w(x_w_processed))
        global_attended_feature = orig_x * attention_w * attention_h

        x_q = self.query_conv1(x)
        x_q = self.query_conv2(x_q)
        x_k = self.key_conv(quarter_scale_x)
        batch_size, C, roi_h, roi_w = x_q.size()
        x_cat = torch.cat((
            x_q.view(batch_size, 1, C, roi_h, roi_w), 
            x_k.view(batch_size, 1, C, roi_h, roi_w)
        ), dim=1)
        batch_size, img_n, _, roi_h, roi_w = x_cat.size()
        x_embed = x_cat.view(batch_size, img_n, self.mult_scale_heads, -1, roi_h, roi_w)
        target_x_embed = x_embed[:, [1]]
        ada_weights = (x_embed * target_x_embed).sum(dim=3, keepdim=True) / ((C / self.mult_scale_heads)**0.5)
        ada_weights = ada_weights.expand(-1, -1, -1, int(C / self.mult_scale_heads), -1, -1).contiguous()
        ada_weights = ada_weights.view(batch_size, img_n, C, roi_h, roi_w).softmax(dim=1)
        aggregated_feature = (x_cat * ada_weights).sum(dim=1)
        
        aggregated_feature = F.interpolate(aggregated_feature, size=orig_x.shape[-2:], mode='bicubic', align_corners=False)

        total_enhancement = aggregated_feature + global_attended_feature
        aggregated_enhanced_representation = orig_x + total_enhancement
        
        return aggregated_enhanced_representation

class AquaFeatPlus(nn.Module):
    def __init__(self, in_channels=3, dropout_p=0.05):
        super(AquaFeatPlus, self).__init__()
        int_out_channels, out_channels = 32, 24
        self.relu = nn.ReLU(inplace=True)
        
        self.e_conv1 = SpecialConv(in_channels, int_out_channels, 3, 1, 1, bias=True)
        self.e_conv2 = conv_reflect(int_out_channels, int_out_channels, kernel_size=3, stride=1, bias=True)
        self.e_conv3 = conv_reflect(int_out_channels, int_out_channels, kernel_size=3, stride=1, bias=True)
        self.e_conv4 = conv_reflect(int_out_channels, int_out_channels, kernel_size=3, stride=1, bias=True)
        self.e_conv5 = conv_reflect(int_out_channels * 2, int_out_channels, kernel_size=3, stride=1, bias=True)
        self.e_conv6 = conv_reflect(int_out_channels * 2, int_out_channels, kernel_size=3, stride=1, bias=True)
        self.e_conv7 = conv_reflect(int_out_channels * 2, out_channels, kernel_size=3, stride=1, bias=True)
        self.ue_conv8 = conv_reflect(out_channels * 2, int_out_channels, kernel_size=3, stride=1, bias=True)

        self.quarter_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, in_channels, 7, 4, padding=0)
        )
        self.hexa_conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3, 2, padding=0)
        )
        
        self.scale_aware_aggregation = ScaleAwareFeatureAggregation(channels=out_channels)
        
        self.min_transmission = 0.1
        self.max_transmission = 1.0
        
        self.final_special_conv = SpecialConv(int_out_channels, int_out_channels, 3, 1, 1, bias=True)
        self.dropout = nn.Dropout(dropout_p)

        self.dehaze_t_head = nn.Sequential(
            nn.Conv2d(int_out_channels, 1, 3, 1, 1, bias=True),
            nn.Sigmoid()
        )
        self.dehaze_A_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(int_out_channels, int_out_channels, 1, 1, 0),
            nn.ReLU(True),
            nn.Conv2d(int_out_channels, 3, 1, 1, 0),
            nn.Tanh()
        )

        self.residual_head = nn.Sequential(
            nn.Conv2d(int_out_channels, 3, 3, 1, 1, bias=True),
            nn.Tanh()
        )
        
        self.gating_head_conv = nn.Conv2d(int_out_channels, 1, 3, 1, 1, bias=True)
        self.gating_head_sigmoid = nn.Sigmoid()

    def forward(self, x):
        original_x = x
        
        quarter_scale_x = self.quarter_conv(x); 
        hexa_scale_x = self.hexa_conv(quarter_scale_x)
        
        x1=self.relu(self.e_conv1(x)); q1=self.relu(self.e_conv1(quarter_scale_x)); h1=self.relu(self.e_conv1(hexa_scale_x))
        x2=self.relu(self.e_conv2(x1)); q2=self.relu(self.e_conv2(q1)); h2=self.relu(self.e_conv2(h1))
        x3=self.relu(self.e_conv3(x2)); q3=self.relu(self.e_conv3(q2)); h3=self.relu(self.e_conv3(h2))
        x4=self.relu(self.e_conv4(x3)); q4=self.relu(self.e_conv4(q3)); h4=self.relu(self.e_conv4(h3))
        x5=self.relu(self.e_conv5(torch.cat([x3,x4],1))); q5=self.relu(self.e_conv5(torch.cat([q3,q4],1))); h5=self.relu(self.e_conv5(torch.cat([h3,h4],1)))
        x6=self.relu(self.e_conv6(torch.cat([x2,x5],1))); q6=self.relu(self.e_conv6(torch.cat([q2,q5],1))); h6=self.relu(self.e_conv6(torch.cat([h2,h5],1)))
        x7=self.relu(self.e_conv7(torch.cat([x1,x6],1))); q7=self.relu(self.e_conv7(torch.cat([q1,q6],1))); h7=self.relu(self.e_conv7(torch.cat([h1,h6],1)))
        
        x7 = self.scale_aware_aggregation(x7, q7)
        
        if h7.shape[-2:] != x7.shape[-2:]: 
            h7 = F.interpolate(h7, size=x7.shape[-2:], mode='bicubic', align_corners=False)
            
        x8 = self.relu(self.ue_conv8(torch.cat([x7, h7], 1))) 
        
        features_before_heads = self.relu(self.final_special_conv(x8))
        final_features = self.dropout(features_before_heads)

        transmission_map_raw = self.dehaze_t_head(final_features)
        transmission_map = self.min_transmission + transmission_map_raw * (self.max_transmission - self.min_transmission)
        atmospheric_light = self.dehaze_A_head(final_features)
        
        dehazed_image = (original_x - atmospheric_light) / (transmission_map + 1e-6) + atmospheric_light

        residual = self.residual_head(final_features)
        residual_enhanced_image = original_x + residual

        gate_logits = self.gating_head_conv(final_features)
        gate = self.gating_head_sigmoid(gate_logits) 

        final_image = gate * dehazed_image + (1 - gate) * residual_enhanced_image
        
        return torch.clamp(final_image, -1, 1)

@dataclass
class AquaFeatPlusConfig:
    channels: int = 3
    dropout_p: float = 0.05
    
class AquaFeatPlusForConsistency(nn.Module):
    def __init__(self, config: AquaFeatPlusConfig) -> None:
        super().__init__()
        self.config = config
        self.aqua_feat_plus = AquaFeatPlus(
            in_channels=config.channels,
            dropout_p=config.dropout_p
        )

    def forward(self, x: torch.Tensor, noise_level: torch.Tensor, v: torch.Tensor, light_emb: torch.Tensor) -> torch.Tensor:
        return self.aqua_feat_plus(v) 

    def save_pretrained(self, pretrained_path: str) -> None:
        os.makedirs(pretrained_path, exist_ok=True)
        with open(os.path.join(pretrained_path, "config.json"), mode="w") as f:
            json.dump(asdict(self.config), f)
        torch.save(self.state_dict(), os.path.join(pretrained_path, "model.pt"))

    @classmethod
    def from_pretrained(cls, pretrained_path: str) -> "AquaFeatPlusForConsistency":
        with open(os.path.join(pretrained_path, "config.json"), mode="r") as f:
            config_dict = json.load(f)
        config = AquaFeatPlusConfig(**config_dict)
        model = cls(config)
        state_dict = torch.load(
            os.path.join(pretrained_path, "model.pt"), map_location=torch.device("cpu")
        )
        model.load_state_dict(state_dict)
        return model

UNet = AquaFeatPlusForConsistency
UNetConfig = AquaFeatPlusConfig

# ===================================================================
# PART 2: DATA LOADING & LIGHTNING DATA MODULE
# ===================================================================
class PairedDataset(TorchDataset):
    def __init__(
        self,
        IHC_dir: str,  
        HE_dir: str,   
        transform: Optional[Callable] = None,
        crop_size: Tuple[int, int] = (256, 256),
    ):
        self.HE_dir = HE_dir
        self.IHC_dir = IHC_dir
        try:
            self.HE_images = sorted([f for f in os.listdir(HE_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            self.IHC_images = sorted([f for f in os.listdir(IHC_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        except FileNotFoundError as e:
            print(f"Error: Dataset directory not found: {e}")
            raise e

        if len(self.HE_images) != len(self.IHC_images):
            print(f"Warning: Mismatched number of images in {HE_dir} ({len(self.HE_images)}) and {IHC_dir} ({len(self.IHC_images)})")
            min_len = min(len(self.HE_images), len(self.IHC_images))
            self.HE_images = self.HE_images[:min_len]
            self.IHC_images = self.IHC_images[:min_len]
            print(f"Using {min_len} image pairs.")

        if not self.HE_images:
            raise ValueError(f"No valid image files found in {HE_dir} or {IHC_dir}")

        self.transform = transform
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.HE_images)

    def __getitem__(self, index: int) -> Optional[Tuple[Tensor, Tensor]]:
        if index >= len(self.HE_images):
            return None

        HE_path = os.path.join(self.HE_dir, self.HE_images[index])
        IHC_path = os.path.join(self.IHC_dir, self.IHC_images[index])

        try:
            HE_image = Image.open(HE_path).convert("RGB")
            IHC_image = Image.open(IHC_path).convert("RGB")
        except Exception as e:
            print(f"Error opening image pair at index {index}: {e}")
            return None

        if HE_image.size != IHC_image.size:
            try:
                HE_image = HE_image.resize(IHC_image.size, Image.BICUBIC)
            except Exception as e:
                print(f"  Resize failed: {e}. Skipping pair.")
                return None
        
        if torch.rand(1).item() > 0.5:
            HE_image = TF.hflip(HE_image)
            IHC_image = TF.hflip(IHC_image)

        img_w, img_h = HE_image.size
        crop_h, crop_w = self.crop_size
        if img_w < crop_w or img_h < crop_h:
            try:
                HE_image = TF.resize(HE_image, self.crop_size, interpolation=T.InterpolationMode.BICUBIC)
                IHC_image = TF.resize(IHC_image, self.crop_size, interpolation=T.InterpolationMode.BICUBIC)
                i, j, h, w = 0, 0, crop_h, crop_w
            except Exception as e:
                return None
        else:
            i, j, h, w = T.RandomCrop.get_params(HE_image, output_size=self.crop_size)

        try:
            HE_image = TF.crop(HE_image, i, j, h, w)
            IHC_image = TF.crop(IHC_image, i, j, h, w)
        except Exception as e:
            return None

        if self.transform:
            HE_image = self.transform(HE_image)
            IHC_image = self.transform(IHC_image)

        return HE_image, IHC_image

@dataclass
class ImageDataModuleConfig:
    data_dir: str = "data/SUIM"
    image_size_crop: Tuple[int, int] = (256, 256)
    batch_size: int = 16
    num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True

class NUIDDataModule(LightningDataModule):
    def __init__(self, config: ImageDataModuleConfig) -> None:
        super().__init__()
        self.config = config
        self.train_dataset = None
        self.val_dataset = None

    def setup(self, stage: str = None) -> None:
        if self.train_dataset is not None:
            return

        self.transform = T.Compose([
            T.ToTensor(),
            T.Lambda(lambda x: (x * 2) - 1), 
        ])

        train_he_dir = os.path.join(self.config.data_dir, "TRAIN/low")
        train_ihc_dir = os.path.join(self.config.data_dir, "TRAIN/gt")
        val_he_dir = os.path.join(self.config.data_dir, "VAL/low")
        val_ihc_dir = os.path.join(self.config.data_dir, "VAL/gt")

        for d in [train_he_dir, train_ihc_dir]:
            if not os.path.isdir(d):
                raise FileNotFoundError(f"Required dataset directory not found: {d}")

        self.train_dataset = PairedDataset(
            IHC_dir=train_ihc_dir, HE_dir=train_he_dir,
            transform=self.transform, crop_size=self.config.image_size_crop,
        )

        if os.path.isdir(val_he_dir) and os.path.isdir(val_ihc_dir):
            self.val_dataset = PairedDataset(
                IHC_dir=val_ihc_dir, HE_dir=val_he_dir,
                transform=self.transform, crop_size=self.config.image_size_crop,
            )
        else:
            self.val_dataset = None

        print(f"Train dataset size: {len(self.train_dataset)}")
        if self.val_dataset: print(f"Validation dataset size: {len(self.val_dataset)}")

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup()
        return DataLoader(
            self.train_dataset, batch_size=self.config.batch_size, shuffle=True,
            num_workers=self.config.num_workers, pin_memory=self.config.pin_memory,
            persistent_workers=self.config.persistent_workers and self.config.num_workers > 0,
            collate_fn=lambda batch: torch.utils.data.dataloader.default_collate([item for item in batch if item is not None])
        )

    def val_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup()
        if not self.val_dataset or len(self.val_dataset) == 0:
            return DataLoader([], batch_size=self.config.batch_size)
        return DataLoader(
            self.val_dataset, batch_size=self.config.batch_size, shuffle=False,
            num_workers=self.config.num_workers, pin_memory=self.config.pin_memory,
            persistent_workers=self.config.persistent_workers and self.config.num_workers > 0,
            collate_fn=lambda batch: torch.utils.data.dataloader.default_collate([item for item in batch if item is not None])
        )

# ===================================================================
# PART 3: LIGHTNING MODULE (FINAL VERSION)
# ===================================================================

@dataclass
class LitImprovedConsistencyModelConfig:
    ema_decay_rate: float = 0.99993
    lr: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.995)
    lr_scheduler_start_factor: float = 1e-5
    lr_scheduler_iters: int = 10_000
    
    w_l1: float = 1.0       
    w_lpips: float = 0.82    
    w_lab_balance: float = 1.1  

class LitImprovedConsistencyModel(LightningModule):
    def __init__(
        self,
        consistency_training: ImprovedConsistencyTraining,
        model: UNet,
        ema_model: UNet,
        config: LitImprovedConsistencyModelConfig,
    ) -> None:
        super().__init__()
        self.consistency_training = consistency_training
        self.model = model
        self.ema_model = ema_model
        self.config = config

        for param in self.ema_model.parameters(): param.requires_grad = False
        self.ema_model.eval()

        self.gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.loss_fn_alex = lpips.LPIPS(net='alex').to(self.gpu_device)
        except Exception as e:
            print(f"Warning: Could not initialize LPIPS loss: {e}.")
            self.loss_fn_alex = None

        self.val_psnr = torchmetrics.image.PeakSignalNoiseRatio(data_range=1.0).to(self.gpu_device)
        self.val_ssim = torchmetrics.image.StructuralSimilarityIndexMeasure(data_range=1.0).to(self.gpu_device)

    def lab_color_balance_loss(self, img: Tensor) -> Tensor:
        img_0_1 = (img + 1.0) / 2.0
        img_0_1 = torch.clamp(img_0_1, min=1e-6)
        
        try:
            img_lab = kornia.color.rgb_to_lab(img_0_1)
        except Exception as e:
            print(f"Error during L*a*b* conversion: {e}")
            return torch.tensor(0.0, device=img.device)

        _, img_a, img_b = torch.chunk(img_lab, 3, dim=1)
        
        img_a_norm = img_a / 128.0
        img_b_norm = img_b / 128.0
        
        loss_a = torch.mean(torch.pow(img_a_norm, 2))
        loss_b = torch.mean(torch.pow(img_b_norm, 2))
        
        loss = loss_a + loss_b
        
        return torch.nan_to_num(loss)

    def training_step(self, batch: Union[Tensor, List[Tensor]], batch_idx: int) -> Optional[Tensor]:
        if not batch: return None
        HE_images, IHC_images = batch
        HE_images, IHC_images = HE_images.to(self.device), IHC_images.to(self.device)

        total_steps = 100000
        if hasattr(self, 'trainer') and self.trainer:
            if self.trainer.max_steps and self.trainer.max_steps > 0:
                total_steps = self.trainer.max_steps
            elif hasattr(self.trainer, 'estimated_stepping_batches') and self.trainer.estimated_stepping_batches:
                total_steps = self.trainer.estimated_stepping_batches

        try:
            output = self.consistency_training(
                model=self.model, x=IHC_images, v=HE_images,
                current_training_step=self.global_step, total_training_steps=total_steps,
            )
            
            loss_l1 = (pseudo_huber_loss(output.predicted, output.target) * output.loss_weights).mean()

            loss_lpips = torch.tensor(0.0, device=self.device)
            if self.loss_fn_alex is not None:
                loss_lpips = (self.loss_fn_alex(output.predicted, output.target) * output.loss_weights).mean()

            loss_lab_balance = self.lab_color_balance_loss(output.predicted) * output.loss_weights.mean()

            loss = (self.config.w_l1 * loss_l1) + \
                   (self.config.w_lpips * loss_lpips) + \
                   (self.config.w_lab_balance * loss_lab_balance)

        except Exception as e:
            print(f"Error during training forward pass: {e}")
            return None

        log_loss = loss.item() if isinstance(loss, torch.Tensor) else 0.0
        if not math.isfinite(log_loss):
            print(f"Warning: Non-finite loss detected ({log_loss}). Skipping.")
            return None

        self.log_dict({
            "train_loss": log_loss,
            "train_loss_l1": loss_l1.item(),
            "train_loss_lpips": loss_lpips.item(),
            "train_loss_lab": loss_lab_balance.item(),
            "num_timesteps": output.num_timesteps
        }, prog_bar=True)
        
        self.log("epoch", float(self.current_epoch), on_step=False, on_epoch=True)
        return loss

    def on_train_batch_end(self, outputs: Optional[torch.Tensor], batch: Any, batch_idx: int) -> None:
        if outputs is not None and isinstance(outputs, torch.Tensor) and torch.isfinite(outputs):
            update_ema_model_(self.model, self.ema_model, self.config.ema_decay_rate)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.config.lr, betas=self.config.betas)
        sched = torch.optim.lr_scheduler.LinearLR(opt,
            start_factor=self.config.lr_scheduler_start_factor, total_iters=self.config.lr_scheduler_iters)
        return [opt], [{"scheduler": sched, "interval": "step"}]

    def validation_step(self, batch: Union[Tensor, List[Tensor]], batch_idx: int) -> Optional[Tensor]:
        if not batch: return None
        
        HE_images, IHC_images = batch
        HE_images = HE_images.to(self.device)
        IHC_images = IHC_images.to(self.device)

        with torch.no_grad():
            predicted = self.ema_model(x=None, noise_level=None, v=HE_images, light_emb=None)
            predicted_processed = (predicted.clamp(-1, 1) + 1) / 2 
            gt_processed = (IHC_images.clamp(-1, 1) + 1) / 2       

            try:
                mean_psnr = self.val_psnr(predicted_processed, gt_processed).item()
            except Exception:
                mean_psnr = np.nan
            try:
                mean_ssim = self.val_ssim(predicted_processed, gt_processed).item()
            except Exception:
                mean_ssim = np.nan

            batch_uiqm, batch_uiconm, batch_niqe = [], [], []
            global_npz_dir = os.getcwd() if os.path.exists('niqe_pris_params.npz') else None
            
            for img_tensor in predicted_processed:
                try:
                    img_np_rgb = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
                    img_255_bgr = cv2.cvtColor((img_np_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    
                    try: 
                        uiqm_v, _, _, uiconm_v = getUIQM(img_255_bgr)
                    except Exception: 
                        uiqm_v, uiconm_v = np.nan, np.nan
                        
                    orig_cwd = os.getcwd()
                    try: 
                        if global_npz_dir: os.chdir(global_npz_dir)
                        niqe_v = float(calculate_niqe(img_255_bgr, crop_border=0)[0])
                    except Exception: 
                        niqe_v = np.nan
                    finally:
                        os.chdir(orig_cwd)
                        
                    batch_uiqm.append(uiqm_v); batch_uiconm.append(uiconm_v); batch_niqe.append(niqe_v)
                except Exception as e_inner:
                    batch_uiqm.append(np.nan); batch_uiconm.append(np.nan); batch_niqe.append(np.nan)

            mean_uiqm = np.nanmean(batch_uiqm) if not all(np.isnan(batch_uiqm)) else 0.0
            mean_uiconm = np.nanmean(batch_uiconm) if not all(np.isnan(batch_uiconm)) else 0.0
            mean_niqe = np.nanmean(batch_niqe) if not all(np.isnan(batch_niqe)) else 0.0
            
            log_psnr = mean_psnr if math.isfinite(mean_psnr) else 0.0
            log_ssim = mean_ssim if math.isfinite(mean_ssim) else 0.0
            log_uiqm = mean_uiqm if math.isfinite(mean_uiqm) else 0.0
            log_uiconm = mean_uiconm if math.isfinite(mean_uiconm) else 0.0
            log_niqe = mean_niqe if math.isfinite(mean_niqe) else 0.0

            try:
                score_psnr = (log_psnr / 30.0)
                score_ssim = (log_ssim / 0.95)
                score_uiqm = (log_uiqm / 3.0)
                score_uiconm = (log_uiconm / 1.0)
                score_niqe = (log_niqe / 4.0)
                overall_score = (score_psnr + score_ssim + score_uiqm + score_uiconm) - score_niqe
                if not math.isfinite(overall_score):
                    overall_score = -1.0
            except Exception:
                overall_score = -1.0
            
            log_params = dict(prog_bar=True, sync_dist=True, on_step=False, on_epoch=True)
            self.log("val_psnr", log_psnr, **log_params)
            self.log("val_ssim", log_ssim, **log_params)
            self.log("val_uiqm", log_uiqm, **log_params)
            self.log("val_uiconm", log_uiconm, **log_params)
            self.log("val_niqe", log_niqe, **log_params)
            self.log("val_overall_score", overall_score, **log_params)

        return torch.tensor(overall_score)

# ===================================================================
# PART 4: TRAINING CONFIGURATION & MAIN EXECUTION
# ===================================================================

@dataclass
class TrainingConfig:
    image_dm_config: ImageDataModuleConfig
    unet_config: UNetConfig
    consistency_training: ImprovedConsistencyTraining
    lit_icm_config: LitImprovedConsistencyModelConfig
    trainer_args: dict
    model_ckpt_path: str
    seed: int = 42

def run_training(config: TrainingConfig, resume_checkpoint_path: Optional[str] = None) -> None:
    seed_everything(config.seed)
    dm = NUIDDataModule(config.image_dm_config)

    model = UNet(config.unet_config)
    ema_model = UNet(config.unet_config)
    ema_model.load_state_dict(model.state_dict())

    lit_icm = LitImprovedConsistencyModel(
        config.consistency_training, model, ema_model, config.lit_icm_config,
    )
    print("Lightning module created with CORRECTED AquaFeatPlus v4 (L*a*b*) backend.")

    trainer = Trainer(**config.trainer_args)
    print("Starting training...")
    try:
        trainer.fit(lit_icm, datamodule=dm, ckpt_path=resume_checkpoint_path)
    except Exception as e:
        print(f"ERROR during trainer.fit(): {e}")
        import traceback; traceback.print_exc()
    print("Training finished or stopped.")

    try:
        if trainer.is_global_zero:
            final_save_path = os.path.join(config.model_ckpt_path, "final_model_AquaFeatPlus_CVPR_v4")
            lit_icm.model.save_pretrained(final_save_path)
            print(f"Final model state saved to {final_save_path}")
    except Exception as e:
        print(f"Error saving final model state: {e}")

def main():
    parser = argparse.ArgumentParser(description="Train C-Feat for Underwater Image Enhancement.")
    parser.add_argument("--resume",        type=str, default=None)
    parser.add_argument("--train_low",     type=str, default="data/SUIM/TRAIN/low")
    parser.add_argument("--train_gt",      type=str, default="data/SUIM/TRAIN/gt")
    parser.add_argument("--val_low",       type=str, default="data/SUIM/VAL/low")
    parser.add_argument("--val_gt",        type=str, default="data/SUIM/VAL/gt")
    parser.add_argument("--batch_size",    type=int, default=16)
    parser.add_argument("--max_epochs",    type=int, default=500)
    args = parser.parse_args()

    experiment_name = "Ablation_Crop"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    run_dir = os.path.join("training_runs", experiment_name, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    print(f"✨ All outputs for this run will be saved in: {run_dir}")

    run_name = f"run_{experiment_name}_{timestamp}"
    wandb.init(project="ConsistencyAquaFeatPlusSUIM", entity="autoceres", name=run_name)

    lr_monitor = LearningRateMonitor(logging_interval="step")
    epoch_chk = ModelCheckpoint(dirpath=run_dir, filename="epoch={epoch}-step={step}", save_top_k=-1, every_n_epochs=50, save_last=True)
    
    best_uiqm_chk = ModelCheckpoint(dirpath=run_dir, filename="best-val-uiqm-model-{epoch}-{val_uiqm:.4f}", save_top_k=3, monitor="val_uiqm", mode="max")
    best_niqe_chk = ModelCheckpoint(dirpath=run_dir, filename="best-val-niqe-model-{epoch}-{val_niqe:.4f}", save_top_k=3, monitor="val_niqe", mode="min")
    best_uiconm_chk = ModelCheckpoint(dirpath=run_dir, filename="best-val-uiconm-model-{epoch}-{val_uiconm:.4f}", save_top_k=3, monitor="val_uiconm", mode="max")
    best_overall_chk = ModelCheckpoint(
        dirpath=run_dir,
        filename="best-OVERALL-model-{epoch}-score={val_overall_score:.3f}-psnr={val_psnr:.2f}-ssim={val_ssim:.3f}",
        save_top_k=3,
        monitor="val_overall_score",
        mode="max",
        auto_insert_metric_name=False
    )
    callbacks = [lr_monitor, epoch_chk, best_uiqm_chk, best_niqe_chk, best_uiconm_chk, best_overall_chk]

    logger = WandbLogger(project="ConsistencyAquaFeatPlusSUIM", log_model=False, save_dir=run_dir)

    trainer_args = {
        "max_epochs": args.max_epochs, "precision": "16-mixed", "log_every_n_steps": 20,
        "logger": logger, "callbacks": callbacks,
        "check_val_every_n_epoch": 1,
        "accelerator": "gpu" if torch.cuda.is_available() else "cpu", "devices": 1,
    }
    
    dm_config = ImageDataModuleConfig(batch_size=args.batch_size)
    dm_config.data_dir = "data/SUIM" # Defaults to matching script args internally if replaced

    training_config = TrainingConfig(
        image_dm_config=dm_config,
        unet_config=UNetConfig(dropout_p=0.05),
        consistency_training=ImprovedConsistencyTraining(final_timesteps=11),
        lit_icm_config=LitImprovedConsistencyModelConfig(), 
        trainer_args=trainer_args,
        model_ckpt_path=run_dir
    )

    wandb_config = {
        "batch_size": training_config.image_dm_config.batch_size,
        "learning_rate": training_config.lit_icm_config.lr,
        "architecture": "AquaFeatPlus-CVPR-v4-Lab",
        "dataset": "NUID",
        "crop_size": training_config.image_dm_config.image_size_crop,
        "max_epochs": trainer_args.get("max_epochs", -1),
        "precision": trainer_args.get("precision"),
        "ema_decay_rate": training_config.lit_icm_config.ema_decay_rate,
        "final_timesteps": training_config.consistency_training.final_timesteps,
        "lr_scheduler_iters": training_config.lit_icm_config.lr_scheduler_iters,
        "dropout_p": training_config.unet_config.dropout_p,
        "w_l1": training_config.lit_icm_config.w_l1,
        "w_lpips": training_config.lit_icm_config.w_lpips,
        "w_lab_balance": training_config.lit_icm_config.w_lab_balance,
    }
    wandb.config.update(wandb_config)

    run_training(training_config, resume_checkpoint_path=args.resume)
    wandb.finish()

if __name__ == "__main__":
    main()