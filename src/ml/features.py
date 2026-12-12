"""Frozen MobileNetV2 backbone + on-disk feature cache.

The backbone is never fine-tuned, so every frame needs to go through it only
once (training: cached to disk; inference: one forward pass per new frame
instead of one per frame of the window).
"""
import hashlib
import os
from typing import List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from config.settings import config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class Backbone(nn.Module):
    """Image (B,3,H,W) -> feature vector (B, 1280*grid*grid)."""

    def __init__(self, grid: int = config.POOL_GRID):
        super().__init__()
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        self.features = net.features
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):      # always stays in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)


def _cache_key(paths: List[str], image_size: int) -> str:
    h = hashlib.md5()
    h.update(f"{image_size}-{config.POOL_GRID}".encode())
    for p in paths:
        h.update(os.path.basename(p).encode())
        h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()[:12]


def extract_features(paths: List[str], image_size: int, device, cache_dir: str,
                     batch_size: int = 64, use_cache: bool = True) -> torch.Tensor:
    """Return a (N, backbone_dim) float tensor, computed once and cached on disk."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(
        cache_dir, f"features_{_cache_key(paths, image_size)}.pt")
    if use_cache and os.path.exists(cache_file):
        print(f"Loading cached features: {cache_file}")
        return torch.load(cache_file)

    from tqdm import tqdm
    tf = build_transform(image_size)
    backbone = Backbone().to(device)
    out = []
    for i in tqdm(range(0, len(paths), batch_size), desc="Extracting features"):
        imgs = [tf(Image.open(p).convert('RGB')) for p in paths[i:i + batch_size]]
        out.append(backbone(torch.stack(imgs).to(device)).cpu())
    feats = torch.cat(out)
    torch.save(feats, cache_file)
    return feats
