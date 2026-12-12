"""Frozen pretrained image encoders (DINOv2-small + CLIP ViT-B/32).

Per frame and per encoder we keep: the patch-token map average-pooled to a
2x2 grid (keeps *where* things are) + the global token (CLS / pooled output).
Features of all encoders are concatenated. Nothing here is trained.

Frames are expected as 224x224 RGB (the collector saves 224x224 frames; at
inference use `prepare_frame`, which reproduces the collector's resize).
"""
import hashlib
import os
from typing import List, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from config.settings import config

FRAME_SIZE = 224

_SPECS = {
    # name: (hf id, mean, std, dim)
    'dinov2s': ('facebook/dinov2-small', [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 384),
    'clip_b32': ('openai/clip-vit-base-patch32', [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758], 768),
}


def feature_dim(encoders: Sequence[str] = None, grid: int = None) -> int:
    """Per-frame feature size (before motion)."""
    encoders = encoders or config.ENCODERS
    grid = grid or config.POOL_GRID
    return sum(_SPECS[e][3] * (grid * grid + 1) for e in encoders)


def prepare_frame(bgr: np.ndarray) -> Image.Image:
    """Screen capture (BGR, any size) -> 224x224 RGB, like the data collector."""
    small = cv2.resize(bgr, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


class FrameEncoder(torch.nn.Module):
    """List of 224px RGB PIL images -> (B, feature_dim) float tensor."""

    def __init__(self, encoders: Sequence[str] = None, grid: int = None):
        super().__init__()
        from transformers import AutoModel, CLIPVisionModel
        self.names: List[str] = list(encoders or config.ENCODERS)
        self.grid = grid or config.POOL_GRID
        self.models = torch.nn.ModuleDict()
        self.tfs = {}
        for n in self.names:
            hf, mean, std, _ = _SPECS[n]
            m = (CLIPVisionModel if n.startswith('clip') else AutoModel).from_pretrained(hf)
            self.models[n] = m
            self.tfs[n] = transforms.Compose([
                transforms.Resize((FRAME_SIZE, FRAME_SIZE)), transforms.ToTensor(),
                transforms.Normalize(mean, std)])
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: List[Image.Image]) -> torch.Tensor:
        outs = []
        for n in self.names:
            x = torch.stack([self.tfs[n](im) for im in images]).to(
                next(self.parameters()).device)
            if n.startswith('clip'):
                o = self.models[n](pixel_values=x)
                h, glob = o.last_hidden_state, o.pooler_output
            else:
                h = self.models[n](pixel_values=x).last_hidden_state
                glob = h[:, 0]
            p = h[:, 1:]
            g = int(p.shape[1] ** .5)
            fmap = p.transpose(1, 2).reshape(len(images), -1, g, g)
            # 4x4 then grid x grid (identical to what the experiments cached)
            fmap = F.adaptive_avg_pool2d(F.adaptive_avg_pool2d(fmap, 4), self.grid)
            outs += [fmap.flatten(1), glob]
        return torch.cat(outs, 1).float()


def _cache_key(paths: Sequence[str]) -> str:
    h = hashlib.md5()
    h.update(f"{config.ENCODERS}-{config.POOL_GRID}".encode())
    for p in paths:
        h.update(os.path.basename(p).encode())
        h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()[:12]


def extract_features(paths: Sequence[str], device='cpu', batch_size: int = 32,
                     use_cache: bool = True) -> torch.Tensor:
    """(N, feature_dim) fp16 features of every frame, cached on disk."""
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(config.CACHE_DIR, f"enc_{_cache_key(paths)}.pt")
    if use_cache and os.path.exists(cache_file):
        print(f"Loading cached features: {cache_file}")
        return torch.load(cache_file).float()
    from tqdm import tqdm
    enc = FrameEncoder().to(device)
    out = []
    for i in tqdm(range(0, len(paths), batch_size), desc="Extracting features"):
        imgs = [Image.open(p).convert('RGB') for p in paths[i:i + batch_size]]
        out.append(enc(imgs).cpu().half())
    feats = torch.cat(out)
    torch.save(feats, cache_file)
    return feats.float()


def add_motion(x: torch.Tensor) -> torch.Tensor:
    """[feature, feature - previous frame's feature] along the stream (first: 0)."""
    d = torch.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    return torch.cat([x, d], 1)
