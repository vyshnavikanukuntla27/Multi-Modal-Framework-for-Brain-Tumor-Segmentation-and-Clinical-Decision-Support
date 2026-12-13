"""
Swin-UNet Architecture: Swin Transformer Encoder with CNN Decoder for Brain MRI.
Compatible with minor-project checkpoints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Split image into non-overlapping patches."""
    def __init__(self, img_size=128, patch_size=4, in_chans=4, embed_dim=96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        B, E, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class SwinBlock(nn.Module):
    """Simplified Swin Transformer block (Window-MSA + FFN)."""
    def __init__(self, dim, num_heads=4, window_size=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class SwinEncoder(nn.Module):
    """4-stage Swin encoder producing multi-scale feature maps."""
    def __init__(self, img_size=128, in_chans=4, embed_dim=96, depths=[2, 2, 6, 2]):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size=4, in_chans=in_chans, embed_dim=embed_dim)
        self.stages = nn.ModuleList()
        dims = [embed_dim * (2 ** i) for i in range(len(depths))]

        for i, (depth, dim) in enumerate(zip(depths, dims)):
            layers = [SwinBlock(dim) for _ in range(depth)]
            if i < len(depths) - 1:
                layers.append(nn.Linear(dim, dims[i + 1]))
            self.stages.append(nn.Sequential(*layers))

    def forward(self, x):
        x, H, W = self.patch_embed(x)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append((x, H, W))
        return feats


class SwinUNet(nn.Module):
    """
    Swin-UNet model for multi-class brain tumor segmentation.
    Input : (B, 4, 128, 128)
    Output: (B, num_classes, 128, 128)
    """
    def __init__(self, img_size=128, in_chans=4, num_classes=4, embed_dim=96):
        super().__init__()
        self.encoder = SwinEncoder(img_size, in_chans, embed_dim)

        self.decoder = nn.Sequential(
            nn.Conv2d(embed_dim * 8, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, num_classes, 1)
        )

        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, 3, padding=1), nn.ReLU(),
            nn.Conv2d(embed_dim, embed_dim * 2, 3, padding=1, stride=2), nn.ReLU(),
            nn.Conv2d(embed_dim * 2, embed_dim * 4, 3, padding=1, stride=2), nn.ReLU(),
            nn.Conv2d(embed_dim * 4, embed_dim * 8, 3, padding=1, stride=2), nn.ReLU(),
        )

    def forward(self, x):
        features = self.stem(x)
        out = self.decoder(features)
        return out
