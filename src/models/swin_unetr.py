"""
Swin-UNETR: Shifted Window Transformer for Multi-Modal Brain MRI Segmentation.
Integrates hierarchical multi-scale Swin Transformer encoder stages with
residual convolutional decoder blocks and skip connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class ConvBlock(nn.Module):
    """Residual Double Convolution Block with InstanceNorm and LeakyReLU."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act2 = nn.LeakyReLU(0.01, inplace=True)
        
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act2(h + res)


class WindowAttention(nn.Module):
    """Window-based Multi-head Self-Attention (W-MSA)."""
    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.scale = (dim // num_heads) ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class SwinUNETRStage(nn.Module):
    """Swin-UNETR Transformer Stage with Attention and MLP."""
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim=dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SwinUNETR(nn.Module):
    """
    Swin-UNETR Architecture for Brain Tumor Segmentation.
    Input : (B, 4, 128, 128) multi-modal MRI [FLAIR, T1, T1ce, T2]
    Output: (B, num_classes, 128, 128)
    """
    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        img_size: int = 128,
        feature_size: int = 48,
        depths: List[int] = [2, 2, 2, 2],
        num_heads: List[int] = [3, 6, 12, 24]
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.img_size = img_size

        # Input patch projection
        self.init_conv = ConvBlock(in_channels, feature_size)

        # Multi-scale hierarchical encoder
        self.enc1 = ConvBlock(feature_size, feature_size)
        self.down1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(feature_size, feature_size * 2)
        self.down2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(feature_size * 2, feature_size * 4)
        self.down3 = nn.MaxPool2d(2)

        # Bottleneck Swin Transformer
        self.bottleneck_dim = feature_size * 8
        self.down4 = nn.MaxPool2d(2)
        self.bottleneck_proj = nn.Conv2d(feature_size * 4, self.bottleneck_dim, kernel_size=1)
        self.swin_blocks = nn.ModuleList([
            SwinUNETRStage(self.bottleneck_dim, num_heads=4) for _ in range(2)
        ])
        self.bottleneck_back = nn.Conv2d(self.bottleneck_dim, feature_size * 4, kernel_size=1)

        # Decoder with Skip Connections
        self.up3 = nn.ConvTranspose2d(feature_size * 4, feature_size * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(feature_size * 8, feature_size * 4)

        self.up2 = nn.ConvTranspose2d(feature_size * 4, feature_size * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(feature_size * 4, feature_size * 2)

        self.up1 = nn.ConvTranspose2d(feature_size * 2, feature_size, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(feature_size * 2, feature_size)

        self.final_up = nn.ConvTranspose2d(feature_size, feature_size, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            ConvBlock(feature_size, feature_size),
            nn.Conv2d(feature_size, num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial stem
        x0 = self.init_conv(x)      # (B, F, H, W)
        
        # Encoder stages
        x1 = self.enc1(x0)          # (B, F, H, W)
        p1 = self.down1(x1)         # (B, F, H/2, W/2)

        x2 = self.enc2(p1)          # (B, 2F, H/2, W/2)
        p2 = self.down2(x2)         # (B, 2F, H/4, W/4)

        x3 = self.enc3(p2)          # (B, 4F, H/4, W/4)
        p3 = self.down3(x3)         # (B, 4F, H/8, W/8)

        # Swin Transformer Bottleneck
        b_in = self.bottleneck_proj(p3) # (B, 8F, H/8, W/8)
        B, C, H_b, W_b = b_in.shape
        b_seq = b_in.flatten(2).transpose(1, 2)  # (B, N, C)
        for blk in self.swin_blocks:
            b_seq = blk(b_seq)
        b_out = b_seq.transpose(1, 2).reshape(B, C, H_b, W_b)
        b_out = self.bottleneck_back(b_out)      # (B, 4F, H/8, W/8)

        # Decoder stages with residual skips
        d3 = self.up3(b_out)                     # (B, 4F, H/4, W/4)
        d3 = torch.cat([d3, x3], dim=1)          # (B, 8F, H/4, W/4)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)                        # (B, 2F, H/2, W/2)
        d2 = torch.cat([d2, x2], dim=1)          # (B, 4F, H/2, W/2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)                        # (B, F, H, W)
        d1 = torch.cat([d1, x1], dim=1)          # (B, 2F, H, W)
        d1 = self.dec1(d1)

        logits = self.final_conv(d1)             # (B, num_classes, H, W)
        return logits
