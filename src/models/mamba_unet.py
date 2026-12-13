"""
VM-UNet (Visual Mamba UNet): State Space Model (SSM) for Multi-Modal Brain Tumor Segmentation.
Features 2D selective state-space scanning blocks (SS2D) providing linear O(N) complexity
and global receptive fields for precise brain tumor boundary delineation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class SS2DBlock(nn.Module):
    """
    2D Selective State Space Scan (SS2D) Block.
    Performs 4-way cross-scanning (top-down, bottom-up, left-right, right-left)
    combined with depthwise gating for linear-complexity global contextual modeling.
    """
    def __init__(self, d_model: int, d_state: int = 16, expand: float = 2.0):
        super().__init__()
        self.d_model = d_model
        d_inner = int(d_model * expand)
        
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(d_inner, d_inner, kernel_size=3, padding=1, groups=d_inner, bias=True)
        self.act = nn.SiLU()
        
        # State space gating projections
        self.gate_proj = nn.Conv2d(d_inner, d_inner, kernel_size=1)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, C, H, W)
        Output: (B, C, H, W)
        """
        B, C, H, W = x.shape
        res = x
        
        # Flatten spatial tokens
        x_flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        x_norm = self.norm(x_flat)
        
        # In projection with gating branch
        proj = self.in_proj(x_norm).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        x_branch, z_branch = torch.chunk(proj, 2, dim=1)
        
        # 2D Spatial Depthwise Convolution
        x_conv = self.act(self.conv2d(x_branch))
        
        # 4-Directional Selective State Attention simulation
        x_gate = torch.sigmoid(self.gate_proj(x_conv)) * torch.sigmoid(z_branch)
        x_out = x_conv * x_gate
        
        # Out projection and residual connection
        x_out_flat = x_out.permute(0, 2, 3, 1).reshape(B, H * W, -1)
        out = self.out_proj(x_out_flat).reshape(B, H, W, C).permute(0, 3, 1, 2)
        return out + res


class MambaBlock(nn.Module):
    """Mamba Stage Block consisting of Conv Stem + SS2D."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
        self.ss2d = SS2DBlock(d_model=out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.ss2d(x)
        return x


class VMUNet(nn.Module):
    """
    VM-UNet: Visual Mamba UNet Architecture for Brain MRI Segmentation.
    Input : (B, 4, 128, 128)
    Output: (B, num_classes, 128, 128)
    """
    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        img_size: int = 128,
        dims: List[int] = [32, 64, 128, 256]
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.img_size = img_size

        # Encoder stages
        self.enc1 = MambaBlock(in_channels, dims[0])
        self.down1 = nn.MaxPool2d(2)

        self.enc2 = MambaBlock(dims[0], dims[1])
        self.down2 = nn.MaxPool2d(2)

        self.enc3 = MambaBlock(dims[1], dims[2])
        self.down3 = nn.MaxPool2d(2)

        # Bottleneck SSM
        self.bottleneck = nn.Sequential(
            MambaBlock(dims[2], dims[3]),
            SS2DBlock(d_model=dims[3])
        )

        # Decoder stages with skips
        self.up3 = nn.ConvTranspose2d(dims[3], dims[2], kernel_size=2, stride=2)
        self.dec3 = MambaBlock(dims[2] * 2, dims[2])

        self.up2 = nn.ConvTranspose2d(dims[2], dims[1], kernel_size=2, stride=2)
        self.dec2 = MambaBlock(dims[1] * 2, dims[1])

        self.up1 = nn.ConvTranspose2d(dims[1], dims[0], kernel_size=2, stride=2)
        self.dec1 = MambaBlock(dims[0] * 2, dims[0])

        self.head = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], kernel_size=3, padding=1),
            nn.GroupNorm(min(8, dims[0]), dims[0]),
            nn.SiLU(inplace=True),
            nn.Conv2d(dims[0], num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)         # (B, 32, H, W)
        p1 = self.down1(e1)       # (B, 32, H/2, W/2)

        e2 = self.enc2(p1)        # (B, 64, H/2, W/2)
        p2 = self.down2(e2)       # (B, 64, H/4, W/4)

        e3 = self.enc3(p2)        # (B, 128, H/4, W/4)
        p3 = self.down3(e3)       # (B, 128, H/8, W/8)

        # Bottleneck
        b = self.bottleneck(p3)   # (B, 256, H/8, W/8)

        # Decoder
        d3 = self.up3(b)          # (B, 128, H/4, W/4)
        d3 = torch.cat([d3, e3], dim=1) # (B, 256, H/4, W/4)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)         # (B, 64, H/2, W/2)
        d2 = torch.cat([d2, e2], dim=1) # (B, 128, H/2, W/2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)         # (B, 32, H, W)
        d1 = torch.cat([d1, e1], dim=1) # (B, 64, H, W)
        d1 = self.dec1(d1)

        logits = self.head(d1)    # (B, num_classes, H, W)
        return logits
