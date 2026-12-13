"""
Vision-Language Model (VLM) Architecture: BioViL/CLIP-inspired Visual Backbone + Segmentation Head.
Compatible with minor-project checkpoints.
"""

import torch
import torch.nn as nn


class VLMVisualEncoder(nn.Module):
    """CNN-based visual encoder inspired by CLIP / BioViL-T."""
    def __init__(self, in_chans=4, embed_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_chans, 64, 7, padding=3, stride=2), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1, stride=2), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1, stride=2), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, embed_dim, 3, padding=1), nn.BatchNorm2d(embed_dim), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((8, 8))

    def forward(self, x):
        feat = self.encoder(x)
        return feat, self.pool(feat).flatten(2).transpose(1, 2)


class VLMSegHead(nn.Module):
    """Segmentation head that fuses multi-scale visual features for pixel-level output."""
    def __init__(self, embed_dim=512, num_classes=4, img_size=128):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(embed_dim, 256, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, num_classes, 1),
            nn.Upsample(size=(img_size, img_size), mode="bilinear", align_corners=False)
        )

    def forward(self, feat):
        return self.upsample(feat)


class VLMSegModel(nn.Module):
    """
    VLM-style segmentation model.
    Input : (B, 4, 128, 128)
    Output: (B, num_classes, 128, 128)
    """
    def __init__(self, in_chans=4, num_classes=4, img_size=128):
        super().__init__()
        self.visual_enc = VLMVisualEncoder(in_chans=in_chans)
        self.seg_head = VLMSegHead(img_size=img_size)

    def forward(self, x):
        feat, _ = self.visual_enc(x)
        return self.seg_head(feat)
