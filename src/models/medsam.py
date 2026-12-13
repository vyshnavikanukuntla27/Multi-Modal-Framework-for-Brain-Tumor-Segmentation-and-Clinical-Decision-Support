"""
MedSAM Architecture: Medical SAM ViT Backbone with Mask Decoder.
Compatible with minor-project checkpoints.
"""

import torch
import torch.nn as nn


class MedSAMEncoder(nn.Module):
    """ViT-B style image encoder for medical images."""
    def __init__(self, in_chans=4, embed_dim=256, img_size=128, patch_size=16):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, embed_dim))
        self.blocks = nn.Sequential(
            *[nn.TransformerEncoderLayer(
                embed_dim, nhead=8, dim_feedforward=1024,
                dropout=0.1, batch_first=True, norm_first=True
            ) for _ in range(6)]
        )
        self.neck = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.LayerNorm(256)
        )

    def forward(self, x):
        x = self.patch_embed(x)
        B, E, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        x = self.blocks(x)
        x = self.neck(x)
        x = x.transpose(1, 2).view(B, 256, h, w)
        return x


class MedSAMDecoder(nn.Module):
    """Mask decoder head upsampling to full resolution."""
    def __init__(self, in_dim=256, num_classes=4, img_size=128, patch_size=16):
        super().__init__()
        self.scale = patch_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, 128, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, num_classes, 1),
            nn.Upsample(size=(img_size, img_size), mode="bilinear", align_corners=False)
        )

    def forward(self, x):
        return self.conv(x)


class MedSAM(nn.Module):
    """
    MedSAM for brain tumor segmentation.
    Input : (B, 4, 128, 128)
    Output: (B, num_classes, 128, 128)
    """
    def __init__(self, in_chans=4, num_classes=4, img_size=128):
        super().__init__()
        self.encoder = MedSAMEncoder(in_chans=in_chans, img_size=img_size)
        self.decoder = MedSAMDecoder(in_dim=256, num_classes=num_classes, img_size=img_size)

    def forward(self, x):
        enc = self.encoder(x)
        out = self.decoder(enc)
        return out
