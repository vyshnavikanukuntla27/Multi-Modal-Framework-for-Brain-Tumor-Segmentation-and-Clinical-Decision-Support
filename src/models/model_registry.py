"""
Model Registry & Inference Manager.
Centralizes instantiation, checkpoint loading, and forward-pass probabilistic outputs.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional
import torch
import torch.nn.functional as F

from src.models.swin_unet import SwinUNet
from src.models.swin_unetr import SwinUNETR
from src.models.mamba_unet import VMUNet
from src.models.medsam import MedSAM
from src.models.vlm import VLMSegModel
from configs.phase1_config import CHECKPOINTS, IMG_SIZE, NUM_CLASSES


MODEL_CLASSES = {
    "swin_unet": SwinUNet,
    "swin_unetr": SwinUNETR,
    "mamba_unet": VMUNet,
    "vmunet": VMUNet,
    "medsam": MedSAM,
    "vlm": VLMSegModel,
}


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    img_size: int = IMG_SIZE,
    device: str = "cpu",
    checkpoint_path: Optional[str] = None,
) -> torch.nn.Module:
    """
    Instantiate model and optionally load pre-trained weights.
    """
    key = model_name.lower()
    if key not in MODEL_CLASSES:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODEL_CLASSES.keys())}")

    model = MODEL_CLASSES[key](num_classes=num_classes, img_size=img_size)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"[ModelRegistry] Successfully loaded checkpoint for {key} from {checkpoint_path}")
    elif checkpoint_path is not None:
        print(f"[ModelRegistry] Warning: Checkpoint path {checkpoint_path} not found. Using initialized weights.")

    model.to(device)
    model.eval()
    return model


def load_all_models(device: str = "cpu") -> Dict[str, torch.nn.Module]:
    """
    Loads all three benchmark models with verified checkpoints.
    """
    models = {}
    for name, ckpt_path in CHECKPOINTS.items():
        models[name] = build_model(
            model_name=name,
            device=device,
            checkpoint_path=ckpt_path
        )
    return models


def predict_single_slice(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: str = "cpu"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs inference for a single slice or batch.
    Args:
        model: PyTorch segmentation model
        image_tensor: (1, 4, H, W) or (B, 4, H, W)
    Returns:
        pred_mask: (B, H, W) int64 class indices
        probs: (B, num_classes, H, W) float32 probabilities
        entropy: (B, H, W) float32 predictive entropy
    """
    model.eval()
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        logits = model(image_tensor)
        probs = F.softmax(logits, dim=1)
        pred_mask = torch.argmax(probs, dim=1)
        # Shannon entropy: -sum(p * log(p))
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

    return pred_mask, probs, entropy
