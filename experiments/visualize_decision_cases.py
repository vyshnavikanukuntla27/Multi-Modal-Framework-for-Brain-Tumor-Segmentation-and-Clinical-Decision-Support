"""
Visualizer for Case-wise Decision Engine Outcomes.
Renders high-resolution comparative diagnostic cards showing:
[FLAIR | T1ce | Ground Truth | Swin-UNet | MedSAM | VLM | Decision Engine Final Selection]
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import torch
import h5py

from configs.phase1_config import DATA_DIR, CHECKPOINTS, IMG_SIZE, PLOTS_DIR, SEED
from src.data.brats_adapter import BraTS2020Adapter, BraTSSliceDataset
from src.models.model_registry import load_all_models, predict_single_slice
from src.decision_engine.decision_engine import AdaptiveDecisionEngine
from src.evaluation.metrics import compute_slice_metrics

CLASS_NAMES = ["Background", "NCR/NET", "Edema", "Enhancing Tumor"]
CLASS_COLORS = ["#000000", "#FF3333", "#33CC33", "#FFFF00"]
CMAP_SEG = ListedColormap(CLASS_COLORS)


def visualize_tumor_decisions(n_cases: int = 3):
    adapter = BraTS2020Adapter(data_dir=str(DATA_DIR))
    _, _, test_paths = adapter.get_patient_splits(seed=SEED)

    # Find test slices with rich tumor (all 3 sub-regions if possible)
    rich_slices = []
    for p in test_paths:
        try:
            with h5py.File(p, "r") as hf:
                mask = hf["mask"][:]
                if np.sum(mask[:, :, 0]) > 50 and np.sum(mask[:, :, 1]) > 100:
                    rich_slices.append(p)
        except Exception:
            continue
        if len(rich_slices) >= n_cases:
            break

    if not rich_slices:
        rich_slices = test_paths[:n_cases]

    ds = BraTSSliceDataset(rich_slices, img_size=IMG_SIZE, augment=False, phase="test")
    models = load_all_models(device="cpu")
    engine = AdaptiveDecisionEngine()

    fig, axes = plt.subplots(len(ds), 6, figsize=(20, 3.8 * len(ds)))
    if len(ds) == 1:
        axes = axes[np.newaxis, :]

    col_titles = [
        "FLAIR (Input)",
        "T1ce (Contrast)",
        "Ground Truth",
        "Swin-UNet Prediction",
        "MedSAM Prediction",
        "Decision Engine (Selected)",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for row in range(len(ds)):
        img, gt, meta = ds[row]
        img_t = img.unsqueeze(0)
        mri_np = img.numpy()
        gt_np = gt.numpy()
        case_id = f"{meta['volume_id']}_slice_{meta['slice_idx']}"

        preds = {}
        probs = {}
        for mname, model in models.items():
            pm, pr, _ = predict_single_slice(model, img_t, device="cpu")
            preds[mname] = pm[0].numpy()
            probs[mname] = pr[0].numpy()

        decision = engine.evaluate_case(preds, probs, mri_np)
        sel_model = decision["selected_model"]
        final_mask = decision["final_mask"]
        sel_dice = compute_slice_metrics(final_mask, gt_np)["mean_dice"]

        # FLAIR and T1ce channels
        flair = mri_np[0]
        t1ce  = mri_np[2]

        def norm(arr):
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-8)

        axes[row, 0].imshow(norm(flair), cmap="gray"); axes[row, 0].axis("off")
        axes[row, 0].text(4, 120, case_id, color="white", fontsize=8, backgroundcolor="black")

        axes[row, 1].imshow(norm(t1ce), cmap="gray"); axes[row, 1].axis("off")

        axes[row, 2].imshow(gt_np, cmap=CMAP_SEG, vmin=0, vmax=3, interpolation="nearest")
        axes[row, 2].axis("off")

        # Swin prediction
        swin_dice = compute_slice_metrics(preds["swin_unet"], gt_np)["mean_dice"]
        axes[row, 3].imshow(preds["swin_unet"], cmap=CMAP_SEG, vmin=0, vmax=3, interpolation="nearest")
        axes[row, 3].set_xlabel(f"Dice: {swin_dice:.3f} | Rel: {decision['reliability_scores']['swin_unet']:.2f}", fontsize=9)
        axes[row, 3].set_xticks([]); axes[row, 3].set_yticks([])

        # MedSAM prediction
        med_dice = compute_slice_metrics(preds["medsam"], gt_np)["mean_dice"]
        axes[row, 4].imshow(preds["medsam"], cmap=CMAP_SEG, vmin=0, vmax=3, interpolation="nearest")
        axes[row, 4].set_xlabel(f"Dice: {med_dice:.3f} | Rel: {decision['reliability_scores']['medsam']:.2f}", fontsize=9)
        axes[row, 4].set_xticks([]); axes[row, 4].set_yticks([])

        # Decision Engine selection
        axes[row, 5].imshow(final_mask, cmap=CMAP_SEG, vmin=0, vmax=3, interpolation="nearest")
        axes[row, 5].set_xlabel(f"Chosen: {sel_model.upper()}\nDice: {sel_dice:.3f} | Rel: {decision['reliability_scores'][sel_model]:.2f}",
                                fontsize=9, fontweight="bold", color="#0055aa")
        axes[row, 5].set_xticks([]); axes[row, 5].set_yticks([])

    patches = [
        mpatches.Patch(color="#FF3333", label="NCR/NET (Core)"),
        mpatches.Patch(color="#33CC33", label="ED (Edema)"),
        mpatches.Patch(color="#FFFF00", label="ET (Enhancing)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])

    out_file = PLOTS_DIR / "sample_decision_visualizations.png"
    plt.savefig(out_file, dpi=180)
    plt.close()
    print(f"[Visualizer] Saved decision visualization to {out_file}")


if __name__ == "__main__":
    visualize_tumor_decisions(n_cases=3)
