import os
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

dataset_folder = "BraTS2020_training_data/content/data"

# ---------------------------------------------------------------------------
# Reasoning about the BraTS2020 file layout:
#   image -> (H, W, 4): four MRI modalities per slice
#       channel 0: FLAIR - fluid-attenuated inversion recovery (oedema pops out)
#       channel 1: T1    - native T1-weighted (anatomy reference)
#       channel 2: T1ce  - T1 after gadolinium contrast (enhancing tumour bright)
#       channel 3: T2    - T2-weighted (fluid / oedema sensitive)
#   mask  -> (H, W, 3): one-hot encoding of the tumour sub-regions,
#                       i.e. every pixel belongs to 0 or exactly 1 class
#       channel 0: NCR/NET - necrotic / non-enhancing tumour core
#       channel 1: ED      - peritumoral oedema
#       channel 2: ET      - GD-enhancing tumour
# ---------------------------------------------------------------------------
MODALITY_NAMES = ["FLAIR", "T1", "T1ce (T1 + contrast)", "T2"]
MASK_CLASS_NAMES = [
    "NCR/NET (necrotic core)",
    "ED (peritumoral edema)",
    "ET (enhancing tumor)",
]
MASK_CLASS_COLORS = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.5, 1.0)]

# Headless-friendly switches so the same script works interactively and in CI.
SHOW_FIGURE = os.environ.get("VIS_SHOW", "1") == "1"
SAVE_FIGURE_PATH = os.environ.get("VIS_SAVE_PATH")


def find_sample_slice(folder):
    """Return (path, name, image, mask) of the first slice containing tumour."""
    for file_name in sorted(os.listdir(folder)):
        if not file_name.endswith(".h5"):
            continue

        file_path = os.path.join(folder, file_name)

        with h5py.File(file_path, "r") as file:
            image = file["image"][:]
            mask = file["mask"][:]

        if np.max(image) > 0 and np.max(mask) > 0:
            return file_path, file_name, image, mask

    return None, None, None, None


def describe_image_intensities(image):
    """Per-modality intensity statistics of the raw slice."""
    print("\n--- MRI modality statistics ---")
    header = f"{'channel':<26}{'min':>8}{'max':>8}{'mean':>10}{'std':>10}{'p99':>10}"
    print(header)
    print("-" * len(header))

    for i, name in enumerate(MODALITY_NAMES):
        channel = image[:, :, i]
        print(
            f"{f'{i} {name}':<26}"
            f"{float(channel.min()):>8.1f}"
            f"{float(channel.max()):>8.1f}"
            f"{float(channel.mean()):>10.2f}"
            f"{float(channel.std()):>10.2f}"
            f"{float(np.percentile(channel, 99)):>10.1f}"
        )


def describe_mask(mask):
    """Per-class tumour burden plus sanity checks on the one-hot encoding."""
    height, width, _ = mask.shape
    slice_area = height * width

    print("\n--- Tumour burden per class ---")
    class_pixels = {}
    for i in range(mask.shape[2]):
        pixels = int(np.sum(mask[:, :, i]))
        share = 100.0 * pixels / slice_area
        class_pixels[MASK_CLASS_NAMES[i]] = pixels
        print(
            f"{MASK_CLASS_NAMES[i]:<34}: {pixels:>7d} px ({share:5.2f} % of slice)"
        )

    whole_tumor = np.any(mask > 0, axis=2)
    total = int(whole_tumor.sum())
    print("-" * 48)
    print(
        f"{'Whole tumor (union of all classes)':<34}: {total:>7d} px "
        f"({100.0 * total / slice_area:5.2f} % of slice)"
    )

    largest = max(class_pixels, key=class_pixels.get)
    print(f"\nLargest sub-region on this slice: {largest}")

    # One-hot sanity check: labels_per_pixel must only contain 0 or 1.
    labels_per_pixel = mask.sum(axis=2)
    unique_labels = np.unique(labels_per_pixel)
    overlapping_pixels = int(np.sum(labels_per_pixel > 1))
    print(
        "\nMask encoding check - labels per pixel take values:",
        unique_labels.tolist(),
    )
    if overlapping_pixels == 0 and unique_labels.max() <= 1:
        print("-> Encoding is strictly one-hot (classes are mutually exclusive).")
    else:
        print(f"-> WARNING: {overlapping_pixels} pixels belong to more than one class!")

    return whole_tumor


def describe_modality_contrast(image, mask, whole_tumor):
    """
    Compare intensities inside each tumour class against healthy brain tissue.
    This explains WHY each modality is useful, e.g. ET lights up on T1ce while
    ED is brightest on FLAIR / T2. Also ranks modalities by how well they
    separate tumour from healthy tissue on this slice.
    """
    print("\n--- Mean intensity inside each region ---")
    healthy_brain = (np.max(image, axis=2) > 0) & ~whole_tumor

    short_names = [name.split(" ")[0] for name in MODALITY_NAMES]
    header = f"{'region':<30}" + "".join(f"{name:>10}" for name in short_names)
    print(header)
    print("-" * len(header))

    def print_row(label, region):
        cells = ""
        for c in range(image.shape[2]):
            if region.any():
                cells += f"{float(image[:, :, c][region].mean()):>10.2f}"
            else:
                cells += f"{'n/a':>10}"
        print(f"{label:<30}{cells}")

    print_row("healthy brain (reference)", healthy_brain)
    for i, name in enumerate(MASK_CLASS_NAMES):
        print_row(name, mask[:, :, i] > 0)

    # Separation score: |mean(tumour) - mean(healthy)| / std(healthy brain).
    scores = {}
    for c in range(image.shape[2]):
        inside = image[:, :, c][whole_tumor]
        outside = image[:, :, c][healthy_brain]
        if inside.size and outside.size:
            scores[short_names[c]] = abs(inside.mean() - outside.mean()) / (
                outside.std() + 1e-9
            )

    print("\nTumour-vs-healthy separation score per modality:")
    for name in sorted(scores, key=scores.get, reverse=True):
        marker = "  <-- best contrast on this slice" if name == max(scores, key=scores.get) else ""
        print(f"  {name:<6}: {scores[name]:.2f}{marker}")


def normalize(slice_2d):
    """Scale a single channel to [0, 1] so overlays stay readable."""
    lo, hi = float(slice_2d.min()), float(slice_2d.max())
    return (slice_2d - lo) / (hi - lo) if hi > lo else slice_2d


def build_overlay(mask):
    """RGB(A) overlay where each mask class is painted in its own colour."""
    overlay = np.zeros((*mask.shape[:2], 4))
    for i, color in enumerate(MASK_CLASS_COLORS):
        overlay[mask[:, :, i] > 0] = (*color, 1.0)
    return overlay


def plot_slice(image, mask, whole_tumor, file_name):
    """Render a 3x4 dashboard: modalities, classes, overlays, histograms."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle(f"BraTS2020 sample: {file_name}", fontsize=14)

    # Row 0: the four MRI modalities.
    for i in range(4):
        axes[0, i].imshow(image[:, :, i], cmap="gray")
        axes[0, i].set_title(MODALITY_NAMES[i])
        axes[0, i].axis("off")

    # Row 1: individual tumour classes + the combined whole-tumour map.
    slice_area = mask[:, :, 0].size
    for i in range(3):
        share = 100.0 * mask[:, :, i].sum() / slice_area
        axes[1, i].imshow(mask[:, :, i], cmap="gray")
        axes[1, i].set_title(f"{MASK_CLASS_NAMES[i]}\n{share:.2f} % of slice")
        axes[1, i].axis("off")
    axes[1, 3].imshow(whole_tumor, cmap="hot")
    axes[1, 3].set_title("Whole tumor (any class)")
    axes[1, 3].axis("off")

    # Row 2, panels 0-1: colour-coded overlays on the most telling sequences.
    legend_handles = [
        Patch(facecolor=color, label=name)
        for name, color in zip(MASK_CLASS_NAMES, MASK_CLASS_COLORS)
    ]
    for col, channel in enumerate([0, 2]):  # FLAIR and T1ce
        ax = axes[2, col]
        ax.imshow(normalize(image[:, :, channel]), cmap="gray")
        ax.imshow(build_overlay(mask))
        ax.set_title(f"Segmentation overlay on {MODALITY_NAMES[channel]}")
        ax.axis("off")
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            fontsize=8,
            framealpha=0.85,
        )

    # Row 2, panels 2-3: intensity histograms proving tumour/brain contrast.
    healthy_brain = (np.max(image, axis=2) > 0) & ~whole_tumor
    for col, channel in enumerate([0, 3]):  # FLAIR and T2
        ax = axes[2, col + 2]
        if healthy_brain.any():
            ax.hist(
                image[:, :, channel][healthy_brain],
                bins=64,
                alpha=0.6,
                density=True,
                label="healthy brain",
            )
        if whole_tumor.any():
            ax.hist(
                image[:, :, channel][whole_tumor],
                bins=64,
                alpha=0.6,
                density=True,
                label="tumor",
            )
        ax.set_title(f"{MODALITY_NAMES[channel]}: tumor vs healthy")
        ax.set_xlabel("intensity")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if SAVE_FIGURE_PATH:
        fig.savefig(SAVE_FIGURE_PATH, dpi=150)
        print("\nFigure saved to:", SAVE_FIGURE_PATH)
    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main: find a slice that actually contains tumour tissue, reason about it
# numerically, then render the visual summary.
# ---------------------------------------------------------------------------
file_path, file_name, image, mask = find_sample_slice(dataset_folder)

if file_path is None:
    print("No slice containing tumour pixels was found in:", dataset_folder)
else:
    print("Using file:", file_name)
    match = re.match(r"(volume_\d+)_slice_(\d+)\.h5", file_name)
    if match:
        print("Volume:", match.group(1), "| Slice index:", match.group(2))

    print("Image shape:", image.shape, "| dtype:", image.dtype)
    print("Mask shape :", mask.shape, "| dtype:", mask.dtype)

    describe_image_intensities(image)
    whole_tumor = describe_mask(mask)
    describe_modality_contrast(image, mask, whole_tumor)
    plot_slice(image, mask, whole_tumor, file_name)
