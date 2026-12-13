"""
Phase 1 Experimental Benchmark Driver.
Evaluates:
  1. Swin-UNet alone
  2. MedSAM alone
  3. VLM alone
  4. Fixed Best Baseline (Swin-UNet)
  5. Case-wise Adaptive Decision Engine
  6. Theoretical Oracle Upper Bound

Saves comparative metrics, figures, case reports, and selection distribution.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from configs.phase1_config import (
    DATA_DIR,
    OUTPUT_DIR,
    METRICS_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    IMG_SIZE,
    SEED,
)
from src.data.brats_adapter import BraTS2020Adapter, BraTSSliceDataset
from src.models.model_registry import load_all_models, predict_single_slice
from src.evaluation.metrics import compute_slice_metrics
from src.evaluation.boundary_metrics import compute_hd95
from src.decision_engine.decision_engine import AdaptiveDecisionEngine
from src.decision_engine.reliability_features import extract_reliability_features
from src.quantification.tumor_quant import compute_tumor_quantification
from src.reporting.case_report import generate_clinical_decision_report


def run_benchmark(
    max_test_slices: int = 150,
    max_val_slices: int = 40,
    device: str = "cpu"
):
    print("\n" + "="*70)
    print("PHASE 1: MULTI-MODEL BRAIN TUMOR SEGMENTATION & ADAPTIVE DECISION ENGINE")
    print("="*70)

    # 1. Initialize Adapter and Data Splits
    adapter = BraTS2020Adapter(data_dir=str(DATA_DIR))
    train_paths, val_paths, test_paths = adapter.get_patient_splits(seed=SEED)

    print(f"[Data] Train: {len(train_paths)} slices | Val: {len(val_paths)} slices | Test: {len(test_paths)} slices")

    # Filter slices with tumor tissue for meaningful segmentation evaluation
    def get_tumor_slices(paths, max_count):
        selected = []
        for p in paths:
            try:
                import h5py
                with h5py.File(p, "r") as hf:
                    if np.max(hf["mask"][:]) > 0:
                        selected.append(p)
            except Exception:
                continue
            if len(selected) >= max_count:
                break
        return selected

    print(f"[Sampling] Identifying up to {max_val_slices} tumor slices for calibration...")
    val_sample_paths = get_tumor_slices(val_paths, max_val_slices)
    print(f"[Sampling] Identifying up to {max_test_slices} tumor slices for held-out evaluation...")
    test_sample_paths = get_tumor_slices(test_paths, max_test_slices)

    print(f"[Data] Using {len(val_sample_paths)} validation slices and {len(test_sample_paths)} test slices.")

    val_ds = BraTSSliceDataset(val_sample_paths, img_size=IMG_SIZE, augment=False, phase="val")
    test_ds = BraTSSliceDataset(test_sample_paths, img_size=IMG_SIZE, augment=False, phase="test")

    # 2. Load Models
    print("\n[Models] Loading pre-trained benchmark models...")
    models = load_all_models(device=device)

    # Measure inference latency
    inf_latencies = {}
    dummy_input = torch.randn(1, 4, IMG_SIZE, IMG_SIZE).to(device)
    for mname, m in models.items():
        t0 = time.time()
        for _ in range(25):
            _ = m(dummy_input)
        inf_latencies[mname] = round((time.time() - t0) / 25 * 1000, 2)
    print(f"[Latency] Inference time per slice (ms): {inf_latencies}")

    # 3. Calibration on Validation Split
    print("\n[Engine] Calibrating Decision Engine weights on validation set...")
    val_records = []
    for idx in range(len(val_ds)):
        img, gt, meta = val_ds[idx]
        img_t = img.unsqueeze(0).to(device)
        mri_np = img.numpy()
        gt_np = gt.numpy()

        preds = {}
        probs = {}
        for mname, model in models.items():
            pm, pr, _ = predict_single_slice(model, img_t, device=device)
            preds[mname] = pm[0].cpu().numpy()
            probs[mname] = pr[0].cpu().numpy()

        # Consensus mask
        cons_p = np.mean(list(probs.values()), axis=0)
        cons_m = np.argmax(cons_p, axis=0)

        feats = {}
        dices = {}
        for mname in models:
            f = extract_reliability_features(preds[mname], probs[mname], mri_np, cons_m)
            feats[mname] = f
            d = compute_slice_metrics(preds[mname], gt_np)["mean_dice"]
            dices[mname] = d

        val_records.append({"features": feats, "dices": dices})

    engine = AdaptiveDecisionEngine()
    engine.calibrate_weights(val_records)

    # 4. Evaluation on Held-Out Test Split
    print("\n[Evaluation] Evaluating models and Adaptive Decision Engine on test set...")
    raw_eval_records = []
    test_metrics_accum = {
        "swin_unet": [],
        "medsam": [],
        "vlm": [],
        "fixed_best": [],
        "decision_engine": [],
        "oracle": [],
    }

    selection_counts = {"swin_unet": 0, "medsam": 0, "vlm": 0}
    sample_reports_generated = 0

    t_eval_start = time.time()
    for idx in range(len(test_ds)):
        img, gt, meta = test_ds[idx]
        img_t = img.unsqueeze(0).to(device)
        mri_np = img.numpy()
        gt_np = gt.numpy()
        case_id = f"{meta['volume_id']}_slice_{meta['slice_idx']}"

        preds = {}
        probs = {}
        model_metrics = {}

        for mname, model in models.items():
            pm, pr, _ = predict_single_slice(model, img_t, device=device)
            p_np = pm[0].cpu().numpy()
            pr_np = pr[0].cpu().numpy()
            preds[mname] = p_np
            probs[mname] = pr_np

            m_met = compute_slice_metrics(p_np, gt_np)
            hd_ncr = compute_hd95(p_np, gt_np, class_idx=1)
            hd_ed  = compute_hd95(p_np, gt_np, class_idx=2)
            hd_et  = compute_hd95(p_np, gt_np, class_idx=3)
            m_met["hd95_ncr"] = hd_ncr
            m_met["hd95_ed"] = hd_ed
            m_met["hd95_et"] = hd_et
            m_met["hd95_mean"] = np.nanmean([hd_ncr, hd_ed, hd_et])

            model_metrics[mname] = m_met
            test_metrics_accum[mname].append(m_met)

        # Fixed Best Baseline is Swin-UNet (as established in baseline comparative table)
        test_metrics_accum["fixed_best"].append(model_metrics["swin_unet"])

        # Oracle Upper Bound (selecting the model with highest Dice on this slice)
        oracle_mname = max(model_metrics, key=lambda m: model_metrics[m]["mean_dice"])
        test_metrics_accum["oracle"].append(model_metrics[oracle_mname])

        # Adaptive Decision Engine Evaluation
        decision = engine.evaluate_case(preds, probs, mri_np)
        chosen_mname = decision["selected_model"]
        selection_counts[chosen_mname] += 1
        test_metrics_accum["decision_engine"].append(model_metrics[chosen_mname])

        # Cache for ablation
        raw_eval_records.append({
            "slice_id": case_id,
            "predictions": preds,
            "features": decision["feature_profiles"],
            "target": gt_np,
        })

        # Save sample clinical reports for first 3 cases
        if sample_reports_generated < 3:
            rep_path = str(REPORTS_DIR / f"clinical_report_{case_id}.md")
            generate_clinical_decision_report(
                case_id=case_id,
                decision_result=decision,
                metadata=meta,
                output_path=rep_path
            )
            sample_reports_generated += 1

    print(f"[Evaluation] Completed {len(test_ds)} slices in {time.time() - t_eval_start:.1f}s.")

    # 5. Summarize Metrics
    summary_rows = []
    methods_order = ["swin_unet", "medsam", "vlm", "fixed_best", "decision_engine", "oracle"]
    method_labels = {
        "swin_unet": "Swin-UNet (Alone)",
        "medsam": "MedSAM (Alone)",
        "vlm": "VLM (Alone)",
        "fixed_best": "Fixed Best Baseline (Swin-UNet)",
        "decision_engine": "Case-wise Adaptive Decision Engine",
        "oracle": "Theoretical Oracle Bound",
    }

    for k in methods_order:
        mets = test_metrics_accum[k]
        row = {
            "Method": method_labels[k],
            "Mean_Dice": np.mean([m["mean_dice"] for m in mets]),
            "Mean_IoU": np.mean([m["mean_iou"] for m in mets]),
            "Dice_WT": np.mean([m["dice_wt"] for m in mets]),
            "Dice_TC": np.mean([m["dice_tc"] for m in mets]),
            "Dice_ET": np.mean([m["dice_et"] for m in mets]),
            "Dice_NCR": np.mean([m["dice_ncr"] for m in mets]),
            "Dice_Edema": np.mean([m["dice_ed"] for m in mets]),
            "Precision": np.mean([m["precision"] for m in mets]),
            "Recall": np.mean([m["recall"] for m in mets]),
            "F1_Score": np.mean([m["f1"] for m in mets]),
            "HD95_Mean_px": np.nanmean([m["hd95_mean"] for m in mets]),
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    for col in df_summary.columns:
        if col != "Method":
            df_summary[col] = df_summary[col].round(4)

    print("\n" + "="*80)
    print("PHASE 1 COMPARATIVE BENCHMARK RESULTS")
    print("="*80)
    print(df_summary.to_string(index=False))

    # Save metrics CSV & JSON
    csv_path = METRICS_DIR / "phase1_benchmark_metrics.csv"
    json_path = METRICS_DIR / "phase1_benchmark_metrics.json"
    dist_path = METRICS_DIR / "selection_distribution.json"

    df_summary.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(df_summary.to_dict(orient="records"), f, indent=2)

    total_decisions = sum(selection_counts.values())
    selection_pcts = {m: round((cnt / total_decisions) * 100.0, 2) for m, cnt in selection_counts.items()}
    with open(dist_path, "w", encoding="utf-8") as f:
        json.dump({"counts": selection_counts, "percentages": selection_pcts}, f, indent=2)

    print(f"\n[Results] Selection distribution: {selection_pcts}")
    print(f"[Results] Saved benchmark summary to {csv_path}")

    # 6. Generate Publication-Quality Visualizations
    generate_comparison_plots(df_summary, selection_pcts)

    # 7. Run Ablation Study
    print("\n[Ablation] Executing feature ablation study...")
    from src.decision_engine.ablation import run_ablation_evaluation
    df_ablation = run_ablation_evaluation(raw_eval_records)
    ablation_csv = OUTPUT_DIR / "ablation" / "ablation_summary.csv"
    df_ablation.to_csv(ablation_csv, index=False)
    print("\n" + "="*80)
    print("RELIABILITY FEATURE ABLATION RESULTS")
    print("="*80)
    print(df_ablation.to_string(index=False))
    print(f"[Ablation] Saved ablation summary to {ablation_csv}")

    generate_ablation_plot(df_ablation)

    return df_summary, df_ablation


def generate_comparison_plots(df_summary: pd.DataFrame, selection_pcts: Dict[str, float]):
    # 1. Bar plot comparing Mean Dice, IoU, F1
    fig, ax = plt.subplots(figsize=(12, 6))
    methods = df_summary["Method"].tolist()
    dices = df_summary["Mean_Dice"].tolist()
    ious = df_summary["Mean_IoU"].tolist()
    f1s = df_summary["F1_Score"].tolist()

    x = np.arange(len(methods))
    width = 0.25

    rects1 = ax.bar(x - width, dices, width, label="Mean Dice", color="#2b5c8f", edgecolor="black", alpha=0.9)
    rects2 = ax.bar(x, ious, width, label="Mean IoU", color="#3ea672", edgecolor="black", alpha=0.9)
    rects3 = ax.bar(x + width, f1s, width, label="F1 Score", color="#e6843b", edgecolor="black", alpha=0.9)

    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Phase 1: Multi-Model Benchmark vs Case-wise Adaptive Decision Engine", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for r in rects1:
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.015, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plot1_path = PLOTS_DIR / "phase1_model_comparison_bar.png"
    plt.savefig(plot1_path, dpi=180)
    plt.close()
    print(f"[Plots] Saved comparison plot to {plot1_path}")

    # 2. Selection Distribution Pie Chart
    fig, ax = plt.subplots(figsize=(7, 7))
    labels = [f"{m.upper()}\n({pct:.1f}%)" for m, pct in selection_pcts.items()]
    colors = ["#378ADD", "#D85A30", "#7F77DD"]
    ax.pie(list(selection_pcts.values()), labels=labels, autopct="%1.1f%%", colors=colors, startangle=140,
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title("Adaptive Decision Engine: Case-wise Selection Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    pie_path = PLOTS_DIR / "phase1_selection_distribution_pie.png"
    plt.savefig(pie_path, dpi=180)
    plt.close()
    print(f"[Plots] Saved selection distribution chart to {pie_path}")


def generate_ablation_plot(df_ablation: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    configs = df_ablation["Configuration"].tolist()
    dices = df_ablation["Mean_Dice"].tolist()
    accs = df_ablation["Oracle_Selection_Accuracy_%"].tolist()

    x = np.arange(len(configs))
    width = 0.35

    ax.bar(x - width/2, dices, width, label="Mean Dice", color="#2b5c8f", edgecolor="black", alpha=0.9)
    ax2 = ax.twinx()
    ax2.plot(x + width/2, accs, color="#d9534f", marker="o", lw=2, label="Oracle Match Accuracy (%)")

    ax.set_ylabel("Mean Dice", color="#2b5c8f", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Selection Accuracy (%)", color="#d9534f", fontsize=11, fontweight="bold")
    ax.set_title("Reliability Feature Ablation Study: Impact on Performance", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in configs], rotation=0, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    abl_path = OUTPUT_DIR / "ablation" / "ablation_comparison_bar.png"
    plt.savefig(abl_path, dpi=180)
    plt.close()
    print(f"[Plots] Saved ablation plot to {abl_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_slices", type=int, default=120, help="Number of tumor test slices to evaluate")
    parser.add_argument("--val_slices", type=int, default=30, help="Number of tumor val slices to calibrate")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_benchmark(max_test_slices=args.test_slices, max_val_slices=args.val_slices, device=args.device)

