"""
Corrected Phase 1 Experimental Benchmark Driver.
Implements:
  1. Strict Case-Wise (Patient Volume-Level) Adaptive Decision Engine
  2. Fair Case Oracle (Theoretical Upper Bound evaluated strictly on whole patient volume)
  3. Secondary Diagnostic Experiment: Slice Adaptive vs Slice Oracle
  4. Validation-Only Calibration Protocol (Zero Test Leakage)
  5. Detailed Case Decision Audit (case_decision_audit.csv)
  6. Visual Diagnostic Cards for test cases in outputs/phase1/final/cases/
  7. Validation-Calibrated Reliability Feature Ablation Study
  8. Publication-Quality Figures & Complete Quantitative Reporting
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from configs.phase1_config import (
    DATA_DIR,
    OUTPUT_DIR,
    IMG_SIZE,
    SEED,
)
from src.data.brats_adapter import BraTS2020Adapter, BraTSSliceDataset
from src.models.model_registry import load_all_models, predict_single_slice
from src.evaluation.metrics import (
    compute_dice_per_class,
    compute_iou_per_class,
    compute_brats_subregion_dice,
    compute_slice_metrics,
)
from src.evaluation.boundary_metrics import compute_hd95
from src.decision_engine.decision_engine import AdaptiveDecisionEngine
from src.decision_engine.reliability_features import extract_reliability_features


def compute_volume_metrics(pred_vol: np.ndarray, gt_vol: np.ndarray) -> Dict[str, float]:
    """
    Computes whole 3D patient volume segmentation metrics.
    pred_vol: (D, H, W)
    gt_vol:   (D, H, W)
    """
    dice_classes = compute_dice_per_class(pred_vol, gt_vol, num_classes=4)
    iou_classes = compute_iou_per_class(pred_vol, gt_vol, num_classes=4)
    subregion = compute_brats_subregion_dice(pred_vol, gt_vol)

    p_flat = pred_vol.ravel()
    t_flat = gt_vol.ravel()
    tp = np.sum((p_flat > 0) & (t_flat > 0))
    fp = np.sum((p_flat > 0) & (t_flat == 0))
    fn = np.sum((p_flat == 0) & (t_flat > 0))

    precision = float(tp / (tp + fp + 1e-8))
    recall = float(tp / (tp + fn + 1e-8))
    f1 = float(2 * precision * recall / (precision + recall + 1e-8))

    # Compute 3D HD95 for each tumor sub-region in pixels
    hd_wt = compute_hd95((pred_vol > 0).astype(int), (gt_vol > 0).astype(int), class_idx=1)
    hd_tc = compute_hd95(((pred_vol == 1) | (pred_vol == 3)).astype(int), ((gt_vol == 1) | (gt_vol == 3)).astype(int), class_idx=1)
    hd_et = compute_hd95((pred_vol == 3).astype(int), (gt_vol == 3).astype(int), class_idx=1)

    valid_hds = [h for h in [hd_wt, hd_tc, hd_et] if not np.isnan(h)]
    hd95_mean_px = float(np.mean(valid_hds)) if valid_hds else np.nan

    return {
        "mean_dice": float(np.mean(dice_classes[1:])),
        "mean_iou": float(np.mean(iou_classes[1:])),
        "dice_wt": subregion["dice_wt"],
        "dice_tc": subregion["dice_tc"],
        "dice_et": subregion["dice_et"],
        "dice_ncr": float(dice_classes[1]),
        "dice_ed": float(dice_classes[2]),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hd95_mean_px": hd95_mean_px,
        "hd95_wt_px": float(hd_wt) if not np.isnan(hd_wt) else np.nan,
        "hd95_tc_px": float(hd_tc) if not np.isnan(hd_tc) else np.nan,
        "hd95_et_px": float(hd_et) if not np.isnan(hd_et) else np.nan,
    }


def run_corrected_phase1_benchmark(
    val_vols_count: int = 3,
    test_vols_count: int = 5,
    slice_stride: int = 2,
    device: str = "cpu",
):
    print("\n" + "="*80)
    print("CORRECTED PHASE 1 BENCHMARK: CASE-WISE ADAPTIVE DECISION ENGINE & FAIR ORACLE")
    print("="*80)

    # Directories
    final_dir = Path("outputs/phase1/final")
    metrics_dir = final_dir / "metrics"
    plots_dir = final_dir / "plots"
    cases_dir = final_dir / "cases"
    ablation_dir = final_dir / "ablation"
    diag_dir = Path("outputs/phase1/diagnostics")

    for d in [metrics_dir, plots_dir, cases_dir, ablation_dir, diag_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Dataset splits
    adapter = BraTS2020Adapter(data_dir=str(DATA_DIR))
    train_paths, val_paths, test_paths = adapter.get_patient_splits(seed=SEED)

    # Group slices by volume
    def group_by_volume(paths):
        vol_map = {}
        for p in paths:
            v = os.path.basename(p).split("_slice_")[0]
            vol_map.setdefault(v, []).append(p)
        for v in vol_map:
            vol_map[v] = sorted(vol_map[v], key=lambda x: int(os.path.basename(x).split("_slice_")[1].split(".h5")[0]))
        return vol_map

    val_vols_map = group_by_volume(val_paths)
    test_vols_map = group_by_volume(test_paths)

    selected_val_vols = sorted(list(val_vols_map.keys()))[:val_vols_count]
    selected_test_vols = sorted(list(test_vols_map.keys()))[:test_vols_count]

    print(f"[Protocol] Validation Volumes (Calibration Only): {selected_val_vols}")
    print(f"[Protocol] Held-Out Test Volumes (Final Evaluation): {selected_test_vols}")

    # 2. Load Models
    models = load_all_models(device=device)

    # 3. Validation Calibration (Strict Zero Test Leakage)
    print("\n" + "-"*60)
    print("[Calibration] Calibrating Decision Engine weights on Validation Volumes...")
    print("-"*60)

    val_tumor_paths = []
    for v_id in selected_val_vols:
        paths = val_vols_map[v_id]
        for p in paths[::slice_stride]:
            try:
                with h5py.File(p, "r") as hf:
                    if np.max(hf["mask"][:]) > 0:
                        val_tumor_paths.append(p)
            except Exception:
                continue

    val_ds = BraTSSliceDataset(val_tumor_paths, img_size=IMG_SIZE, augment=False, phase="val")
    val_calibration_records = []
    print(f"[Calibration] Processing {len(val_ds)} validation slices for weight calibration...", flush=True)
    for idx in range(len(val_ds)):
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  [Calibration] Slice {idx+1}/{len(val_ds)}...", flush=True)
        img_t, mask_t, meta = val_ds[idx]
        img_t = img_t.unsqueeze(0).to(device)
        mri_np = img_t[0].cpu().numpy()
        gt_np = mask_t.numpy()

        preds = {}
        probs = {}
        for mname, model in models.items():
            pm, pr, _ = predict_single_slice(model, img_t, device=device)
            preds[mname] = pm[0].cpu().numpy()
            probs[mname] = pr[0].cpu().numpy()

        cons_p = np.mean(list(probs.values()), axis=0)
        cons_m = np.argmax(cons_p, axis=0)

        feats = {}
        dices = {}
        for mname in models:
            feats[mname] = extract_reliability_features(preds[mname], probs[mname], mri_np, cons_m)
            dices[mname] = compute_slice_metrics(preds[mname], gt_np)["mean_dice"]

        val_calibration_records.append({"features": feats, "dices": dices})

    print(f"[Calibration] Gathered {len(val_calibration_records)} tumor slice records across {len(selected_val_vols)} validation volumes.")
    engine = AdaptiveDecisionEngine()
    calibrated_weights = engine.calibrate_weights(val_calibration_records)
    print(f"[Calibration] Frozen Calibrated Weights: {calibrated_weights}")

    # 4. Held-Out Test Evaluation
    print("\n" + "-"*60)
    print("[Evaluation] Executing Held-Out Test Benchmark (Case-Wise Primary)...")
    print("-"*60)

    # Containers for Case-Wise Volume Metrics
    case_metrics = {
        "swin_unet": [],
        "medsam": [],
        "vlm": [],
        "fixed_best": [],
        "case_adaptive": [],
        "case_oracle": [],
    }

    # Containers for Slice-Wise Diagnostic Metrics
    slice_diagnostic_metrics = {
        "swin_unet": [],
        "medsam": [],
        "vlm": [],
        "slice_adaptive": [],
        "slice_oracle": [],
    }

    case_selection_counts = {"swin_unet": 0, "medsam": 0, "vlm": 0}
    slice_selection_counts = {"swin_unet": 0, "medsam": 0, "vlm": 0}
    case_oracle_counts = {"swin_unet": 0, "medsam": 0, "vlm": 0}

    case_audit_rows = []
    eval_cache_for_ablation = []

    for v_idx, v_id in enumerate(selected_test_vols):
        print(f"\n[Test Case {v_idx+1}/{len(selected_test_vols)}] Processing Patient Volume: {v_id}...")
        paths = test_vols_map[v_id]

        # Gather tumor-bearing slices with uniform stride
        vol_tumor_paths = []
        for p in paths[::slice_stride]:
            try:
                with h5py.File(p, "r") as hf:
                    if np.max(hf["mask"][:]) > 0:
                        vol_tumor_paths.append(p)
            except Exception:
                continue

        if not vol_tumor_paths:
            print(f"[Warning] No active tumor slices found in {v_id}. Skipping.")
            continue

        vol_ds = BraTSSliceDataset(vol_tumor_paths, img_size=IMG_SIZE, augment=False, phase="test")
        vol_slice_records = []
        vol_gt_slices = []
        vol_mri_slices = []

        for idx in range(len(vol_ds)):
            if (idx + 1) % 10 == 0 or idx == 0:
                print(f"  [Progress] Inferring slice {idx+1}/{len(vol_ds)} of volume {v_id}...", flush=True)
            img_t, mask_t, meta = vol_ds[idx]
            s_idx = meta["slice_idx"]
            img_t = img_t.unsqueeze(0).to(device)
            mri_np = img_t[0].cpu().numpy()
            gt_np = mask_t.numpy()

            preds = {}
            probs = {}
            for mname, model in models.items():
                pm, pr, _ = predict_single_slice(model, img_t, device=device)
                preds[mname] = pm[0].cpu().numpy()
                probs[mname] = pr[0].cpu().numpy()

            vol_slice_records.append({
                "slice_idx": s_idx,
                "predictions": preds,
                "probabilities": probs,
                "mri_slice": mri_np,
            })
            vol_gt_slices.append(gt_np)
            vol_mri_slices.append(mri_np)

        if not vol_slice_records:
            print(f"[Warning] No valid slices processed in {v_id}. Skipping.")
            continue

        num_slices = len(vol_slice_records)
        print(f"  -> Analyzed {num_slices} tumor slices across patient {v_id}.")

        # Stack into 3D volume arrays for whole-volume evaluation
        gt_vol_3d = np.stack(vol_gt_slices, axis=0)  # (D, H, W)

        # 4a. Model-wise 3D Volume Assembly & Metrics
        model_vol_metrics = {}
        model_vol_3d = {}
        for mname in ["swin_unet", "medsam", "vlm"]:
            m_vol_3d = np.stack([s["predictions"][mname] for s in vol_slice_records], axis=0)
            model_vol_3d[mname] = m_vol_3d
            model_vol_metrics[mname] = compute_volume_metrics(m_vol_3d, gt_vol_3d)

        # 4b. CASE ORACLE (Primary Fair Oracle)
        # Evaluates complete volume segmentation for each model and selects the model with highest whole-volume Dice
        case_oracle_mname = max(model_vol_metrics, key=lambda m: model_vol_metrics[m]["mean_dice"])
        case_oracle_counts[case_oracle_mname] += 1
        case_oracle_metrics = model_vol_metrics[case_oracle_mname]

        # 4c. CASE ADAPTIVE DECISION ENGINE
        # Operates WITHOUT access to ground truth. Aggregates slice reliability into volume reliability.
        case_decision = engine.evaluate_patient_volume(vol_slice_records, patient_id=v_id)
        case_chosen_mname = case_decision["selected_model"]
        case_selection_counts[case_chosen_mname] += 1
        case_adaptive_metrics = model_vol_metrics[case_chosen_mname]

        # 4d. FIXED BEST BASELINE (Swin-UNet)
        fixed_best_metrics = model_vol_metrics["swin_unet"]

        # Record volume metrics
        case_metrics["swin_unet"].append(model_vol_metrics["swin_unet"])
        case_metrics["medsam"].append(model_vol_metrics["medsam"])
        case_metrics["vlm"].append(model_vol_metrics["vlm"])
        case_metrics["fixed_best"].append(fixed_best_metrics)
        case_metrics["case_adaptive"].append(case_adaptive_metrics)
        case_metrics["case_oracle"].append(case_oracle_metrics)

        # 4e. Secondary Diagnostic: Slice-Level Selection & Evaluation
        for s_idx_inner, s_rec in enumerate(vol_slice_records):
            s_gt = vol_gt_slices[s_idx_inner]
            s_preds = s_rec["predictions"]
            s_probs = s_rec["probabilities"]
            s_mri = s_rec["mri_slice"]

            s_met_models = {}
            for m in ["swin_unet", "medsam", "vlm"]:
                m_met = compute_slice_metrics(s_preds[m], s_gt)
                s_met_models[m] = m_met
                slice_diagnostic_metrics[m].append(m_met)

            # Slice Oracle
            s_oracle_m = max(s_met_models, key=lambda m: s_met_models[m]["mean_dice"])
            slice_diagnostic_metrics["slice_oracle"].append(s_met_models[s_oracle_m])

            # Slice Adaptive
            s_dec = case_decision["slice_decisions"][s_idx_inner]
            s_chosen_m = s_dec["selected_model"]
            slice_selection_counts[s_chosen_m] += 1
            slice_diagnostic_metrics["slice_adaptive"].append(s_met_models[s_chosen_m])

            # Cache for ablation
            eval_cache_for_ablation.append({
                "slice_id": f"{v_id}_slice_{s_rec['slice_idx']}",
                "predictions": s_preds,
                "features": s_dec["feature_profiles"],
                "target": s_gt,
            })

        # 4f. Case Decision Audit Row
        is_oracle_match = (case_chosen_mname == case_oracle_mname)
        case_audit_rows.append({
            "patient_id": v_id,
            "active_slices": num_slices,
            "swin_vol_dice": round(model_vol_metrics["swin_unet"]["mean_dice"], 4),
            "medsam_vol_dice": round(model_vol_metrics["medsam"]["mean_dice"], 4),
            "vlm_vol_dice": round(model_vol_metrics["vlm"]["mean_dice"], 4),
            "swin_reliability": round(case_decision["volume_scores"]["swin_unet"], 4),
            "medsam_reliability": round(case_decision["volume_scores"]["medsam"], 4),
            "vlm_reliability": round(case_decision["volume_scores"]["vlm"], 4),
            "case_selected_model": case_chosen_mname,
            "case_oracle_model": case_oracle_mname,
            "is_oracle_match": is_oracle_match,
            "selected_vol_dice": round(case_adaptive_metrics["mean_dice"], 4),
            "oracle_vol_dice": round(case_oracle_metrics["mean_dice"], 4),
            "fixed_swin_vol_dice": round(fixed_best_metrics["mean_dice"], 4),
            "decision_rationale": case_decision["decision_rationale"],
        })

        print(f"  [Volume Results] Swin: {model_vol_metrics['swin_unet']['mean_dice']:.4f} | "
              f"MedSAM: {model_vol_metrics['medsam']['mean_dice']:.4f} | "
              f"VLM: {model_vol_metrics['vlm']['mean_dice']:.4f}")
        print(f"  [Decision] Selected: {case_chosen_mname.upper()} (Dice: {case_adaptive_metrics['mean_dice']:.4f}) | "
              f"Oracle: {case_oracle_mname.upper()} (Dice: {case_oracle_metrics['mean_dice']:.4f}) | Match: {is_oracle_match}")

        # 4g. Generate Visual Diagnostic Card for Case
        generate_case_diagnostic_card(
            patient_id=v_id,
            vol_mri=vol_mri_slices,
            vol_gt=vol_gt_slices,
            model_preds={m: [s["predictions"][m] for s in vol_slice_records] for m in ["swin_unet", "medsam", "vlm"]},
            case_decision=case_decision,
            case_oracle_mname=case_oracle_mname,
            model_metrics=model_vol_metrics,
            output_dir=cases_dir,
        )

    # 5. Export Case Decision Audit Table
    df_audit = pd.DataFrame(case_audit_rows)
    audit_csv = diag_dir / "case_decision_audit.csv"
    df_audit.to_csv(audit_csv, index=False)
    print(f"\n[Audit] Exported case decision audit to {audit_csv}")

    # 6. Aggregate Primary Case-Wise Benchmark Table
    primary_rows = []
    primary_keys = [
        ("fixed_best", "Fixed Best Baseline (Swin-UNet)"),
        ("swin_unet", "Swin-UNet (Alone)"),
        ("medsam", "MedSAM (Alone)"),
        ("vlm", "VLM (Alone)"),
        ("case_adaptive", "Case-wise Adaptive Decision Engine (Ours)"),
        ("case_oracle", "Case Oracle (Theoretical Upper Bound)"),
    ]

    for k, label in primary_keys:
        mets = case_metrics[k]
        primary_rows.append({
            "Method": label,
            "Mean_Dice": round(float(np.mean([m["mean_dice"] for m in mets])), 4),
            "Mean_IoU": round(float(np.mean([m["mean_iou"] for m in mets])), 4),
            "Dice_WT": round(float(np.mean([m["dice_wt"] for m in mets])), 4),
            "Dice_TC": round(float(np.mean([m["dice_tc"] for m in mets])), 4),
            "Dice_ET": round(float(np.mean([m["dice_et"] for m in mets])), 4),
            "Precision": round(float(np.mean([m["precision"] for m in mets])), 4),
            "Recall": round(float(np.mean([m["recall"] for m in mets])), 4),
            "F1_Score": round(float(np.mean([m["f1"] for m in mets])), 4),
            "HD95_Mean_px": round(float(np.nanmean([m["hd95_mean_px"] for m in mets])), 4),
        })

    df_primary = pd.DataFrame(primary_rows)
    case_csv = metrics_dir / "case_level_benchmark_metrics.csv"
    case_json = metrics_dir / "case_level_benchmark_metrics.json"
    df_primary.to_csv(case_csv, index=False)
    with open(case_json, "w", encoding="utf-8") as f:
        json.dump(df_primary.to_dict(orient="records"), f, indent=2)

    print("\n" + "="*80)
    print("PRIMARY CASE-WISE BENCHMARK RESULTS (PATIENT VOLUME LEVEL)")
    print("="*80)
    print(df_primary.to_string(index=False))

    # 7. Aggregate Secondary Diagnostic Slice-Wise Table
    secondary_rows = []
    secondary_keys = [
        ("swin_unet", "Swin-UNet (Slice Alone)"),
        ("medsam", "MedSAM (Slice Alone)"),
        ("vlm", "VLM (Slice Alone)"),
        ("slice_adaptive", "Slice-wise Adaptive Decision Engine"),
        ("slice_oracle", "Slice Oracle (Theoretical Slice Bound)"),
    ]

    for k, label in secondary_keys:
        mets = slice_diagnostic_metrics[k]
        secondary_rows.append({
            "Method": label,
            "Mean_Dice": round(float(np.mean([m["mean_dice"] for m in mets])), 4),
            "Mean_IoU": round(float(np.mean([m["mean_iou"] for m in mets])), 4),
            "Dice_WT": round(float(np.mean([m["dice_wt"] for m in mets])), 4),
            "Dice_TC": round(float(np.mean([m["dice_tc"] for m in mets])), 4),
            "Dice_ET": round(float(np.mean([m["dice_et"] for m in mets])), 4),
            "Precision": round(float(np.mean([m["precision"] for m in mets])), 4),
            "Recall": round(float(np.mean([m["recall"] for m in mets])), 4),
            "F1_Score": round(float(np.mean([m["f1"] for m in mets])), 4),
        })

    df_secondary = pd.DataFrame(secondary_rows)
    slice_csv = metrics_dir / "slice_diagnostic_metrics.csv"
    df_secondary.to_csv(slice_csv, index=False)
    print("\n" + "="*80)
    print("SECONDARY DIAGNOSTIC RESULTS (SLICE LEVEL)")
    print("="*80)
    print(df_secondary.to_string(index=False))

    # 8. Selection Distributions
    tot_cases = sum(case_selection_counts.values())
    case_pcts = {m: round((cnt / max(tot_cases, 1)) * 100.0, 2) for m, cnt in case_selection_counts.items()}
    tot_slices = sum(slice_selection_counts.values())
    slice_pcts = {m: round((cnt / max(tot_slices, 1)) * 100.0, 2) for m, cnt in slice_selection_counts.items()}

    dist_payload = {
        "case_selection_counts": case_selection_counts,
        "case_selection_percentages": case_pcts,
        "case_oracle_counts": case_oracle_counts,
        "slice_selection_counts": slice_selection_counts,
        "slice_selection_percentages": slice_pcts,
    }
    with open(metrics_dir / "case_selection_distribution.json", "w", encoding="utf-8") as f:
        json.dump(dist_payload, f, indent=2)

    # 9. Publication-Quality Figures
    generate_publication_plots(df_primary, df_secondary, case_pcts, plots_dir)

    # 10. Validation-Calibrated Feature Ablation Study
    print("\n" + "-"*60)
    print("[Ablation] Executing Validation-Calibrated Feature Ablation Study...")
    print("-"*60)
    from src.decision_engine.ablation import run_ablation_evaluation
    df_ablation = run_ablation_evaluation(eval_cache_for_ablation)
    abl_csv = ablation_dir / "ablation_summary.csv"
    df_ablation.to_csv(abl_csv, index=False)
    print(df_ablation.to_string(index=False))
    generate_ablation_plot(df_ablation, ablation_dir)

    print("\n" + "="*80)
    print("PHASE 1 EXPERIMENTAL EXECUTION COMPLETED SUCCESSFULLY")
    print("="*80)

    return df_primary, df_secondary, df_audit, df_ablation


def generate_case_diagnostic_card(
    patient_id: str,
    vol_mri: List[np.ndarray],
    vol_gt: List[np.ndarray],
    model_preds: Dict[str, List[np.ndarray]],
    case_decision: Dict[str, Any],
    case_oracle_mname: str,
    model_metrics: Dict[str, Dict[str, float]],
    output_dir: Path,
):
    """
    Generates a high-resolution visual diagnostic card for a patient case.
    Shows the central tumor slice across modalities, models, ground truth, and decision metadata.
    """
    mid_idx = len(vol_mri) // 2
    mri = vol_mri[mid_idx]
    gt = vol_gt[mid_idx]

    flair = mri[0]
    t1ce = mri[2]

    swin_p = model_preds["swin_unet"][mid_idx]
    medsam_p = model_preds["medsam"][mid_idx]
    vlm_p = model_preds["vlm"][mid_idx]

    chosen_m = case_decision["selected_model"]
    chosen_p = model_preds[chosen_m][mid_idx]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # Row 1: MRI Modalities & GT
    axes[0, 0].imshow(flair, cmap="gray")
    axes[0, 0].set_title(f"FLAIR (Modality 0)\nPatient: {patient_id}", fontsize=10, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(t1ce, cmap="gray")
    axes[0, 1].set_title("T1ce (Modality 2)\nEnhancing Core", fontsize=10, fontweight="bold")
    axes[0, 1].axis("off")

    cmap_mask = plt.colormaps.get_cmap("viridis").resampled(4)
    im_gt = axes[0, 2].imshow(gt, cmap=cmap_mask, vmin=0, vmax=3)
    axes[0, 2].set_title("Ground Truth Mask\n(1=NCR, 2=ED, 3=ET)", fontsize=10, fontweight="bold")
    axes[0, 2].axis("off")

    # Decision Engine Selected Mask
    is_match = (chosen_m == case_oracle_mname)
    status_text = "MATCHES ORACLE" if is_match else "DIVERGES FROM ORACLE"
    status_color = "#2b7b3b" if is_match else "#b83227"

    axes[0, 3].imshow(chosen_p, cmap=cmap_mask, vmin=0, vmax=3)
    axes[0, 3].set_title(f"Adaptive Engine Selection\n{chosen_m.upper()} [{status_text}]",
                         fontsize=10, fontweight="bold", color=status_color)
    axes[0, 3].axis("off")

    # Row 2: Candidate Models & Audit Details
    axes[1, 0].imshow(swin_p, cmap=cmap_mask, vmin=0, vmax=3)
    axes[1, 0].set_title(f"Swin-UNet\nVol Dice: {model_metrics['swin_unet']['mean_dice']:.4f}\nRel: {case_decision['volume_scores']['swin_unet']:.3f}",
                         fontsize=9)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(medsam_p, cmap=cmap_mask, vmin=0, vmax=3)
    axes[1, 1].set_title(f"MedSAM\nVol Dice: {model_metrics['medsam']['mean_dice']:.4f}\nRel: {case_decision['volume_scores']['medsam']:.3f}",
                         fontsize=9)
    axes[1, 1].axis("off")

    axes[1, 2].imshow(vlm_p, cmap=cmap_mask, vmin=0, vmax=3)
    axes[1, 2].set_title(f"VLM\nVol Dice: {model_metrics['vlm']['mean_dice']:.4f}\nRel: {case_decision['volume_scores']['vlm']:.3f}",
                         fontsize=9)
    axes[1, 2].axis("off")

    # Audit & Rationale Card
    axes[1, 3].axis("off")
    card_text = (
        f"DECISION AUDIT CARD\n"
        f"-----------------------------\n"
        f"Patient ID: {patient_id}\n"
        f"Active Slices: {len(vol_mri)}\n"
        f"Case Oracle: {case_oracle_mname.upper()} (Dice: {model_metrics[case_oracle_mname]['mean_dice']:.4f})\n"
        f"Engine Pick: {chosen_m.upper()} (Dice: {model_metrics[chosen_m]['mean_dice']:.4f})\n"
        f"Fixed Swin: (Dice: {model_metrics['swin_unet']['mean_dice']:.4f})\n\n"
        f"Clinical Rationale:\n{case_decision['decision_rationale']}"
    )
    axes[1, 3].text(0.05, 0.95, card_text, fontsize=8.5, va="top", ha="left", wrap=True,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#ced4da", lw=1.5))

    plt.tight_layout()
    card_path = output_dir / f"{patient_id}_diagnostic_card.png"
    plt.savefig(card_path, dpi=160)
    plt.close()


def generate_publication_plots(
    df_primary: pd.DataFrame,
    df_secondary: pd.DataFrame,
    case_pcts: Dict[str, float],
    plots_dir: Path,
):
    # 1. Primary Benchmark Bar Plot (Fixed Swin vs Case Adaptive vs Case Oracle)
    fig, ax = plt.subplots(figsize=(12, 6))
    methods = df_primary["Method"].tolist()
    dices = df_primary["Mean_Dice"].tolist()
    ious = df_primary["Mean_IoU"].tolist()
    f1s = df_primary["F1_Score"].tolist()

    x = np.arange(len(methods))
    width = 0.25

    colors_d = ["#2b5c8f", "#4a7bb0", "#769fcd", "#b0c4de", "#1e3d59", "#17b978"]
    rects1 = ax.bar(x - width, dices, width, label="Whole-Volume Mean Dice", color="#2b5c8f", edgecolor="black", alpha=0.9)
    rects2 = ax.bar(x, ious, width, label="Whole-Volume Mean IoU", color="#3ea672", edgecolor="black", alpha=0.9)
    rects3 = ax.bar(x + width, f1s, width, label="F1 Score", color="#e6843b", edgecolor="black", alpha=0.9)

    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_title("Primary Benchmark: Case-Wise Adaptive Decision Engine vs Fair Case Oracle", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (Ours)", "\n(Ours)").replace(" (Theoretical Upper Bound)", "\n(Oracle)") for m in methods],
                       rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for r in rects1:
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.015, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    p1 = plots_dir / "phase1_model_comparison_bar.png"
    plt.savefig(p1, dpi=180)
    plt.close()
    print(f"[Plots] Saved primary model comparison bar to {p1}")

    # 2. Case Selection Distribution Pie Chart
    fig, ax = plt.subplots(figsize=(7, 7))
    labels = [f"{m.upper()}\n({pct:.1f}%)" for m, pct in case_pcts.items()]
    colors = ["#2b5c8f", "#d9534f", "#f0ad4e"]
    ax.pie(list(case_pcts.values()), labels=labels, autopct="%1.1f%%", colors=colors, startangle=140,
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title("Case-Wise Model Selection Distribution (Patient Level)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p2 = plots_dir / "phase1_selection_distribution_pie.png"
    plt.savefig(p2, dpi=180)
    plt.close()
    print(f"[Plots] Saved selection distribution chart to {p2}")

    # 3. Secondary Diagnostic: Slice Adaptive vs Slice Oracle
    fig, ax = plt.subplots(figsize=(10, 5))
    s_methods = df_secondary["Method"].tolist()
    s_dices = df_secondary["Mean_Dice"].tolist()
    s_ious = df_secondary["Mean_IoU"].tolist()

    x_s = np.arange(len(s_methods))
    w_s = 0.35
    ax.bar(x_s - w_s/2, s_dices, w_s, label="Slice Mean Dice", color="#34495e", edgecolor="black", alpha=0.9)
    ax.bar(x_s + w_s/2, s_ious, w_s, label="Slice Mean IoU", color="#16a085", edgecolor="black", alpha=0.9)

    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_title("Secondary Diagnostic Experiment: Slice-Wise Adaptive Engine vs Slice Oracle", fontsize=12, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels(s_methods, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    p3 = plots_dir / "slice_diagnostic_comparison.png"
    plt.savefig(p3, dpi=180)
    plt.close()
    print(f"[Plots] Saved slice diagnostic plot to {p3}")


def generate_ablation_plot(df_ablation: pd.DataFrame, ablation_dir: Path):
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
    ax2.set_ylabel("Oracle Match Accuracy (%)", color="#d9534f", fontsize=11, fontweight="bold")
    ax.set_title("Validation-Calibrated Reliability Feature Ablation Study", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in configs], rotation=0, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    abl_path = ablation_dir / "ablation_comparison_bar.png"
    plt.savefig(abl_path, dpi=180)
    plt.close()
    print(f"[Plots] Saved ablation plot to {abl_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Corrected Phase 1 Benchmark")
    parser.add_argument("--val_vols", type=int, default=2, help="Number of validation volumes for calibration")
    parser.add_argument("--test_vols", type=int, default=4, help="Number of held-out test volumes for evaluation")
    parser.add_argument("--stride", type=int, default=2, help="Slice stride across tumor slices")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu or cuda)")
    args = parser.parse_args()

    run_corrected_phase1_benchmark(
        val_vols_count=args.val_vols,
        test_vols_count=args.test_vols,
        slice_stride=args.stride,
        device=args.device,
    )

