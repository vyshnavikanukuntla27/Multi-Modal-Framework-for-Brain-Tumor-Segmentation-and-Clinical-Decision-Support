"""
Feature Ablation Study Engine for Adaptive Decision Engine.
Quantifies the impact of each reliability component on overall selection quality and test metrics.
"""

from typing import Dict, List, Any
import numpy as np
import pandas as pd

from src.decision_engine.decision_engine import AdaptiveDecisionEngine
from src.evaluation.metrics import compute_slice_metrics


ABLATION_CONFIGS = {
    "Full_Decision_Engine": {"conf": 0.25, "bound": 0.35, "anat": 0.25, "agree": 0.15},
    "Ablated_No_Boundary":  {"conf": 0.40, "bound": 0.00, "anat": 0.35, "agree": 0.25},
    "Ablated_No_Entropy":   {"conf": 0.00, "bound": 0.50, "anat": 0.30, "agree": 0.20},
    "Ablated_No_Anatomy":   {"conf": 0.35, "bound": 0.45, "anat": 0.00, "agree": 0.20},
    "Ablated_No_Consensus": {"conf": 0.35, "bound": 0.40, "anat": 0.25, "agree": 0.00},
}


def run_ablation_evaluation(
    eval_records: List[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Runs ablation experiment across cached evaluation records.
    Each record contains:
      - 'predictions': {model_name: mask}
      - 'features': {model_name: features}
      - 'target': ground truth mask
      - 'slice_id': slice identifier

    Returns:
        pd.DataFrame comparing Mean Dice, Mean IoU, Selection Accuracy for each ablated variant.
    """
    results = []

    for name, weights in ABLATION_CONFIGS.items():
        engine = AdaptiveDecisionEngine(weights=weights)
        dices = []
        ious = []
        oracle_matches = 0
        total = 0

        for rec in eval_records:
            preds = rec["predictions"]
            feats = rec["features"]
            gt = rec["target"]

            # Calculate actual dice for each model on this slice
            actual_dices = {}
            for m in preds:
                m_dice = compute_slice_metrics(preds[m], gt)["mean_dice"]
                actual_dices[m] = m_dice

            oracle_model = max(actual_dices, key=actual_dices.get)

            # Score using ablated engine
            scores = {m: engine.score_prediction(feats[m])[0] for m in preds}
            chosen_model = max(scores, key=scores.get)

            if chosen_model == oracle_model:
                oracle_matches += 1

            chosen_mask = preds[chosen_model]
            metrics = compute_slice_metrics(chosen_mask, gt)
            dices.append(metrics["mean_dice"])
            ious.append(metrics["mean_iou"])
            total += 1

        selection_acc = (oracle_matches / max(total, 1)) * 100.0
        mean_dice = float(np.mean(dices)) if dices else 0.0
        mean_iou = float(np.mean(ious)) if ious else 0.0

        results.append({
            "Configuration": name,
            "Mean_Dice": round(mean_dice, 4),
            "Mean_IoU": round(mean_iou, 4),
            "Oracle_Selection_Accuracy_%": round(selection_acc, 2),
            "Weight_Conf": weights["conf"],
            "Weight_Bound": weights["bound"],
            "Weight_Anat": weights["anat"],
            "Weight_Agree": weights["agree"],
        })

    df = pd.DataFrame(results).sort_values("Mean_Dice", ascending=False)
    return df
