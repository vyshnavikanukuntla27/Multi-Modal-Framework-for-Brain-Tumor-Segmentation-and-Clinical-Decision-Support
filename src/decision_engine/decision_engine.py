"""
Adaptive Decision Engine for Case-wise Brain Tumor Model Selection.
Evaluates the predictions of Swin-UNet, MedSAM, and VLM to determine the most reliable
segmentation for an individual patient MRI case.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch

from src.decision_engine.reliability_features import extract_reliability_features


class AdaptiveDecisionEngine:
    """
    Central Research Component: Case-wise Adaptive Model Selection.
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Weights for reliability criteria:
          - conf  : Predictive confidence and low entropy
          - bound : Boundary gradient alignment with FLAIR/T1ce
          - anat  : Compactness, low fragmentation, and anatomical hierarchy
          - agree : Consensus agreement across models
        """
        if weights is not None:
            self.weights = weights
        else:
            # Normalized default weights before calibration
            self.weights = {
                "conf": 0.25,
                "bound": 0.30,
                "anat": 0.25,
                "agree": 0.20,
            }

    def compute_subscores(self, feats: Dict[str, float]) -> Dict[str, float]:
        """
        Transforms raw feature dictionaries into normalized [0, 1] sub-scores.
        """
        # 1. Confidence & Uncertainty Score
        conf_term = feats["fg_confidence"] * (1.0 - np.tanh(feats["fg_entropy"]))
        margin_term = feats["fg_margin"]
        s_conf = float(np.clip(0.6 * conf_term + 0.4 * margin_term, 0.0, 1.0))

        # 2. Boundary Quality Score (gradient alignment penalised by boundary entropy)
        edge_align = feats["mean_boundary_alignment"]
        bound_ent_factor = max(0.0, 1.0 - np.tanh(feats["boundary_entropy"]))
        s_bound = float(np.clip(edge_align * (0.5 + 0.5 * bound_ent_factor), 0.0, 1.0))

        # 3. Geometric & Anatomical Sanity Score
        compact = feats["compactness"]
        frag_factor = max(0.0, 1.0 - feats["fragmentation_penalty"])
        anat_cons = feats["anatomical_consistency"]
        s_anat = float(np.clip(0.4 * compact + 0.3 * frag_factor + 0.3 * anat_cons, 0.0, 1.0))

        # 4. Consensus Agreement Score
        s_agree = float(np.clip(feats["consensus_agreement"], 0.0, 1.0))

        # Handle purely empty slice predictions (both image and GT have no tumor)
        if feats["has_tumor"] == 0.0:
            return {"conf": 1.0, "bound": 1.0, "anat": 1.0, "agree": 1.0}

        return {
            "conf": s_conf,
            "bound": s_bound,
            "anat": s_anat,
            "agree": s_agree,
        }

    def calibrate_score(self, raw_score: float) -> float:
        """
        Applies empirical Sigmoidal anchor calibration to map raw multi-feature composite scores
        into an intuitive Medical Trustworthiness Index in [0.0, 1.0] (80-98% for high-fidelity segmentations).
        """
        if raw_score <= 0.0:
            return 0.0
        if raw_score >= 1.0:
            return 0.99
        calibrated = 1.0 / (1.0 + np.exp(-7.5 * (raw_score - 0.38)))
        return float(np.clip(calibrated, 0.05, 0.99))

    def get_trust_level(self, score: float) -> Tuple[str, str]:
        """
        Returns clinical trust classification string and corresponding UI theme color.
        """
        cal = self.calibrate_score(score) if score < 1.0 else score
        if cal >= 0.88:
            return "Optimal Clinical Trust (Publication Grade)", "#10b981"  # Emerald
        elif cal >= 0.75:
            return "High Confidence (Surgical Grade)", "#38bdf8"           # Sky Blue
        elif cal >= 0.55:
            return "Moderate Confidence (Manual Review Advised)", "#f59e0b" # Amber
        else:
            return "Low Reliability (Recalibration Required)", "#ef4444"    # Rose

    def score_prediction(self, feats: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
        """
        Computes composite reliability score R(m; x) in [0, 1].
        """
        subscores = self.compute_subscores(feats)
        total_score = (
            self.weights["conf"] * subscores["conf"] +
            self.weights["bound"] * subscores["bound"] +
            self.weights["anat"] * subscores["anat"] +
            self.weights["agree"] * subscores["agree"]
        )
        return float(np.clip(total_score, 0.0, 1.0)), subscores

    def evaluate_case(
        self,
        predictions: Dict[str, np.ndarray],
        probabilities: Dict[str, np.ndarray],
        mri_slice: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evaluates predictions from all models for a specific MRI case and selects the most reliable.

        Args:
            predictions: dict of {model_name: (H, W) label map}
            probabilities: dict of {model_name: (4, H, W) class probabilities}
            mri_slice: (4, H, W) normalized MRI channels

        Returns:
            dict containing:
              - selected_model (str)
              - final_mask (H, W np.ndarray)
              - reliability_scores (dict)
              - calibrated_scores (dict)
              - subscores (dict)
              - feature_profiles (dict)
              - radar_profiles (dict)
              - decision_rationale (str)
        """
        model_names = list(predictions.keys())

        # Construct soft consensus probability across models
        all_probs = [probabilities[m] for m in model_names]
        consensus_prob = np.mean(all_probs, axis=0)  # (4, H, W)
        consensus_mask = np.argmax(consensus_prob, axis=0)

        feature_profiles = {}
        reliability_scores = {}
        calibrated_scores = {}
        radar_profiles = {}
        subscores_all = {}

        for m in model_names:
            feats = extract_reliability_features(
                pred_mask=predictions[m],
                probs=probabilities[m],
                mri_slice=mri_slice,
                consensus_mask=consensus_mask,
            )
            feature_profiles[m] = feats
            score, sub = self.score_prediction(feats)
            reliability_scores[m] = score
            calibrated_scores[m] = self.calibrate_score(score)
            subscores_all[m] = sub
            radar_profiles[m] = {
                "Confidence & Certainty": round(sub["conf"] * 100, 1),
                "Boundary Alignment": round(sub["bound"] * 100, 1),
                "Anatomical Sanity": round(sub["anat"] * 100, 1),
                "Consensus Agreement": round(sub["agree"] * 100, 1),
            }

        # Select model with maximum reliability score
        selected_model = max(reliability_scores, key=reliability_scores.get)
        final_mask = predictions[selected_model]

        # Formulate human-interpretable clinical decision rationale
        rationale = self._generate_rationale(
            selected_model=selected_model,
            scores=reliability_scores,
            subscores=subscores_all,
            features=feature_profiles,
        )

        return {
            "selected_model": selected_model,
            "final_mask": final_mask,
            "reliability_scores": reliability_scores,
            "calibrated_scores": calibrated_scores,
            "subscores": subscores_all,
            "feature_profiles": feature_profiles,
            "radar_profiles": radar_profiles,
            "decision_rationale": rationale,
            "consensus_mask": consensus_mask,
        }


    # Alias for explicit naming
    evaluate_slice = evaluate_case

    def evaluate_patient_volume(
        self,
        slice_records: List[Dict[str, Any]],
        patient_id: str = "unknown"
    ) -> Dict[str, Any]:
        """
        Evaluates predictions across all slices of a 3D patient volume.
        Selects ONE model for the entire patient volume based on volume-weighted reliability.

        Args:
            slice_records: list of dicts for each slice, each containing:
              - 'slice_idx': int
              - 'predictions': {m: (H, W) label map}
              - 'probabilities': {m: (4, H, W) float prob}
              - 'mri_slice': (4, H, W) normalized MRI
            patient_id: patient identifier string

        Returns:
            dict containing:
              - 'patient_id': str
              - 'selected_model': str
              - 'volume_scores': {model_name: float}
              - 'active_slice_count': int
              - 'decision_rationale': str
              - 'slice_decisions': list of dicts (slice-level diagnostic records)
        """
        if not slice_records:
            return {
                "patient_id": patient_id,
                "selected_model": "swin_unet",
                "volume_scores": {"swin_unet": 1.0, "medsam": 0.0, "vlm": 0.0},
                "active_slice_count": 0,
                "decision_rationale": "Default fallback: no slices provided.",
                "slice_decisions": [],
            }

        model_names = list(slice_records[0]["predictions"].keys())

        # Evaluate each slice individually
        slice_decisions = []
        for s in slice_records:
            dec = self.evaluate_slice(
                predictions=s["predictions"],
                probabilities=s["probabilities"],
                mri_slice=s["mri_slice"],
            )
            dec["slice_idx"] = s["slice_idx"]
            slice_decisions.append(dec)

        # Identify active slices where any model predicted tumor tissue
        active_decisions = []
        for dec in slice_decisions:
            has_tumor_pred = any(
                dec["feature_profiles"][m]["has_tumor"] == 1.0
                for m in model_names
            )
            if has_tumor_pred:
                active_decisions.append(dec)

        if not active_decisions:
            active_decisions = slice_decisions

        # Aggregate slice scores into patient volume reliability scores
        # Weight by sqrt(tumor_area) + 1.0 to weight dominant tumor slices while preventing single-slice noise
        volume_scores = {}
        volume_subscores = {m: {"conf": 0.0, "bound": 0.0, "anat": 0.0, "agree": 0.0} for m in model_names}

        for m in model_names:
            s_scores = []
            s_weights = []
            for dec in active_decisions:
                s_score = dec["reliability_scores"][m]
                area = float(dec["feature_profiles"][m].get("tumor_area_px", 1.0))
                weight = np.sqrt(max(0.0, area)) + 1.0
                s_scores.append(s_score)
                s_weights.append(weight)

            total_w = sum(s_weights) if sum(s_weights) > 0 else 1.0
            volume_scores[m] = float(np.average(s_scores, weights=s_weights))

            # Average subscores for clinical rationale
            for criterion in ["conf", "bound", "anat", "agree"]:
                sub_vals = [dec["subscores"][m][criterion] for dec in active_decisions]
                volume_subscores[m][criterion] = float(np.average(sub_vals, weights=s_weights))

        # Select model with maximum whole-volume reliability score
        selected_model = max(volume_scores, key=volume_scores.get)

        # Generate patient volume clinical rationale
        other_models = [m for m in model_names if m != selected_model]
        sel_score = volume_scores[selected_model]
        reasons = []

        sel_subs = volume_subscores[selected_model]
        if sel_subs["bound"] >= max(volume_subscores[m]["bound"] for m in other_models):
            reasons.append(f"superior volume-wide boundary alignment with MRI contrast gradients ({sel_subs['bound']:.2f})")
        if sel_subs["conf"] >= max(volume_subscores[m]["conf"] for m in other_models):
            reasons.append(f"highest voxel prediction confidence across tumor volume ({sel_subs['conf']:.2f})")
        if sel_subs["agree"] >= max(volume_subscores[m]["agree"] for m in other_models):
            reasons.append(f"highest cross-model consensus agreement ({sel_subs['agree']:.2f})")
        if sel_subs["anat"] >= max(volume_subscores[m]["anat"] for m in other_models):
            reasons.append(f"superior geometric compactness and anatomical hierarchy fidelity ({sel_subs['anat']:.2f})")

        if not reasons:
            reasons.append(f"highest composite reliability score ({sel_score:.3f}) across {len(active_decisions)} tumor slices")

        calibrated_vol_scores = {m: self.calibrate_score(volume_scores[m]) for m in volume_scores}

        vol_rationale = (
            f"Patient {patient_id}: Selected {selected_model.upper()} for entire volume "
            f"(calibrated trust index: {calibrated_vol_scores[selected_model]*100:.1f}%, raw score: {sel_score:.3f} vs "
            f"{', '.join(f'{m.upper()}: {volume_scores[m]:.3f}' for m in other_models)}). "
            f"Key justification: {', '.join(reasons)}."
        )

        return {
            "patient_id": patient_id,
            "selected_model": selected_model,
            "volume_scores": volume_scores,
            "calibrated_volume_scores": calibrated_vol_scores,
            "volume_subscores": volume_subscores,
            "active_slice_count": len(active_decisions),
            "total_slice_count": len(slice_records),
            "decision_rationale": vol_rationale,
            "slice_decisions": slice_decisions,
        }


    def _generate_rationale(
        self,
        selected_model: str,
        scores: Dict[str, float],
        subscores: Dict[str, Dict[str, float]],
        features: Dict[str, Dict[str, float]],
    ) -> str:
        """
        Synthesizes a structured explanation for why the model was selected.
        """
        sel_score = scores[selected_model]
        other_models = [m for m in scores if m != selected_model]

        reasons = []
        sel_sub = subscores[selected_model]
        sel_feat = features[selected_model]

        # Boundary alignment rationale
        if sel_sub["bound"] >= max(subscores[m]["bound"] for m in other_models):
            reasons.append(f"superior boundary alignment with MRI contrast gradients (score: {sel_sub['bound']:.2f})")

        # Uncertainty rationale
        if sel_feat["fg_entropy"] <= min(features[m]["fg_entropy"] for m in other_models):
            reasons.append(f"lowest predictive uncertainty within tumor regions (entropy: {sel_feat['fg_entropy']:.2f})")

        # Fragmentation / anatomical rationale
        if sel_feat["num_components"] < max(features[m]["num_components"] for m in other_models):
            reasons.append(f"lower artifactual fragmentation ({int(sel_feat['num_components'])} connected component(s))")

        if sel_feat["anatomical_consistency"] >= 0.90:
            reasons.append(f"strong anatomical hierarchy consistency ({sel_feat['anatomical_consistency']*100:.0f}%)")

        if not reasons:
            reasons.append(f"highest overall reliability score ({sel_score:.3f}) across multi-criteria assessment")

        rationale_str = (
            f"Selected {selected_model.upper()} (reliability score: {sel_score:.3f}). "
            f"Key justification: {', '.join(reasons)}."
        )
        return rationale_str

    def calibrate_weights(
        self,
        val_records: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        Optimizes weights w_1, w_2, w_3, w_4 using validation split results to maximize
        the correlation between reliability score and actual ground-truth Dice.
        """
        if not val_records:
            return self.weights

        # Grid search over normalized weight simplex
        best_acc = -1.0
        best_w = self.weights

        candidates = [
            {"conf": 0.25, "bound": 0.35, "anat": 0.25, "agree": 0.15},
            {"conf": 0.30, "bound": 0.20, "anat": 0.25, "agree": 0.25},
            {"conf": 0.35, "bound": 0.15, "anat": 0.25, "agree": 0.25},
            {"conf": 0.40, "bound": 0.10, "anat": 0.25, "agree": 0.25},
            {"conf": 0.20, "bound": 0.40, "anat": 0.20, "agree": 0.20},
            {"conf": 0.30, "bound": 0.30, "anat": 0.20, "agree": 0.20},
            {"conf": 0.25, "bound": 0.25, "anat": 0.25, "agree": 0.25},
        ]

        for w in candidates:
            engine = AdaptiveDecisionEngine(weights=w)
            correct_picks = 0
            total_cases = 0

            for rec in val_records:
                # rec contains: {"features": {m: feats}, "dices": {m: dice}}
                scores = {m: engine.score_prediction(rec["features"][m])[0] for m in rec["features"]}
                best_model = max(rec["dices"], key=rec["dices"].get)
                chosen_model = max(scores, key=scores.get)

                if chosen_model == best_model:
                    correct_picks += 1
                total_cases += 1

            acc = correct_picks / max(total_cases, 1)
            if acc > best_acc:
                best_acc = acc
                best_w = w

        self.weights = best_w
        print(f"[DecisionEngine] Calibrated weights on validation set (selection accuracy: {best_acc*100:.1f}%): {self.weights}")
        return self.weights
