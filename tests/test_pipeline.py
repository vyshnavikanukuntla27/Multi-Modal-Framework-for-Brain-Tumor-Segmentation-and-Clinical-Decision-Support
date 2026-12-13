"""
Comprehensive Test Suite for Phase 1 Multi-Model Framework and Adaptive Decision Engine.
Tests:
  1. Zero-leakage volume splitting in BraTS2020Adapter
  2. Model loading and forward pass from checkpoints
  3. Reliability feature extraction (uncertainty, boundary, geometry, consensus)
  4. Case-wise Adaptive Decision Engine selection and rationale generation
  5. Clinical quantification and report compilation
"""
import os
import sys
import unittest
from pathlib import Path
import numpy as np
import torch

# Setup Project Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.phase1_config import DATA_DIR_BRATS, CHECKPOINTS, IMG_SIZE
from src.data.brats_adapter import BraTS2020Adapter
from src.models.model_registry import build_model, predict_single_slice
from src.evaluation.metrics import compute_slice_metrics
from src.decision_engine.reliability_features import extract_reliability_features
from src.decision_engine.decision_engine import AdaptiveDecisionEngine
from src.quantification.tumor_quant import compute_tumor_quantification
from src.quantification.clinical_planner import compute_surgical_metrics, compute_rano_diameters
from src.reporting.case_report import generate_clinical_decision_report


class TestPhase1Pipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.adapter = BraTS2020Adapter(data_dir=str(DATA_DIR_BRATS))

    def test_01_zero_leakage_volume_splitting(self):
        """Verifies volume-level partitioning guarantees zero patient slice leakage."""
        train_p, val_p, test_p = self.adapter.get_patient_splits(seed=42)
        self.assertGreater(len(train_p), 0)
        self.assertGreater(len(val_p), 0)
        self.assertGreater(len(test_p), 0)

        # Extract patient IDs from filenames
        def get_vols(paths):
            return set(os.path.basename(p).split("_slice_")[0] for p in paths)

        train_vols = get_vols(train_p)
        val_vols = get_vols(val_p)
        test_vols = get_vols(test_p)

        # Strict disjoint set assertion
        self.assertEqual(len(train_vols.intersection(val_vols)), 0, "Leakage between Train and Val!")
        self.assertEqual(len(train_vols.intersection(test_vols)), 0, "Leakage between Train and Test!")
        self.assertEqual(len(val_vols.intersection(test_vols)), 0, "Leakage between Val and Test!")
        print(f"[Test] Zero-leakage verified: {len(train_vols)} train, {len(val_vols)} val, {len(test_vols)} test volumes.")

    def test_02_model_checkpoints_and_shapes(self):
        """Verifies that all five models (Swin-UNet, Swin-UNETR, VM-UNet, MedSAM, VLM) produce (1, 4, 128, 128) outputs."""
        dummy_input = torch.randn(1, 4, IMG_SIZE, IMG_SIZE)
        for mname in ["swin_unet", "swin_unetr", "mamba_unet", "medsam", "vlm"]:
            ckpt = CHECKPOINTS.get(mname, None)
            model = build_model(mname, img_size=IMG_SIZE, checkpoint_path=ckpt)
            pred_mask, probs, entropy = predict_single_slice(model, dummy_input)

            self.assertEqual(pred_mask.shape, (1, IMG_SIZE, IMG_SIZE))
            self.assertEqual(probs.shape, (1, 4, IMG_SIZE, IMG_SIZE))
            self.assertEqual(entropy.shape, (1, IMG_SIZE, IMG_SIZE))
            self.assertFalse(torch.isnan(probs).any())
            print(f"[Test] {mname} verified successfully.")

    def test_03_reliability_features(self):
        """Verifies that reliability features are computed without NaNs or Infs."""
        dummy_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.int64)
        dummy_mask[40:80, 40:80] = 2  # Edema
        dummy_mask[50:70, 50:70] = 3  # Enhancing Tumor
        dummy_probs = np.full((4, IMG_SIZE, IMG_SIZE), 0.1, dtype=np.float32)
        dummy_probs[2, 40:80, 40:80] = 0.8
        dummy_probs[3, 50:70, 50:70] = 0.85
        dummy_mri = np.random.randn(4, IMG_SIZE, IMG_SIZE).astype(np.float32)

        feats = extract_reliability_features(dummy_mask, dummy_probs, dummy_mri)
        self.assertIn("fg_confidence", feats)
        self.assertIn("mean_boundary_alignment", feats)
        self.assertIn("compactness", feats)
        self.assertIn("anatomical_consistency", feats)

        for k, v in feats.items():
            self.assertFalse(np.isnan(v), f"Feature {k} is NaN")
            self.assertFalse(np.isinf(v), f"Feature {k} is Inf")
        print("[Test] Reliability features verified.")

    def test_04_decision_engine_and_calibration(self):
        """Verifies AdaptiveDecisionEngine selection, calibrated trustworthiness, and radar profiles."""
        engine = AdaptiveDecisionEngine()

        # Construct synthetic model predictions
        h, w = IMG_SIZE, IMG_SIZE
        mri = np.random.randn(4, h, w).astype(np.float32)

        swin_mask = np.zeros((h, w), dtype=np.int64)
        swin_mask[30:80, 30:80] = 2
        swin_probs = np.full((4, h, w), 0.05, dtype=np.float32)
        swin_probs[2, 30:80, 30:80] = 0.85

        med_mask = np.zeros((h, w), dtype=np.int64)
        med_mask[45:75, 45:75] = 2
        med_probs = np.full((4, h, w), 0.05, dtype=np.float32)
        med_probs[2, 45:75, 45:75] = 0.80

        vlm_mask = np.zeros((h, w), dtype=np.int64)
        vlm_mask[40:70, 40:70] = 2
        vlm_probs = np.full((4, h, w), 0.05, dtype=np.float32)
        vlm_probs[2, 40:70, 40:70] = 0.75

        predictions = {"swin_unet": swin_mask, "medsam": med_mask, "vlm": vlm_mask}
        probabilities = {"swin_unet": swin_probs, "medsam": med_probs, "vlm": vlm_probs}

        decision = engine.evaluate_case(predictions, probabilities, mri)

        self.assertIn(decision["selected_model"], ["swin_unet", "medsam", "vlm"])
        self.assertEqual(decision["final_mask"].shape, (h, w))
        self.assertIn("calibrated_scores", decision)
        self.assertIn("radar_profiles", decision)
        self.assertGreater(len(decision["decision_rationale"]), 10)
        
        # Test calibration
        cal_val = decision["calibrated_scores"][decision["selected_model"]]
        self.assertGreaterEqual(cal_val, 0.0)
        self.assertLessEqual(cal_val, 1.0)
        
        print(f"[Test] Decision Engine selected: {decision['selected_model']}")
        print(f"[Test] Calibrated Trust Index: {cal_val*100:.1f}%")
        print(f"[Test] Rationale: {decision['decision_rationale']}")

    def test_05_neurosurgical_cds_and_rano(self):
        """Verifies RANO criteria, lobar localization, and surgical resectability index."""
        mask = np.zeros((128, 128), dtype=np.int64)
        mask[30:70, 40:80] = 2  # Edema
        mask[45:55, 50:60] = 3  # Core

        surg = compute_surgical_metrics(mask)
        self.assertGreater(surg["tumor_volume_cm3"], 0.0)
        self.assertIn("rano_d1_mm", surg)
        self.assertIn("rano_spd_mm2", surg)
        self.assertIn("anatomical_lobe", surg)
        self.assertIn("molecular_risk_heuristic", surg)
        self.assertGreater(surg["resectability_index"], 0.0)
        print(f"[Test] Neurosurgical CDS verified: Volume {surg['tumor_volume_cm3']:.2f} cm³, RANO D1: {surg['rano_d1_mm']} mm, Lobe: {surg['anatomical_lobe']}.")

    def test_06_quantification_and_reporting(self):
        """Verifies clinical report synthesis."""
        mask = np.zeros((128, 128), dtype=np.int64)
        mask[40:60, 40:60] = 1  # NCR
        mask[60:80, 60:80] = 2  # ED
        mask[50:60, 50:60] = 3  # ET

        decision_dummy = {
            "selected_model": "swin_unet",
            "final_mask": mask,
            "reliability_scores": {"swin_unet": 0.84, "medsam": 0.78, "vlm": 0.72},
            "subscores": {
                "swin_unet": {"conf": 0.85, "bound": 0.82, "anat": 0.90, "agree": 0.80},
                "medsam": {"conf": 0.75, "bound": 0.85, "anat": 0.80, "agree": 0.75},
                "vlm": {"conf": 0.70, "bound": 0.72, "anat": 0.75, "agree": 0.70},
            },
            "decision_rationale": "Selected SWIN_UNET due to superior confidence and anatomical consistency.",
        }

        report = generate_clinical_decision_report(
            case_id="volume_test_slice_50",
            decision_result=decision_dummy
        )
        self.assertIn("Clinical Decision Support Report", report)
        self.assertIn("SWIN_UNET", report)
        print("[Test] Clinical report generated successfully.")



if __name__ == "__main__":
    unittest.main()
