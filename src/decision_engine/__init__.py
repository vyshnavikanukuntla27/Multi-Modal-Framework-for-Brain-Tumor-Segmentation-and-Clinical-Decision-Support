"""
Decision Engine package for case-wise adaptive model selection and reliability assessment.
"""
from src.decision_engine.reliability_features import extract_reliability_features
from src.decision_engine.quality_assessment import (
    compute_shape_compactness,
    compute_connected_components,
    evaluate_anatomical_consistency,
)
from src.decision_engine.decision_engine import AdaptiveDecisionEngine
from src.decision_engine.ablation import (
    ABLATION_CONFIGS,
    run_ablation_evaluation,
)

__all__ = [
    "extract_reliability_features",
    "compute_shape_compactness",
    "compute_connected_components",
    "evaluate_anatomical_consistency",
    "AdaptiveDecisionEngine",
    "ABLATION_CONFIGS",
    "run_ablation_evaluation",
]
