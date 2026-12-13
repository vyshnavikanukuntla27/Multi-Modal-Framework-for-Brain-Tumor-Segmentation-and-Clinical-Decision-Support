"""
Structured Clinical Decision-Support Reporting.
Generates research-grade diagnostic case summaries with reliability rationale and tumor burden metrics.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

from src.quantification.tumor_quant import compute_tumor_quantification


def generate_clinical_decision_report(
    case_id: str,
    decision_result: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None
) -> str:
    """
    Synthesizes a structured clinical decision support report for an MRI case.

    Args:
        case_id: patient or volume slice identifier (e.g. 'volume_105_slice_75')
        decision_result: output dictionary from AdaptiveDecisionEngine.evaluate_case()
        metadata: optional dict with scanner/modality info
        output_path: optional path to save the generated markdown report
    """
    sel_model = decision_result["selected_model"]
    final_mask = decision_result["final_mask"]
    scores = decision_result["reliability_scores"]
    subscores = decision_result["subscores"]
    rationale = decision_result["decision_rationale"]

    # Tumor quantification on selected mask
    quant = compute_tumor_quantification(final_mask)

    # Format markdown document
    lines = [
        f"# Clinical Decision Support Report: {case_id}",
        "",
        "> **IMPORTANT NOTICE**: This system is designed solely as an AI-assisted *Clinical Decision Support* tool for research and validation. It is not an autonomous diagnostic device and does not replace certified radiological evaluation.",
        "",
        "## 1. Case Summary & Dataset Configuration",
        f"- **Case Identifier**: `{case_id}`",
        f"- **Dataset**: BraTS 2020 Multi-Modal Glioma Benchmark",
        f"- **MRI Sequences Assessed**: T1, T1ce (contrast-enhanced), T2, FLAIR",
        f"- **Image Dimensions**: {metadata.get('original_shape', (240, 240)) if metadata else (240, 240)} native",
        "",
        "## 2. Multi-Model Reliability Assessment & Engine Selection",
        "The Adaptive Decision Engine analyzed predictions from all three candidate architectures:",
        "",
        "| Candidate Model | Composite Reliability | Confidence Sub-score | Boundary Alignment | Anatomical Sanity | Consensus Agreement |",
        "|---|---|---|---|---|---|",
    ]

    for m in sorted(scores.keys()):
        marker = " **(SELECTED)**" if m == sel_model else ""
        sub = subscores[m]
        lines.append(
            f"| **{m.upper()}**{marker} | `{scores[m]:.3f}` | `{sub['conf']:.2f}` | `{sub['bound']:.2f}` | `{sub['anat']:.2f}` | `{sub['agree']:.2f}` |"
        )

    lines.extend([
        "",
        "### Decision Engine Rationale",
        f"> {rationale}",
        "",
        "## 3. Quantitative Tumor Region Measurements",
        f"Measurements derived from the selected `{sel_model.upper()}` segmentation mask:",
        "",
        f"- **Whole Tumor (WT)**: {quant['whole_tumor_pixels']} pixels ({quant['whole_tumor_burden_pct']}% of slice area)",
        f"- **Tumor Core (TC = NCR + ET)**: {quant['tumor_core_pixels']} pixels ({quant['tumor_core_burden_pct']}% of slice area)",
        f"- **Enhancing Tumor (ET)**: {quant['enhancing_tumor_pixels']} pixels ({quant['enhancing_tumor_burden_pct']}% of slice area)",
        f"- **Peritumoral Edema (ED)**: {quant['edema_pixels']} pixels ({quant['edema_burden_pct']}% of slice area)",
        f"- **Necrotic / Non-enhancing Core (NCR)**: {quant['necrotic_core_pixels']} pixels ({quant['necrotic_core_burden_pct']}% of slice area)",
        f"- **Active Enhancing Fraction (ET / WT)**: `{quant['et_to_wt_ratio']:.2f}`",
        f"- **Edema to Tumor Core Ratio**: `{quant['edema_to_core_ratio']:.2f}`",
        "",
        "## 4. Model Agreement & Boundary Fidelity",
        f"- **Consensus Overlap**: `{subscores[sel_model]['agree']*100:.1f}%` agreement with soft multi-model ensemble",
        f"- **Contrast Boundary Alignment Score**: `{subscores[sel_model]['bound']:.2f}` (normalized FLAIR/T1ce gradient adherence)",
        "",
        "---",
        "*Report automatically compiled by Multi-Model Brain Tumor Segmentation & Clinical Decision Support Engine.*",
    ])

    report_text = "\n".join(lines)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_text)

    return report_text
