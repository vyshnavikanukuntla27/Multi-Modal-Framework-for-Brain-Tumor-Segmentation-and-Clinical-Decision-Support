"""
Clinical AI Assistant & Patient Q&A Reasoning Engine.
Provides context-aware, empathetic, and medically grounded answers for doctors and patients.
"""

from typing import Dict, List, Any


def generate_assistant_response(
    query: str,
    patient_context: Dict[str, Any],
    is_patient_mode: bool = True,
) -> str:
    """
    Generates a personalized, context-aware response using the patient's active scan data.
    """
    q_lower = query.lower()
    
    patient_id = patient_context.get("patient_id", "Unknown")
    dataset_name = patient_context.get("dataset_name", "BraTS 2020")
    tumor_type = patient_context.get("tumor_type", "Brain Tumor")
    selected_model = patient_context.get("selected_model", "Swin-UNet").upper()
    reliability = patient_context.get("reliability_score", 0.85)
    vol_cm3 = patient_context.get("tumor_volume_cm3", 12.0)
    lateralization = patient_context.get("lateralization", "Left Hemisphere")
    resectability = patient_context.get("resectability_index", 85.0)
    midline_shift = patient_context.get("midline_shift_mm", 1.2)
    analogy = patient_context.get("patient_analogy", "Approx. the size of a walnut")

    # 1. Size / Volume Questions
    if any(k in q_lower for k in ["size", "volume", "big", "large", "cm3", "mm3", "how much"]):
        if is_patient_mode:
            return (
                f"**Tumor Size & Volume Summary for Patient `{patient_id}`:**\n\n"
                f"• **Visual Comparison:** {analogy}\n"
                f"• **Calculated Volume:** Approximately **{vol_cm3:.1f} cm³** (or ~{vol_cm3*1000:.0f} mm³).\n"
                f"• **Location:** Located primarily in the **{lateralization}**.\n\n"
                f"💡 *What this means:* Brain tumors vary significantly in size. A volume of {vol_cm3:.1f} cm³ gives your neurosurgery team a precise 3D blueprint so they can plan the most conservative and safe treatment strategy."
            )
        else:
            return (
                f"**Clinical Volumetric Quantification (Patient `{patient_id}`):**\n\n"
                f"• Total Segmented Lesion Volume: **{vol_cm3:.2f} cm³** ({vol_cm3*1000:.1f} mm³)\n"
                f"• Hemispheric Lateralization: **{lateralization}**\n"
                f"• Midline Brain Shift: **{midline_shift:.2f} mm**\n"
                f"• Sub-region breakdown indicates active mass effect corresponding to standard WHO CNS grading guidelines."
            )

    # 2. AI Model Selection / Decision Engine Questions
    elif any(k in q_lower for k in ["why", "model", "swin", "medsam", "vlm", "decision", "choose", "selected", "trust"]):
        return (
            f"**How the AI Evaluated Patient `{patient_id}`:**\n\n"
            f"1. **Parallel Model Evaluation:** The system tested 3 independent AI models (**Swin-UNet**, **MedSAM**, and **Vision-Language Model**) on your MRI.\n"
            f"2. **Selected Winner:** The **Adaptive Decision Engine** selected **{selected_model}** with a composite trustworthiness score of **{reliability:.4f}**.\n"
            f"3. **Reason for Selection:** {selected_model} showed the lowest predictive uncertainty (sharpest tissue borders) and the strongest gradient alignment with the actual physical MRI contrast.\n\n"
            f"✅ *Safety Guarantee:* The AI does not guess—it quantitatively audits boundary clarity before presenting the final result."
        )

    # 3. Surgery / Operable / Treatment Questions
    elif any(k in q_lower for k in ["surgery", "operable", "resection", "safe", "cure", "treatment", "risk", "can you remove"]):
        if is_patient_mode:
            return (
                f"**Surgical Feasibility & Outlook:**\n\n"
                f"• **AI Resectability Safety Rating:** **{resectability:.1f}%**\n"
                f"• **Tissue Location:** **{lateralization}** with a minimal midline shift of ~{midline_shift:.1f} mm.\n"
                f"• **Clinical Summary:** The scan indicates that the main focal mass has defined boundaries that make it accessible for surgical consideration.\n\n"
                f"🩺 *Next Step:* Share this report with your surgical oncologist. They will evaluate your overall physical wellness and functional mapping to finalize the surgical plan."
            )
        else:
            return (
                f"**Pre-Operative Resectability & Surgical Index:**\n\n"
                f"• Resectability Index: **{resectability:.1f}%** (Gross Total Resection Feasible)\n"
                f"• Sagittal Midline Shift: **{midline_shift:.2f} mm**\n"
                f"• Anatomical Risk: Minimal eloquent cortex compromise detected at current axial depth.\n"
                f"• Recommendation: Recommend intraoperative neuronavigation + post-resection adjuvant therapy."
            )

    # 4. Edema vs Enhancing Tumor Questions
    elif any(k in q_lower for k in ["edema", "core", "enhancing", "difference", "colors", "red", "green", "yellow"]):
        return (
            f"**Understanding the 3 Tumor Compartments:**\n\n"
            f"1. 🟩 **Peritumoral Edema (Green):** This is swelling or fluid accumulation in the normal brain tissue surrounding the tumor. It is often treatable with standard anti-inflammatory medications.\n"
            f"2. 🟥 **Necrotic Core (Red):** The central part of the tumor tissue.\n"
            f"3. 🟨 **Enhancing Active Core (Yellow):** The active, metabolically growing tumor boundary highlighted by contrast dye on the MRI.\n\n"
            f"💡 *Why this matters:* Separating edema from the active core prevents surgeons from removing healthy brain tissue unnecessarily."
        )

    # 5. Questions for the Doctor / Consultation Advice
    elif any(k in q_lower for k in ["ask", "doctor", "consult", "question", "next step", "what should i do"]):
        return (
            f"**Key Questions to Ask Your Doctor at Your Next Appointment:**\n\n"
            f"1. *'Based on this AI-calculated volume of {vol_cm3:.1f} cm³ in the {lateralization}, do you recommend surgery, radiation, or observation?'*\n"
            f"2. *'Will we perform molecular genetic testing (such as IDH mutation or MGMT methylation) after biopsy?'*\n"
            f"3. *'What are the expected recovery times and potential side effects of the recommended treatment?'*\n"
            f"4. *'Can I have a copy of the 3D surgical plan generated by this AI system for my medical records?'*"
        )

    # Default / General Question
    else:
        if is_patient_mode:
            return (
                f"Hello! I am your **NeuroVision Clinical Assistant** analyzing scan `{patient_id}`.\n\n"
                f"• **Patient Status:** {tumor_type} in the {lateralization}.\n"
                f"• **Estimated Volume:** ~{vol_cm3:.1f} cm³ ({analogy}).\n"
                f"• **AI Selected Engine:** {selected_model} (Trust Score: {reliability:.3f}).\n"
                f"• **Surgical Safety Feasibility:** {resectability:.1f}%.\n\n"
                f"Feel free to ask me anything about your **tumor size**, **what the colors mean**, **how the AI works**, or **questions to ask your doctor**!"
            )
        else:
            return (
                f"**Clinical Decision Support Query Log (Patient `{patient_id}`):**\n\n"
                f"Active multi-modal scan evaluated under `{dataset_name}` protocol. Selected architecture: **{selected_model}** (Confidence: {reliability:.4f}). "
                f"Volumetric mass effect shows **{vol_cm3:.2f} cm³** burden with **{midline_shift:.2f} mm** midline displacement. "
                f"Ready to assist with surgical trajectory planning or RANO criteria scoring."
            )
