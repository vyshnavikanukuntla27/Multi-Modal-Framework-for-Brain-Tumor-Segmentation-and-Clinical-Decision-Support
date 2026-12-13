"""
3D Volumetric Mesh & Isosurface Reconstruction for Brain Tumor AI.
Generates interactive WebGL 3D Plotly visualizations.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import plotly.graph_objects as go


def build_3d_tumor_figure(
    mask_volume: np.ndarray,
    patient_id: str = "Unknown",
    dataset_name: str = "BraTS 2020",
    downsample_factor: int = 2,
) -> go.Figure:
    """
    Constructs an interactive 3D WebGL scatter/mesh representation of the tumor volume.
    mask_volume: (D, H, W) integer label map (0: BG, 1: NCR, 2: ED, 3: ET or binary 1)
    """
    fig = go.Figure()

    # Downsample for snappy browser rendering
    d, h, w = mask_volume.shape
    sub_vol = mask_volume[::downsample_factor, ::downsample_factor, ::downsample_factor]
    
    # Coordinates of active tumor points
    z_wt, y_wt, x_wt = np.where(sub_vol > 0)

    if len(z_wt) == 0:
        # Empty volume placeholder
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode="text",
            text=["No Tumor Tissue Detected in this Volume"],
            textposition="middle center",
            textfont=dict(color="white", size=14),
        ))
        fig.update_layout(
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                bgcolor="#070b14",
            ),
            paper_bgcolor="#070b14",
            margin=dict(l=0, r=0, b=0, t=30),
            height=500,
        )
        return fig

    # Check if multi-class BraTS (classes 1, 2, 3) or binary
    unique_classes = np.unique(sub_vol)

    if 2 in unique_classes or 3 in unique_classes:
        # Multi-class BraTS 3D rendering
        # 1. Edema (Green outer shell)
        z_ed, y_ed, x_ed = np.where(sub_vol == 2)
        if len(z_ed) > 0:
            fig.add_trace(go.Scatter3d(
                x=x_ed * downsample_factor,
                y=y_ed * downsample_factor,
                z=z_ed * downsample_factor,
                mode="markers",
                name="Peritumoral Edema (ED)",
                marker=dict(size=3.5, color="#34d399", opacity=0.35),
                hoverinfo="name",
            ))

        # 2. Necrotic Core (Red)
        z_ncr, y_ncr, x_ncr = np.where(sub_vol == 1)
        if len(z_ncr) > 0:
            fig.add_trace(go.Scatter3d(
                x=x_ncr * downsample_factor,
                y=y_ncr * downsample_factor,
                z=z_ncr * downsample_factor,
                mode="markers",
                name="Necrotic Core (NCR/NET)",
                marker=dict(size=4.0, color="#f87171", opacity=0.85),
                hoverinfo="name",
            ))

        # 3. Enhancing Active Core (Yellow)
        z_et, y_et, x_et = np.where(sub_vol == 3)
        if len(z_et) > 0:
            fig.add_trace(go.Scatter3d(
                x=x_et * downsample_factor,
                y=y_et * downsample_factor,
                z=z_et * downsample_factor,
                mode="markers",
                name="Enhancing Tumor (ET)",
                marker=dict(size=4.5, color="#fbbf24", opacity=0.95),
                hoverinfo="name",
            ))
    else:
        # Binary tumor (TCGA / Figshare)
        fig.add_trace(go.Scatter3d(
            x=x_wt * downsample_factor,
            y=y_wt * downsample_factor,
            z=z_wt * downsample_factor,
            mode="markers",
            name="Tumor Lesion Volume",
            marker=dict(size=4.0, color="#38bdf8", opacity=0.85),
            hoverinfo="name",
        ))

    # Add Translucent Brain Anatomical Reference Wireframe
    z_grid, y_grid, x_grid = np.mgrid[0:d:8, 0:h:16, 0:w:16]
    # Ellipsoid brain contour approximation
    cz, cy, cx = d / 2.0, h / 2.0, w / 2.0
    rz, ry, rx = d * 0.45, h * 0.42, w * 0.38
    ellipsoid = ((z_grid - cz)/rz)**2 + ((y_grid - cy)/ry)**2 + ((x_grid - cx)/rx)**2
    b_pts = (ellipsoid > 0.92) & (ellipsoid < 1.08)
    
    fig.add_trace(go.Scatter3d(
        x=x_grid[b_pts],
        y=y_grid[b_pts],
        z=z_grid[b_pts],
        mode="markers",
        name="Brain Anatomical Bounding Contour",
        marker=dict(size=1.5, color="#475569", opacity=0.15),
        hoverinfo="skip",
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>Interactive 3D Tumor Reconstruction</b> • {patient_id} ({dataset_name})",
            font=dict(color="#f8fafc", size=14),
            x=0.02, y=0.98,
        ),
        scene=dict(
            xaxis=dict(title="X (Sagittal mm)", color="#94a3b8", backgroundcolor="#0b0f19", gridcolor="#1e293b", showbackground=True),
            yaxis=dict(title="Y (Coronal mm)", color="#94a3b8", backgroundcolor="#0b0f19", gridcolor="#1e293b", showbackground=True),
            zaxis=dict(title="Z (Axial Depth)", color="#94a3b8", backgroundcolor="#0b0f19", gridcolor="#1e293b", showbackground=True),
            bgcolor="#070b14",
            camera=dict(
                eye=dict(x=1.6, y=1.6, z=1.2),
            ),
        ),
        paper_bgcolor="#070b14",
        legend=dict(
            font=dict(color="#f8fafc", size=11),
            bgcolor="rgba(15, 23, 42, 0.8)",
            bordercolor="rgba(255, 255, 255, 0.1)",
            borderwidth=1,
            x=0.02, y=0.05,
        ),
        margin=dict(l=0, r=0, b=0, t=35),
        height=540,
    )

    return fig


def build_radar_chart(
    model_radar_data: Dict[str, Dict[str, float]],
    selected_model: str,
) -> go.Figure:
    """
    Constructs an interactive Spider / Radar chart comparing XAI reliability subscores
    across models across 4 axes: Confidence, Boundary Alignment, Anatomical Sanity, Consensus.
    """
    categories = ["Confidence & Certainty", "Boundary Alignment", "Anatomical Sanity", "Consensus Agreement"]
    fig = go.Figure()

    colors = {
        "swin_unet": "#38bdf8",
        "swin_unetr": "#a855f7",
        "mamba_unet": "#10b981",
        "vmunet": "#10b981",
        "medsam": "#f59e0b",
        "vlm": "#ec4899",
    }

    for model_name, subscores in model_radar_data.items():
        values = [subscores.get(c, 50.0) for c in categories]
        values.append(values[0])  # Close polygon
        cat_closed = categories + [categories[0]]
        
        is_sel = (model_name.lower() == selected_model.lower())
        c = colors.get(model_name.lower(), "#94a3b8")
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=cat_closed,
            fill='toself' if is_sel else 'none',
            name=f"{model_name.upper()}{' ★' if is_sel else ''}",
            line=dict(color=c, width=3.0 if is_sel else 1.5),
            opacity=0.85 if is_sel else 0.45,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                color="#94a3b8",
                gridcolor="#334155",
            ),
            angularaxis=dict(
                color="#f8fafc",
                gridcolor="#334155",
            ),
            bgcolor="#0b0f19",
        ),
        paper_bgcolor="#070b14",
        font=dict(color="#f8fafc", size=11),
        margin=dict(l=35, r=35, b=25, t=25),
        height=360,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.28,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color="#f8fafc"),
        )
    )
    return fig

