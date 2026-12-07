"""Reporting utilities: JSON, Excel/CSV tables, 3D color heatmap meshes, and histograms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh


def matrix_to_string(matrix: np.ndarray) -> str:
    """Format a 4x4 transform matrix as a semicolon-separated string."""
    rows = [" ".join(f"{float(v):.6f}" for v in row) for row in matrix]
    return "; ".join(rows)


def export_heatmap_mesh(
    aligned_mesh: trimesh.Trimesh,
    distances: np.ndarray,
    output_path: Union[str, Path],
    signed: bool = True,
    vmax: Optional[float] = None,
) -> Path:
    """Attach per-vertex deviation heatmap colors and export as PLY or GLB."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    colored = aligned_mesh.copy()
    vals = np.asarray(distances, dtype=np.float64)

    if signed:
        limit = float(vmax) if vmax is not None else max(float(np.percentile(np.abs(vals), 98)), 1e-6)
        norm = np.clip((vals + limit) / (2.0 * limit), 0.0, 1.0)
        cmap = plt.get_cmap("coolwarm")
    else:
        limit = float(vmax) if vmax is not None else max(float(np.percentile(vals, 98)), 1e-6)
        norm = np.clip(vals / limit, 0.0, 1.0)
        cmap = plt.get_cmap("turbo")

    rgba = (cmap(norm) * 255.0).astype(np.uint8)
    colored.visual.vertex_colors = rgba
    colored.export(str(out))
    return out


def export_distance_histogram(
    distances: np.ndarray,
    output_path: Union[str, Path],
    title: str = "Surface Deviation Distribution",
    signed: bool = True,
    tolerance_mm: float = 0.25,
) -> Path:
    """Save a headless PNG histogram of surface deviation distances."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    vals = np.asarray(distances, dtype=np.float64)
    ax.hist(vals, bins=50, color="#2563eb", alpha=0.82, edgecolor="white", linewidth=0.4)

    if signed:
        ax.axvline(0.0, color="#111827", linestyle="-", linewidth=1.0, label="0 mm")
        ax.axvline(tolerance_mm, color="#dc2626", linestyle="--", linewidth=1.0, label=f"+/- {tolerance_mm} mm")
        ax.axvline(-tolerance_mm, color="#dc2626", linestyle="--", linewidth=1.0)
        ax.set_xlabel("Signed Surface Deviation (mm)")
    else:
        ax.axvline(tolerance_mm, color="#dc2626", linestyle="--", linewidth=1.0, label=f"Tolerance {tolerance_mm} mm")
        ax.set_xlabel("Absolute Surface Deviation (mm)")

    ax.set_ylabel("Vertex Count")
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out))
    plt.close(fig)
    return out


def export_results_json(records: Sequence[Dict[str, Any]], output_path: Union[str, Path]) -> Path:
    """Export structured comparison records to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(list(records), fh, indent=2, ensure_ascii=False)
    return out


def export_results_table(records: Sequence[Dict[str, Any]], output_path: Union[str, Path]) -> Path:
    """Export batch comparison summary records to Excel (.xlsx) or CSV (.csv)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(list(records))
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(out, index=False, sheet_name="Results")
    return out
