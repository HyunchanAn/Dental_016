"""Dental_016: Headless 3D dental mesh registration and quantitative comparison engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import trimesh

from .mesh_io import MeshPair, find_mesh_pairs, load_mesh, load_pairs_from_manifest
from .metrics import DistanceMetrics, compute_mesh_distances
from .registration import RegistrationResult, register_meshes
from .report import (
    export_distance_histogram,
    export_heatmap_mesh,
    export_results_json,
    export_results_table,
    matrix_to_string,
)


@dataclass
class MeshComparisonResult:
    """End-to-end result for a single reference vs comparison 3D mesh pair."""

    case_id: str
    registration: RegistrationResult
    metrics: DistanceMetrics
    timestamp_utc: str
    heatmap_mesh_path: Optional[Path] = None
    histogram_path: Optional[Path] = None

    def to_record(self) -> Dict[str, Any]:
        """Serialize summary fields into a flat JSON/Excel-ready dictionary."""
        return {
            "case_id": self.case_id,
            "hausdorff_symmetric_mm": round(self.metrics.hausdorff_symmetric, 6),
            "hausdorff_comp_to_ref_mm": round(self.metrics.hausdorff_comp_to_ref, 6),
            "hausdorff_ref_to_comp_mm": round(self.metrics.hausdorff_ref_to_comp, 6),
            "rms_distance_mm": round(self.metrics.rms_distance, 6),
            "mean_abs_distance_mm": round(self.metrics.mean_abs_distance, 6),
            "median_abs_distance_mm": round(self.metrics.median_abs_distance, 6),
            "percentile_95_abs_mm": round(self.metrics.percentile_95_abs, 6),
            "signed_mean_mm": (
                round(self.metrics.signed_mean, 6) if self.metrics.signed_mean is not None else None
            ),
            "signed_min_mm": (
                round(self.metrics.signed_min, 6) if self.metrics.signed_min is not None else None
            ),
            "signed_max_mm": (
                round(self.metrics.signed_max, 6) if self.metrics.signed_max is not None else None
            ),
            "tolerance_mm": self.metrics.tolerance_mm,
            "within_tolerance_pct": round(self.metrics.within_tolerance_pct, 3),
            "num_points_reference": self.metrics.num_points_reference,
            "num_points_comparison": self.metrics.num_points_comparison,
            "icp_iterations": self.registration.iterations,
            "icp_converged": self.registration.converged,
            "transform_matrix": matrix_to_string(self.registration.transform_matrix),
            "timestamp_utc": self.timestamp_utc,
            "heatmap_mesh_path": str(self.heatmap_mesh_path) if self.heatmap_mesh_path else None,
            "histogram_path": str(self.histogram_path) if self.histogram_path else None,
        }


def compare_meshes(
    reference: Union[str, Path, trimesh.Trimesh],
    comparison: Union[str, Path, trimesh.Trimesh],
    case_id: Optional[str] = None,
    reference_landmarks: Optional[Sequence[Sequence[float]]] = None,
    comparison_landmarks: Optional[Sequence[Sequence[float]]] = None,
    use_icp: bool = True,
    match_centroids_if_no_landmarks: bool = True,
    max_iterations: int = 200,
    icp_tolerance: float = 1e-5,
    max_sample_points: int = 5000,
    trim_fraction: float = 1.0,
    signed: bool = True,
    tolerance_mm: float = 0.25,
    compute_symmetric: bool = True,
    output_dir: Optional[Union[str, Path]] = None,
    heatmap_format: str = "ply",
) -> MeshComparisonResult:
    """Run rigid alignment and quantitative 3D surface comparison for one mesh pair."""
    ref_mesh = load_mesh(reference)
    comp_mesh = load_mesh(comparison)

    if case_id is None:
        if isinstance(comparison, (str, Path)):
            case_id = Path(comparison).stem
        else:
            case_id = "mesh_pair"

    reg = register_meshes(
        reference_mesh=ref_mesh,
        comparison_mesh=comp_mesh,
        reference_landmarks=reference_landmarks,
        comparison_landmarks=comparison_landmarks,
        use_icp=use_icp,
        match_centroids_if_no_landmarks=match_centroids_if_no_landmarks,
        max_iterations=max_iterations,
        tolerance=icp_tolerance,
        max_sample_points=max_sample_points,
        trim_fraction=trim_fraction,
    )

    metrics = compute_mesh_distances(
        reference_mesh=ref_mesh,
        aligned_comparison_mesh=reg.aligned_mesh,
        signed=signed,
        tolerance_mm=tolerance_mm,
        compute_symmetric=compute_symmetric,
    )

    heatmap_path: Optional[Path] = None
    hist_path: Optional[Path] = None
    if output_dir is not None:
        out_root = Path(output_dir)
        vals = (
            metrics.signed_vertex_distances
            if (signed and metrics.signed_vertex_distances is not None)
            else metrics.vertex_distances
        )
        ext = heatmap_format.lstrip(".").lower()
        heatmap_path = export_heatmap_mesh(
            aligned_mesh=reg.aligned_mesh,
            distances=vals,
            output_path=out_root / "heatmaps" / f"{case_id}_heatmap.{ext}",
            signed=signed,
        )
        hist_path = export_distance_histogram(
            distances=vals,
            output_path=out_root / "histograms" / f"{case_id}_hist.png",
            title=f"{case_id} Surface Deviation",
            signed=signed,
            tolerance_mm=tolerance_mm,
        )

    return MeshComparisonResult(
        case_id=case_id,
        registration=reg,
        metrics=metrics,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        heatmap_mesh_path=heatmap_path,
        histogram_path=hist_path,
    )


__all__ = [
    "DistanceMetrics",
    "MeshComparisonResult",
    "MeshPair",
    "RegistrationResult",
    "compare_meshes",
    "export_results_json",
    "export_results_table",
    "find_mesh_pairs",
    "load_mesh",
    "load_pairs_from_manifest",
]
