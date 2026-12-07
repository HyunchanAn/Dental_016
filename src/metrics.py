"""Surface-to-surface 3D distance metrics (signed & symmetric Hausdorff)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh


@dataclass
class DistanceMetrics:
    """Quantitative 3D surface deviation metrics in mesh units (typically mm)."""

    hausdorff_comp_to_ref: float
    hausdorff_ref_to_comp: float
    hausdorff_symmetric: float
    rms_distance: float
    mean_abs_distance: float
    median_abs_distance: float
    percentile_95_abs: float
    signed_mean: Optional[float]
    signed_min: Optional[float]
    signed_max: Optional[float]
    tolerance_mm: float
    within_tolerance_pct: float
    num_points_reference: int
    num_points_comparison: int
    vertex_distances: np.ndarray        # unsigned comp->ref per comparison vertex
    signed_vertex_distances: Optional[np.ndarray]  # signed comp->ref per vertex


def _compute_point_to_surface_distances(
    query_points: np.ndarray,
    target_mesh: trimesh.Trimesh,
    compute_signed: bool = True,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute exact closest-point Euclidean distances from query_points to target_mesh.

    If ``compute_signed`` is True, assigns sign using the dot product between
    ``(query_point - closest_point)`` and the target face normal at the closest triangle:
    positive (+) means outward protrusion relative to target surface normal,
    negative (-) means inward recession/wear.
    """
    closest_pts, unsigned_dists, triangle_ids = trimesh.proximity.closest_point(
        target_mesh, query_points
    )
    unsigned_dists = np.asarray(unsigned_dists, dtype=np.float64)

    if not compute_signed:
        return unsigned_dists, None

    face_normals = np.asarray(target_mesh.face_normals[triangle_ids], dtype=np.float64)
    diff = query_points - closest_pts
    dots = np.einsum("ij,ij->i", diff, face_normals)
    signs = np.where(dots >= 0.0, 1.0, -1.0)
    signed_dists = unsigned_dists * signs
    return unsigned_dists, signed_dists


def compute_mesh_distances(
    reference_mesh: trimesh.Trimesh,
    aligned_comparison_mesh: trimesh.Trimesh,
    signed: bool = True,
    tolerance_mm: float = 0.25,
    compute_symmetric: bool = True,
) -> DistanceMetrics:
    """Compute publication-grade 3D surface deviation metrics between two aligned meshes."""
    comp_verts = np.asarray(aligned_comparison_mesh.vertices, dtype=np.float64)
    ref_verts = np.asarray(reference_mesh.vertices, dtype=np.float64)

    comp_to_ref_abs, comp_to_ref_signed = _compute_point_to_surface_distances(
        comp_verts, reference_mesh, compute_signed=signed
    )

    if compute_symmetric:
        ref_to_comp_abs, _ = _compute_point_to_surface_distances(
            ref_verts, aligned_comparison_mesh, compute_signed=False
        )
        hausdorff_ref_to_comp = float(np.max(ref_to_comp_abs))
    else:
        hausdorff_ref_to_comp = float(np.max(comp_to_ref_abs))

    hausdorff_comp_to_ref = float(np.max(comp_to_ref_abs))
    hausdorff_sym = max(hausdorff_comp_to_ref, hausdorff_ref_to_comp)

    rms = float(np.sqrt(np.mean(comp_to_ref_abs ** 2)))
    mean_abs = float(np.mean(comp_to_ref_abs))
    median_abs = float(np.median(comp_to_ref_abs))
    p95_abs = float(np.percentile(comp_to_ref_abs, 95))
    within_tol = float(np.mean(comp_to_ref_abs <= tolerance_mm) * 100.0)

    if comp_to_ref_signed is not None:
        signed_mean: Optional[float] = float(np.mean(comp_to_ref_signed))
        signed_min: Optional[float] = float(np.min(comp_to_ref_signed))
        signed_max: Optional[float] = float(np.max(comp_to_ref_signed))
    else:
        signed_mean = None
        signed_min = None
        signed_max = None

    return DistanceMetrics(
        hausdorff_comp_to_ref=hausdorff_comp_to_ref,
        hausdorff_ref_to_comp=hausdorff_ref_to_comp,
        hausdorff_symmetric=hausdorff_sym,
        rms_distance=rms,
        mean_abs_distance=mean_abs,
        median_abs_distance=median_abs,
        percentile_95_abs=p95_abs,
        signed_mean=signed_mean,
        signed_min=signed_min,
        signed_max=signed_max,
        tolerance_mm=float(tolerance_mm),
        within_tolerance_pct=within_tol,
        num_points_reference=len(ref_verts),
        num_points_comparison=len(comp_verts),
        vertex_distances=comp_to_ref_abs,
        signed_vertex_distances=comp_to_ref_signed,
    )
