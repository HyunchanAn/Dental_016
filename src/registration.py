"""Rigid 3D mesh registration (Landmark Kabsch + Iterative Closest Point)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import trimesh


@dataclass
class RegistrationResult:
    """Result of rigid 3D mesh alignment."""

    aligned_mesh: trimesh.Trimesh
    transform_matrix: np.ndarray  # 4x4 homogeneous rigid matrix
    landmark_matrix: np.ndarray   # 4x4 initial alignment matrix
    icp_matrix: np.ndarray        # 4x4 ICP refinement matrix
    iterations: int
    final_mean_distance: float
    converged: bool


def compute_rigid_landmark_transform(
    source_points: np.ndarray,
    target_points: np.ndarray,
) -> np.ndarray:
    """Compute a 4x4 rigid-body transform (Kabsch algorithm) mapping source -> target.

    Parameters
    ----------
    source_points : (N, 3) array
        Landmarks on the comparison (moving) mesh. Requires N >= 3.
    target_points : (N, 3) array
        Corresponding landmarks on the reference (fixed) mesh.
    """
    src = np.asarray(source_points, dtype=np.float64)
    tgt = np.asarray(target_points, dtype=np.float64)

    if src.ndim != 2 or tgt.ndim != 2 or src.shape[1] != 3 or tgt.shape[1] != 3:
        raise ValueError("Landmarks must have shape (N, 3).")
    if src.shape[0] != tgt.shape[0] or src.shape[0] < 3:
        raise ValueError("At least 3 matching landmark pairs are required.")

    src_centroid = src.mean(axis=0)
    tgt_centroid = tgt.mean(axis=0)
    src_centered = src - src_centroid
    tgt_centered = tgt - tgt_centroid

    cov = src_centered.T @ tgt_centered
    u_mat, _, vt_mat = np.linalg.svd(cov)
    rot = vt_mat.T @ u_mat.T

    # Enforce proper rotation (det(R) = +1) without reflection
    if np.linalg.det(rot) < 0.0:
        vt_mat[-1, :] *= -1.0
        rot = vt_mat.T @ u_mat.T

    translation = tgt_centroid - rot @ src_centroid

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = translation
    return mat


def _sample_points(
    mesh: trimesh.Trimesh,
    max_points: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically subsample mesh vertices or surface points for ICP."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) <= max_points:
        return verts.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(verts), size=max_points, replace=False)
    return verts[idx]


def run_icp(
    source_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh,
    max_iterations: int = 200,
    tolerance: float = 1e-5,
    max_sample_points: int = 5000,
    trim_fraction: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, int, float, bool]:
    """Run point-to-point rigid Iterative Closest Point (ICP) registration.

    Parameters
    ----------
    source_mesh : trimesh.Trimesh
        Pre-aligned moving mesh.
    target_mesh : trimesh.Trimesh
        Fixed reference mesh.
    max_iterations : int
        Maximum ICP iterations.
    tolerance : float
        Convergence threshold on absolute change in mean nearest-neighbor distance.
    max_sample_points : int
        Maximum number of source points sampled per ICP run.
    trim_fraction : float
        Fraction of closest correspondences retained per iteration in (0, 1].
        Values < 1.0 (e.g. 0.85) implement Trimmed ICP for partial-overlap meshes.
    """
    if not (0.0 < trim_fraction <= 1.0):
        raise ValueError("trim_fraction must be in (0, 1].")

    src_pts = _sample_points(source_mesh, max_sample_points, seed=seed)
    tgt_pts = np.asarray(target_mesh.vertices, dtype=np.float64)
    tree = cKDTree(tgt_pts)

    cumulative = np.eye(4, dtype=np.float64)
    prev_mean = np.inf
    converged = False
    iters_done = 0

    curr_pts = src_pts.copy()
    for it in range(1, max_iterations + 1):
        iters_done = it
        dists, indices = tree.query(curr_pts, workers=-1)

        if trim_fraction < 1.0:
            keep_n = max(3, int(len(dists) * trim_fraction))
            order = np.argpartition(dists, keep_n - 1)[:keep_n]
            active_src = curr_pts[order]
            active_tgt = tgt_pts[indices[order]]
            mean_dist = float(np.mean(dists[order]))
        else:
            active_src = curr_pts
            active_tgt = tgt_pts[indices]
            mean_dist = float(np.mean(dists))

        step = compute_rigid_landmark_transform(active_src, active_tgt)
        curr_pts = (curr_pts @ step[:3, :3].T) + step[:3, 3]
        cumulative = step @ cumulative

        if abs(prev_mean - mean_dist) < tolerance:
            converged = True
            prev_mean = mean_dist
            break
        prev_mean = mean_dist

    return cumulative, iters_done, float(prev_mean), converged


def register_meshes(
    reference_mesh: trimesh.Trimesh,
    comparison_mesh: trimesh.Trimesh,
    reference_landmarks: Optional[Sequence[Sequence[float]]] = None,
    comparison_landmarks: Optional[Sequence[Sequence[float]]] = None,
    use_icp: bool = True,
    match_centroids_if_no_landmarks: bool = True,
    max_iterations: int = 200,
    tolerance: float = 1e-5,
    max_sample_points: int = 5000,
    trim_fraction: float = 1.0,
) -> RegistrationResult:
    """Align comparison_mesh onto reference_mesh using optional landmarks + ICP.

    Unlike the original 3D Slicer prototype, centroid matching is NOT forced
    after landmark alignment so partial-mesh landmark registration is preserved.
    """
    working = comparison_mesh.copy()
    landmark_mat = np.eye(4, dtype=np.float64)

    has_landmarks = reference_landmarks is not None and comparison_landmarks is not None
    if has_landmarks:
        landmark_mat = compute_rigid_landmark_transform(
            np.asarray(comparison_landmarks, dtype=np.float64),
            np.asarray(reference_landmarks, dtype=np.float64),
        )
        working.apply_transform(landmark_mat)
    elif match_centroids_if_no_landmarks:
        shift = np.asarray(reference_mesh.centroid, dtype=np.float64) - np.asarray(
            working.centroid, dtype=np.float64
        )
        landmark_mat[:3, 3] = shift
        working.apply_transform(landmark_mat)

    if use_icp:
        icp_mat, iterations, final_mean, converged = run_icp(
            source_mesh=working,
            target_mesh=reference_mesh,
            max_iterations=max_iterations,
            tolerance=tolerance,
            max_sample_points=max_sample_points,
            trim_fraction=trim_fraction,
        )
        working.apply_transform(icp_mat)
    else:
        icp_mat = np.eye(4, dtype=np.float64)
        iterations = 0
        final_mean = 0.0
        converged = True

    combined = icp_mat @ landmark_mat
    return RegistrationResult(
        aligned_mesh=working,
        transform_matrix=combined,
        landmark_matrix=landmark_mat,
        icp_matrix=icp_mat,
        iterations=iterations,
        final_mean_distance=final_mean,
        converged=converged,
    )
