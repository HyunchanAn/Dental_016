"""Unit and integration tests for Dental_016 3D mesh comparison engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from src import compare_meshes, find_mesh_pairs, load_pairs_from_manifest
from src.registration import compute_rigid_landmark_transform


def _make_tooth_like_mesh() -> trimesh.Trimesh:
    """Create an asymmetric dental-crown-like synthetic mesh (mm scale)."""
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=5.0)
    verts = mesh.vertices.copy()
    # Asymmetric scaling + occlusal cusp modulation so rigid pose is unique
    verts[:, 0] *= 1.35
    verts[:, 1] *= 0.90
    verts[:, 2] *= 1.15
    verts[:, 2] += 0.6 * np.sin(0.5 * verts[:, 0]) * np.cos(0.4 * verts[:, 1])
    return trimesh.Trimesh(vertices=verts, faces=mesh.faces.copy(), process=False)


def _rigid_matrix(angles_deg: tuple[float, float, float], translation: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = np.deg2rad(angles_deg)
    mat = trimesh.transformations.euler_matrix(rx, ry, rz, axes="sxyz")
    mat[:3, 3] = translation
    return mat


def test_landmark_kabsch_and_icp_recover_exact_rigid_transform():
    ref = _make_tooth_like_mesh()
    gt_transform = _rigid_matrix((18.0, -12.0, 25.0), (4.5, -3.2, 7.1))
    comp = ref.copy()
    comp.apply_transform(gt_transform)

    # Pick 4 non-collinear landmarks
    idx = [0, 35, 90, 150]
    ref_lm = ref.vertices[idx]
    comp_lm = comp.vertices[idx]

    mat = compute_rigid_landmark_transform(comp_lm, ref_lm)
    assert np.allclose(mat @ gt_transform, np.eye(4), atol=1e-6)

    result = compare_meshes(
        reference=ref,
        comparison=comp,
        case_id="rigid_recovery",
        reference_landmarks=ref_lm,
        comparison_landmarks=comp_lm,
        use_icp=True,
        signed=True,
        tolerance_mm=0.05,
    )
    assert result.metrics.hausdorff_symmetric < 1e-4
    assert result.metrics.rms_distance < 1e-4
    assert result.metrics.within_tolerance_pct == pytest.approx(100.0)


def test_icp_without_landmarks_aligns_moderate_pose_and_detects_signed_protrusion():
    ref = _make_tooth_like_mesh()
    comp = ref.copy()

    # Apply a known outward protrusion (+0.5 mm) on top cusp vertices (z > 4.5)
    verts = comp.vertices.copy()
    protrusion_mask = verts[:, 2] > 4.5
    assert np.any(protrusion_mask)
    verts[protrusion_mask, 2] += 0.50
    comp = trimesh.Trimesh(vertices=verts, faces=comp.faces.copy(), process=False)

    # Apply a small rigid displacement
    comp.apply_transform(_rigid_matrix((3.0, -2.5, 4.0), (1.2, -0.8, 0.5)))

    result = compare_meshes(
        reference=ref,
        comparison=comp,
        case_id="protrusion_case",
        use_icp=True,
        trim_fraction=0.80,
        signed=True,
        tolerance_mm=0.25,
    )
    assert result.metrics.signed_max is not None
    assert result.metrics.signed_max > 0.35
    assert result.metrics.hausdorff_symmetric >= result.metrics.hausdorff_comp_to_ref


def test_symmetric_hausdorff_captures_missing_region():
    ref = _make_tooth_like_mesh()
    # Keep only the lower half of faces to simulate a partial/missing scan
    face_centers = ref.triangles_center
    keep_faces = face_centers[:, 2] < 1.0
    comp = trimesh.Trimesh(
        vertices=ref.vertices.copy(),
        faces=ref.faces[keep_faces],
        process=True,
    )

    result = compare_meshes(
        reference=ref,
        comparison=comp,
        case_id="partial_scan",
        use_icp=False,
        match_centroids_if_no_landmarks=False,
        signed=True,
        compute_symmetric=True,
    )
    # Comparison points lie on reference (comp->ref ~ 0), while ref->comp captures missing crown height
    assert result.metrics.hausdorff_comp_to_ref < 1e-5
    assert result.metrics.hausdorff_ref_to_comp > 2.0
    assert result.metrics.hausdorff_symmetric == pytest.approx(result.metrics.hausdorff_ref_to_comp)


def test_batch_file_io_and_artifact_exports(tmp_path: Path):
    ref = _make_tooth_like_mesh()
    comp = ref.copy()
    comp.apply_transform(_rigid_matrix((2.0, -1.0, 1.5), (0.3, -0.2, 0.4)))

    ref_file = tmp_path / "patient01.ply"
    comp_file = tmp_path / "patient01.stl"
    ref.export(str(ref_file))
    comp.export(str(comp_file))

    pairs = find_mesh_pairs(tmp_path, reference_ext=".ply", comparison_ext=".stl")
    assert len(pairs) == 1
    assert pairs[0].case_id == "patient01"

    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        f"case_id,reference_path,comparison_path\npatient01,{ref_file.name},{comp_file.name}\n",
        encoding="utf-8",
    )
    manifest_pairs = load_pairs_from_manifest(manifest)
    assert len(manifest_pairs) == 1

    out_dir = tmp_path / "out"
    res = compare_meshes(
        reference=ref_file,
        comparison=comp_file,
        case_id="patient01",
        output_dir=out_dir,
        heatmap_format="ply",
    )
    assert res.heatmap_mesh_path is not None and res.heatmap_mesh_path.is_file()
    assert res.histogram_path is not None and res.histogram_path.is_file()
    rec = res.to_record()
    assert rec["case_id"] == "patient01"
    assert rec["rms_distance_mm"] < 0.05
