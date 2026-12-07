"""Mesh I/O, validation, and batch pair discovery for Dental_016."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import trimesh

SUPPORTED_EXTENSIONS = {".stl", ".ply", ".obj"}


@dataclass(frozen=True)
class MeshPair:
    """Reference and comparison mesh file pair."""

    case_id: str
    reference_path: Path
    comparison_path: Path


def load_mesh(source: Union[str, Path, trimesh.Trimesh]) -> trimesh.Trimesh:
    """Load a 3D surface mesh from a file path or return a copy of a Trimesh.

    Parameters
    ----------
    source : str | Path | trimesh.Trimesh
        Path to an STL/PLY/OBJ file or an in-memory trimesh.Trimesh instance.

    Returns
    -------
    trimesh.Trimesh
        A validated triangle mesh with non-empty vertices and faces.
    """
    if isinstance(source, trimesh.Trimesh):
        mesh = source.copy()
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Mesh file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported mesh extension '{path.suffix}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        loaded = trimesh.load(str(path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            if not loaded.geometry:
                raise ValueError(f"Mesh scene contains no geometry: {path}")
            mesh = trimesh.util.concatenate(tuple(loaded.geometry.values()))
        elif isinstance(loaded, trimesh.Trimesh):
            mesh = loaded
        else:
            raise ValueError(f"Could not load triangle mesh from: {path}")

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Loaded mesh has no vertices or faces.")

    mesh.remove_unreferenced_vertices()
    return mesh


def get_mesh_extent_mm(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return axis-aligned bounding box extents [dx, dy, dz]."""
    return np.asarray(mesh.extents, dtype=np.float64)


def find_mesh_pairs(
    directory: Union[str, Path],
    reference_ext: str = ".ply",
    comparison_ext: str = ".stl",
) -> List[MeshPair]:
    """Find matching reference/comparison mesh pairs in a directory by stem.

    Supports both cross-format pairing (e.g. PLY vs STL) and same-format
    pairing via suffix conventions when reference_ext == comparison_ext
    (using ``*_ref.<ext>`` and ``*_comp.<ext>``).
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")

    ref_ext = reference_ext.lower()
    comp_ext = comparison_ext.lower()
    if not ref_ext.startswith("."):
        ref_ext = f".{ref_ext}"
    if not comp_ext.startswith("."):
        comp_ext = f".{comp_ext}"

    pairs: List[MeshPair] = []
    if ref_ext == comp_ext:
        refs = {}
        comps = {}
        for item in sorted(root.iterdir()):
            if not item.is_file() or item.suffix.lower() != ref_ext:
                continue
            stem = item.stem
            if stem.endswith("_ref"):
                refs[stem[:-4]] = item
            elif stem.endswith("_comp"):
                comps[stem[:-5]] = item
        for case_id in sorted(refs.keys() & comps.keys()):
            pairs.append(MeshPair(case_id, refs[case_id], comps[case_id]))
        return pairs

    refs = {}
    comps = {}
    for item in sorted(root.iterdir()):
        if not item.is_file():
            continue
        ext = item.suffix.lower()
        if ext == ref_ext:
            refs[item.stem] = item
        elif ext == comp_ext:
            comps[item.stem] = item

    for case_id in sorted(refs.keys() & comps.keys()):
        pairs.append(MeshPair(case_id, refs[case_id], comps[case_id]))
    return pairs


def load_pairs_from_manifest(manifest_path: Union[str, Path]) -> List[MeshPair]:
    """Load explicit mesh pairs from a CSV/TSV manifest.

    Expected columns: ``case_id``, ``reference_path``, ``comparison_path``.
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    pairs: List[MeshPair] = []
    base_dir = path.parent

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        for idx, row in enumerate(reader, start=1):
            ref_raw = (row.get("reference_path") or "").strip()
            comp_raw = (row.get("comparison_path") or "").strip()
            if not ref_raw or not comp_raw:
                raise ValueError(f"Missing mesh path at manifest row {idx}")
            case_id = (row.get("case_id") or Path(comp_raw).stem).strip()
            ref_p = Path(ref_raw)
            comp_p = Path(comp_raw)
            if not ref_p.is_absolute():
                ref_p = (base_dir / ref_p).resolve()
            if not comp_p.is_absolute():
                comp_p = (base_dir / comp_p).resolve()
            pairs.append(MeshPair(case_id=case_id, reference_path=ref_p, comparison_path=comp_p))

    return pairs
