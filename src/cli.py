"""Command-line interface for Dental_016 3D mesh comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from . import (
    compare_meshes,
    export_results_json,
    export_results_table,
    find_mesh_pairs,
    load_pairs_from_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dental-016",
        description="Headless 3D dental mesh registration and deviation analysis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    single = sub.add_parser("compare", help="Compare a single reference/comparison mesh pair.")
    single.add_argument("--reference", required=True, help="Reference mesh path (.stl/.ply/.obj).")
    single.add_argument("--comparison", required=True, help="Comparison mesh path (.stl/.ply/.obj).")
    single.add_argument("--case-id", default=None, help="Optional case identifier.")
    single.add_argument("--output-dir", default=None, help="Output directory for heatmaps, JSON, and Excel.")
    single.add_argument("--tolerance-mm", type=float, default=0.25, help="Tolerance band in mm.")
    single.add_argument("--no-icp", action="store_true", help="Disable ICP refinement.")
    single.add_argument("--unsigned", action="store_true", help="Compute unsigned distances only.")
    single.add_argument("--trim-fraction", type=float, default=1.0, help="Trimmed ICP fraction in (0, 1].")
    single.add_argument("--heatmap-format", default="ply", choices=["ply", "glb"], help="3D heatmap mesh format.")

    batch = sub.add_parser("batch", help="Batch-compare mesh pairs from a directory or manifest.")
    group = batch.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-dir", help="Directory containing matching mesh pairs.")
    group.add_argument("--manifest", help="CSV/TSV manifest with case_id, reference_path, comparison_path.")
    batch.add_argument("--ref-ext", default=".ply", help="Reference file extension (for --input-dir).")
    batch.add_argument("--comp-ext", default=".stl", help="Comparison file extension (for --input-dir).")
    batch.add_argument("--output-dir", required=True, help="Output directory for summary reports and heatmaps.")
    batch.add_argument("--tolerance-mm", type=float, default=0.25, help="Tolerance band in mm.")
    batch.add_argument("--no-icp", action="store_true", help="Disable ICP refinement.")
    batch.add_argument("--unsigned", action="store_true", help="Compute unsigned distances only.")
    batch.add_argument("--trim-fraction", type=float, default=1.0, help="Trimmed ICP fraction in (0, 1].")
    batch.add_argument("--heatmap-format", default="ply", choices=["ply", "glb"], help="3D heatmap mesh format.")

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compare":
        res = compare_meshes(
            reference=args.reference,
            comparison=args.comparison,
            case_id=args.case_id,
            use_icp=not args.no_icp,
            signed=not args.unsigned,
            tolerance_mm=args.tolerance_mm,
            trim_fraction=args.trim_fraction,
            output_dir=args.output_dir,
            heatmap_format=args.heatmap_format,
        )
        record = res.to_record()
        if args.output_dir:
            out_dir = Path(args.output_dir)
            export_results_json([record], out_dir / f"{res.case_id}_result.json")
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0

    if args.command == "batch":
        pairs = (
            load_pairs_from_manifest(args.manifest)
            if args.manifest
            else find_mesh_pairs(args.input_dir, reference_ext=args.ref_ext, comparison_ext=args.comp_ext)
        )
        if not pairs:
            raise SystemExit("No matching mesh pairs found.")

        out_dir = Path(args.output_dir)
        records = []
        for pair in pairs:
            res = compare_meshes(
                reference=pair.reference_path,
                comparison=pair.comparison_path,
                case_id=pair.case_id,
                use_icp=not args.no_icp,
                signed=not args.unsigned,
                tolerance_mm=args.tolerance_mm,
                trim_fraction=args.trim_fraction,
                output_dir=out_dir,
                heatmap_format=args.heatmap_format,
            )
            records.append(res.to_record())

        export_results_json(records, out_dir / "mesh_comparison_results.json")
        export_results_table(records, out_dir / "mesh_comparison_results.xlsx")
        print(f"Processed {len(records)} mesh pairs -> {out_dir}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
