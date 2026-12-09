"""Summarize the isolated GPU full-fusion benchmark against CPU parallel fusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def number(value: object) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def pair_total(columns: list[dict], key: str) -> float:
    return sum(number(pair.get(key)) for column in columns for pair in column.get("pairs", []))


def gpu_total(columns: list[dict], key: str) -> float:
    return sum(number(metric.get(key)) for column in columns for metric in column.get("gpu_metrics", []))


def columns_total(columns: list[dict], key: str) -> float:
    return sum(number(column.get(key)) for column in columns)


def metrics(manifest: dict, zen: dict) -> dict:
    columns = manifest["columns"]
    result = {
        "tile_fusion_wall_seconds": number(manifest.get("seconds")),
        "tile_fusion_sum_seconds": columns_total(columns, "total_seconds"),
        "registration_fft_seconds": pair_total(columns, "fft_seconds"),
        "registration_affine_seconds": sum(number(pair.get("global_affine", {}).get("seconds")) for c in columns for pair in c.get("pairs", [])),
        "registration_bspline_seconds": sum(number(pair.get("local_bspline", {}).get("seconds")) for c in columns for pair in c.get("pairs", [])),
        "resample_fusion_seconds": columns_total(columns, "fusion_seconds"),
        "tile_write_seconds": columns_total(columns, "tile_write_seconds"),
        "zen_assembly_seconds": number(zen.get("assembly_seconds")),
        "zen_save_seconds": number(zen.get("save_seconds")),
        "zen_total_seconds": number(zen.get("total_seconds")),
    }
    if manifest.get("gpu"):
        result.update({
            "gpu_field_seconds": gpu_total(columns, "gpu_field_seconds"),
            "gpu_resample_blend_seconds": gpu_total(columns, "gpu_resample_blend_seconds"),
            "gpu_download_seconds": gpu_total(columns, "gpu_download_seconds"),
        })
    result["recorded_phases_seconds"] = result["tile_fusion_wall_seconds"] + result["zen_total_seconds"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-manifest", type=Path, required=True)
    parser.add_argument("--cpu-zen", type=Path, required=True)
    parser.add_argument("--gpu-manifest", type=Path, required=True)
    parser.add_argument("--gpu-zen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cpu = metrics(load(args.cpu_manifest), load(args.cpu_zen))
    gpu = metrics(load(args.gpu_manifest), load(args.gpu_zen))
    report = {
        "cpu_parallel": cpu,
        "gpu_single_owner": gpu,
        "tile_fusion_speedup": cpu["tile_fusion_wall_seconds"] / gpu["tile_fusion_wall_seconds"],
        "recorded_phases_speedup": cpu["recorded_phases_seconds"] / gpu["recorded_phases_seconds"],
        "validation": {
            "cpu_tile_count": load(args.cpu_zen).get("tile_count"),
            "gpu_tile_count": load(args.gpu_zen).get("tile_count"),
            "gpu_verified_tile_placement_count": len(load(args.gpu_zen).get("verified_tile_starts_xy_px", {})),
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
