"""Parse Nsight Compute raw CSV metrics and produce a roofline report/plot."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from typing import Any


REQUIRED_METRICS = {
    "duration": "gpu__time_duration.sum",
    "dram_read": "dram__bytes_read.sum",
    "dram_write": "dram__bytes_write.sum",
    "ffma": "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "fadd": "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "fmul": "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
}


def _number(text: str) -> float:
    cleaned = text.strip().replace(",", "").replace(" ", "")
    if cleaned in {"", "N/A", "n/a"}:
        raise ValueError(f"metric has no numeric value: {text!r}")
    return float(cleaned)


def _scale(unit: str, dimensions: str) -> float:
    normalized = unit.strip().lower().replace(" ", "")
    if dimensions == "seconds":
        factors = {
            "second": 1.0,
            "seconds": 1.0,
            "s": 1.0,
            "msecond": 1.0e-3,
            "ms": 1.0e-3,
            "usecond": 1.0e-6,
            "µsecond": 1.0e-6,
            "us": 1.0e-6,
            "nsecond": 1.0e-9,
            "ns": 1.0e-9,
        }
    elif dimensions == "bytes":
        factors = {
            "byte": 1.0,
            "bytes": 1.0,
            "kbyte": 1.0e3,
            "kb": 1.0e3,
            "mbyte": 1.0e6,
            "mb": 1.0e6,
            "gbyte": 1.0e9,
            "gb": 1.0e9,
        }
    else:
        factors = {"": 1.0, "inst": 1.0, "instruction": 1.0}
    if normalized not in factors:
        raise ValueError(f"unsupported Nsight unit {unit!r} for {dimensions}")
    return factors[normalized]


def parse_ncu_csv(path: Path) -> dict[str, tuple[float, str]]:
    """Return ``metric_name: (value, unit)`` from an Nsight raw-page CSV.

    Nsight Compute has emitted two different ``--page raw --csv`` layouts:

    - an older long layout with ``Metric Name``, ``Metric Unit``, and
      ``Metric Value`` columns and one row per metric;
    - the 2026 wide layout with one column per metric, followed by a units row
      and then one data row per kernel launch.

    Supporting both keeps archived reports and the current local toolchain
    reproducible.
    """
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if "ERR_NVGPUCTRPERM" in text:
        raise RuntimeError(
            f"{path} reports ERR_NVGPUCTRPERM; enable NVIDIA performance counters"
        )
    lines = text.splitlines()

    # Nsight Compute 2026 wide layout. Find the first CSV row whose columns
    # include every requested metric, then consume its units and data rows.
    for header_index, line in enumerate(lines):
        header = next(csv.reader([line]))
        if not header or header[0] != "ID":
            continue
        if not all(name in header for name in REQUIRED_METRICS.values()):
            continue
        if header_index + 2 >= len(lines):
            raise ValueError(f"{path} has an incomplete wide Nsight CSV table")
        units = next(csv.reader([lines[header_index + 1]]))
        data = next(csv.reader([lines[header_index + 2]]))
        if len(units) != len(header) or len(data) != len(header):
            raise ValueError(
                f"{path} wide CSV has inconsistent header/unit/data lengths: "
                f"{len(header)}, {len(units)}, {len(data)}"
            )
        return {
            metric_name: (
                _number(data[header.index(metric_name)]),
                units[header.index(metric_name)].strip(),
            )
            for metric_name in REQUIRED_METRICS.values()
        }

    # Older long layout.
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if "Metric Name" in line and "Metric Value" in line
        ),
        None,
    )
    if header_index is None:
        raise ValueError(f"{path} does not contain an Nsight raw CSV header")

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_index:])))
    metrics: dict[str, tuple[float, str]] = {}
    for row in reader:
        metric_name = (row.get("Metric Name") or "").strip()
        metric_value = (row.get("Metric Value") or "").strip()
        metric_unit = (row.get("Metric Unit") or "").strip()
        if not metric_name or metric_name == "Metric Name" or not metric_value:
            continue
        try:
            metrics[metric_name] = (_number(metric_value), metric_unit)
        except ValueError:
            continue
    missing = [
        metric_name
        for metric_name in REQUIRED_METRICS.values()
        if metric_name not in metrics
    ]
    if missing:
        raise ValueError(
            f"{path} is missing required metric(s): {', '.join(missing)}"
        )
    return metrics


def analyze_kernel(
    name: str,
    path: Path,
    size: int,
    tile_size: int,
    peak_gflops: float,
    memory_gbps: float,
) -> dict[str, Any]:
    metrics = parse_ncu_csv(path)

    duration_value, duration_unit = metrics[REQUIRED_METRICS["duration"]]
    duration_seconds = duration_value * _scale(duration_unit, "seconds")
    read_value, read_unit = metrics[REQUIRED_METRICS["dram_read"]]
    write_value, write_unit = metrics[REQUIRED_METRICS["dram_write"]]
    read_bytes = read_value * _scale(read_unit, "bytes")
    write_bytes = write_value * _scale(write_unit, "bytes")

    instruction_counts: dict[str, float] = {}
    for key in ("ffma", "fadd", "fmul"):
        value, unit = metrics[REQUIRED_METRICS[key]]
        instruction_counts[key] = value * _scale(unit, "count")
    sass_flops = (
        2.0 * instruction_counts["ffma"]
        + instruction_counts["fadd"]
        + instruction_counts["fmul"]
    )
    algorithmic_flops = 2.0 * size**3
    dram_bytes = read_bytes + write_bytes
    measured_gflops = sass_flops / duration_seconds / 1.0e9
    algorithmic_gflops = algorithmic_flops / duration_seconds / 1.0e9
    achieved_memory_gbps = dram_bytes / duration_seconds / 1.0e9
    measured_intensity = sass_flops / dram_bytes
    ridge_point = peak_gflops / memory_gbps
    # Position only. Being left of the ridge says the bandwidth roof is the lower
    # of the two; it does not say bandwidth limits the kernel. That needs achieved
    # bandwidth close to the peak, which percent_of_peak_memory_bandwidth reports.
    position = (
        "left-of-ridge" if measured_intensity < ridge_point else "right-of-ridge"
    )
    roofline_ceiling = min(peak_gflops, measured_intensity * memory_gbps)

    if name == "naive":
        logical_bytes = 8.0 * size**3 + 4.0 * size**2
    else:
        tile_count = math.ceil(size / tile_size)
        # Each block loads two tile_size^2 tiles for every K tile. The formula
        # includes edge blocks and one final output write per launched thread.
        blocks_per_axis = math.ceil(size / tile_size)
        logical_bytes = (
            blocks_per_axis**2
            * tile_count
            * 2.0
            * tile_size**2
            * 4.0
            + size**2 * 4.0
        )

    return {
        "kernel": name,
        "matrix_size": size,
        "duration_ms": duration_seconds * 1000.0,
        "sass_fp32_flops": sass_flops,
        "algorithmic_flops_2n3": algorithmic_flops,
        "sass_gflops": measured_gflops,
        "algorithmic_gflops": algorithmic_gflops,
        "dram_read_bytes": read_bytes,
        "dram_write_bytes": write_bytes,
        "dram_total_bytes": dram_bytes,
        "achieved_dram_gbps": achieved_memory_gbps,
        "measured_arithmetic_intensity_flops_per_byte": measured_intensity,
        "logical_global_bytes_without_cache_model": logical_bytes,
        "logical_arithmetic_intensity_flops_per_byte": (
            algorithmic_flops / logical_bytes
        ),
        "ridge_point_flops_per_byte": ridge_point,
        "roofline_position": position,
        "percent_of_peak_memory_bandwidth": (
            100.0 * achieved_memory_gbps / memory_gbps
        ),
        "percent_of_peak_compute": 100.0 * measured_gflops / peak_gflops,
        "roofline_ceiling_gflops_at_measured_intensity": roofline_ceiling,
        "percent_of_applicable_roof": 100.0 * measured_gflops / roofline_ceiling,
        "counter_instruction_counts": instruction_counts,
        "source_csv": path.name,
    }


def write_csv(path: Path, analyses: list[dict[str, Any]]) -> None:
    fields = [
        "kernel",
        "matrix_size",
        "duration_ms",
        "sass_gflops",
        "algorithmic_gflops",
        "achieved_dram_gbps",
        "dram_total_bytes",
        "measured_arithmetic_intensity_flops_per_byte",
        "logical_arithmetic_intensity_flops_per_byte",
        "ridge_point_flops_per_byte",
        "roofline_position",
        "percent_of_peak_memory_bandwidth",
        "percent_of_peak_compute",
        "roofline_ceiling_gflops_at_measured_intensity",
        "percent_of_applicable_roof",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for analysis in analyses:
            writer.writerow({field: analysis[field] for field in fields})


def write_plot(
    path: Path,
    analyses: list[dict[str, Any]],
    peak_gflops: float,
    memory_gbps: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    intensities = np.logspace(-2, 3, 500)
    ceilings = np.minimum(peak_gflops, memory_gbps * intensities)
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.loglog(intensities, ceilings, color="black", linewidth=2, label="GPU roof")
    annotation_offsets = {
        "naive": (18, -34),
        "tiled": (18, 24),
    }
    for analysis, color in zip(analyses, ("tab:orange", "tab:blue"), strict=True):
        x = analysis["measured_arithmetic_intensity_flops_per_byte"]
        y = analysis["sass_gflops"]
        axis.scatter(x, y, s=100, color=color, zorder=3)
        axis.annotate(
            f"{analysis['kernel']}\n{x:.2f} FLOP/B, {y:.1f} GFLOP/s\n"
            f"{analysis['percent_of_applicable_roof']:.1f}% of its roof",
            (x, y),
            xytext=annotation_offsets[analysis["kernel"]],
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.75},
        )
    ridge = peak_gflops / memory_gbps
    axis.axvline(ridge, color="gray", linestyle="--", alpha=0.7, label="ridge point")
    axis.set(
        xlabel="Measured arithmetic intensity (FP32 FLOP / DRAM byte)",
        ylabel="Measured FP32 throughput (GFLOP/s)",
        title="RTX 3050 Laptop GPU: custom matmul roofline",
    )
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--naive", type=Path, required=True)
    parser.add_argument("--tiled", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--peak-gflops", type=float, required=True)
    parser.add_argument("--memory-gbps", type=float, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if min(
        args.size,
        args.tile_size,
        args.peak_gflops,
        args.memory_gbps,
    ) <= 0:
        raise ValueError("size, tile size, and roof values must be positive")

    analyses = [
        analyze_kernel(
            "naive",
            args.naive,
            args.size,
            args.tile_size,
            args.peak_gflops,
            args.memory_gbps,
        ),
        analyze_kernel(
            "tiled",
            args.tiled,
            args.size,
            args.tile_size,
            args.peak_gflops,
            args.memory_gbps,
        ),
    ]
    report = {
        "gpu_peak_fp32_gflops": args.peak_gflops,
        "gpu_peak_memory_gbps": args.memory_gbps,
        "ridge_point_flops_per_byte": args.peak_gflops / args.memory_gbps,
        "measurement_method": (
            "Nsight Compute SASS FP32 instruction counts, DRAM byte counters, "
            "and GPU duration"
        ),
        "kernels": analyses,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(args.output_csv, analyses)
    write_plot(args.plot, analyses, args.peak_gflops, args.memory_gbps)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
