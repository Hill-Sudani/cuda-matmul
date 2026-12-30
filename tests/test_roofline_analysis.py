from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from roofline_analysis import analyze_kernel, parse_ncu_csv  # noqa: E402


def _sample_csv() -> str:
    rows = [
        ("gpu__time_duration.sum", "msecond", "2.0"),
        ("dram__bytes_read.sum", "Mbyte", "100.0"),
        ("dram__bytes_write.sum", "Mbyte", "20.0"),
        (
            "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
            "inst",
            "100,000,000",
        ),
        (
            "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
            "inst",
            "5,000,000",
        ),
        (
            "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
            "inst",
            "3,000,000",
        ),
    ]
    lines = [
        "==PROF== synthetic test",
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
    ]
    for index, (name, unit, value) in enumerate(rows):
        lines.append(f'"{index}","kernel","{name}","{unit}","{value}"')
    return "\n".join(lines)


def test_parse_and_analyze_ncu_metrics(tmp_path: Path) -> None:
    csv_path = tmp_path / "profile.csv"
    csv_path.write_text(_sample_csv(), encoding="utf-8")
    metrics = parse_ncu_csv(csv_path)
    assert metrics["gpu__time_duration.sum"] == (2.0, "msecond")

    analysis = analyze_kernel(
        "naive",
        csv_path,
        size=512,
        tile_size=32,
        peak_gflops=6144.0,
        memory_gbps=192.032,
    )
    assert analysis["sass_fp32_flops"] == 208_000_000
    assert analysis["sass_gflops"] == 104.0
    assert analysis["achieved_dram_gbps"] == 60.0
    assert analysis["roofline_position"] == "left-of-ridge"
    assert analysis["percent_of_peak_memory_bandwidth"] == pytest.approx(
        100 * 60.0 / 192.032
    )
    # Left of the ridge, the applicable roof is the bandwidth roof, so the two
    # percentages are the same number.
    assert analysis["percent_of_applicable_roof"] == pytest.approx(
        analysis["percent_of_peak_memory_bandwidth"]
    )


def test_parse_current_wide_ncu_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "wide_profile.csv"
    metric_names = list(
        (
            "gpu__time_duration.sum",
            "dram__bytes_read.sum",
            "dram__bytes_write.sum",
            "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
        )
    )
    header = ["ID", "Kernel Name", *metric_names]
    units = ["", "", "ns", "byte", "byte", "inst", "inst", "inst"]
    values = [
        "0",
        "matmul_naive_kernel",
        "38,60,81,312",
        "9,84,56,60,032",
        "6,87,65,952",
        "68,71,94,76,736",
        "0",
        "0",
    ]
    import csv
    import io

    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerow(units)
    writer.writerow(values)
    csv_path.write_text(
        "==PROF== synthetic wide test\n" + stream.getvalue(),
        encoding="utf-8",
    )

    metrics = parse_ncu_csv(csv_path)
    assert metrics["gpu__time_duration.sum"] == (386_081_312.0, "ns")
    assert metrics["dram__bytes_read.sum"] == (9_845_660_032.0, "byte")
    assert metrics[
        "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"
    ] == (68_719_476_736.0, "inst")
