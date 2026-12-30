"""Recompute every reported metric from saved artifacts and check it against hashes.

    python scripts\\verify.py              # run everything
    python scripts\\verify.py roofline     # one check by name
    python scripts\\verify.py --update-manifest

Scope note, stated up front because it is the honest limit of this script:

  A GPU timing is a *measurement*, not a derivation. `cpu_ms`, `naive_ms`,
  `tiled_ms` and `cublas_ms` in benchmark_results.csv cannot be recomputed from
  anything on disk - reproducing them means re-running the benchmark on the same
  hardware, which produces new numbers rather than confirming old ones. This
  script therefore pins those raw measurements by hash and verifies everything
  *derived* from them: throughput, speedups, ratios, roofline placement, and
  whether the documentation still quotes what the artifacts contain.

Checks:
  integrity   Artifacts still hash to the values recorded in the manifest
  roofline    roofline_results.json/csv re-derive from the raw Nsight counter CSVs
  derived     Throughput and speedup columns re-derive from the raw millisecond columns
  provenance  The original nn-from-scratch sources still match their recorded SHA-256
  docs        The benchmark tables in README / ARCHITECTURE / COMPLETION_AUDIT
              still match results/benchmark_results.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

MANIFEST = ROOT / "scripts" / "metrics_manifest.json"
RESULTS = ROOT / "results"

HASHED = [
    "results/benchmark_results.csv",
    "results/smoke_benchmarks.csv",
    "results/ncu_naive.csv",
    "results/ncu_tiled.csv",
    "results/roofline_results.csv",
    "results/roofline_results.json",
    "results/nn_training_results.json",
    "results/nn_training_smoke.json",
]

# The four originals that COMPLETION_AUDIT.md and SOURCE_PROVENANCE.md promise
# were read but never modified.
ORIGINAL_PROJECT = ROOT.parent / "nn-from-scratch"
PROVENANCE_DOC = ROOT / "nn_integration" / "SOURCE_PROVENANCE.md"

TOL = 1e-9


def _hdr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_manifest() -> dict:
    if not MANIFEST.exists():
        raise SystemExit(
            f"{MANIFEST} is missing. Create it with:\n"
            "    python scripts\\verify.py --update-manifest"
        )
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _benchmark_rows() -> dict[int, dict[str, str]]:
    with open(RESULTS / "benchmark_results.csv", newline="", encoding="utf-8") as handle:
        return {int(row["size"]): row for row in csv.DictReader(handle)}


def check_integrity() -> bool:
    """Every pinned artifact still hashes to its recorded SHA-256.

    This is the check that would have caught the situation this script was
    written for: a benchmark re-run that replaces the CSV while the prose keeps
    quoting the previous run."""
    _hdr("CHECK: artifact integrity (SHA-256)")
    recorded = _load_manifest()["sha256"]
    ok = True
    for rel in HASHED:
        path = ROOT / rel
        if not path.exists():
            print(f"  [MISSING] {rel}")
            ok = False
            continue
        actual = sha256_file(path)
        expected = recorded.get(rel)
        if expected is None:
            print(f"  [UNPINNED] {rel} - not in manifest")
            ok = False
        elif actual != expected:
            print(f"  [CHANGED] {rel}")
            print(f"      recorded {expected}")
            print(f"      actual   {actual}")
            ok = False
        else:
            print(f"  [ok] {rel}  {actual[:16]}...")
    return ok


def check_roofline() -> bool:
    """Re-parse the raw Nsight counter CSVs and rebuild the roofline analysis.

    Unlike the wall-clock benchmark, this one *is* fully recomputable: the
    .ncu-rep exports are raw hardware counters, and every published roofline
    figure is arithmetic on top of them."""
    _hdr("CHECK: recompute roofline_results.json from raw Nsight counter CSVs")
    from roofline_analysis import analyze_kernel

    stored = json.loads((RESULTS / "roofline_results.json").read_text(encoding="utf-8"))
    peak_gflops = stored["gpu_peak_fp32_gflops"]
    memory_gbps = stored["gpu_peak_memory_gbps"]

    ridge = peak_gflops / memory_gbps
    if abs(ridge - stored["ridge_point_flops_per_byte"]) > TOL:
        print(f"  [FAIL] ridge point {ridge!r} != stored {stored['ridge_point_flops_per_byte']!r}")
        return False
    print(f"  [ok] ridge point {ridge:.6f} FLOP/byte = {peak_gflops:.0f} GFLOP/s / {memory_gbps:.3f} GB/s")

    ok = True
    for kernel in stored["kernels"]:
        name = kernel["kernel"]
        size = int(kernel["matrix_size"])
        recomputed = analyze_kernel(
            name, RESULTS / f"ncu_{name}.csv", size, 32, peak_gflops, memory_gbps
        )
        compared = 0
        for field, value in kernel.items():
            if not isinstance(value, float) or field not in recomputed:
                continue
            if not isinstance(recomputed[field], float):
                continue
            compared += 1
            if abs(recomputed[field] - value) > TOL:
                print(f"  [FAIL] {name}.{field}: recomputed {recomputed[field]!r} stored {value!r}")
                ok = False
        if ok:
            print(f"  [ok] {name}: {compared} fields reproduce exactly from ncu_{name}.csv")

        # The FFMA count must equal N^3 exactly, and 2 FLOPs per FFMA must give
        # the algorithmic 2N^3. If either drifts, the counter parse is wrong.
        ffma = kernel["counter_instruction_counts"]["ffma"]
        if abs(ffma - size ** 3) > 0.5:
            print(f"  [FAIL] {name}: FFMA count {ffma:,.0f} != N^3 = {size ** 3:,}")
            ok = False
        elif abs(kernel["sass_fp32_flops"] - 2 * size ** 3) > 0.5:
            print(f"  [FAIL] {name}: sass_fp32_flops != 2*N^3")
            ok = False
        else:
            print(f"       FFMA {ffma:,.0f} = N^3 exactly; 2*N^3 = {2 * size ** 3:,} FLOPs")

        classification = "memory-bound" if kernel["measured_arithmetic_intensity_flops_per_byte"] < ridge else "compute-bound"
        if classification != kernel["roofline_classification"]:
            print(f"  [FAIL] {name}: classification {kernel['roofline_classification']} "
                  f"disagrees with its own intensity vs the ridge")
            ok = False
        else:
            print(f"       {classification} at {kernel['measured_arithmetic_intensity_flops_per_byte']:.3f} "
                  f"FLOP/B (ridge {ridge:.3f})")
    return ok


def check_derived() -> bool:
    """Re-derive every computed column from the raw millisecond measurements.

    The timings themselves are pinned by hash, not recomputed - see the module
    docstring. What is checked here is that the throughput and speedup columns
    are arithmetically consistent with the timings they claim to summarise."""
    _hdr("CHECK: recompute derived columns from raw millisecond measurements")
    ok = True

    for size, row in sorted(_benchmark_rows().items()):
        flops = 2.0 * size ** 3
        for method in ("cpu", "naive", "tiled", "cublas"):
            milliseconds = float(row[f"{method}_ms"])
            expected = flops / (milliseconds / 1000.0) / 1e9
            stored = float(row[f"{method}_gflops"])
            if abs(expected - stored) / stored > 1e-6:
                print(f"  [FAIL] N={size} {method}_gflops: 2N^3/t gives {expected!r}, stored {stored!r}")
                ok = False
        checks = {
            "cpu_vs_naive_speedup": float(row["cpu_ms"]) / float(row["naive_ms"]),
            "cpu_vs_tiled_speedup": float(row["cpu_ms"]) / float(row["tiled_ms"]),
            "cpu_vs_cublas_speedup": float(row["cpu_ms"]) / float(row["cublas_ms"]),
            "tiled_vs_naive_speedup": float(row["naive_ms"]) / float(row["tiled_ms"]),
            "tiled_percent_of_cublas": float(row["tiled_gflops"]) / float(row["cublas_gflops"]) * 100.0,
        }
        for field, expected in checks.items():
            stored = float(row[field])
            if abs(expected - stored) / abs(stored) > 1e-6:
                print(f"  [FAIL] N={size} {field}: recomputed {expected!r}, stored {stored!r}")
                ok = False
        if not all(row[f"{m}_correct"] == "true" for m in ("naive", "tiled", "cublas")):
            print(f"  [FAIL] N={size}: a kernel is recorded as numerically incorrect")
            ok = False
    if ok:
        print(f"  [ok] benchmark_results.csv: throughput and all 5 speedup columns "
              f"re-derive from the raw ms columns for every N")
        print("       every kernel recorded correct=true against the CPU reference")

    training = json.loads((RESULTS / "nn_training_results.json").read_text(encoding="utf-8"))
    training_ok = True
    for backend in ("numpy", "custom_cuda"):
        block = training[backend]
        epochs = block["epoch_seconds"]
        mean = sum(epochs) / len(epochs)
        if abs(mean - block["mean_epoch_seconds"]) > TOL:
            print(f"  [FAIL] nn_training {backend}: mean_epoch_seconds != mean(epoch_seconds)")
            training_ok = False
        # total_seconds spans the whole loop, so it is expected to exceed the sum
        # of the per-epoch timers by a little loop bookkeeping - but only a little.
        overhead = block["total_seconds"] - sum(epochs)
        if overhead < 0:
            print(f"  [FAIL] nn_training {backend}: total_seconds is less than sum(epoch_seconds)")
            training_ok = False
        elif overhead / block["total_seconds"] > 0.01:
            print(f"  [FAIL] nn_training {backend}: {overhead:.4f}s ({overhead / block['total_seconds']:.2%}) "
                  f"of wall time falls outside the per-epoch timers")
            training_ok = False
    ratio = training["numpy"]["mean_epoch_seconds"] / training["custom_cuda"]["mean_epoch_seconds"]
    if abs(ratio - training["numpy_seconds_divided_by_cuda_seconds"]) > 1e-6:
        print(f"  [FAIL] nn_training ratio: recomputed {ratio!r}, "
              f"stored {training['numpy_seconds_divided_by_cuda_seconds']!r}")
        training_ok = False
    ok &= training_ok
    if training_ok:
        print(f"  [ok] nn_training_results.json: epoch means, loop overhead and the "
              f"{ratio:.4f}x ratio ({1 / ratio:.2f}x slowdown) all re-derive")

    # The comparison is only meaningful if both backends computed the same thing.
    loss_gap = abs(training["numpy"]["final_loss"] - training["custom_cuda"]["final_loss"])
    if abs(loss_gap - training["loss_difference"]) > 1e-15:
        print(f"  [FAIL] nn_training loss_difference is not the gap between the two final losses")
        ok = False
    elif loss_gap > 1e-6:
        print(f"  [FAIL] nn_training: backends disagree on final loss by {loss_gap:.3e} - "
              f"the timing comparison is not like-for-like")
        ok = False
    else:
        print(f"       both backends reached the same final loss to {loss_gap:.3e} and "
              f"identical accuracy - the timings compare the same computation")
    return ok


def check_provenance() -> bool:
    """The original nn-from-scratch sources still match their recorded hashes.

    COMPLETION_AUDIT.md claims the source project was read but never modified.
    That is a falsifiable claim about files outside this repository, so it is
    worth re-testing rather than trusting."""
    _hdr("CHECK: original nn-from-scratch sources unmodified")
    if not ORIGINAL_PROJECT.exists():
        print(f"  [SKIP] {ORIGINAL_PROJECT} not present on this machine")
        print("         The recorded hashes cannot be re-tested here.")
        return True

    text = PROVENANCE_DOC.read_text(encoding="utf-8")
    recorded = {
        match.group(1): match.group(2).lower()
        for match in re.finditer(r"`(\w+\.py)`\s*\|\s*`([0-9A-Fa-f]{64})`", text)
    }
    if not recorded:
        print(f"  [FAIL] no hashes parsed out of {PROVENANCE_DOC.name}")
        return False

    ok = True
    for name, expected in sorted(recorded.items()):
        path = ORIGINAL_PROJECT / name
        if not path.exists():
            print(f"  [FAIL] {name} missing from {ORIGINAL_PROJECT}")
            ok = False
            continue
        actual = sha256_file(path)
        if actual != expected:
            print(f"  [FAIL] {name} MODIFIED since integration")
            print(f"      recorded {expected}")
            print(f"      actual   {actual}")
            ok = False
        else:
            print(f"  [ok] {name} unchanged  {actual[:16]}...")
    if ok:
        print(f"       all {len(recorded)} originals byte-identical to the pre-integration record")
    return ok


def check_docs() -> bool:
    """The published benchmark tables must match results/benchmark_results.csv.

    Every millisecond figure quoted in README.md, ARCHITECTURE.md and
    COMPLETION_AUDIT.md is a claim about the CSV in this repository. This check
    parses the CSV, formats it the way the documents do, and looks for those
    strings."""
    _hdr("CHECK: published benchmark tables against results/benchmark_results.csv")
    rows = _benchmark_rows()
    documents = {
        name: (ROOT / name).read_text(encoding="utf-8")
        for name in ("README.md", "ARCHITECTURE.md", "COMPLETION_AUDIT.md")
    }

    ok = True
    for size, row in sorted(rows.items()):
        for method in ("cpu", "naive", "tiled", "cublas"):
            milliseconds = float(row[f"{method}_ms"])
            # Match the documents' own precision: 3 decimals, thousands-separated.
            rendered = f"{milliseconds:,.3f}"
            found = [name for name, text in documents.items() if rendered in text]
            if not found:
                print(f"  [FAIL] N={size} {method}: CSV says {rendered} ms - "
                      f"that value appears in none of the three documents")
                ok = False
        percent = f"{float(row['tiled_percent_of_cublas']):.2f}%"
        if not any(percent in text for text in documents.values()):
            print(f"  [FAIL] N={size} tiled/cuBLAS: CSV says {percent} - not found in any document")
            ok = False

    if not ok:
        print()
        print("  The documents and the stored CSV describe different benchmark runs.")
        print("  Current contents of results/benchmark_results.csv:")
        print(f"    {'N':>6} {'cpu_ms':>12} {'naive_ms':>10} {'tiled_ms':>10} "
              f"{'cublas_ms':>10} {'tiled/cuBLAS':>13}")
        for size, row in sorted(rows.items()):
            print(f"    {size:>6} {float(row['cpu_ms']):>12,.3f} {float(row['naive_ms']):>10.3f} "
                  f"{float(row['tiled_ms']):>10.3f} {float(row['cublas_ms']):>10.3f} "
                  f"{float(row['tiled_percent_of_cublas']):>12.2f}%")
        print()
        print("  Resolving this needs a decision, not a code change: either re-run")
        print("  .\\scripts\\run_benchmarks.ps1 and update the prose from the new CSV,")
        print("  or restore the CSV that the prose was written against.")
    else:
        print(f"  [ok] every millisecond and percentage in the CSV appears in the documentation")
    return ok


def update_manifest() -> int:
    payload = {
        "_comment": (
            "SHA-256 of every artifact whose bytes back a reported number. "
            "Regenerate with: python scripts\\verify.py --update-manifest"
        ),
        "sha256": {},
    }
    for rel in HASHED:
        path = ROOT / rel
        if not path.exists():
            print(f"  [MISSING] {rel} - skipped")
            continue
        payload["sha256"][rel] = sha256_file(path)
        print(f"  pinned {rel}")
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {MANIFEST}")
    return 0


CHECKS = {
    "integrity": check_integrity,
    "roofline": check_roofline,
    "derived": check_derived,
    "provenance": check_provenance,
    "docs": check_docs,
}


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--update-manifest":
        return update_manifest()

    selected = argv or list(CHECKS)
    unknown = [name for name in selected if name not in CHECKS]
    if unknown:
        print(f"unknown check(s): {', '.join(unknown)}")
        print(f"available: {', '.join(CHECKS)}")
        return 2

    results = {name: CHECKS[name]() for name in selected}

    _hdr("SUMMARY")
    for name, passed in results.items():
        print(f"  {name:<12} {'PASS' if passed else 'FAIL'}")
    failed = [name for name, passed in results.items() if not passed]
    print()
    if failed:
        print(f"FAILURES PRESENT: {', '.join(failed)}")
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
