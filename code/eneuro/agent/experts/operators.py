"""Read the M1-09 NumPy, CuPy and CUDA C operator benchmark."""

import csv
import json
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from .schema import ExpertFeedback


_BACKENDS = frozenset({"numpy", "cupy", "cuda_c"})
_REQUIRED_FIELDS = {"case_id", "op", "backend", "effective_backend", "status", "correct", "avg_ms"}
_CASE_FIELDS = ("case_id", "op", "shape", "kernel", "stride", "pad", "dilation", "output_shape", "iters", "warmup")
_GPU_TIE_REL_TOLERANCE = 0.03


def _native_cuda(row: dict) -> bool:
    if row.get("native_cuda_c", "").casefold() != "true":
        return False
    if "kernel_launches" not in row:
        return True
    try:
        launches = json.loads(row["kernel_launches"])
    except (TypeError, ValueError):
        return False
    return isinstance(launches, dict) and any(type(count) is int and count > 0 for count in launches.values())


def _comparison(timings: dict) -> dict:
    averages = {backend: median(measurements) for backend, measurements in sorted(timings.items())}
    comparison = {"avg_ms": averages, "fastest_backend": min(averages, key=averages.get), "fastest_gpu_backend": None}
    baseline = averages.get("numpy")
    if baseline is not None:
        comparison["speedup_vs_numpy"] = {
            backend: ratio for backend, elapsed in averages.items()
            if isfinite(ratio := baseline / elapsed)
        }
    if {"cuda_c", "cupy"} <= averages.keys():
        native, cupy = averages["cuda_c"], averages["cupy"]
        if not isclose(native, cupy, rel_tol=_GPU_TIE_REL_TOLERANCE):
            comparison["fastest_gpu_backend"] = "cuda_c" if native < cupy else "cupy"
    return comparison


def read_operator_optimization(path: Path) -> ExpertFeedback:
    """Compare matched operator cases with correctness and backend checks."""
    cases: dict = defaultdict(lambda: defaultdict(list))
    gpu_cases = set()
    excluded: Counter[str] = Counter()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not _REQUIRED_FIELDS <= set(reader.fieldnames or ()):
            raise ValueError("expected an M1-09 tri-backend benchmark CSV")
        for row in reader:
            fields = {key: (value or "").strip() for key, value in row.items() if key is not None}
            key = tuple(fields.get(name, "") for name in _CASE_FIELDS)
            backend = fields["backend"]
            if not all(key[:2]) or backend not in _BACKENDS:
                excluded["invalid_row"] += 1
                continue
            if backend in {"cuda_c", "cupy"}:
                # An unavailable or fallback path cannot support a recommendation
                # across the benchmark's requested GPU coverage.
                gpu_cases.add(key)
            status = fields["status"]
            if status != "ok":
                excluded[status or "missing_status"] += 1
                continue
            if fields["correct"].casefold() != "true" or fields["effective_backend"] != backend:
                excluded["incorrect_or_fallback"] += 1
                continue
            if backend == "cuda_c" and not _native_cuda(fields):
                excluded["native_cuda_c_unverified"] += 1
                continue
            expected_timing = "perf_counter" if backend == "numpy" else "cuda_event"
            if fields.get("timing_source", expected_timing) != expected_timing:
                excluded["incompatible_timing_source"] += 1
                continue
            try:
                elapsed = float(fields["avg_ms"])
            except ValueError:
                elapsed = 0.0
            if not isfinite(elapsed) or elapsed <= 0:
                excluded["invalid_timing"] += 1
                continue
            cases[key][backend].append(elapsed)

    matched = [
        {**{field: value for field, value in zip(_CASE_FIELDS, key, strict=True) if value}, **_comparison(timings)}
        for key, timings in sorted(cases.items()) if len(timings) >= 2
    ]
    if not matched:
        raise ValueError("operator benchmark contains no compatible verified measurements for two backends")
    gpu_winners = Counter(case["fastest_gpu_backend"] for case in matched if case["fastest_gpu_backend"] is not None)
    recommended = next((backend for backend, wins in gpu_winners.items() if wins == len(gpu_cases)), None)
    summary = f"Compared {len(matched)} matched operator cases"
    if recommended is not None:
        summary += f". {recommended} had the lowest mean time in all {len(gpu_cases)} GPU cases"
    else:
        summary += ". GPU coverage, timing differences or winners vary across cases"
    return ExpertFeedback(expert="operator_optimization", summary=summary, findings={
        "matched_cases": matched, "gpu_wins": dict(gpu_winners), "total_gpu_cases": len(gpu_cases),
        "excluded_rows": dict(excluded), "recommended_backend": recommended,
    })
