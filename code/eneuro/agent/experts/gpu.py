"""Read GPU telemetry and instrumented training phases from EnNeuro profiles."""

import json
from collections.abc import Iterable, Mapping
from math import isfinite
from pathlib import Path
from typing import Any

from .schema import ExpertFeedback


_STEP_PHASES = ("data_wait", "transfer", "forward", "loss", "backward", "optimizer")
_COARSE_PHASES = ("data_prepare", "train", "validation", "automl.test", "automl.checkpoint")
_SAMPLE_TAIL_BYTES = 1024 * 1024


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _number(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        return float(value) if isfinite(value) else None
    except OverflowError:
        return None


def _percentage(value: Any) -> float | None:
    number = _number(value)
    return number if number is not None and 0 <= number <= 100 else None


def _memory_fraction(gpu: Mapping) -> float | None:
    if (percentage := _percentage(gpu.get("memory_percent"))) is not None:
        return percentage / 100
    used = _number(gpu.get("memory_used_bytes"))
    total = _number(gpu.get("memory_total_bytes"))
    return used / total if used is not None and total is not None and 0 <= used <= total and total > 0 else None


def _rank_phases(timings: Mapping, unit: str) -> list[dict]:
    def read_rank(names):
        ranked = []
        for phase in names:
            timing = _mapping(_mapping(timings.get(phase)).get(unit))
            mean = _number(timing.get("mean"))
            count = timing.get("count")
            if mean is None or mean < 0 or type(count) is not int or count < 1:
                continue
            total = _number(timing.get("total"))
            if total is None and (finite_count := _number(count)) is not None:
                total = _number(mean * finite_count)
            if total is not None and total >= 0:
                ranked.append({"phase": phase, "mean_ms": mean, "total_ms": total, "count": count})
        return sorted(ranked, key=lambda record: record["total_ms"], reverse=True)

    # Total time ranks comparable training subphases. Coarse spans are a fallback
    # since they can include the same work as the more detailed samples.
    return read_rank(_STEP_PHASES) or read_rank(_COARSE_PHASES)


def _devices(report: Mapping, samples: Iterable[Mapping]) -> tuple[dict, int]:
    devices = {}
    peaks = _mapping(_mapping(report.get("peaks")).get("gpus"))
    averages = _mapping(_mapping(report.get("averages")).get("gpus"))

    def update(identity, gpu, *, peak=False):
        entry = devices.setdefault(identity, {})
        if type(gpu.get("index")) is int and gpu["index"] >= 0:
            entry["device_id"] = gpu["index"]
        if isinstance(gpu.get("name"), str) and gpu["name"]:
            entry["device_name"] = gpu["name"]
        if isinstance(gpu.get("uuid"), str) and gpu["uuid"]:
            entry["device_uuid"] = gpu["uuid"]
        elif identity.startswith("GPU-"):
            entry["device_uuid"] = identity
        if (fraction := _memory_fraction(gpu)) is not None:
            entry["gpu_memory_fraction"] = max(fraction, entry.get("gpu_memory_fraction", 0.0))
            if not peak:
                entry["latest_gpu_memory_fraction"] = fraction
        if (temperature := _number(gpu.get("temperature_c"))) is not None:
            entry["peak_temperature_c"] = max(temperature, entry.get("peak_temperature_c", temperature))
        if (utilization := _percentage(gpu.get("utilization_percent"))) is not None:
            entry["peak_utilization_percent"] = max(utilization, entry.get("peak_utilization_percent", 0.0))

    for identity, peak in peaks.items():
        if isinstance(peak, Mapping):
            update(str(identity), peak, peak=True)
            mean = _percentage(_mapping(averages.get(identity)).get("utilization_percent"))
            if mean is not None:
                devices[str(identity)]["mean_utilization_percent"] = mean

    def update_sample(sample):
        readings = _mapping(sample).get("gpus")
        if not isinstance(readings, list):
            return
        for reading in readings:
            if isinstance(reading, Mapping) and (key := reading.get("uuid") or reading.get("index")) is not None:
                update(str(key), reading)

    update_sample(report.get("last_sample"))
    samples_read = 0
    for sample in samples:
        update_sample(sample)
        samples_read += 1
    return devices, samples_read


def _selected_device(report: Mapping, devices: Mapping) -> Mapping:
    metadata = _mapping(report.get("metadata"))
    protocol = _mapping(metadata.get("protocol"))
    if metadata.get("device") == "cpu" or protocol.get("device") == "CPU":
        return {}
    uuid = metadata.get("device_uuid") or protocol.get("device_uuid")
    if isinstance(uuid, str):
        return devices.get(uuid, {})
    name = metadata.get("device_name") or protocol.get("device") or metadata.get("device")
    if isinstance(name, str) and name.lower() not in {"cuda", "gpu"}:
        matches = [device for device in devices.values() if device.get("device_name") == name]
    else:
        matches = list(devices.values())
    # CUDA device ordinals may be remapped. Multi-GPU samples are ambiguous
    # unless the experiment identifies a unique physical GPU by UUID or name.
    return matches[0] if len(matches) == 1 else {}


def analyze_gpu_profile(report: Mapping, samples: Iterable[Mapping] = ()) -> ExpertFeedback:
    """Extract per-device pressure and the costliest instrumented training phase."""
    if not isinstance(report, Mapping) or report.get("schema_version", 1) != 1:
        raise ValueError("expected an EnNeuro profiling report (schema version 1)")
    devices, samples_read = _devices(report, samples)
    selected = dict(_selected_device(report, devices))
    timings = _mapping(report.get("timings"))
    wall = _rank_phases(timings, "wall_ms")
    cuda = _rank_phases(timings, "cuda_ms")
    gauge_fields = {"gpu_memory_fraction", "peak_utilization_percent", "mean_utilization_percent", "peak_temperature_c"}
    if not wall and not cuda and not any(gauge_fields.intersection(device) for device in devices.values()):
        raise ValueError("profile contains no usable GPU samples or training-phase timing")

    if selected.get("gpu_memory_fraction", 0.0) >= 0.90:
        bottleneck = "gpu_memory"
        device = selected.get("device_name", selected.get("device_id", "device"))
        summary = f"GPU {device} used {selected['gpu_memory_fraction']:.1%} of device memory at peak"
    elif top := (wall or cuda):
        bottleneck = top[0]["phase"]
        summary = f"{bottleneck} has the highest measured training-phase time ({top[0]['total_ms']:.2f} ms total)"
    else:
        bottleneck = None
        summary = "GPU samples provide resource readings with no instrumented phase timings"

    findings = {
        "bottleneck": bottleneck, "trainer_wall": wall, "trainer_cuda_stream": cuda, "gpus": devices,
        "sample_count": report.get("sample_count") if type(report.get("sample_count")) is int else samples_read,
        "samples_read": samples_read,
        **selected,
    }
    if "gpu_memory_fraction" in selected:
        findings["gpu_memory_scope"] = "device_wide"
    run_id = report.get("run_id")
    if isinstance(run_id, str):
        findings["run_id"] = run_id
    return ExpertFeedback(expert="gpu_monitor", summary=summary, findings=findings)


def _read_sample_tail(path: Path) -> list[Mapping]:
    """Read a bounded recent window, leaving in-progress JSONL records alone."""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        start = max(0, size - _SAMPLE_TAIL_BYTES)
        stream.seek(start)
        lines = stream.read(size - start).splitlines(keepends=True)
    samples = []
    for line in (lines[1:] if start else lines):
        if not line.endswith(b"\n") or not line.strip():
            continue
        try:
            sample = json.loads(line.decode("utf-8-sig"))
        except (UnicodeError, ValueError):
            continue
        if isinstance(sample, Mapping) and isinstance(sample.get("gpus"), list):
            samples.append(sample)
    return samples


def read_gpu_monitor(path: Path) -> ExpertFeedback:
    """Read a profiling summary or its live JSONL sample stream."""
    if path.suffix.lower() == ".jsonl":
        return analyze_gpu_profile({}, _read_sample_tail(path))
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    companion = path.with_suffix(".samples.jsonl")
    try:
        samples = _read_sample_tail(companion)
    except FileNotFoundError:
        samples = []
    return analyze_gpu_profile(report, samples)
