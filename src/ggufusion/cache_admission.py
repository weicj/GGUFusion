from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CacheCandidate:
    key: tuple[Any, ...]
    device: str
    size_bytes: int
    dequant_ms: float
    calls: int = 1
    layer_name: str | None = None


@dataclass(frozen=True)
class CacheAdmissionPlan:
    selected_keys: frozenset[tuple[Any, ...]]
    bytes_by_device: dict[str, int]
    selected_count_by_device: dict[str, int]
    skipped: dict[str, int]
    dequant_ms_by_device: dict[str, float]
    eligible_dequant_ms_by_device: dict[str, float]

    def to_json(self) -> dict[str, Any]:
        return {
            "selected_count": len(self.selected_keys),
            "bytes_by_device": dict(sorted(self.bytes_by_device.items())),
            "selected_count_by_device": dict(sorted(self.selected_count_by_device.items())),
            "dequant_ms_by_device": dict(sorted(self.dequant_ms_by_device.items())),
            "eligible_dequant_ms_by_device": dict(sorted(self.eligible_dequant_ms_by_device.items())),
            "selected_dequant_ms": sum(self.dequant_ms_by_device.values()),
            "eligible_dequant_ms": sum(self.eligible_dequant_ms_by_device.values()),
            "skips": dict(sorted(self.skipped.items())),
        }


def _score(candidate: CacheCandidate, score: str) -> tuple[float, float, int]:
    dequant_ms = max(0.0, float(candidate.dequant_ms))
    size_bytes = max(1, int(candidate.size_bytes))
    if score == "dequant-ms":
        primary = dequant_ms
    elif score == "dequant-ms-per-byte":
        primary = dequant_ms / size_bytes
    elif score == "bytes":
        primary = float(size_bytes)
    else:
        raise ValueError(f"unknown cache admission score: {score}")
    return primary, dequant_ms, -size_bytes


def select_cache_candidates(
    candidates: list[CacheCandidate],
    *,
    max_bytes_per_device: int | None,
    min_bytes: int = 1,
    max_tensor_bytes: int | None = None,
    layer_name_contains: str | None = None,
    score: str = "dequant-ms",
    min_dequant_ms_per_mib: float | None = None,
    target_dequant_ms_coverage: float | None = None,
) -> CacheAdmissionPlan:
    selected_keys: set[tuple[Any, ...]] = set()
    bytes_by_device: dict[str, int] = {}
    selected_count_by_device: dict[str, int] = {}
    dequant_ms_by_device: dict[str, float] = {}
    eligible_dequant_ms_by_device: dict[str, float] = {}
    skipped: dict[str, int] = {}
    eligible_by_device: dict[str, list[CacheCandidate]] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for candidate in candidates:
        size = int(candidate.size_bytes)
        if size <= 0:
            skip("non_positive_bytes")
            continue
        if min_dequant_ms_per_mib is not None:
            dequant_ms_per_mib = max(0.0, float(candidate.dequant_ms)) / max(size / (1024 * 1024), 1e-9)
            if dequant_ms_per_mib < min_dequant_ms_per_mib:
                skip("below_min_dequant_ms_per_mib")
                continue
        if size < min_bytes:
            skip("below_min_bytes")
            continue
        if max_tensor_bytes is not None and size > max_tensor_bytes:
            skip("above_max_tensor_bytes")
            continue
        if layer_name_contains and layer_name_contains not in str(candidate.layer_name or ""):
            skip("layer_name_filter")
            continue
        eligible_by_device.setdefault(candidate.device, []).append(candidate)
        eligible_dequant_ms_by_device[candidate.device] = eligible_dequant_ms_by_device.get(
            candidate.device, 0.0
        ) + max(0.0, float(candidate.dequant_ms))

    for device, device_candidates in eligible_by_device.items():
        used = 0
        selected_dequant_ms = 0.0
        target_dequant_ms = None
        if target_dequant_ms_coverage is not None:
            target_dequant_ms = eligible_dequant_ms_by_device.get(device, 0.0) * target_dequant_ms_coverage
        for candidate in sorted(device_candidates, key=lambda item: _score(item, score), reverse=True):
            size = int(candidate.size_bytes)
            candidate_dequant_ms = max(0.0, float(candidate.dequant_ms))
            if target_dequant_ms is not None and selected_dequant_ms >= target_dequant_ms:
                skip("target_dequant_ms_coverage_reached")
                continue
            if max_bytes_per_device is not None and used + size > max_bytes_per_device:
                skip("cache_budget_exceeded")
                continue
            selected_keys.add(candidate.key)
            used += size
            selected_dequant_ms += candidate_dequant_ms
            selected_count_by_device[device] = selected_count_by_device.get(device, 0) + 1
        if used:
            bytes_by_device[device] = used
        if selected_dequant_ms:
            dequant_ms_by_device[device] = selected_dequant_ms

    return CacheAdmissionPlan(
        selected_keys=frozenset(selected_keys),
        bytes_by_device=bytes_by_device,
        selected_count_by_device=selected_count_by_device,
        dequant_ms_by_device=dequant_ms_by_device,
        eligible_dequant_ms_by_device=eligible_dequant_ms_by_device,
        skipped=skipped,
    )
