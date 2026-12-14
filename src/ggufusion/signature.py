from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any


@dataclass(frozen=True)
class TensorSignature:
    path: str
    class_name: str
    shape: list[int] | None
    dtype: str | None
    device: str | None
    element_count: int | None
    finite_count: int | None
    nonfinite_count: int | None
    sample_count: int
    sample_values: list[float]
    min_value: float | None
    max_value: float | None
    mean_value: float | None
    sha256: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "class_name": self.class_name,
            "shape": self.shape,
            "dtype": self.dtype,
            "device": self.device,
            "element_count": self.element_count,
            "finite_count": self.finite_count,
            "nonfinite_count": self.nonfinite_count,
            "sample_count": self.sample_count,
            "sample_values": self.sample_values,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "mean_value": self.mean_value,
            "sha256": self.sha256,
        }


def _shape(value: Any) -> list[int] | None:
    try:
        shape = getattr(value, "shape", None)
    except Exception:
        return None
    if shape is None:
        return None
    try:
        return [int(dim) for dim in shape]
    except Exception:
        return None


def _element_count(shape: list[int] | None) -> int | None:
    if shape is None:
        return None
    count = 1
    for dim in shape:
        count *= dim
    return count


def _dense_if_nested(value: Any) -> Any:
    try:
        is_nested = bool(getattr(value, "is_nested", False))
    except Exception:
        is_nested = False
    if is_nested and hasattr(value, "tensors"):
        return value
    to_dense = getattr(value, "to_padded_tensor", None)
    if is_nested and callable(to_dense):
        try:
            return to_dense(0)
        except Exception:
            return value
    return value


def _flatten_raw_values(raw: Any) -> list[float] | None:
    values: list[float] = []

    def visit(item: Any) -> bool:
        if isinstance(item, (list, tuple)):
            for child in item:
                if not visit(child):
                    return False
            return True
        try:
            values.append(float(item))
        except (TypeError, ValueError):
            return False
        return True

    return values if visit(raw) else None


def _as_value_stats(value: Any, *, max_values: int) -> dict[str, Any] | None:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    value = _dense_if_nested(value)
    flatten = getattr(value, "flatten", None)
    if callable(flatten):
        try:
            value = flatten()
        except Exception:
            pass
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        try:
            value = cpu()
        except Exception:
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            raw = tolist()
        except Exception:
            return None
    else:
        raw = value

    values = _flatten_raw_values(raw)
    if values is None:
        return None
    finite_values = [number for number in values if math.isfinite(number)]
    sample_values = finite_values[:max_values]
    return {
        "element_count": len(values),
        "finite_count": len(finite_values),
        "nonfinite_count": len(values) - len(finite_values),
        "sample_values": sample_values,
    }


def _signature_for_value(path: str, value: Any, *, max_values: int) -> TensorSignature | None:
    value = _dense_if_nested(value)
    shape = _shape(value)
    if shape is None:
        return None
    stats = _as_value_stats(value, max_values=max_values)
    if stats is None:
        element_count = _element_count(shape)
        finite_count = None
        nonfinite_count = None
        samples = []
    else:
        element_count = stats["element_count"]
        finite_count = stats["finite_count"]
        nonfinite_count = stats["nonfinite_count"]
        samples = stats["sample_values"]
    encoded = ",".join(f"{sample:.9g}" for sample in samples).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest() if samples else None
    return TensorSignature(
        path=path,
        class_name=value.__class__.__name__,
        shape=shape,
        dtype=None if getattr(value, "dtype", None) is None else str(getattr(value, "dtype")),
        device=None if getattr(value, "device", None) is None else str(getattr(value, "device")),
        element_count=element_count,
        finite_count=finite_count,
        nonfinite_count=nonfinite_count,
        sample_count=len(samples),
        sample_values=samples,
        min_value=min(samples) if samples else None,
        max_value=max(samples) if samples else None,
        mean_value=(sum(samples) / len(samples)) if samples else None,
        sha256=digest,
    )


def collect_tensor_signatures(value: Any, *, max_values: int = 64) -> list[dict[str, Any]]:
    signatures: list[TensorSignature] = []
    seen: set[int] = set()

    def visit(path: str, item: Any) -> None:
        if item is None:
            return
        item_id = id(item)
        if item_id in seen:
            return
        seen.add(item_id)
        try:
            is_nested = bool(getattr(item, "is_nested", False))
        except Exception:
            is_nested = False
        nested_tensors = getattr(item, "tensors", None)
        if is_nested and isinstance(nested_tensors, (list, tuple)):
            for index, child in enumerate(nested_tensors):
                visit(f"{path}.tensors[{index}]", child)
            return
        signature = _signature_for_value(path, item, max_values=max_values)
        if signature is not None:
            signatures.append(signature)
            return
        if isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(f"{path}[{index}]", child)
            return
        if isinstance(item, dict):
            for key, child in item.items():
                visit(f"{path}.{key}", child)
            return
        result = getattr(item, "result", None)
        if result is not None:
            visit(f"{path}.result", result)
        samples = getattr(item, "samples", None)
        if samples is not None:
            visit(f"{path}.samples", samples)

    visit("$", value)
    return [signature.to_json() for signature in signatures]


def compare_signature_lists(
    reference: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    mean_abs_tolerance: float = 1e-4,
    value_abs_tolerance: float | None = None,
) -> dict[str, Any]:
    if value_abs_tolerance is None:
        value_abs_tolerance = mean_abs_tolerance
    issues: list[str] = []
    if len(reference) != len(candidate):
        issues.append("signature_count_mismatch")
    pairs = list(zip(reference, candidate))
    per_signature = []
    for index, (left, right) in enumerate(pairs):
        item_issues: list[str] = []
        for key in ("path", "class_name", "shape", "dtype", "sample_count"):
            if left.get(key) != right.get(key):
                item_issues.append(f"{key}_mismatch")
        for side, signature in (("reference", left), ("candidate", right)):
            sample_count = signature.get("sample_count")
            if not isinstance(sample_count, int) or sample_count <= 0:
                item_issues.append(f"{side}_has_no_finite_samples")
            finite_count = signature.get("finite_count")
            if isinstance(finite_count, int) and finite_count <= 0:
                item_issues.append(f"{side}_has_no_finite_values")
            nonfinite_count = signature.get("nonfinite_count")
            if isinstance(nonfinite_count, int) and nonfinite_count > 0:
                item_issues.append(f"{side}_has_nonfinite_values")
        for key in ("element_count", "finite_count", "nonfinite_count"):
            left_value = left.get(key)
            right_value = right.get(key)
            if left_value is not None and right_value is not None and left_value != right_value:
                item_issues.append(f"{key}_mismatch")
        stat_abs_diffs: dict[str, float | None] = {}
        for key in ("min_value", "max_value", "mean_value"):
            left_value = left.get(key)
            right_value = right.get(key)
            stat_abs_diffs[key] = None
            if isinstance(left_value, (int, float)) and isinstance(right_value, (int, float)):
                stat_abs_diffs[key] = abs(float(left_value) - float(right_value))
                if stat_abs_diffs[key] > mean_abs_tolerance:
                    item_issues.append(f"{key}_diff_exceeds_tolerance")

        sample_hash_match = None
        left_hash = left.get("sha256")
        right_hash = right.get("sha256")
        if left_hash is not None or right_hash is not None:
            sample_hash_match = left_hash == right_hash

        left_samples = left.get("sample_values")
        right_samples = right.get("sample_values")
        sample_abs_diffs: list[float] = []
        max_sample_abs_diff = None
        mean_sample_abs_diff = None
        if isinstance(left_samples, list) and isinstance(right_samples, list):
            if len(left_samples) != len(right_samples):
                item_issues.append("sample_values_count_mismatch")
            for left_sample, right_sample in zip(left_samples, right_samples):
                if not isinstance(left_sample, (int, float)) or not isinstance(right_sample, (int, float)):
                    item_issues.append("sample_values_non_numeric")
                    break
                sample_abs_diffs.append(abs(float(left_sample) - float(right_sample)))
            if sample_abs_diffs:
                max_sample_abs_diff = max(sample_abs_diffs)
                mean_sample_abs_diff = sum(sample_abs_diffs) / len(sample_abs_diffs)
                if max_sample_abs_diff > value_abs_tolerance:
                    item_issues.append("sample_values_diff_exceeds_tolerance")
        elif sample_hash_match is False:
            item_issues.append("sample_sha256_mismatch")

        if item_issues:
            issues.append(f"signature_{index}_mismatch")
        per_signature.append(
            {
                "index": index,
                "path": left.get("path"),
                "sample_hash_match": sample_hash_match,
                "min_abs_diff": stat_abs_diffs["min_value"],
                "max_abs_diff": stat_abs_diffs["max_value"],
                "mean_abs_diff": stat_abs_diffs["mean_value"],
                "max_sample_abs_diff": max_sample_abs_diff,
                "mean_sample_abs_diff": mean_sample_abs_diff,
                "issues": item_issues,
            }
        )
    return {
        "schema": "ggufusion.signature_comparison.v1",
        "ok": not issues,
        "mean_abs_tolerance": mean_abs_tolerance,
        "value_abs_tolerance": value_abs_tolerance,
        "issues": issues,
        "per_signature": per_signature,
    }
