from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

from ggufusion.introspect import DEFAULT_BLOCK_PATTERNS, _iter_named_modules, _match_block_index
import re


@dataclass(frozen=True)
class TensorLikeSummary:
    shape: list[int] | None
    dtype: str | None
    device: str | None
    bytes: int | None


@dataclass(frozen=True)
class ActivationEvent:
    block_index: int
    block_name: str
    class_name: str
    elapsed_ms: float
    inputs: list[TensorLikeSummary]
    outputs: list[TensorLikeSummary]


@dataclass(frozen=True)
class ActivationTrace:
    schema: str
    block_patterns: list[str]
    event_count: int
    events: list[ActivationEvent]

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "block_patterns": self.block_patterns,
            "event_count": self.event_count,
            "events": [
                {
                    "block_index": event.block_index,
                    "block_name": event.block_name,
                    "class_name": event.class_name,
                    "elapsed_ms": event.elapsed_ms,
                    "inputs": [_tensor_summary_to_json(item) for item in event.inputs],
                    "outputs": [_tensor_summary_to_json(item) for item in event.outputs],
                }
                for event in self.events
            ],
        }


def _tensor_summary_to_json(summary: TensorLikeSummary) -> dict[str, object]:
    return {
        "shape": summary.shape,
        "dtype": summary.dtype,
        "device": summary.device,
        "bytes": summary.bytes,
    }


def _element_size_from_dtype(dtype: str | None) -> int | None:
    if dtype is None:
        return None
    lowered = dtype.lower()
    if "float64" in lowered or "int64" in lowered:
        return 8
    if "float32" in lowered or "int32" in lowered or lowered.endswith("f32"):
        return 4
    if "float16" in lowered or "bfloat16" in lowered or "int16" in lowered or lowered.endswith("f16"):
        return 2
    if "int8" in lowered or "uint8" in lowered or "bool" in lowered:
        return 1
    return None


def _numel(shape: list[int] | None) -> int | None:
    if shape is None:
        return None
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _summarize_tensor_like(value: Any) -> list[TensorLikeSummary]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: list[TensorLikeSummary] = []
        for item in value:
            out.extend(_summarize_tensor_like(item))
        return out
    if isinstance(value, dict):
        out = []
        for item in value.values():
            out.extend(_summarize_tensor_like(item))
        return out

    shape_raw = getattr(value, "shape", None)
    if shape_raw is None:
        size = getattr(value, "size", None)
        if callable(size):
            shape_raw = size()
    if shape_raw is None:
        return []
    try:
        shape = [int(dim) for dim in list(shape_raw)]
    except TypeError:
        shape = None
    dtype = str(getattr(value, "dtype", "")) or None
    device = getattr(value, "device", None)
    device_text = None if device is None else str(device)
    element_size = None
    element_size_func = getattr(value, "element_size", None)
    if callable(element_size_func):
        try:
            element_size = int(element_size_func())
        except Exception:
            element_size = None
    if element_size is None:
        element_size = _element_size_from_dtype(dtype)
    count = _numel(shape)
    byte_count = None if count is None or element_size is None else count * element_size
    return [
        TensorLikeSummary(
            shape=shape,
            dtype=dtype,
            device=device_text,
            bytes=byte_count,
        )
    ]


class _HookHandle:
    def __init__(self, remove: Callable[[], None]) -> None:
        self._remove = remove

    def remove(self) -> None:
        self._remove()


def _register_fake_hook(module: Any, hook: Callable[..., Any]) -> _HookHandle:
    hooks = getattr(module, "_ggufusion_forward_hooks", None)
    if hooks is None:
        hooks = []
        setattr(module, "_ggufusion_forward_hooks", hooks)
    hooks.append(hook)

    def remove() -> None:
        if hook in hooks:
            hooks.remove(hook)

    return _HookHandle(remove)


def register_forward_hook(module: Any, hook: Callable[..., Any]) -> Any:
    register = getattr(module, "register_forward_hook", None)
    if callable(register):
        return register(hook)
    return _register_fake_hook(module, hook)


def trace_forward(
    model: Any,
    forward: Callable[[], Any],
    *,
    block_patterns: list[str] | None = None,
) -> ActivationTrace:
    raw_patterns = block_patterns or DEFAULT_BLOCK_PATTERNS
    compiled = [re.compile(pattern) for pattern in raw_patterns]
    events: list[ActivationEvent] = []
    start_times: dict[int, float] = {}
    handles = []

    for name, module in _iter_named_modules(model):
        block_index = _match_block_index(name, compiled)
        if block_index is None:
            continue

        def make_hook(block_name: str, index: int, target: Any):
            def hook(_module: Any, inputs: Any, outputs: Any) -> None:
                started = start_times.pop(id(target), None)
                elapsed_ms = 0.0 if started is None else (time.perf_counter() - started) * 1000.0
                events.append(
                    ActivationEvent(
                        block_index=index,
                        block_name=block_name,
                        class_name=target.__class__.__name__,
                        elapsed_ms=elapsed_ms,
                        inputs=_summarize_tensor_like(inputs),
                        outputs=_summarize_tensor_like(outputs),
                    )
                )

            return hook

        pre_register = getattr(module, "register_forward_pre_hook", None)
        if callable(pre_register):
            handles.append(pre_register(lambda target, _inputs, target_id=id(module): start_times.__setitem__(target_id, time.perf_counter())))
        else:
            start_times[id(module)] = time.perf_counter()
        handles.append(register_forward_hook(module, make_hook(name, block_index, module)))

    try:
        forward()
    finally:
        for handle in handles:
            remove = getattr(handle, "remove", None)
            if callable(remove):
                remove()

    events.sort(key=lambda item: (item.block_index, item.block_name))
    return ActivationTrace(
        schema="ggufusion.loaded_model.activation_trace.v1",
        block_patterns=raw_patterns,
        event_count=len(events),
        events=events,
    )

