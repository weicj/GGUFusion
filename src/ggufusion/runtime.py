from __future__ import annotations

import inspect
import queue
import threading
import traceback
import time
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, ContextManager

from ggufusion.planner import PlacementPlan


@dataclass(frozen=True)
class TransferEvent:
    from_device: str | None
    to_device: str
    bytes: int


@dataclass(frozen=True)
class CommunicationSummary:
    planned_boundary_count: int
    actual_transfer_count: int
    actual_transfer_bytes: int
    unique_routes: list[str]
    route_changes: int
    bounce_count: int
    zero_byte_mismatch_count: int

    def to_json(self) -> dict[str, object]:
        return {
            "planned_boundary_count": self.planned_boundary_count,
            "actual_transfer_count": self.actual_transfer_count,
            "actual_transfer_bytes": self.actual_transfer_bytes,
            "unique_routes": self.unique_routes,
            "route_changes": self.route_changes,
            "bounce_count": self.bounce_count,
            "zero_byte_mismatch_count": self.zero_byte_mismatch_count,
        }


@dataclass(frozen=True)
class RuntimeBlockEvent:
    block_index: int
    block_name: str
    device: str
    elapsed_ms: float
    input_bytes: int
    output_bytes: int


@dataclass(frozen=True)
class BlockSplitRun:
    schema: str
    strategy: str
    block_count: int
    transfer_count: int
    transfer_bytes: int
    output_device: str | None
    transfers: list[TransferEvent]
    blocks: list[RuntimeBlockEvent]
    communication: CommunicationSummary

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "strategy": self.strategy,
            "block_count": self.block_count,
            "transfer_count": self.transfer_count,
            "transfer_bytes": self.transfer_bytes,
            "output_device": self.output_device,
            "transfers": [
                {
                    "from_device": item.from_device,
                    "to_device": item.to_device,
                    "bytes": item.bytes,
                }
                for item in self.transfers
            ],
            "blocks": [
                {
                    "block_index": item.block_index,
                    "block_name": item.block_name,
                    "device": item.device,
                    "elapsed_ms": item.elapsed_ms,
                    "input_bytes": item.input_bytes,
                    "output_bytes": item.output_bytes,
                }
                for item in self.blocks
            ],
            "communication": self.communication.to_json(),
        }


@dataclass(frozen=True)
class PipelineStagePlan:
    stage_index: int
    device: str
    block_indices: list[int]
    block_names: list[str]

    def to_json(self) -> dict[str, object]:
        return {
            "stage_index": self.stage_index,
            "device": self.device,
            "block_indices": self.block_indices,
            "block_names": self.block_names,
        }


@dataclass(frozen=True)
class PipelineStageEvent:
    microbatch_index: int
    stage_index: int
    device: str
    block_indices: list[int]
    elapsed_ms: float
    started_ms: float
    finished_ms: float
    input_bytes: int
    output_bytes: int
    transfer_bytes: int

    def to_json(self) -> dict[str, object]:
        return {
            "microbatch_index": self.microbatch_index,
            "stage_index": self.stage_index,
            "device": self.device,
            "block_indices": self.block_indices,
            "elapsed_ms": self.elapsed_ms,
            "started_ms": self.started_ms,
            "finished_ms": self.finished_ms,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
            "transfer_bytes": self.transfer_bytes,
        }


@dataclass(frozen=True)
class PipelineBlockEvent:
    microbatch_index: int
    stage_index: int
    block_index: int
    block_name: str
    device: str
    elapsed_ms: float
    started_ms: float
    finished_ms: float
    input_bytes: int
    output_bytes: int

    def to_json(self) -> dict[str, object]:
        return {
            "microbatch_index": self.microbatch_index,
            "stage_index": self.stage_index,
            "block_index": self.block_index,
            "block_name": self.block_name,
            "device": self.device,
            "elapsed_ms": self.elapsed_ms,
            "started_ms": self.started_ms,
            "finished_ms": self.finished_ms,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
        }


@dataclass(frozen=True)
class PipelineSplitRun:
    schema: str
    strategy: str
    microbatch_count: int
    stage_count: int
    transfer_count: int
    transfer_bytes: int
    output_devices: list[str | None]
    stages: list[PipelineStagePlan]
    events: list[PipelineStageEvent]
    block_events: list[PipelineBlockEvent]
    transfers: list[TransferEvent]
    elapsed_ms: float
    communication: CommunicationSummary

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "strategy": self.strategy,
            "microbatch_count": self.microbatch_count,
            "stage_count": self.stage_count,
            "transfer_count": self.transfer_count,
            "transfer_bytes": self.transfer_bytes,
            "output_devices": self.output_devices,
            "stages": [stage.to_json() for stage in self.stages],
            "events": [event.to_json() for event in self.events],
            "block_events": [event.to_json() for event in self.block_events],
            "transfers": [
                {
                    "from_device": item.from_device,
                    "to_device": item.to_device,
                    "bytes": item.bytes,
                }
                for item in self.transfers
            ],
            "elapsed_ms": self.elapsed_ms,
            "communication": self.communication.to_json(),
        }


class PipelineSplitExecutionError(RuntimeError):
    def __init__(self, message: str, original: BaseException) -> None:
        super().__init__(message)
        self.original = original

    def to_json(self) -> dict[str, object]:
        return {
            "message": str(self),
            "original_error_type": self.original.__class__.__name__,
            "original_error": str(self.original),
            "original_traceback": "".join(
                traceback.format_exception(type(self.original), self.original, self.original.__traceback__)
            ),
        }


@dataclass(frozen=True)
class _PipelineStageRuntime:
    plan: PipelineStagePlan
    blocks: list[tuple[int, str, Any]]


@dataclass(frozen=True)
class _PipelineWorkItem:
    microbatch_index: int
    value: Any


def _tensor_device(value: Any) -> str | None:
    devices = sorted(_tensor_devices(value))
    if not devices:
        return None
    if len(devices) == 1:
        return devices[0]
    return "mixed:" + ",".join(devices)


def _tensor_devices(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple)) and value:
        out: set[str] = set()
        for item in value:
            out.update(_tensor_devices(item))
        return out
    if isinstance(value, dict) and value:
        out = set()
        for item in value.values():
            out.update(_tensor_devices(item))
        return out
    device = getattr(value, "device", None)
    return set() if device is None else {str(device)}


def _tensor_bytes(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(_tensor_bytes(item) for item in value.values())
    shape = getattr(value, "shape", None)
    if shape is None:
        return 0
    total = 1
    for dim in shape:
        total *= int(dim)
    element_size = None
    element_size_func = getattr(value, "element_size", None)
    if callable(element_size_func):
        try:
            element_size = int(element_size_func())
        except Exception:
            element_size = None
    if element_size is None:
        dtype = str(getattr(value, "dtype", ""))
        element_size = 2 if "16" in dtype else 4
    return total * element_size


def _tensor_bytes_not_on_device(value: Any, device: str) -> int:
    if value is None:
        return 0
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes_not_on_device(item, device) for item in value)
    if isinstance(value, dict):
        return sum(_tensor_bytes_not_on_device(item, device) for item in value.values())
    current_device = getattr(value, "device", None)
    if current_device is not None and str(current_device) == device:
        return 0
    return _tensor_bytes(value)


def _planned_device_sequence(placement: PlacementPlan) -> list[str]:
    return [block.device for block in placement.blocks]


def _planned_boundary_count(placement: PlacementPlan) -> int:
    devices = _planned_device_sequence(placement)
    return sum(1 for left, right in zip(devices, devices[1:]) if left != right)


def _route_label(transfer: TransferEvent) -> str:
    return f"{transfer.from_device}->{transfer.to_device}"


def _communication_summary(
    *,
    placement: PlacementPlan,
    transfers: list[TransferEvent],
    zero_byte_mismatch_count: int = 0,
    planned_boundary_count: int | None = None,
) -> CommunicationSummary:
    routes = [_route_label(transfer) for transfer in transfers]
    unique_routes = sorted(set(routes))
    route_changes = sum(1 for left, right in zip(routes, routes[1:]) if left != right)
    bounce_count = 0
    for left, right in zip(transfers, transfers[1:]):
        if left.from_device == right.to_device and left.to_device == right.from_device:
            bounce_count += 1
    return CommunicationSummary(
        planned_boundary_count=_planned_boundary_count(placement)
        if planned_boundary_count is None
        else planned_boundary_count,
        actual_transfer_count=len(transfers),
        actual_transfer_bytes=sum(item.bytes for item in transfers),
        unique_routes=unique_routes,
        route_changes=route_changes,
        bounce_count=bounce_count,
        zero_byte_mismatch_count=zero_byte_mismatch_count,
    )


def _move_value(value: Any, device: str, memo: dict[tuple[int, str], Any] | None = None) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [_move_value(item, device, memo) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value(item, device, memo) for item in value)
    if isinstance(value, dict):
        return {key: _move_value(item, device, memo) for key, item in value.items()}
    key = (id(value), device)
    if memo is not None and key in memo:
        return memo[key]
    current_device = getattr(value, "device", None)
    if current_device is not None and str(current_device) == device:
        if memo is not None:
            memo[key] = value
        return value
    to = getattr(value, "to", None)
    if callable(to):
        moved = to(device)
        if memo is not None:
            memo[key] = moved
        return moved
    if hasattr(value, "device"):
        try:
            setattr(value, "device", device)
        except Exception:
            pass
        if memo is not None:
            memo[key] = value
    return value


def _move_value_non_blocking(value: Any, device: str, memo: dict[tuple[int, str], Any] | None = None) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [_move_value_non_blocking(item, device, memo) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value_non_blocking(item, device, memo) for item in value)
    if isinstance(value, dict):
        return {key: _move_value_non_blocking(item, device, memo) for key, item in value.items()}
    key = (id(value), device)
    if memo is not None and key in memo:
        return memo[key]
    current_device = getattr(value, "device", None)
    if current_device is not None and str(current_device) == device:
        if memo is not None:
            memo[key] = value
        return value
    to = getattr(value, "to", None)
    if callable(to):
        try:
            moved = to(device, non_blocking=True)
        except TypeError:
            moved = to(device)
        if memo is not None:
            memo[key] = moved
        return moved
    if hasattr(value, "device"):
        try:
            setattr(value, "device", device)
        except Exception:
            pass
        if memo is not None:
            memo[key] = value
    return value


def _is_unexpected_non_blocking_keyword_error(error: TypeError) -> bool:
    message = str(error).lower()
    return "non_blocking" in message and "keyword" in message


def _move_value_with_optional_non_blocking(
    move_value: Callable[[Any, str], Any],
    value: Any,
    device: str,
) -> Any:
    if move_value is _move_value:
        return _move_value_non_blocking(value, device)
    try:
        return move_value(value, device, non_blocking=True)  # type: ignore[misc]
    except TypeError as error:
        if not _is_unexpected_non_blocking_keyword_error(error):
            raise
    return move_value(value, device)


def _move_value_skip_same_device(value: Any, device: str, move_value: Callable[[Any, str], Any]) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [_move_value_skip_same_device(item, device, move_value) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value_skip_same_device(item, device, move_value) for item in value)
    if isinstance(value, dict):
        return {key: _move_value_skip_same_device(item, device, move_value) for key, item in value.items()}
    current_device = getattr(value, "device", None)
    if current_device is not None and str(current_device) == device:
        return value
    return move_value(value, device)


def _normalize_cache_admission_policy(policy: str) -> str:
    normalized = str(policy).strip().lower().replace("_", "-")
    if normalized not in {"always", "reuse-only"}:
        raise ValueError("cache_admission_policy must be one of: always, reuse-only")
    return normalized


def _memo_cache_get(
    memo: dict[tuple[int, str], Any] | OrderedDict[tuple[int, str], Any],
    key: tuple[int, str],
) -> Any | None:
    if key not in memo:
        return None
    value = memo[key]
    move_to_end = getattr(memo, "move_to_end", None)
    if callable(move_to_end):
        move_to_end(key)
    return value


def _memo_cache_put(
    memo: dict[tuple[int, str], Any] | OrderedDict[tuple[int, str], Any],
    key: tuple[int, str],
    value: Any,
    max_entries: int | None = None,
) -> None:
    memo[key] = value
    move_to_end = getattr(memo, "move_to_end", None)
    if callable(move_to_end):
        move_to_end(key)
    if max_entries is None:
        return
    if max_entries <= 0:
        return
    popitem = getattr(memo, "popitem", None)
    if callable(popitem):
        while len(memo) > max_entries:
            popitem(last=False)
    else:
        while len(memo) > max_entries:
            first_key = next(iter(memo))
            memo.pop(first_key, None)


def _should_admit_cache_entry(
    key: tuple[int, str],
    *,
    cache_admission_policy: str,
    admission_seen_once: OrderedDict[tuple[int, str], None] | None,
    admission_history_max_entries: int | None,
) -> bool:
    if cache_admission_policy == "always":
        return True
    if admission_seen_once is None:
        return True
    if key in admission_seen_once:
        admission_seen_once.pop(key, None)
        return True
    admission_seen_once[key] = None
    if admission_history_max_entries is not None and admission_history_max_entries > 0:
        while len(admission_seen_once) > admission_history_max_entries:
            admission_seen_once.popitem(last=False)
    return False


def _move_value_with_stats(
    value: Any,
    device: str,
    memo: dict[tuple[int, str], Any] | OrderedDict[tuple[int, str], Any],
    move_value: Callable[[Any, str], Any] = _move_value,
    *,
    cache_max_entries: int | None = None,
    cache_admission_policy: str = "always",
    admission_seen_once: OrderedDict[tuple[int, str], None] | None = None,
    admission_history_max_entries: int | None = None,
) -> tuple[Any, int]:
    if value is None:
        return None, 0
    if isinstance(value, list):
        moved_items = []
        moved_bytes = 0
        for item in value:
            moved_item, item_bytes = _move_value_with_stats(
                item,
                device,
                memo,
                move_value,
                cache_max_entries=cache_max_entries,
                cache_admission_policy=cache_admission_policy,
                admission_seen_once=admission_seen_once,
                admission_history_max_entries=admission_history_max_entries,
            )
            moved_items.append(moved_item)
            moved_bytes += item_bytes
        return moved_items, moved_bytes
    if isinstance(value, tuple):
        moved_items = []
        moved_bytes = 0
        for item in value:
            moved_item, item_bytes = _move_value_with_stats(
                item,
                device,
                memo,
                move_value,
                cache_max_entries=cache_max_entries,
                cache_admission_policy=cache_admission_policy,
                admission_seen_once=admission_seen_once,
                admission_history_max_entries=admission_history_max_entries,
            )
            moved_items.append(moved_item)
            moved_bytes += item_bytes
        return tuple(moved_items), moved_bytes
    if isinstance(value, dict):
        moved_items = {}
        moved_bytes = 0
        for key, item in value.items():
            moved_item, item_bytes = _move_value_with_stats(
                item,
                device,
                memo,
                move_value,
                cache_max_entries=cache_max_entries,
                cache_admission_policy=cache_admission_policy,
                admission_seen_once=admission_seen_once,
                admission_history_max_entries=admission_history_max_entries,
            )
            moved_items[key] = moved_item
            moved_bytes += item_bytes
        return moved_items, moved_bytes
    key = (id(value), device)
    if key in memo:
        cached = _memo_cache_get(memo, key)
        return cached, 0
    current_device = getattr(value, "device", None)
    if current_device is not None and str(current_device) == device:
        if _should_admit_cache_entry(
            key,
            cache_admission_policy=cache_admission_policy,
            admission_seen_once=admission_seen_once,
            admission_history_max_entries=admission_history_max_entries,
        ):
            _memo_cache_put(memo, key, value, cache_max_entries)
        return value, 0
    moved_bytes = _tensor_bytes(value)
    moved = move_value(value, device)
    if _should_admit_cache_entry(
        key,
        cache_admission_policy=cache_admission_policy,
        admission_seen_once=admission_seen_once,
        admission_history_max_entries=admission_history_max_entries,
    ):
        _memo_cache_put(memo, key, moved, cache_max_entries)
    return moved, moved_bytes


def _call_block(block: Any, value: Any) -> Any:
    if callable(block):
        return block(value)
    forward = getattr(block, "forward", None)
    if callable(forward):
        return forward(value)
    raise ValueError(f"block {block!r} is not callable")


def _named_module_map(model: Any) -> dict[str, Any]:
    named_modules = getattr(model, "named_modules", None)
    if callable(named_modules):
        return {name: module for name, module in named_modules()}
    return {"": model}


def _module_by_path(model: Any, name: str) -> Any:
    modules = _named_module_map(model)
    if name in modules:
        return modules[name]
    current = model
    for part in name.split("."):
        children = getattr(current, "_modules", None)
        if isinstance(children, dict) and part in children:
            current = children[part]
            continue
        current = getattr(current, part)
    return current


def runtime_blocks_from_scan(model: Any, scan: Any) -> list[tuple[int, str, Any]]:
    return [
        (block.index, block.name, _module_by_path(model, block.name))
        for block in scan.blocks
    ]


def _move_module(module: Any, device: str) -> None:
    to = getattr(module, "to", None)
    if callable(to):
        to(device)


def _module_primary_device(module: Any) -> tuple[str | None, bool]:
    inspected = False
    for getter_name in ("parameters", "buffers"):
        getter = getattr(module, getter_name, None)
        if not callable(getter):
            continue
        try:
            values = getter(recurse=True)
        except TypeError:
            values = getter()
        except Exception:
            continue
        inspected = True
        try:
            value = next(iter(values))
        except StopIteration:
            continue
        device = getattr(value, "device", None)
        if device is not None:
            return str(device), inspected
    return None, inspected


def _ensure_module_device(module: Any, device: str) -> None:
    current_device, inspected = _module_primary_device(module)
    if current_device == device:
        return
    if current_device is None and inspected:
        return
    _move_module(module, device)


@dataclass
class _ForwardBlockState:
    started: float | None = None
    input_bytes: int = 0


def _register_required_hook(module: Any, name: str, hook: Callable[..., Any]) -> Any:
    register = getattr(module, name, None)
    if not callable(register):
        raise ValueError(f"{module.__class__.__name__} does not support {name}")
    return register(hook)


def _register_forward_pre_hook(module: Any, hook: Callable[[Any, Any, dict[str, Any]], Any]) -> Any:
    register = getattr(module, "register_forward_pre_hook", None)
    if not callable(register):
        raise ValueError(f"{module.__class__.__name__} does not support register_forward_pre_hook")
    try:
        return register(hook, with_kwargs=True)
    except TypeError:
        def args_only_hook(target: Any, inputs: Any) -> Any:
            replacement = hook(target, inputs, {})
            if replacement is None:
                return None
            return replacement[0]

        return register(args_only_hook)


def _module_transfer_kwargs_keys(module: Any) -> set[str] | None:
    raw = getattr(module, "ggufusion_transfer_kwargs", None)
    if raw is None:
        return None
    if isinstance(raw, str):
        return {raw}
    if isinstance(raw, (list, tuple, set, frozenset)):
        return {str(item) for item in raw}
    raise TypeError("ggufusion_transfer_kwargs must be None, str, or a sequence/set of strings")


def _module_forward_supported_kwargs(module: Any) -> set[str] | None:
    sentinel = object()
    cached = getattr(module, "_ggufusion_supported_forward_kwargs", sentinel)
    if cached is None:
        return None
    if isinstance(cached, set):
        return cached

    forward = getattr(module, "forward", None)
    if not callable(forward):
        setattr(module, "_ggufusion_supported_forward_kwargs", None)
        return None
    try:
        signature = inspect.signature(forward)
    except (TypeError, ValueError):
        setattr(module, "_ggufusion_supported_forward_kwargs", None)
        return None
    supports_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if supports_var_kwargs:
        setattr(module, "_ggufusion_supported_forward_kwargs", None)
        return None

    supported = {
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
    }
    setattr(module, "_ggufusion_supported_forward_kwargs", supported)
    return supported


def build_pipeline_stages(
    blocks: list[tuple[int, str, Any]],
    placement: PlacementPlan,
) -> list[PipelineStagePlan]:
    return [stage.plan for stage in _build_pipeline_stage_runtimes(blocks, placement)]


def _build_pipeline_stage_runtimes(
    blocks: list[tuple[int, str, Any]],
    placement: PlacementPlan,
) -> list[_PipelineStageRuntime]:
    placement_by_index = {block.group_index: block.device for block in placement.blocks}
    ordered_blocks = sorted(blocks, key=lambda item: item[0])
    missing = [block_index for block_index, _name, _block in ordered_blocks if block_index not in placement_by_index]
    if missing:
        raise ValueError(f"placement is missing blocks: {missing}")
    if not ordered_blocks:
        raise ValueError("pipeline split requires at least one block")

    stages: list[_PipelineStageRuntime] = []
    stage_blocks: list[tuple[int, str, Any]] = []
    stage_device: str | None = None

    def flush_stage() -> None:
        nonlocal stage_blocks, stage_device
        if stage_device is None or not stage_blocks:
            return
        stage_index = len(stages)
        stages.append(
            _PipelineStageRuntime(
                plan=PipelineStagePlan(
                    stage_index=stage_index,
                    device=stage_device,
                    block_indices=[block_index for block_index, _name, _block in stage_blocks],
                    block_names=[name for _block_index, name, _block in stage_blocks],
                ),
                blocks=stage_blocks,
            )
        )
        stage_blocks = []

    for block_index, block_name, block in ordered_blocks:
        device = placement_by_index[block_index]
        if stage_device is None:
            stage_device = device
        if device != stage_device:
            flush_stage()
            stage_device = device
        stage_blocks.append((block_index, block_name, block))
    flush_stage()
    return stages


def run_block_split(
    blocks: list[tuple[int, str, Any]],
    placement: PlacementPlan,
    input_value: Any,
    *,
    move_value: Callable[[Any, str], Any] = _move_value,
) -> tuple[Any, BlockSplitRun]:
    placement_by_index = {block.group_index: block.device for block in placement.blocks}
    transfers: list[TransferEvent] = []
    block_events: list[RuntimeBlockEvent] = []
    value = input_value
    zero_byte_mismatch_count = 0

    for block_index, block_name, block in sorted(blocks, key=lambda item: item[0]):
        target_device = placement_by_index.get(block_index)
        if target_device is None:
            raise ValueError(f"placement is missing block {block_index}")
        current_device = _tensor_device(value)
        input_bytes = _tensor_bytes(value)
        if current_device != target_device:
            transfer_bytes = _tensor_bytes_not_on_device(value, target_device)
            if transfer_bytes > 0:
                transfers.append(
                    TransferEvent(
                        from_device=current_device,
                        to_device=target_device,
                        bytes=transfer_bytes,
                    )
                )
            else:
                zero_byte_mismatch_count += 1
            value = move_value(value, target_device)
        started = time.perf_counter()
        value = _call_block(block, value)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        block_events.append(
            RuntimeBlockEvent(
                block_index=block_index,
                block_name=block_name,
                device=target_device,
                elapsed_ms=elapsed_ms,
                input_bytes=input_bytes,
                output_bytes=_tensor_bytes(value),
            )
        )

    run = BlockSplitRun(
        schema="ggufusion.block_split_run.v1",
        strategy=placement.strategy,
        block_count=len(block_events),
        transfer_count=len(transfers),
        transfer_bytes=sum(item.bytes for item in transfers),
        output_device=_tensor_device(value),
        transfers=transfers,
        blocks=block_events,
        communication=_communication_summary(
            placement=placement,
            transfers=transfers,
            zero_byte_mismatch_count=zero_byte_mismatch_count,
        ),
    )
    return value, run


def run_pipeline_split(
    blocks: list[tuple[int, str, Any]],
    placement: PlacementPlan,
    input_values: list[Any],
    *,
    move_value: Callable[[Any, str], Any] = _move_value,
    move_modules: bool = True,
    cache_value_moves: bool = True,
    cache_max_entries: int | None = None,
    cache_admission_policy: str = "always",
    transfer_non_blocking: bool = False,
    max_inflight_microbatches: int | None = None,
    call_context_factory: Callable[[], ContextManager[Any]] = nullcontext,
    block_runner: Callable[[Any, Any], Any] = _call_block,
) -> tuple[list[Any], PipelineSplitRun]:
    if not input_values:
        raise ValueError("pipeline split requires at least one input value")
    cache_admission_policy = _normalize_cache_admission_policy(cache_admission_policy)
    if cache_max_entries is not None and cache_max_entries <= 0:
        raise ValueError("cache_max_entries must be positive when provided")
    if max_inflight_microbatches is not None and max_inflight_microbatches <= 0:
        raise ValueError("max_inflight_microbatches must be positive when provided")

    move_value_impl = move_value
    if transfer_non_blocking:
        move_value_impl = lambda value, device: _move_value_with_optional_non_blocking(move_value, value, device)

    stages = _build_pipeline_stage_runtimes(blocks, placement)
    for stage in stages:
        if move_modules:
            for _block_index, _block_name, block in stage.blocks:
                _move_module(block, stage.plan.device)

    queue_maxsize = 0
    if max_inflight_microbatches is not None:
        queue_maxsize = min(max_inflight_microbatches, len(input_values))
    queues: list[queue.Queue[_PipelineWorkItem | None]] = [queue.Queue(maxsize=queue_maxsize) for _stage in stages]
    results: list[Any] = [None] * len(input_values)
    events: list[PipelineStageEvent] = []
    block_events: list[PipelineBlockEvent] = []
    transfers: list[TransferEvent] = []
    zero_byte_mismatch_count = [0]
    errors: queue.Queue[BaseException] = queue.Queue()
    lock = threading.Lock()
    stop_event = threading.Event()
    started = time.perf_counter()

    def worker(stage_position: int, stage: _PipelineStageRuntime) -> None:
        in_queue = queues[stage_position]
        out_queue = queues[stage_position + 1] if stage_position + 1 < len(queues) else None
        stage_move_cache: OrderedDict[tuple[int, str], Any] | None = OrderedDict() if cache_value_moves else None
        stage_cache_seen_once: OrderedDict[tuple[int, str], None] | None = (
            OrderedDict() if cache_value_moves and cache_admission_policy == "reuse-only" else None
        )
        stage_admission_history_max_entries = (
            cache_max_entries if cache_max_entries is not None else 4096
        )
        while True:
            item = in_queue.get()
            if item is None:
                if out_queue is not None:
                    out_queue.put(None)
                return
            if stop_event.is_set():
                continue
            try:
                with call_context_factory():
                    event_started = time.perf_counter()
                    value = item.value
                    input_bytes = _tensor_bytes(value)
                    current_device = _tensor_device(value)
                    transfer_bytes = 0
                    if current_device != stage.plan.device:
                        memo = stage_move_cache if stage_move_cache is not None else {}
                        value, transfer_bytes = _move_value_with_stats(
                            value,
                            stage.plan.device,
                            memo,
                            move_value_impl,
                            cache_max_entries=cache_max_entries if stage_move_cache is not None else None,
                            cache_admission_policy=cache_admission_policy,
                            admission_seen_once=stage_cache_seen_once,
                            admission_history_max_entries=stage_admission_history_max_entries,
                        )
                        if transfer_bytes > 0:
                            with lock:
                                transfers.append(
                                    TransferEvent(
                                        from_device=current_device,
                                        to_device=stage.plan.device,
                                        bytes=transfer_bytes,
                                    )
                                )
                        else:
                            with lock:
                                zero_byte_mismatch_count[0] += 1
                    local_block_events: list[PipelineBlockEvent] = []
                    for block_index, block_name, block in stage.blocks:
                        block_started = time.perf_counter()
                        block_input_bytes = _tensor_bytes(value)
                        value = block_runner(block, value)
                        block_finished = time.perf_counter()
                        local_block_events.append(
                            PipelineBlockEvent(
                                microbatch_index=item.microbatch_index,
                                stage_index=stage.plan.stage_index,
                                block_index=block_index,
                                block_name=block_name,
                                device=stage.plan.device,
                                elapsed_ms=(block_finished - block_started) * 1000.0,
                                started_ms=(block_started - started) * 1000.0,
                                finished_ms=(block_finished - started) * 1000.0,
                                input_bytes=block_input_bytes,
                                output_bytes=_tensor_bytes(value),
                            )
                        )
                    event_finished = time.perf_counter()
                with lock:
                    block_events.extend(local_block_events)
                    events.append(
                        PipelineStageEvent(
                            microbatch_index=item.microbatch_index,
                            stage_index=stage.plan.stage_index,
                            device=stage.plan.device,
                            block_indices=stage.plan.block_indices,
                            elapsed_ms=(event_finished - event_started) * 1000.0,
                            started_ms=(event_started - started) * 1000.0,
                            finished_ms=(event_finished - started) * 1000.0,
                            input_bytes=input_bytes,
                            output_bytes=_tensor_bytes(value),
                            transfer_bytes=transfer_bytes,
                        )
                    )
                if out_queue is None:
                    results[item.microbatch_index] = value
                else:
                    out_queue.put(_PipelineWorkItem(item.microbatch_index, value))
            except Exception as error:
                stop_event.set()
                errors.put(error)
                if out_queue is not None:
                    out_queue.put(None)
                return

    threads = [
        threading.Thread(target=worker, args=(stage_position, stage), daemon=True)
        for stage_position, stage in enumerate(stages)
    ]
    for thread in threads:
        thread.start()
    for microbatch_index, value in enumerate(input_values):
        queues[0].put(_PipelineWorkItem(microbatch_index, value))
    queues[0].put(None)
    for thread in threads:
        thread.join()

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if not errors.empty():
        original = errors.get()
        raise PipelineSplitExecutionError("pipeline split execution failed", original) from original
    if any(result is None for result in results):
        raise PipelineSplitExecutionError(
            "pipeline split execution did not produce every microbatch output",
            RuntimeError("missing pipeline output"),
        )

    ordered_events = sorted(events, key=lambda event: (event.started_ms, event.stage_index, event.microbatch_index))
    ordered_block_events = sorted(
        block_events,
        key=lambda event: (event.started_ms, event.stage_index, event.microbatch_index, event.block_index),
    )
    run = PipelineSplitRun(
        schema="ggufusion.pipeline_split_run.v1",
        strategy=placement.strategy,
        microbatch_count=len(input_values),
        stage_count=len(stages),
        transfer_count=len(transfers),
        transfer_bytes=sum(item.bytes for item in transfers),
        output_devices=[_tensor_device(value) for value in results],
        stages=[stage.plan for stage in stages],
        events=ordered_events,
        block_events=ordered_block_events,
        transfers=transfers,
        elapsed_ms=elapsed_ms,
        communication=_communication_summary(
            placement=placement,
            transfers=transfers,
            zero_byte_mismatch_count=zero_byte_mismatch_count[0],
            planned_boundary_count=max(0, len(stages) - 1),
        ),
    )
    return results, run


def run_forward_split(
    model: Any,
    scan: Any,
    placement: PlacementPlan,
    forward: Callable[[], Any],
    *,
    move_value: Callable[[Any, str], Any] = _move_value,
    move_modules: bool = True,
    cache_value_moves: bool = True,
    cache_move_scope: str = "kwargs",
    cache_max_entries: int | None = None,
    cache_admission_policy: str = "always",
    transfer_non_blocking: bool = False,
    ensure_module_device_on_call: bool = False,
) -> tuple[Any, BlockSplitRun]:
    blocks = runtime_blocks_from_scan(model, scan)
    placement_by_index = {block.group_index: block.device for block in placement.blocks}
    missing = [block_index for block_index, _name, _block in blocks if block_index not in placement_by_index]
    if missing:
        raise ValueError(f"placement is missing blocks: {missing}")

    transfers: list[TransferEvent] = []
    block_events: list[RuntimeBlockEvent] = []
    handles: list[Any] = []
    states: dict[int, _ForwardBlockState] = {}
    if cache_move_scope not in {"all", "kwargs", "none"}:
        raise ValueError("cache_move_scope must be one of: all, kwargs, none")
    cache_admission_policy = _normalize_cache_admission_policy(cache_admission_policy)
    if cache_max_entries is not None and cache_max_entries <= 0:
        raise ValueError("cache_max_entries must be positive when provided")
    move_value_impl = move_value
    if transfer_non_blocking:
        move_value_impl = lambda value, device: _move_value_with_optional_non_blocking(move_value, value, device)

    input_move_cache: OrderedDict[tuple[int, str], Any] | None = None
    kwargs_move_cache: OrderedDict[tuple[int, str], Any] | None = None
    if cache_value_moves:
        if cache_move_scope == "all":
            input_move_cache = OrderedDict()
            kwargs_move_cache = input_move_cache
        elif cache_move_scope == "kwargs":
            kwargs_move_cache = OrderedDict()
    input_cache_seen_once: OrderedDict[tuple[int, str], None] | None = (
        OrderedDict() if input_move_cache is not None and cache_admission_policy == "reuse-only" else None
    )
    kwargs_cache_seen_once: OrderedDict[tuple[int, str], None] | None = (
        OrderedDict() if kwargs_move_cache is not None and cache_admission_policy == "reuse-only" else None
    )
    admission_history_max_entries = cache_max_entries if cache_max_entries is not None else 4096
    kwargs_transfer_keys_by_block: dict[int, set[str] | None] = {}
    kwargs_supported_keys_by_block: dict[int, set[str] | None] = {}
    zero_byte_mismatch_count = 0

    for block_index, _block_name, block in blocks:
        target_device = placement_by_index[block_index]
        if move_modules:
            _move_module(block, target_device)

    for block_index, block_name, block in blocks:
        target_device = placement_by_index[block_index]
        state = _ForwardBlockState()
        states[block_index] = state

        def make_pre_hook(index: int, device: str, block_state: _ForwardBlockState):
            def pre_hook(_module: Any, inputs: Any, kwargs: dict[str, Any]) -> Any:
                nonlocal zero_byte_mismatch_count
                if ensure_module_device_on_call and move_modules:
                    _ensure_module_device(_module, device)
                block_state.started = time.perf_counter()
                full_input = (inputs, kwargs)
                block_state.input_bytes = _tensor_bytes(full_input)
                current_device = _tensor_device(full_input)
                if current_device == device:
                    return None
                transfer_kwargs_keys = kwargs_transfer_keys_by_block.get(index)
                if index not in kwargs_transfer_keys_by_block:
                    transfer_kwargs_keys = _module_transfer_kwargs_keys(_module)
                    kwargs_transfer_keys_by_block[index] = transfer_kwargs_keys
                supported_kwargs = kwargs_supported_keys_by_block.get(index)
                if index not in kwargs_supported_keys_by_block:
                    supported_kwargs = _module_forward_supported_kwargs(_module)
                    kwargs_supported_keys_by_block[index] = supported_kwargs
                kwargs_to_move = kwargs
                if transfer_kwargs_keys is not None:
                    kwargs_to_move = {key: value for key, value in kwargs.items() if key in transfer_kwargs_keys}
                if supported_kwargs is not None:
                    kwargs_to_move = {key: value for key, value in kwargs_to_move.items() if key in supported_kwargs}
                passthrough_kwargs = kwargs if transfer_kwargs_keys is None else {
                    key: value for key, value in kwargs.items() if key not in transfer_kwargs_keys
                }
                if input_move_cache is None and kwargs_move_cache is None:
                    transfer_bytes = _tensor_bytes_not_on_device(inputs, device) + _tensor_bytes_not_on_device(
                        kwargs_to_move,
                        device,
                    )
                    moved_inputs = _move_value_skip_same_device(inputs, device, move_value_impl)
                    moved_kwargs_only = _move_value_skip_same_device(kwargs_to_move, device, move_value_impl)
                else:
                    input_cache = input_move_cache if input_move_cache is not None else {}
                    kwargs_cache = kwargs_move_cache if kwargs_move_cache is not None else {}
                    moved_inputs, input_transfer_bytes = _move_value_with_stats(
                        inputs,
                        device,
                        input_cache,
                        move_value_impl,
                        cache_max_entries=cache_max_entries if input_move_cache is not None else None,
                        cache_admission_policy=cache_admission_policy,
                        admission_seen_once=input_cache_seen_once,
                        admission_history_max_entries=admission_history_max_entries,
                    )
                    moved_kwargs_only, kwargs_transfer_bytes = _move_value_with_stats(
                        kwargs_to_move,
                        device,
                        kwargs_cache,
                        move_value_impl,
                        cache_max_entries=cache_max_entries if kwargs_move_cache is not None else None,
                        cache_admission_policy=cache_admission_policy,
                        admission_seen_once=kwargs_cache_seen_once,
                        admission_history_max_entries=admission_history_max_entries,
                    )
                    transfer_bytes = input_transfer_bytes + kwargs_transfer_bytes
                moved_kwargs = dict(passthrough_kwargs)
                for key, value in moved_kwargs_only.items():
                    moved_kwargs[key] = value
                if transfer_bytes > 0:
                    transfers.append(
                        TransferEvent(
                            from_device=current_device,
                            to_device=device,
                            bytes=transfer_bytes,
                        )
                    )
                else:
                    zero_byte_mismatch_count += 1
                return moved_inputs, moved_kwargs

            return pre_hook

        def make_forward_hook(index: int, name: str, device: str, block_state: _ForwardBlockState):
            def forward_hook(_module: Any, _inputs: Any, outputs: Any) -> None:
                started = block_state.started
                elapsed_ms = 0.0 if started is None else (time.perf_counter() - started) * 1000.0
                block_events.append(
                    RuntimeBlockEvent(
                        block_index=index,
                        block_name=name,
                        device=device,
                        elapsed_ms=elapsed_ms,
                        input_bytes=block_state.input_bytes,
                        output_bytes=_tensor_bytes(outputs),
                    )
                )

            return forward_hook

        handles.append(_register_forward_pre_hook(block, make_pre_hook(block_index, target_device, state)))
        handles.append(_register_required_hook(block, "register_forward_hook", make_forward_hook(block_index, block_name, target_device, state)))

    try:
        output = forward()
    finally:
        for handle in handles:
            remove = getattr(handle, "remove", None)
            if callable(remove):
                remove()

    run = BlockSplitRun(
        schema="ggufusion.forward_split_run.v1",
        strategy=placement.strategy,
        block_count=len(block_events),
        transfer_count=len(transfers),
        transfer_bytes=sum(item.bytes for item in transfers),
        output_device=_tensor_device(output),
        transfers=transfers,
        blocks=block_events,
        communication=_communication_summary(
            placement=placement,
            transfers=transfers,
            zero_byte_mismatch_count=zero_byte_mismatch_count,
        ),
    )
    return output, run
