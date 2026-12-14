from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import time
import traceback
from typing import Any, Callable


def parse_device_list(raw: str | None) -> list[str]:
    if raw is None:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def required_cuda_device_count(mode: str, cfg_replica_execution_mode: str = "off") -> int:
    if cfg_replica_execution_mode != "off":
        return 2
    return 2 if mode in {"split", "pipeline"} else 1


def cfg_active_cond_indices(conds: list[Any]) -> list[int]:
    return [index for index, cond in enumerate(conds) if cond is not None]


def cfg_branch_plan(conds: list[Any], branch_devices: list[str]) -> dict[str, Any]:
    active_indices = cfg_active_cond_indices(conds)
    assignments = {
        str(cond_index): branch_devices[position]
        for position, cond_index in enumerate(active_indices)
        if position < len(branch_devices)
    }
    return {
        "cond_count": len(conds),
        "active_cond_indices": active_indices,
        "branch_devices": branch_devices,
        "assignments": assignments,
        "parallelizable": len(active_indices) >= 2,
        "fully_assigned": len(active_indices) >= 2 and len(assignments) == len(active_indices),
    }


def build_branch_model_options(
    runtime_options: Any,
    patcher_options: Any,
) -> tuple[dict[Any, Any], dict[str, Any]]:
    runtime_dict = runtime_options if isinstance(runtime_options, dict) else {}
    if not isinstance(patcher_options, dict):
        copied = {
            key: value
            for key, value in runtime_dict.items()
            if key != "sampler_calc_cond_batch_function"
        }
        return copied, {
            "source": "runtime_args",
            "runtime_keys": sorted(str(key) for key in runtime_dict.keys()),
            "merged_keys": sorted(str(key) for key in copied.keys()),
        }

    merged = {
        key: value
        for key, value in patcher_options.items()
        if key != "sampler_calc_cond_batch_function"
    }
    runtime_keys: list[str] = []
    for key, value in runtime_dict.items():
        if key == "sampler_calc_cond_batch_function":
            continue
        runtime_keys.append(str(key))
        if key not in merged:
            merged[key] = value
    return merged, {
        "source": "branch_patcher_plus_runtime_missing_keys",
        "runtime_keys": sorted(runtime_keys),
        "merged_keys": sorted(str(key) for key in merged.keys()),
    }


@dataclass(frozen=True)
class CfgBranchEvent:
    cond_index: int
    device: str | None
    elapsed_ms: float
    ok: bool
    error_type: str | None = None
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "cond_index": self.cond_index,
            "device": self.device,
            "elapsed_ms": self.elapsed_ms,
            "ok": self.ok,
            "error_type": self.error_type,
            "error": self.error,
        }


@dataclass(frozen=True)
class CfgBranchRun:
    schema: str
    execution_mode: str
    parallel: bool
    cond_count: int
    active_cond_indices: list[int]
    branch_devices: list[str]
    assignments: dict[str, str]
    elapsed_ms: float
    events: list[CfgBranchEvent]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "execution_mode": self.execution_mode,
            "parallel": self.parallel,
            "cond_count": self.cond_count,
            "active_cond_indices": self.active_cond_indices,
            "branch_devices": self.branch_devices,
            "assignments": self.assignments,
            "elapsed_ms": self.elapsed_ms,
            "events": [event.to_json() for event in self.events],
        }


class CfgBranchExecutionError(RuntimeError):
    def __init__(self, message: str, run: CfgBranchRun, original: BaseException | None = None) -> None:
        super().__init__(message)
        self.run = run
        self.original = original

    def to_json(self) -> dict[str, Any]:
        original_traceback = None
        if self.original is not None:
            original_traceback = "".join(
                traceback.format_exception(type(self.original), self.original, self.original.__traceback__)
            )
        return {
            "message": str(self),
            "run": self.run.to_json(),
            "original_error_type": None if self.original is None else self.original.__class__.__name__,
            "original_error": None if self.original is None else str(self.original),
            "original_traceback": original_traceback,
        }


def _run_one_branch(
    *,
    cond_index: int,
    cond: Any,
    device: str | None,
    branch_fn: Callable[[int, Any, str | None], Any],
) -> tuple[int, Any, CfgBranchEvent, BaseException | None]:
    started = time.perf_counter()
    try:
        output = branch_fn(cond_index, cond, device)
    except BaseException as exc:  # pragma: no cover - exercised through public wrapper
        return (
            cond_index,
            None,
            CfgBranchEvent(
                cond_index=cond_index,
                device=device,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                ok=False,
                error_type=exc.__class__.__name__,
                error=str(exc),
            ),
            exc,
        )
    return (
        cond_index,
        output,
        CfgBranchEvent(
            cond_index=cond_index,
            device=device,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            ok=True,
        ),
        None,
    )


def execute_cfg_branches(
    conds: list[Any],
    branch_devices: list[str],
    branch_fn: Callable[[int, Any, str | None], Any],
    *,
    parallel: bool,
    execution_mode: str | None = None,
    require_full_assignment: bool = True,
) -> tuple[list[Any], CfgBranchRun]:
    plan = cfg_branch_plan(conds, branch_devices)
    if require_full_assignment and not plan["fully_assigned"]:
        raise ValueError("CFG branch execution requires every active branch to have a planned device")

    active_indices = list(plan["active_cond_indices"])
    assignments = dict(plan["assignments"])
    outputs: list[Any] = [None] * len(conds)
    events: list[CfgBranchEvent] = []
    errors: list[BaseException] = []
    started = time.perf_counter()

    def run_index(cond_index: int) -> tuple[int, Any, CfgBranchEvent, BaseException | None]:
        return _run_one_branch(
            cond_index=cond_index,
            cond=conds[cond_index],
            device=assignments.get(str(cond_index)),
            branch_fn=branch_fn,
        )

    if parallel and len(active_indices) > 1:
        with ThreadPoolExecutor(max_workers=len(active_indices)) as executor:
            futures = [executor.submit(run_index, cond_index) for cond_index in active_indices]
            for future in as_completed(futures):
                cond_index, output, event, error = future.result()
                outputs[cond_index] = output
                events.append(event)
                if error is not None:
                    errors.append(error)
    else:
        for cond_index in active_indices:
            cond_index, output, event, error = run_index(cond_index)
            outputs[cond_index] = output
            events.append(event)
            if error is not None:
                errors.append(error)

    events.sort(key=lambda event: event.cond_index)
    run = CfgBranchRun(
        schema="ggufusion.cfg_branch_run.v1",
        execution_mode=execution_mode or ("threaded" if parallel else "serial"),
        parallel=parallel and len(active_indices) > 1,
        cond_count=len(conds),
        active_cond_indices=active_indices,
        branch_devices=list(branch_devices),
        assignments=assignments,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        events=events,
    )
    if errors:
        raise CfgBranchExecutionError("CFG branch execution failed", run, errors[0])
    return outputs, run
