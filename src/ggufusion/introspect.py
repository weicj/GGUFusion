from __future__ import annotations

from dataclasses import dataclass
import importlib
import re
from typing import Any, Callable


@dataclass(frozen=True)
class ParameterSummary:
    count: int
    bytes: int
    device: str | None
    dtype: str | None


@dataclass(frozen=True)
class ModuleSummary:
    name: str
    class_name: str
    parameter_count: int
    parameter_bytes: int
    devices: list[str]
    dtypes: list[str]
    child_count: int


@dataclass(frozen=True)
class BlockSummary:
    index: int
    name: str
    class_name: str
    parameter_count: int
    parameter_bytes: int
    devices: list[str]
    dtypes: list[str]


@dataclass(frozen=True)
class ModuleScan:
    schema: str
    root_class: str
    module_count: int
    parameter_count: int
    parameter_bytes: int
    block_patterns: list[str]
    blocks: list[BlockSummary]
    modules: list[ModuleSummary]

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "root_class": self.root_class,
            "module_count": self.module_count,
            "parameter_count": self.parameter_count,
            "parameter_bytes": self.parameter_bytes,
            "block_patterns": self.block_patterns,
            "block_count": len(self.blocks),
            "blocks": [
                {
                    "index": block.index,
                    "name": block.name,
                    "class_name": block.class_name,
                    "parameter_count": block.parameter_count,
                    "parameter_bytes": block.parameter_bytes,
                    "devices": block.devices,
                    "dtypes": block.dtypes,
                }
                for block in self.blocks
            ],
            "modules": [
                {
                    "name": module.name,
                    "class_name": module.class_name,
                    "parameter_count": module.parameter_count,
                    "parameter_bytes": module.parameter_bytes,
                    "devices": module.devices,
                    "dtypes": module.dtypes,
                    "child_count": module.child_count,
                }
                for module in self.modules
            ],
        }


DEFAULT_BLOCK_PATTERNS = [
    r"^transformer_blocks\.(\d+)(?:\.|$)",
    r"^double_blocks\.(\d+)(?:\.|$)",
    r"^single_blocks\.(\d+)(?:\.|$)",
    r"^blocks\.(\d+)(?:\.|$)",
    r"^blk\.(\d+)(?:\.|$)",
]


def _iter_named_modules(model: Any) -> list[tuple[str, Any]]:
    named_modules = getattr(model, "named_modules", None)
    if callable(named_modules):
        return list(named_modules())
    return [("", model)]


def _iter_children(module: Any) -> list[Any]:
    children = getattr(module, "children", None)
    if callable(children):
        return list(children())
    modules = getattr(module, "_modules", None)
    if isinstance(modules, dict):
        return list(modules.values())
    return []


def _iter_parameters(module: Any, *, recurse: bool) -> list[Any]:
    parameters = getattr(module, "parameters", None)
    if callable(parameters):
        try:
            return list(parameters(recurse=recurse))
        except TypeError:
            if recurse:
                return list(parameters())
            return list(getattr(module, "_parameters", {}).values())
    raw = getattr(module, "_parameters", None)
    if isinstance(raw, dict):
        return [value for value in raw.values() if value is not None]
    return []


def _parameter_summary(parameters: list[Any]) -> ParameterSummary:
    count = 0
    total_bytes = 0
    devices: set[str] = set()
    dtypes: set[str] = set()
    for parameter in parameters:
        numel = getattr(parameter, "numel", None)
        element_size = getattr(parameter, "element_size", None)
        param_count = int(numel() if callable(numel) else getattr(parameter, "count", 0))
        param_element_size = int(
            element_size() if callable(element_size) else getattr(parameter, "element_size_bytes", 0)
        )
        count += param_count
        total_bytes += param_count * param_element_size
        device = getattr(parameter, "device", None)
        dtype = getattr(parameter, "dtype", None)
        if device is not None:
            devices.add(str(device))
        if dtype is not None:
            dtypes.add(str(dtype))
    return ParameterSummary(
        count=count,
        bytes=total_bytes,
        device=",".join(sorted(devices)) if devices else None,
        dtype=",".join(sorted(dtypes)) if dtypes else None,
    )


def _match_block_index(name: str, patterns: list[re.Pattern[str]]) -> int | None:
    for pattern in patterns:
        match = pattern.match(name)
        if match:
            return int(match.group(1))
    return None


def scan_model_modules(
    model: Any,
    *,
    block_patterns: list[str] | None = None,
    module_limit: int = 256,
) -> ModuleScan:
    raw_patterns = block_patterns or DEFAULT_BLOCK_PATTERNS
    compiled_patterns = [re.compile(pattern) for pattern in raw_patterns]
    module_summaries: list[ModuleSummary] = []
    block_candidates: dict[int, tuple[str, Any, ParameterSummary]] = {}

    total = _parameter_summary(_iter_parameters(model, recurse=True))
    for name, module in _iter_named_modules(model):
        local_params = _iter_parameters(module, recurse=False)
        summary = _parameter_summary(local_params)
        if len(module_summaries) < module_limit:
            module_summaries.append(
                ModuleSummary(
                    name=name,
                    class_name=module.__class__.__name__,
                    parameter_count=summary.count,
                    parameter_bytes=summary.bytes,
                    devices=[] if summary.device is None else summary.device.split(","),
                    dtypes=[] if summary.dtype is None else summary.dtype.split(","),
                    child_count=len(_iter_children(module)),
                )
            )
        block_index = _match_block_index(name, compiled_patterns)
        if block_index is not None and block_index not in block_candidates:
            block_summary = _parameter_summary(_iter_parameters(module, recurse=True))
            block_candidates[block_index] = (name, module, block_summary)

    blocks = [
        BlockSummary(
            index=index,
            name=name,
            class_name=module.__class__.__name__,
            parameter_count=summary.count,
            parameter_bytes=summary.bytes,
            devices=[] if summary.device is None else summary.device.split(","),
            dtypes=[] if summary.dtype is None else summary.dtype.split(","),
        )
        for index, (name, module, summary) in sorted(block_candidates.items())
    ]

    return ModuleScan(
        schema="ggufusion.loaded_model.module_scan.v1",
        root_class=model.__class__.__name__,
        module_count=len(_iter_named_modules(model)),
        parameter_count=total.count,
        parameter_bytes=total.bytes,
        block_patterns=raw_patterns,
        blocks=blocks,
        modules=module_summaries,
    )


def load_factory(factory_path: str) -> Callable[[], Any]:
    if ":" not in factory_path:
        raise ValueError("factory path must be MODULE:CALLABLE")
    module_name, callable_name = factory_path.split(":", 1)
    module = importlib.import_module(module_name)
    factory = module
    for part in callable_name.split("."):
        factory = getattr(factory, part)
    if not callable(factory):
        raise ValueError(f"{factory_path} is not callable")
    return factory

