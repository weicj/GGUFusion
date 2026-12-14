from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ggufusion.activation_trace import trace_forward
from ggufusion.block_plan import (
    blocks_from_module_scan,
    enrich_plan_with_activation_trace,
    plan_blocks_capacity_balanced,
    plan_blocks_trace_balanced,
)
from ggufusion.gguf.catalog import build_tensor_catalog
from ggufusion.gguf.quantization import build_quant_contract
from ggufusion.gguf.reader import GGUFReader
from ggufusion.introspect import load_factory, scan_model_modules
from ggufusion.planner import plan_capacity_balanced
from ggufusion.runtime import run_forward_split
from ggufusion.topology import capture_topology, simulated_topology, topology_from_env


def _emit_json(payload: dict[str, object]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _add_common_model_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", type=Path, help="Path to a GGUF model")


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = GGUFReader().read(args.model)
    payload: dict[str, object] = {
        "engine": "GGUFusion",
        "schema": "ggufusion.gguf.inspect.v1",
        "path": str(info.path),
        "file_size": info.file_size,
        "gguf_version": info.version,
        "alignment": info.alignment,
        "tensor_data_offset": info.tensor_data_offset,
        "metadata_count": len(info.metadata),
        "tensor_count": len(info.tensors),
        "metadata": [
            {
                "key": item.key,
                "type": item.type_name,
                "summary": item.summary,
            }
            for item in info.metadata[: args.metadata_limit]
        ],
        "tensors": [
            {
                "name": item.name,
                "dimensions": item.dimensions,
                "type": item.type_name,
                "offset": item.offset,
                "absolute_offset": item.absolute_offset,
                "physical_size": item.physical_size,
                "logical_size": item.logical_size,
                "padding_size": item.padding_size,
            }
            for item in info.tensors[: args.tensor_limit]
        ],
    }
    _emit_json(payload)
    return 0


def _cmd_tensor_catalog(args: argparse.Namespace) -> int:
    info = GGUFReader().read(args.model)
    catalog = build_tensor_catalog(info, grouping=args.grouping)
    tensors = catalog.tensors
    if args.tensor_name:
        tensors = [item for item in tensors if item.name == args.tensor_name]
    if args.group is not None:
        tensors = [item for item in tensors if item.group_index == args.group]

    payload: dict[str, object] = {
        "engine": "GGUFusion",
        "schema": "ggufusion.gguf.tensor_catalog.v1",
        "path": str(info.path),
        "grouping": catalog.grouping,
        "catalog_ready": True,
        "tensor_count": catalog.tensor_count,
        "named_tensor_count": catalog.named_tensor_count,
        "duplicate_name_count": catalog.duplicate_name_count,
        "group_count": catalog.group_count,
        "ungrouped_tensor_count": catalog.ungrouped_tensor_count,
        "physical_bytes_total": catalog.physical_bytes_total,
        "logical_bytes_total": catalog.logical_bytes_total,
        "planned_bytes_total": catalog.planned_bytes_total,
        "selected_tensor_count": len(tensors[: args.tensor_limit]),
        "groups": [
            {
                "group_index": item.group_index,
                "tensor_count": len(item.tensor_indices),
                "physical_bytes": item.physical_bytes,
                "logical_bytes": item.logical_bytes,
                "planned_bytes": item.planned_bytes,
            }
            for item in catalog.groups
        ],
        "tensors": [
            {
                "index": item.index,
                "name": item.name,
                "type": item.type_name,
                "dimensions": item.dimensions,
                "physical_size": item.physical_size,
                "logical_size": item.logical_size,
                "planned_size": item.planned_size,
                "group_index": item.group_index,
                "role": item.role,
            }
            for item in tensors[: args.tensor_limit]
        ],
    }
    _emit_json(payload)
    return 0


def _cmd_quant_contract(args: argparse.Namespace) -> int:
    info = GGUFReader().read(args.model)
    payload = build_quant_contract(info, tensor_name=args.tensor_name, sample_limit=args.sample)
    payload["engine"] = "GGUFusion"
    payload["schema"] = "ggufusion.gguf.quant_contract.v1"
    _emit_json(payload)
    return 0 if payload["quant_contract_ready"] else 1


def _parse_budget_list(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        return None
    return [int(item) for item in values]


def _resolve_topology(args: argparse.Namespace):
    if getattr(args, "simulate_devices", None):
        return simulated_topology(args.simulate_devices, args.simulate_memory_bytes)
    from_env = topology_from_env()
    if from_env is not None:
        return from_env
    return capture_topology()


def _cmd_topology(args: argparse.Namespace) -> int:
    topology = _resolve_topology(args)
    payload = {
        "engine": "GGUFusion",
        **topology.to_json(),
    }
    _emit_json(payload)
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    info = GGUFReader().read(args.model)
    catalog = build_tensor_catalog(info, grouping=args.grouping)
    topology = _resolve_topology(args)
    plan = plan_capacity_balanced(
        catalog,
        topology,
        device_budget_bytes=_parse_budget_list(args.device_budget_bytes),
    )
    payload = {
        "engine": "GGUFusion",
        "model": str(info.path),
        "catalog": {
            "schema": "ggufusion.gguf.tensor_catalog.v1",
            "grouping": catalog.grouping,
            "tensor_count": catalog.tensor_count,
            "group_count": catalog.group_count,
            "planned_bytes_total": catalog.planned_bytes_total,
        },
        "topology": topology.to_json(),
        "placement": plan.to_json(),
    }
    _emit_json(payload)
    return 0 if plan.feasible else 1


def _cmd_module_scan(args: argparse.Namespace) -> int:
    factory = load_factory(args.factory)
    model = factory()
    scan = scan_model_modules(
        model,
        block_patterns=args.block_pattern,
        module_limit=args.module_limit,
    )
    payload = {
        "engine": "GGUFusion",
        "factory": args.factory,
        **scan.to_json(),
    }
    _emit_json(payload)
    return 0 if scan.blocks else 1


def _cmd_module_plan(args: argparse.Namespace) -> int:
    factory = load_factory(args.factory)
    model = factory()
    scan = scan_model_modules(
        model,
        block_patterns=args.block_pattern,
        module_limit=args.module_limit,
    )
    topology = _resolve_topology(args)
    trace_payload = None
    trace = None
    if args.trace_forward or args.placement_strategy == "trace-balanced":
        forward = getattr(model, args.forward_method)
        if not callable(forward):
            raise ValueError(f"{args.forward_method} is not callable on loaded model")
        trace = trace_forward(
            model,
            forward,
            block_patterns=args.block_pattern,
        )
        trace_payload = trace.to_json()
    if args.placement_strategy == "trace-balanced":
        if trace is None:
            raise ValueError("trace-balanced placement requires --trace-forward")
        plan = plan_blocks_trace_balanced(
            blocks_from_module_scan(scan),
            topology,
            trace,
            device_budget_bytes=_parse_budget_list(args.device_budget_bytes),
        )
    else:
        plan = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            topology,
            device_budget_bytes=_parse_budget_list(args.device_budget_bytes),
        )
    if trace is not None and args.placement_strategy != "trace-balanced":
        plan = enrich_plan_with_activation_trace(plan, trace)
    payload = {
        "engine": "GGUFusion",
        "factory": args.factory,
        "module_scan": scan.to_json(),
        "topology": topology.to_json(),
        "placement": plan.to_json(),
    }
    if trace_payload is not None:
        payload["activation_trace"] = trace_payload
    _emit_json(payload)
    return 0 if plan.feasible else 1


def _cmd_trace_forward(args: argparse.Namespace) -> int:
    factory = load_factory(args.factory)
    model = factory()
    forward = getattr(model, args.forward_method)
    if not callable(forward):
        raise ValueError(f"{args.forward_method} is not callable on loaded model")
    trace = trace_forward(
        model,
        forward,
        block_patterns=args.block_pattern,
    )
    payload = {
        "engine": "GGUFusion",
        "factory": args.factory,
        "forward_method": args.forward_method,
        **trace.to_json(),
    }
    _emit_json(payload)
    return 0 if trace.event_count else 1


def _cmd_run_forward_split(args: argparse.Namespace) -> int:
    factory = load_factory(args.factory)
    model = factory()
    scan = scan_model_modules(
        model,
        block_patterns=args.block_pattern,
        module_limit=args.module_limit,
    )
    topology = _resolve_topology(args)
    if args.placement_strategy == "trace-balanced":
        trace_forward_method = getattr(model, args.forward_method)
        if not callable(trace_forward_method):
            raise ValueError(f"{args.forward_method} is not callable on loaded model")
        trace = trace_forward(
            model,
            trace_forward_method,
            block_patterns=args.block_pattern,
        )
        plan = plan_blocks_trace_balanced(
            blocks_from_module_scan(scan),
            topology,
            trace,
            device_budget_bytes=_parse_budget_list(args.device_budget_bytes),
        )
    else:
        plan = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            topology,
            device_budget_bytes=_parse_budget_list(args.device_budget_bytes),
        )
    if not plan.feasible and not args.allow_infeasible:
        payload = {
            "engine": "GGUFusion",
            "factory": args.factory,
            "module_scan": scan.to_json(),
            "topology": topology.to_json(),
            "placement": plan.to_json(),
            "run": None,
        }
        _emit_json(payload)
        return 1
    forward = getattr(model, args.forward_method)
    if not callable(forward):
        raise ValueError(f"{args.forward_method} is not callable on loaded model")
    output, run = run_forward_split(
        model,
        scan,
        plan,
        forward,
        move_modules=not args.no_move_modules,
        cache_move_scope=args.cache_move_scope,
        cache_max_entries=args.cache_max_entries,
        cache_admission_policy=args.cache_admission_policy,
        transfer_non_blocking=args.transfer_non_blocking,
    )
    payload = {
        "engine": "GGUFusion",
        "factory": args.factory,
        "forward_method": args.forward_method,
        "module_scan": scan.to_json(),
        "topology": topology.to_json(),
        "placement": plan.to_json(),
        "run": run.to_json(),
        "output": {
            "class_name": output.__class__.__name__ if output is not None else None,
            "device": run.output_device,
        },
    }
    _emit_json(payload)
    return 0 if run.block_count == len(scan.blocks) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ggufusion")
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    subparsers = parser.add_subparsers(dest="command")

    inspect = subparsers.add_parser("inspect", help="Inspect GGUF metadata and tensors")
    _add_common_model_arg(inspect)
    inspect.add_argument("--metadata-limit", type=int, default=16)
    inspect.add_argument("--tensor-limit", type=int, default=16)
    inspect.set_defaults(func=_cmd_inspect)

    catalog = subparsers.add_parser("tensor-catalog", help="Build a GGUF tensor catalog")
    _add_common_model_arg(catalog)
    catalog.add_argument("--grouping", default="auto", choices=["auto", "blk", "none"])
    catalog.add_argument("--tensor-limit", type=int, default=32)
    catalog.add_argument("--tensor-name")
    catalog.add_argument("--group", type=int)
    catalog.set_defaults(func=_cmd_tensor_catalog)

    quant = subparsers.add_parser("quant-contract", help="Validate GGML quant layout contracts")
    _add_common_model_arg(quant)
    quant.add_argument("--tensor-name")
    quant.add_argument("--sample", type=int, default=8)
    quant.set_defaults(func=_cmd_quant_contract)

    topology = subparsers.add_parser("topology", help="Capture or simulate device topology")
    topology.add_argument("--simulate-devices", type=int)
    topology.add_argument("--simulate-memory-bytes", type=int, default=12 * 1024 * 1024 * 1024)
    topology.set_defaults(func=_cmd_topology)

    plan = subparsers.add_parser("plan", help="Build a first-pass dual-device placement plan")
    _add_common_model_arg(plan)
    plan.add_argument("--grouping", default="auto", choices=["auto", "blk", "none"])
    plan.add_argument("--simulate-devices", type=int)
    plan.add_argument("--simulate-memory-bytes", type=int, default=12 * 1024 * 1024 * 1024)
    plan.add_argument("--device-budget-bytes", help="Comma-separated per-device memory budgets")
    plan.set_defaults(func=_cmd_plan)

    module_scan = subparsers.add_parser(
        "module-scan",
        help="Scan a loaded model object from a MODULE:CALLABLE factory",
    )
    module_scan.add_argument("--factory", required=True, help="Python MODULE:CALLABLE returning a model object")
    module_scan.add_argument(
        "--block-pattern",
        action="append",
        help="Regex with one capture group for block index; can be repeated",
    )
    module_scan.add_argument("--module-limit", type=int, default=256)
    module_scan.set_defaults(func=_cmd_module_scan)

    module_plan = subparsers.add_parser(
        "module-plan",
        help="Plan placement from a loaded model object factory",
    )
    module_plan.add_argument("--factory", required=True, help="Python MODULE:CALLABLE returning a model object")
    module_plan.add_argument("--block-pattern", action="append")
    module_plan.add_argument("--module-limit", type=int, default=256)
    module_plan.add_argument("--simulate-devices", type=int)
    module_plan.add_argument("--simulate-memory-bytes", type=int, default=12 * 1024 * 1024 * 1024)
    module_plan.add_argument("--device-budget-bytes", help="Comma-separated per-device memory budgets")
    module_plan.add_argument(
        "--placement-strategy",
        choices=["capacity", "trace-balanced"],
        default="capacity",
    )
    module_plan.add_argument("--trace-forward", action="store_true")
    module_plan.add_argument("--forward-method", default="forward")
    module_plan.set_defaults(func=_cmd_module_plan)

    trace_forward_parser = subparsers.add_parser(
        "trace-forward",
        help="Run a loaded model forward method and capture block activation shapes",
    )
    trace_forward_parser.add_argument("--factory", required=True, help="Python MODULE:CALLABLE returning a model object")
    trace_forward_parser.add_argument("--forward-method", default="forward")
    trace_forward_parser.add_argument("--block-pattern", action="append")
    trace_forward_parser.set_defaults(func=_cmd_trace_forward)

    run_forward_split_parser = subparsers.add_parser(
        "run-forward-split",
        help="Run a loaded model forward method with block placement hooks",
    )
    run_forward_split_parser.add_argument("--factory", required=True, help="Python MODULE:CALLABLE returning a model object")
    run_forward_split_parser.add_argument("--forward-method", default="forward")
    run_forward_split_parser.add_argument("--block-pattern", action="append")
    run_forward_split_parser.add_argument("--module-limit", type=int, default=256)
    run_forward_split_parser.add_argument("--simulate-devices", type=int)
    run_forward_split_parser.add_argument("--simulate-memory-bytes", type=int, default=12 * 1024 * 1024 * 1024)
    run_forward_split_parser.add_argument("--device-budget-bytes", help="Comma-separated per-device memory budgets")
    run_forward_split_parser.add_argument(
        "--placement-strategy",
        choices=["capacity", "trace-balanced"],
        default="capacity",
    )
    run_forward_split_parser.add_argument("--allow-infeasible", action="store_true")
    run_forward_split_parser.add_argument("--no-move-modules", action="store_true")
    run_forward_split_parser.add_argument(
        "--cache-move-scope",
        choices=["all", "kwargs", "none"],
        default="kwargs",
        help="Control move-cache scope for split forwards.",
    )
    run_forward_split_parser.add_argument(
        "--cache-max-entries",
        type=int,
        help="Optional per-cache-entry cap for split move caches.",
    )
    run_forward_split_parser.add_argument(
        "--cache-admission-policy",
        choices=["always", "reuse-only"],
        default="always",
        help="Cache admission policy for split move caches.",
    )
    run_forward_split_parser.add_argument(
        "--transfer-non-blocking",
        action="store_true",
        help="Use non_blocking=True for cross-device value transfer when supported.",
    )
    run_forward_split_parser.set_defaults(func=_cmd_run_forward_split)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        from ggufusion import __version__

        print(f"GGUFusion {__version__}")
        return 0
    if not hasattr(args, "func"):
        parser.print_help(sys.stderr)
        return 2
    try:
        return int(args.func(args))
    except Exception as error:
        print(f"ggufusion: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
