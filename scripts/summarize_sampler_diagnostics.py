#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _event(payload: dict[str, Any], label: str) -> dict[str, Any] | None:
    for item in payload.get("diagnostics", {}).get("events", []):
        if item.get("label") == label:
            return item
    return None


def _events(payload: dict[str, Any], label: str) -> list[dict[str, Any]]:
    return [item for item in payload.get("diagnostics", {}).get("events", []) if item.get("label") == label]


def _first_device(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    if not snapshot:
        return {}
    devices = snapshot.get("devices", [])
    return devices[0] if devices else {}


def _event_first_device(event: dict[str, Any] | None) -> dict[str, Any]:
    return _first_device(None if event is None else event.get("cuda_memory"))


def _event_extra(event: dict[str, Any] | None) -> dict[str, Any]:
    extra = None if event is None else event.get("extra")
    return extra if isinstance(extra, dict) else {}


def _load_kwargs(event: dict[str, Any] | None) -> dict[str, Any]:
    extra = _event_extra(event)
    kwargs = extra.get("kwargs")
    return kwargs if isinstance(kwargs, dict) else {}


def _model_self(event: dict[str, Any] | None) -> dict[str, Any]:
    extra = _event_extra(event)
    self_value = extra.get("self")
    return self_value if isinstance(self_value, dict) else {}


def _last_override(payload: dict[str, Any], label: str) -> dict[str, Any] | None:
    matches = _events(payload, label)
    return matches[-1] if matches else None


def summarize(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    load_enter = _event(payload, "comfy.model_patcher.ModelPatcher.load:enter")
    load_exit = _event(payload, "comfy.model_patcher.ModelPatcher.load:exit")
    partial_exit = _event(payload, "comfy.model_patcher.ModelPatcher.partially_load:exit")
    after_forward = _event(payload, "main.after_forward")
    cap_event = _last_override(payload, "override.cap_comfy_lowvram_model_memory")
    force_event = _last_override(payload, "override.force_comfy_prepare_offload")
    load_exit_extra = _event_extra(load_exit)
    after = _first_device(payload.get("cuda_memory", {}).get("after"))

    return {
        "path": str(path),
        "ok": payload.get("ok"),
        "failed_stage": payload.get("failed_stage"),
        "mode": payload.get("mode"),
        "elapsed_ms": payload.get("elapsed_ms"),
        "setup_ms": payload.get("setup_ms"),
        "force_comfy_prepare_offload": payload.get("params", {}).get("force_comfy_prepare_offload"),
        "cap_comfy_lowvram_model_memory_bytes": payload.get("params", {}).get("cap_comfy_lowvram_model_memory_bytes"),
        "load_full_load": _load_kwargs(load_enter).get("full_load"),
        "load_lowvram_model_memory": _load_kwargs(load_enter).get("lowvram_model_memory"),
        "load_elapsed_ms": load_exit_extra.get("elapsed_ms"),
        "loaded_size_after_load": _model_self(load_exit).get("loaded_size"),
        "model_loaded_weight_memory_after_load": _model_self(load_exit).get("model_loaded_weight_memory"),
        "model_offload_buffer_memory_after_load": _model_self(load_exit).get("model_offload_buffer_memory"),
        "partially_load_result": _event_extra(partial_exit).get("result"),
        "after_allocated_bytes": after.get("allocated_bytes"),
        "after_max_allocated_bytes": after.get("max_allocated_bytes"),
        "after_free_bytes": after.get("free_bytes"),
        "after_forward_allocated_bytes": _event_first_device(after_forward).get("allocated_bytes"),
        "after_forward_max_allocated_bytes": _event_first_device(after_forward).get("max_allocated_bytes"),
        "cap_override": None if cap_event is None else _event_extra(cap_event),
        "force_offload_override": None if force_event is None else _event_extra(force_event),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize GGUFusion LTX/Sulphur sampler diagnostic JSON files.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = {
        "schema": "ggufusion.sampler_diagnostics_summary.v1",
        "items": [summarize(path) for path in args.inputs],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
