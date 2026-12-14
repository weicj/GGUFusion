#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ggufusion.signature import compare_signature_lists


SCHEMA = "ggufusion.sampler_benchmark_evaluation.v1"
GIB = 1024 * 1024 * 1024

WORKLOAD_KEYS = (
    "unet",
    "lora",
    "lora_strength",
    "audio_vae",
    "width",
    "height",
    "frames",
    "batch_size",
    "fps",
    "steps",
    "cfg",
    "sampler",
    "max_shift",
    "base_shift",
    "terminal",
    "seed",
    "conditioning_mode",
    "text_tokens",
    "text_encoder",
    "text_connector",
    "text_device",
    "cpu_comfy",
    "grad_context",
)

TIMING_KEYS = (
    "warmup_runs",
    "measure_runs",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _path_get(value: dict[str, Any], *path: str) -> Any:
    current: Any = value
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _params(payload: dict[str, Any]) -> dict[str, Any]:
    params = payload.get("params")
    return params if isinstance(params, dict) else {}


def _elapsed_ms(payload: dict[str, Any]) -> float | None:
    value = payload.get("elapsed_ms")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _timing_protocol(payload: dict[str, Any]) -> dict[str, Any]:
    params = _params(payload)
    timing = payload.get("timing")
    timing_dict = timing if isinstance(timing, dict) else {}
    return {
        "elapsed_ms_source": timing_dict.get("elapsed_ms_source", "legacy_single_forward"),
        "warmup_runs": params.get("warmup_runs", 0),
        "measure_runs": params.get("measure_runs", 1),
    }


def _memory_devices(payload: dict[str, Any]) -> list[dict[str, Any]]:
    devices = _path_get(payload, "cuda_memory", "after", "devices")
    return devices if isinstance(devices, list) else []


def _peak_allocated_bytes(payload: dict[str, Any]) -> list[int]:
    peaks: list[int] = []
    for device in _memory_devices(payload):
        if isinstance(device, dict) and isinstance(device.get("max_allocated_bytes"), int):
            peaks.append(device["max_allocated_bytes"])
    return peaks


def _sum_or_none(values: list[int]) -> int | None:
    return sum(values) if values else None


def _ratio_or_none(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _float_map(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    values: dict[str, float] = {}
    for key, item in value.items():
        parsed = _float_or_none(item)
        if isinstance(key, str) and parsed is not None:
            values[key] = parsed
    return values


def _split_run(payload: dict[str, Any]) -> dict[str, Any]:
    run = _path_get(payload, "split", "run")
    return run if isinstance(run, dict) else {}


def _communication_summary(payload: dict[str, Any]) -> dict[str, Any]:
    communication = _split_run(payload).get("communication")
    if isinstance(communication, dict):
        return communication
    return {
        "planned_boundary_count": None,
        "actual_transfer_count": None,
        "actual_transfer_bytes": None,
        "unique_routes": [],
        "route_changes": None,
        "bounce_count": None,
        "zero_byte_mismatch_count": None,
    }


def _split_topology(payload: dict[str, Any]) -> dict[str, Any]:
    topology = _path_get(payload, "split", "topology")
    if isinstance(topology, dict):
        return topology
    topology = payload.get("preflight_topology")
    return topology if isinstance(topology, dict) else {}


def _block_cuda_devices(payload: dict[str, Any]) -> list[str]:
    devices: set[str] = set()
    blocks = _split_run(payload).get("blocks")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            device = block.get("device")
            if isinstance(device, str) and device.startswith("cuda:"):
                devices.add(device)
    events = _split_run(payload).get("events")
    if isinstance(events, list):
        for event in events:
            if not isinstance(event, dict):
                continue
            device = event.get("device")
            if isinstance(device, str) and device.startswith("cuda:"):
                devices.add(device)
    return sorted(devices)


def _has_p2p_link(payload: dict[str, Any]) -> bool:
    links = _split_topology(payload).get("links")
    if not isinstance(links, list):
        return False
    return any(isinstance(link, dict) and link.get("p2p") is True for link in links)


def _workload_mismatches(single: dict[str, Any], split: dict[str, Any]) -> dict[str, dict[str, Any]]:
    single_params = _params(single)
    split_params = _params(split)
    mismatches: dict[str, dict[str, Any]] = {}
    for key in WORKLOAD_KEYS:
        if single_params.get(key) != split_params.get(key):
            mismatches[key] = {
                "single": single_params.get(key),
                "split": split_params.get(key),
            }
    return mismatches


def _timing_mismatches(single: dict[str, Any], split: dict[str, Any]) -> dict[str, dict[str, Any]]:
    single_timing = _timing_protocol(single)
    split_timing = _timing_protocol(split)
    mismatches: dict[str, dict[str, Any]] = {}
    for key in ("elapsed_ms_source", *TIMING_KEYS):
        if single_timing.get(key) != split_timing.get(key):
            mismatches[key] = {
                "single": single_timing.get(key),
                "split": split_timing.get(key),
            }
    return mismatches


def _is_single_resident_candidate(payload: dict[str, Any]) -> bool:
    params = _params(payload)
    return (
        payload.get("mode") == "single"
        and params.get("force_comfy_prepare_offload") in (None, False)
        and params.get("cap_comfy_lowvram_model_memory_bytes") is None
    )


def _load_policy(payload: dict[str, Any]) -> dict[str, Any]:
    params = _params(payload)
    return {
        "force_comfy_prepare_offload": bool(params.get("force_comfy_prepare_offload", False)),
        "cap_comfy_lowvram_model_memory_bytes": params.get("cap_comfy_lowvram_model_memory_bytes"),
        "gguf_dequant_cache": bool(params.get("gguf_dequant_cache", False)),
        "gguf_dequant_cache_max_bytes_per_device": params.get("gguf_dequant_cache_max_bytes_per_device"),
        "gguf_dequant_cache_min_bytes": params.get("gguf_dequant_cache_min_bytes"),
        "gguf_dequant_cache_max_tensor_bytes": params.get("gguf_dequant_cache_max_tensor_bytes"),
        "gguf_dequant_cache_layer_name_contains": params.get("gguf_dequant_cache_layer_name_contains"),
        "gguf_dequant_cache_record_entries": params.get("gguf_dequant_cache_record_entries"),
    }


def _cache_summary(payload: dict[str, Any]) -> dict[str, Any]:
    cache = payload.get("gguf_dequant_cache")
    if not isinstance(cache, dict):
        return {
            "available": False,
            "enabled": False,
            "bytes_by_device": {},
            "total_bytes": None,
            "hits": None,
            "misses": None,
            "hit_rate": None,
            "selected_key_hits": None,
            "selected_key_misses": None,
            "selected_key_hit_rate": None,
            "rejected_key_misses": None,
            "gate_hit_rate": None,
            "gate_hit_rate_source": None,
            "stores": None,
            "item_count": None,
            "admission_policy": None,
            "admission_score": None,
            "admission_selected_count": None,
            "admission_selected_dequant_ms": None,
            "admission_eligible_dequant_ms": None,
            "admission_selected_dequant_ms_coverage": None,
            "admission_selected_dequant_ms_by_device": {},
            "admission_eligible_dequant_ms_by_device": {},
            "admission_selected_dequant_ms_coverage_by_device": {},
            "selected_dequant_ms_per_cache_gib": None,
            "cache_bytes_per_selected_dequant_ms": None,
        }
    bytes_by_device_raw = cache.get("bytes_by_device")
    bytes_by_device: dict[str, int] = {}
    if isinstance(bytes_by_device_raw, dict):
        for device, value in bytes_by_device_raw.items():
            if isinstance(device, str) and isinstance(value, int):
                bytes_by_device[device] = value
    hits = cache.get("hits")
    misses = cache.get("misses")
    hit_rate = None
    if isinstance(hits, int) and isinstance(misses, int) and hits + misses > 0:
        hit_rate = hits / (hits + misses)
    selected_key_hits = cache.get("selected_key_hits")
    selected_key_misses = cache.get("selected_key_misses")
    rejected_key_misses = cache.get("rejected_key_misses")
    selected_key_hit_rate = None
    if (
        isinstance(selected_key_hits, int)
        and isinstance(selected_key_misses, int)
        and selected_key_hits + selected_key_misses > 0
    ):
        selected_key_hit_rate = selected_key_hits / (selected_key_hits + selected_key_misses)
    admission_plan = cache.get("admission_plan")
    selected_count = None
    if isinstance(admission_plan, dict) and isinstance(admission_plan.get("selected_count"), int):
        selected_count = admission_plan["selected_count"]
    selected_dequant_ms_by_device: dict[str, float] = {}
    eligible_dequant_ms_by_device: dict[str, float] = {}
    selected_dequant_ms = None
    eligible_dequant_ms = None
    if isinstance(admission_plan, dict):
        selected_dequant_ms_by_device = _float_map(admission_plan.get("dequant_ms_by_device"))
        eligible_dequant_ms_by_device = _float_map(admission_plan.get("eligible_dequant_ms_by_device"))
        selected_dequant_ms = _float_or_none(admission_plan.get("selected_dequant_ms"))
        eligible_dequant_ms = _float_or_none(admission_plan.get("eligible_dequant_ms"))
    if selected_dequant_ms is None and selected_dequant_ms_by_device:
        selected_dequant_ms = sum(selected_dequant_ms_by_device.values())
    if eligible_dequant_ms is None and eligible_dequant_ms_by_device:
        eligible_dequant_ms = sum(eligible_dequant_ms_by_device.values())
    coverage_by_device: dict[str, float] = {}
    for device, eligible_ms in sorted(eligible_dequant_ms_by_device.items()):
        if eligible_ms > 0:
            coverage_by_device[device] = selected_dequant_ms_by_device.get(device, 0.0) / eligible_ms
    total_bytes = sum(bytes_by_device.values()) if bytes_by_device else None
    gate_hit_rate = selected_key_hit_rate if selected_key_hit_rate is not None else hit_rate
    gate_hit_rate_source = "selected-key" if selected_key_hit_rate is not None else "overall"
    return {
        "available": True,
        "enabled": bool(cache.get("enabled", False)),
        "bytes_by_device": bytes_by_device,
        "total_bytes": total_bytes,
        "hits": hits if isinstance(hits, int) else None,
        "misses": misses if isinstance(misses, int) else None,
        "hit_rate": hit_rate,
        "selected_key_hits": selected_key_hits if isinstance(selected_key_hits, int) else None,
        "selected_key_misses": selected_key_misses if isinstance(selected_key_misses, int) else None,
        "selected_key_hit_rate": selected_key_hit_rate,
        "rejected_key_misses": rejected_key_misses if isinstance(rejected_key_misses, int) else None,
        "gate_hit_rate": gate_hit_rate,
        "gate_hit_rate_source": gate_hit_rate_source,
        "stores": cache.get("stores") if isinstance(cache.get("stores"), int) else None,
        "item_count": cache.get("item_count") if isinstance(cache.get("item_count"), int) else None,
        "admission_policy": cache.get("admission_policy"),
        "admission_score": cache.get("admission_score"),
        "admission_selected_count": selected_count,
        "admission_selected_dequant_ms": selected_dequant_ms,
        "admission_eligible_dequant_ms": eligible_dequant_ms,
        "admission_selected_dequant_ms_coverage": _ratio_or_none(selected_dequant_ms, eligible_dequant_ms),
        "admission_selected_dequant_ms_by_device": selected_dequant_ms_by_device,
        "admission_eligible_dequant_ms_by_device": eligible_dequant_ms_by_device,
        "admission_selected_dequant_ms_coverage_by_device": coverage_by_device,
        "selected_dequant_ms_per_cache_gib": None
        if total_bytes is None
        else _ratio_or_none(selected_dequant_ms, total_bytes / GIB),
        "cache_bytes_per_selected_dequant_ms": _ratio_or_none(total_bytes, selected_dequant_ms),
    }


def _output_signature(payload: dict[str, Any]) -> list[dict[str, Any]]:
    signature = payload.get("output_signature")
    return signature if isinstance(signature, list) else []


def _signature_validity(signatures: list[dict[str, Any]], label: str) -> dict[str, Any]:
    issues: list[str] = []
    per_signature: list[dict[str, Any]] = []
    for index, signature in enumerate(signatures):
        item_issues: list[str] = []
        for key in ("element_count", "finite_count", "nonfinite_count"):
            if not isinstance(signature.get(key), int):
                item_issues.append(f"missing_{key}")
        sample_count = signature.get("sample_count")
        if not isinstance(sample_count, int) or sample_count <= 0:
            item_issues.append("has_no_finite_samples")
        finite_count = signature.get("finite_count")
        if isinstance(finite_count, int) and finite_count <= 0:
            item_issues.append("has_no_finite_values")
        nonfinite_count = signature.get("nonfinite_count")
        if isinstance(nonfinite_count, int) and nonfinite_count > 0:
            item_issues.append("has_nonfinite_values")
        if item_issues:
            issues.append(f"{label}_signature_{index}_invalid")
        per_signature.append(
            {
                "index": index,
                "path": signature.get("path"),
                "element_count": signature.get("element_count"),
                "finite_count": signature.get("finite_count"),
                "nonfinite_count": signature.get("nonfinite_count"),
                "sample_count": signature.get("sample_count"),
                "issues": item_issues,
            }
        )
    return {
        "ok": not issues,
        "issues": issues,
        "per_signature": per_signature,
    }


def _diagnostic_events(payload: dict[str, Any]) -> list[dict[str, Any]]:
    events = _path_get(payload, "diagnostics", "events")
    return events if isinstance(events, list) else []


def _cfg_replica_enabled(payload: dict[str, Any]) -> bool:
    return _params(payload).get("cfg_replica_execution_mode", "off") != "off"


def _pipeline_candidate_enabled(payload: dict[str, Any]) -> bool:
    return payload.get("mode") == "pipeline"


def _q4k_direct_linear_tensor_parallel(payload: dict[str, Any]) -> dict[str, Any]:
    sources: list[str] = []
    enabled = False
    calls = 0
    devices: list[str] = []
    input_transfer_bytes: int | None = None
    output_transfer_bytes: int | None = None
    reduce_bytes: int | None = None
    elapsed_ms: float | None = None

    def add_bytes(current: int | None, value: Any) -> int | None:
        if not isinstance(value, int):
            return current
        return value if current is None else current + value

    def add_elapsed(current: float | None, value: Any) -> float | None:
        if not isinstance(value, (int, float)):
            return current
        return float(value) if current is None else current + float(value)

    def add_devices(items: Any) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if isinstance(item, str) and item not in devices:
                devices.append(item)

    q4 = payload.get("gguf_q4k_direct_linear")
    if isinstance(q4, dict):
        tp = q4.get("tensor_parallel")
        if isinstance(tp, dict):
            tp_calls = tp.get("calls")
            if bool(tp.get("enabled", False)):
                enabled = True
                if isinstance(tp_calls, int) and tp_calls > 0:
                    sources.append("q4k_direct_linear")
            if isinstance(tp_calls, int):
                calls += tp_calls
            add_devices(tp.get("devices"))
            input_transfer_bytes = add_bytes(input_transfer_bytes, tp.get("input_transfer_bytes"))
            output_transfer_bytes = add_bytes(output_transfer_bytes, tp.get("output_transfer_bytes"))
            reduce_bytes = add_bytes(reduce_bytes, tp.get("reduce_bytes"))
            elapsed_ms = add_elapsed(elapsed_ms, tp.get("elapsed_ms"))

    ffn = payload.get("gguf_q4k_ffn_tensor_parallel")
    if isinstance(ffn, dict):
        ffn_calls = ffn.get("calls")
        if bool(ffn.get("enabled", False)):
            enabled = True
            if isinstance(ffn_calls, int) and ffn_calls > 0:
                sources.append("q4k_ffn")
        if isinstance(ffn_calls, int):
            calls += ffn_calls
        add_devices(ffn.get("devices"))
        input_transfer_bytes = add_bytes(input_transfer_bytes, ffn.get("input_transfer_bytes"))
        reduce_bytes = add_bytes(reduce_bytes, ffn.get("reduce_bytes"))
        elapsed_ms = add_elapsed(elapsed_ms, ffn.get("elapsed_ms"))

    attention = payload.get("ltx_attention_sequence_parallel")
    if isinstance(attention, dict):
        attention_calls = attention.get("calls")
        if bool(attention.get("enabled", False)):
            enabled = True
            if isinstance(attention_calls, int) and attention_calls > 0:
                sources.append("ltx_attention")
        if isinstance(attention_calls, int):
            calls += attention_calls
        add_devices(attention.get("devices"))
        input_transfer_bytes = add_bytes(input_transfer_bytes, attention.get("input_transfer_bytes"))
        input_transfer_bytes = add_bytes(input_transfer_bytes, attention.get("kv_transfer_bytes"))
        output_transfer_bytes = add_bytes(output_transfer_bytes, attention.get("output_transfer_bytes"))
        elapsed_ms = add_elapsed(elapsed_ms, attention.get("elapsed_ms"))

    attention_head = payload.get("ltx_attention_head_parallel")
    if isinstance(attention_head, dict):
        attention_head_calls = attention_head.get("calls")
        if bool(attention_head.get("enabled", False)):
            enabled = True
            if isinstance(attention_head_calls, int) and attention_head_calls > 0:
                sources.append("ltx_attention_head")
        if isinstance(attention_head_calls, int):
            calls += attention_head_calls
        add_devices(attention_head.get("devices"))
        input_transfer_bytes = add_bytes(input_transfer_bytes, attention_head.get("input_transfer_bytes"))
        input_transfer_bytes = add_bytes(input_transfer_bytes, attention_head.get("kv_transfer_bytes"))
        output_transfer_bytes = add_bytes(output_transfer_bytes, attention_head.get("output_transfer_bytes"))
        elapsed_ms = add_elapsed(elapsed_ms, attention_head.get("elapsed_ms"))

    return {
        "enabled": enabled,
        "sources": sources,
        "calls": calls,
        "devices": devices,
        "input_transfer_bytes": input_transfer_bytes,
        "output_transfer_bytes": output_transfer_bytes,
        "reduce_bytes": reduce_bytes,
        "elapsed_ms": elapsed_ms,
    }


def _tensor_parallel_candidate_enabled(payload: dict[str, Any]) -> bool:
    tp = _q4k_direct_linear_tensor_parallel(payload)
    return bool(tp["enabled"])


def _cfg_replica_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    params = _params(payload)
    requested_mode = params.get("cfg_replica_execution_mode", "off")
    enabled = requested_mode != "off"
    events = _diagnostic_events(payload)
    installed_events = [
        event.get("extra")
        for event in events
        if isinstance(event, dict) and event.get("label") == "cfg_batch_diagnostics.installed"
    ]
    branch_runs = [
        event.get("extra")
        for event in events
        if isinstance(event, dict) and event.get("label") == "cfg_batch.branch_run"
    ]
    branch_model_calls = [
        event.get("extra")
        for event in events
        if isinstance(event, dict) and event.get("label") == "cfg_batch.branch_model_call"
    ]
    max_branch_model_count = 0
    for event in installed_events:
        if isinstance(event, dict) and isinstance(event.get("branch_model_count"), int):
            max_branch_model_count = max(max_branch_model_count, event["branch_model_count"])

    successful_branch_devices: set[str] = set()
    branch_parallel_run_observed = False
    branch_success_run_observed = False
    branch_run_count = 0
    for run in branch_runs:
        if not isinstance(run, dict):
            continue
        branch_run_count += 1
        run_events = run.get("events")
        if not isinstance(run_events, list):
            continue
        ok_events = [
            event
            for event in run_events
            if isinstance(event, dict) and event.get("ok") is True and isinstance(event.get("device"), str)
        ]
        run_devices = {event["device"] for event in ok_events if event["device"].startswith("cuda:")}
        if len(ok_events) >= 2 and len(run_devices) >= 2:
            branch_success_run_observed = True
            successful_branch_devices.update(run_devices)
            if run.get("parallel") is True:
                branch_parallel_run_observed = True

    branch_model_devices: set[str] = set()
    branch_model_object_ids: set[str] = set()
    branch_model_option_sources: set[str] = set()
    loaded_branch_model_object_ids: set[str] = set()
    branch_model_call_count = 0
    for call in branch_model_calls:
        if not isinstance(call, dict):
            continue
        branch_model_call_count += 1
        planned_device = call.get("planned_device")
        if isinstance(planned_device, str) and planned_device.startswith("cuda:"):
            branch_model_devices.add(planned_device)
        model = _path_get(call, "branch_model", "model")
        if isinstance(model, dict) and isinstance(model.get("object_id"), str):
            branch_model_object_ids.add(model["object_id"])
        source = _path_get(call, "model_options_context", "source")
        if isinstance(source, str):
            branch_model_option_sources.add(source)
        loaded_weight_memory = _path_get(call, "load_context", "model_loaded_weight_memory")
        if isinstance(loaded_weight_memory, int) and loaded_weight_memory > 0:
            if isinstance(model, dict) and isinstance(model.get("object_id"), str):
                loaded_branch_model_object_ids.add(model["object_id"])

    return {
        "enabled": enabled,
        "requested_mode": requested_mode,
        "requested_devices": params.get("cfg_replica_devices"),
        "branch_model_count": max_branch_model_count,
        "branch_run_count": branch_run_count,
        "successful_branch_devices": sorted(successful_branch_devices),
        "branch_success_run_observed": branch_success_run_observed,
        "branch_parallel_run_observed": branch_parallel_run_observed,
        "branch_model_call_count": branch_model_call_count,
        "branch_model_devices": sorted(branch_model_devices),
        "branch_model_object_ids": sorted(branch_model_object_ids),
        "branch_model_option_sources": sorted(branch_model_option_sources),
        "loaded_branch_model_object_ids": sorted(loaded_branch_model_object_ids),
        "branch_model_call_observed": branch_model_call_count >= 2,
        "distinct_branch_models_observed": len(branch_model_object_ids) >= 2,
        "loaded_branch_models_observed": len(loaded_branch_model_object_ids) >= 2,
    }


def evaluate_payloads(
    single: dict[str, Any],
    split: dict[str, Any],
    *,
    min_speedup_ratio: float,
    signature_mean_abs_tolerance: float = 1e-4,
    signature_value_abs_tolerance: float | None = None,
    max_split_max_peak_bytes: int | None = None,
    max_split_total_peak_bytes: int | None = None,
    max_split_transfer_bytes: int | None = None,
    max_split_transfer_count: int | None = None,
    max_split_cache_total_bytes: int | None = None,
    min_split_cache_hit_rate: float | None = None,
    min_split_cache_selected_dequant_ms_coverage: float | None = None,
) -> dict[str, Any]:
    issues: list[str] = []
    single_elapsed_ms = _elapsed_ms(single)
    split_elapsed_ms = _elapsed_ms(split)
    speedup_ratio = None
    if single_elapsed_ms is None or split_elapsed_ms is None or split_elapsed_ms <= 0:
        issues.append("missing_or_invalid_elapsed_ms")
    else:
        speedup_ratio = single_elapsed_ms / split_elapsed_ms

    if single.get("ok") is not True:
        issues.append("single_artifact_not_ok")
    if split.get("ok") is not True:
        issues.append("split_artifact_not_ok")
    if single.get("mode") != "single":
        issues.append("single_artifact_mode_is_not_single")
    cfg_replica = _cfg_replica_evidence(split)
    pipeline_candidate = _pipeline_candidate_enabled(split)
    tensor_parallel = _q4k_direct_linear_tensor_parallel(split)
    tensor_parallel_candidate = _tensor_parallel_candidate_enabled(split)
    if (
        split.get("mode") != "split"
        and not cfg_replica["enabled"]
        and not pipeline_candidate
        and not tensor_parallel_candidate
    ):
        issues.append("split_artifact_mode_is_not_split")
    if not _is_single_resident_candidate(single):
        issues.append("single_baseline_is_not_resident_candidate")

    workload_mismatches = _workload_mismatches(single, split)
    if workload_mismatches:
        issues.append("workload_params_do_not_match")
    timing_mismatches = _timing_mismatches(single, split)
    if timing_mismatches:
        issues.append("timing_protocol_does_not_match")

    single_signature = _output_signature(single)
    split_signature = _output_signature(split)
    signature_comparison: dict[str, Any] | None = None
    single_signature_validity: dict[str, Any] | None = None
    split_signature_validity: dict[str, Any] | None = None
    if not single_signature:
        issues.append("single_missing_output_signature")
    else:
        single_signature_validity = _signature_validity(single_signature, "single")
        issues.extend(single_signature_validity["issues"])
    if not split_signature:
        issues.append("split_missing_output_signature")
    else:
        split_signature_validity = _signature_validity(split_signature, "split")
        issues.extend(split_signature_validity["issues"])
    if single_signature and split_signature:
        signature_comparison = compare_signature_lists(
            single_signature,
            split_signature,
            mean_abs_tolerance=signature_mean_abs_tolerance,
            value_abs_tolerance=signature_value_abs_tolerance,
        )
        if signature_comparison.get("ok") is not True:
            issues.append("output_signature_mismatch")

    split_run = _split_run(split)
    split_block_devices = _block_cuda_devices(split)
    if tensor_parallel_candidate:
        if tensor_parallel["calls"] <= 0:
            issues.append("tensor_parallel_calls_not_recorded")
        if len(tensor_parallel["devices"]) < 2:
            issues.append("tensor_parallel_did_not_record_two_devices")
    elif not cfg_replica["enabled"]:
        transfer_count = split_run.get("transfer_count")
        block_or_stage_count = split_run.get("block_count")
        if not isinstance(block_or_stage_count, int):
            block_or_stage_count = split_run.get("stage_count")
        split_is_real_dual_gpu = (
            len(split_block_devices) >= 2
            and isinstance(transfer_count, int)
            and transfer_count > 0
            and isinstance(block_or_stage_count, int)
            and block_or_stage_count > 0
        )
        if not split_is_real_dual_gpu:
            issues.append("split_artifact_does_not_show_real_dual_gpu_execution")

    if not _has_p2p_link(split):
        issues.append("split_topology_does_not_show_p2p_link")

    if cfg_replica["enabled"]:
        if cfg_replica["requested_mode"] != "threaded":
            issues.append("cfg_replica_execution_mode_is_not_threaded")
        if cfg_replica["branch_model_count"] < 2:
            issues.append("cfg_replica_branch_models_not_recorded")
        if not cfg_replica["branch_success_run_observed"]:
            issues.append("cfg_replica_branch_run_not_recorded")
        if len(cfg_replica["successful_branch_devices"]) < 2:
            issues.append("cfg_replica_branch_run_did_not_record_two_devices")
        if not cfg_replica["branch_parallel_run_observed"]:
            issues.append("cfg_replica_branch_run_not_parallel")
        if not cfg_replica["branch_model_call_observed"]:
            issues.append("cfg_replica_branch_model_calls_not_recorded")
        if len(cfg_replica["branch_model_devices"]) < 2:
            issues.append("cfg_replica_branch_model_calls_did_not_record_two_devices")
        if not cfg_replica["distinct_branch_models_observed"]:
            issues.append("cfg_replica_branch_model_calls_did_not_record_distinct_models")
        if not cfg_replica["loaded_branch_models_observed"]:
            issues.append("cfg_replica_branch_model_calls_did_not_record_loaded_models")

    speedup_pass = speedup_ratio is not None and speedup_ratio >= min_speedup_ratio
    if not speedup_pass:
        issues.append("split_is_not_fast_enough_vs_single_resident")

    single_peaks = _peak_allocated_bytes(single)
    split_peaks = _peak_allocated_bytes(split)
    single_total_peak = _sum_or_none(single_peaks)
    split_total_peak = _sum_or_none(split_peaks)
    single_max_peak = max(single_peaks) if single_peaks else None
    split_max_peak = max(split_peaks) if split_peaks else None
    split_cache_summary = _cache_summary(split)
    split_communication = _communication_summary(split)
    transfer_count = split_run.get("transfer_count")
    transfer_bytes = split_run.get("transfer_bytes")
    transfer_count_value = transfer_count if isinstance(transfer_count, int) else None
    transfer_bytes_value = transfer_bytes if isinstance(transfer_bytes, int) else None
    acceleration_claim_supported = not issues
    resource_gate_enabled = any(
        value is not None
        for value in (
            max_split_max_peak_bytes,
            max_split_total_peak_bytes,
            max_split_transfer_bytes,
            max_split_transfer_count,
            max_split_cache_total_bytes,
            min_split_cache_hit_rate,
            min_split_cache_selected_dequant_ms_coverage,
        )
    )
    resource_issues: list[str] = []
    if max_split_max_peak_bytes is not None:
        if split_max_peak is None:
            resource_issues.append("split_peak_allocated_bytes_missing")
        elif split_max_peak > max_split_max_peak_bytes:
            resource_issues.append("split_max_peak_allocated_bytes_exceeds_limit")
    if max_split_total_peak_bytes is not None:
        if split_total_peak is None:
            resource_issues.append("split_peak_allocated_bytes_missing")
        elif split_total_peak > max_split_total_peak_bytes:
            resource_issues.append("split_total_peak_allocated_bytes_exceeds_limit")
    if max_split_transfer_bytes is not None:
        if transfer_bytes_value is None:
            resource_issues.append("split_transfer_bytes_missing")
        elif transfer_bytes_value > max_split_transfer_bytes:
            resource_issues.append("split_transfer_bytes_exceeds_limit")
    if max_split_transfer_count is not None:
        if transfer_count_value is None:
            resource_issues.append("split_transfer_count_missing")
        elif transfer_count_value > max_split_transfer_count:
            resource_issues.append("split_transfer_count_exceeds_limit")
    if max_split_cache_total_bytes is not None:
        cache_total = split_cache_summary["total_bytes"]
        if cache_total is None:
            resource_issues.append("split_cache_total_bytes_missing")
        elif cache_total > max_split_cache_total_bytes:
            resource_issues.append("split_cache_total_bytes_exceeds_limit")
    if min_split_cache_hit_rate is not None:
        cache_hit_rate = split_cache_summary["gate_hit_rate"]
        if cache_hit_rate is None:
            resource_issues.append("split_cache_hit_rate_missing")
        elif cache_hit_rate < min_split_cache_hit_rate:
            resource_issues.append("split_cache_hit_rate_below_limit")
    if min_split_cache_selected_dequant_ms_coverage is not None:
        cache_dequant_coverage = split_cache_summary["admission_selected_dequant_ms_coverage"]
        if cache_dequant_coverage is None:
            resource_issues.append("split_cache_selected_dequant_ms_coverage_missing")
        elif cache_dequant_coverage < min_split_cache_selected_dequant_ms_coverage:
            resource_issues.append("split_cache_selected_dequant_ms_coverage_below_limit")
    resource_gate_supported = None if not resource_gate_enabled else not resource_issues
    optimization_claim_supported = (
        None if resource_gate_supported is None else acceleration_claim_supported and resource_gate_supported
    )

    return {
        "schema": SCHEMA,
        "acceleration_claim_supported": acceleration_claim_supported,
        "optimization_claim_supported": optimization_claim_supported,
        "min_speedup_ratio": min_speedup_ratio,
        "speedup_ratio": speedup_ratio,
        "resource_summary": {
            "single_peak_allocated_total_bytes": single_total_peak,
            "split_peak_allocated_total_bytes": split_total_peak,
            "single_max_peak_allocated_bytes": single_max_peak,
            "split_max_peak_allocated_bytes": split_max_peak,
            "split_total_peak_ratio_vs_single_total": _ratio_or_none(split_total_peak, single_total_peak),
            "split_max_peak_ratio_vs_single_max": _ratio_or_none(split_max_peak, single_max_peak),
            "split_extra_total_peak_bytes_vs_single_total": None
            if split_total_peak is None or single_total_peak is None
            else split_total_peak - single_total_peak,
            "split_transfer_count": transfer_count_value,
            "split_transfer_bytes": transfer_bytes_value,
            "split_transfer_bytes_per_elapsed_ms": _ratio_or_none(transfer_bytes_value, split_elapsed_ms),
            "split_communication": split_communication,
            "split_cache": split_cache_summary,
        },
        "resource_gate": {
            "enabled": resource_gate_enabled,
            "supported": resource_gate_supported,
            "issues": resource_issues,
            "thresholds": {
                "max_split_max_peak_bytes": max_split_max_peak_bytes,
                "max_split_total_peak_bytes": max_split_total_peak_bytes,
                "max_split_transfer_bytes": max_split_transfer_bytes,
                "max_split_transfer_count": max_split_transfer_count,
                "max_split_cache_total_bytes": max_split_cache_total_bytes,
                "min_split_cache_hit_rate": min_split_cache_hit_rate,
                "min_split_cache_selected_dequant_ms_coverage": min_split_cache_selected_dequant_ms_coverage,
            },
        },
        "signature_comparison": signature_comparison,
        "single": {
            "mode": single.get("mode"),
            "ok": single.get("ok"),
            "elapsed_ms": single_elapsed_ms,
            "timing": _timing_protocol(single),
            "load_policy": _load_policy(single),
            "output_signature_count": len(single_signature),
            "output_signature_validity": single_signature_validity,
            "peak_allocated_bytes": single_peaks,
            "max_peak_allocated_bytes": single_max_peak,
            "total_peak_allocated_bytes": single_total_peak,
        },
        "split": {
            "mode": split.get("mode"),
            "ok": split.get("ok"),
            "elapsed_ms": split_elapsed_ms,
            "timing": _timing_protocol(split),
            "load_policy": _load_policy(split),
            "gguf_dequant_cache": split.get("gguf_dequant_cache"),
            "gguf_dequant_cache_summary": split_cache_summary,
            "block_devices": split_block_devices,
            "transfer_count": transfer_count_value,
            "transfer_bytes": transfer_bytes_value,
            "communication": split_communication,
            "has_p2p_link": _has_p2p_link(split),
            "cfg_replica": cfg_replica,
            "tensor_parallel": tensor_parallel,
            "output_signature_count": len(split_signature),
            "output_signature_validity": split_signature_validity,
            "peak_allocated_bytes": split_peaks,
            "max_peak_allocated_bytes": split_max_peak,
            "total_peak_allocated_bytes": split_total_peak,
        },
        "workload_mismatches": workload_mismatches,
        "timing_mismatches": timing_mismatches,
        "issues": issues,
    }


def evaluate_paths(
    single_path: Path,
    split_path: Path,
    *,
    min_speedup_ratio: float,
    signature_mean_abs_tolerance: float = 1e-4,
    signature_value_abs_tolerance: float | None = None,
    max_split_max_peak_bytes: int | None = None,
    max_split_total_peak_bytes: int | None = None,
    max_split_transfer_bytes: int | None = None,
    max_split_transfer_count: int | None = None,
    max_split_cache_total_bytes: int | None = None,
    min_split_cache_hit_rate: float | None = None,
    min_split_cache_selected_dequant_ms_coverage: float | None = None,
) -> dict[str, Any]:
    payload = evaluate_payloads(
        _load_json(single_path),
        _load_json(split_path),
        min_speedup_ratio=min_speedup_ratio,
        signature_mean_abs_tolerance=signature_mean_abs_tolerance,
        signature_value_abs_tolerance=signature_value_abs_tolerance,
        max_split_max_peak_bytes=max_split_max_peak_bytes,
        max_split_total_peak_bytes=max_split_total_peak_bytes,
        max_split_transfer_bytes=max_split_transfer_bytes,
        max_split_transfer_count=max_split_transfer_count,
        max_split_cache_total_bytes=max_split_cache_total_bytes,
        min_split_cache_hit_rate=min_split_cache_hit_rate,
        min_split_cache_selected_dequant_ms_coverage=min_split_cache_selected_dequant_ms_coverage,
    )
    payload["single"]["path"] = str(single_path)
    payload["split"]["path"] = str(split_path)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate whether GGUFusion sampler artifacts support a fair dual-GPU acceleration claim."
    )
    parser.add_argument("--single", required=True, type=Path, help="Single-card resident sampler artifact JSON.")
    parser.add_argument("--split", required=True, type=Path, help="Dual-card split sampler artifact JSON.")
    parser.add_argument(
        "--min-speedup-ratio",
        type=float,
        default=1.05,
        help="Minimum single_elapsed/split_elapsed ratio required for a real acceleration claim.",
    )
    parser.add_argument("--signature-mean-abs-tolerance", type=float, default=1e-4)
    parser.add_argument("--signature-value-abs-tolerance", type=float)
    parser.add_argument(
        "--max-split-max-peak-bytes",
        type=int,
        help="Optional resource gate: split max peak allocated bytes on any one GPU must not exceed this.",
    )
    parser.add_argument(
        "--max-split-total-peak-bytes",
        type=int,
        help="Optional resource gate: sum of split peak allocated bytes across GPUs must not exceed this.",
    )
    parser.add_argument(
        "--max-split-transfer-bytes",
        type=int,
        help="Optional resource gate: split cross-device transfer bytes must not exceed this.",
    )
    parser.add_argument(
        "--max-split-transfer-count",
        type=int,
        help="Optional resource gate: split cross-device transfer count must not exceed this.",
    )
    parser.add_argument(
        "--max-split-cache-total-bytes",
        type=int,
        help="Optional resource gate: total split GGUF dequant cache bytes must not exceed this.",
    )
    parser.add_argument(
        "--min-split-cache-hit-rate",
        type=float,
        help="Optional resource gate: split GGUF dequant cache hits / (hits + misses) must meet this.",
    )
    parser.add_argument(
        "--min-split-cache-selected-dequant-ms-coverage",
        type=float,
        help=(
            "Optional resource gate: split cache selected profiled dequant time divided by eligible "
            "profiled dequant time must meet this."
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--require-acceleration",
        action="store_true",
        help="Exit non-zero when the artifacts do not support the acceleration claim.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.min_speedup_ratio <= 1.0:
        raise SystemExit("--min-speedup-ratio must be greater than 1.0 to avoid noise-level wins")
    if args.max_split_max_peak_bytes is not None and args.max_split_max_peak_bytes < 1:
        raise SystemExit("--max-split-max-peak-bytes must be >= 1")
    if args.max_split_total_peak_bytes is not None and args.max_split_total_peak_bytes < 1:
        raise SystemExit("--max-split-total-peak-bytes must be >= 1")
    if args.max_split_transfer_bytes is not None and args.max_split_transfer_bytes < 0:
        raise SystemExit("--max-split-transfer-bytes must be >= 0")
    if args.max_split_transfer_count is not None and args.max_split_transfer_count < 0:
        raise SystemExit("--max-split-transfer-count must be >= 0")
    if args.max_split_cache_total_bytes is not None and args.max_split_cache_total_bytes < 0:
        raise SystemExit("--max-split-cache-total-bytes must be >= 0")
    if args.min_split_cache_hit_rate is not None and not 0.0 <= args.min_split_cache_hit_rate <= 1.0:
        raise SystemExit("--min-split-cache-hit-rate must be between 0 and 1")
    if (
        args.min_split_cache_selected_dequant_ms_coverage is not None
        and not 0.0 <= args.min_split_cache_selected_dequant_ms_coverage <= 1.0
    ):
        raise SystemExit("--min-split-cache-selected-dequant-ms-coverage must be between 0 and 1")
    payload = evaluate_paths(
        args.single,
        args.split,
        min_speedup_ratio=args.min_speedup_ratio,
        signature_mean_abs_tolerance=args.signature_mean_abs_tolerance,
        signature_value_abs_tolerance=args.signature_value_abs_tolerance,
        max_split_max_peak_bytes=args.max_split_max_peak_bytes,
        max_split_total_peak_bytes=args.max_split_total_peak_bytes,
        max_split_transfer_bytes=args.max_split_transfer_bytes,
        max_split_transfer_count=args.max_split_transfer_count,
        max_split_cache_total_bytes=args.max_split_cache_total_bytes,
        min_split_cache_hit_rate=args.min_split_cache_hit_rate,
        min_split_cache_selected_dequant_ms_coverage=args.min_split_cache_selected_dequant_ms_coverage,
    )
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    if args.require_acceleration and not payload["acceleration_claim_supported"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
