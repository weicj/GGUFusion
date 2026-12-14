#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import contextlib
from contextlib import AbstractContextManager
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback
import importlib.util
from typing import Any, Callable

import torch
from torch import nn

from ggufusion.block_plan import blocks_from_module_scan, plan_blocks_capacity_balanced
from ggufusion.introspect import scan_model_modules
from ggufusion.planner import PlacementBlock, PlacementDevice, PlacementPlan, swap_two_device_plan
from ggufusion.runtime import run_forward_split, run_pipeline_split, runtime_blocks_from_scan
from ggufusion.signature import collect_tensor_signatures, compare_signature_lists
from ggufusion.topology import capture_topology


DEFAULT_COMFY_ROOT = Path(os.environ.get("LTX_SULPHUR_COMFY_ROOT", "ComfyUI"))
DEFAULT_BLOCK_PATTERN = r"^transformer_blocks\.(\d+)(?:\.|$)"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _cuda_memory_snapshot() -> dict[str, Any]:
    try:
        available = torch.cuda.is_available()
    except Exception as exc:  # pragma: no cover - backend/runtime specific
        return {"available": False, "devices": [], "error_type": exc.__class__.__name__, "error": str(exc)}
    if not available:
        return {"available": False, "devices": []}
    try:
        device_count = torch.cuda.device_count()
    except Exception as exc:  # pragma: no cover - backend/runtime specific
        return {"available": True, "devices": [], "error_type": exc.__class__.__name__, "error": str(exc)}
    devices = []
    for index in range(device_count):
        item: dict[str, Any] = {"logical": f"cuda:{index}"}
        try:
            item.update(
                {
                    "name": torch.cuda.get_device_name(index),
                    "allocated_bytes": int(torch.cuda.memory_allocated(index)),
                    "reserved_bytes": int(torch.cuda.memory_reserved(index)),
                    "max_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
                    "max_reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
                }
            )
            free, total = torch.cuda.mem_get_info(index)
            item["free_bytes"] = int(free)
            item["total_bytes"] = int(total)
        except Exception as exc:  # pragma: no cover - backend/runtime specific
            item["snapshot_error_type"] = exc.__class__.__name__
            item["snapshot_error"] = str(exc)
        devices.append(item)
    return {"available": True, "devices": devices}


def _reset_cuda_peak_stats() -> None:
    if not torch.cuda.is_available():
        return
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)


def _grad_context(name: str) -> AbstractContextManager[Any]:
    if name == "none":
        return contextlib.nullcontext()
    if name == "no_grad":
        return torch.no_grad()
    if name == "inference_mode":
        return torch.inference_mode()
    raise ValueError(f"unknown grad context: {name}")


def _grad_context_factory(name: str) -> Callable[[], AbstractContextManager[Any]]:
    def factory() -> AbstractContextManager[Any]:
        return _grad_context(name)

    return factory


def _setup_comfy(comfy_root: Path, *, load_on_cpu: bool) -> Any:
    os.chdir(comfy_root)
    sys.path.insert(0, str(comfy_root))
    _prefer_comfy_root_utils_package(comfy_root)
    sys.argv = [
        sys.argv[0],
        "--base-directory",
        str(comfy_root),
        "--disable-auto-launch",
        "--preview-method",
        "none",
    ]
    if load_on_cpu:
        sys.argv.append("--cpu")
    import nodes  # type: ignore

    init_extra_nodes = getattr(nodes, "init_extra_nodes", None)
    if callable(init_extra_nodes):
        try:
            result = init_extra_nodes(init_custom_nodes=True, init_api_nodes=False)
        except TypeError:
            result = init_extra_nodes(init_custom_nodes=True)
        if inspect.isawaitable(result):
            asyncio.run(result)
    return nodes


def _prefer_comfy_root_utils_package(comfy_root: Path) -> None:
    utils_dir = comfy_root / "utils"
    init_file = utils_dir / "__init__.py"
    current = sys.modules.get("utils")
    current_file = Path(str(getattr(current, "__file__", ""))) if current is not None else None
    if current_file is not None and current_file == init_file:
        return
    if not init_file.exists():
        return
    spec = importlib.util.spec_from_file_location(
        "utils",
        init_file,
        submodule_search_locations=[str(utils_dir)],
    )
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["utils"] = module
    spec.loader.exec_module(module)


def _to_device(value: Any, device: str | torch.device, non_blocking: bool = False) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [_to_device(item, device, non_blocking=non_blocking) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device, non_blocking=non_blocking) for item in value)
    if isinstance(value, dict):
        return {key: _to_device(item, device, non_blocking=non_blocking) for key, item in value.items()}
    to = getattr(value, "to", None)
    if callable(to):
        if non_blocking:
            try:
                return to(device, non_blocking=True)
            except TypeError:
                return to(device)
        return to(device)
    if not isinstance(value, nn.Module):
        slots = getattr(value, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for attr in slots:
            if attr.startswith("_") or not hasattr(value, attr):
                continue
            item = getattr(value, attr)
            moved = _to_device(item, device, non_blocking=non_blocking)
            if moved is not item:
                try:
                    setattr(value, attr, moved)
                except AttributeError:
                    pass
        data = getattr(value, "data", None)
        if data is not None and hasattr(data, "to") and not callable(to):
            try:
                if non_blocking:
                    value.data = data.to(device, non_blocking=True)
                else:
                    value.data = data.to(device)
            except TypeError:
                value.data = data.to(device)
            except AttributeError:
                pass
    return value


def _clone_for_rerun(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [_clone_for_rerun(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_for_rerun(item) for item in value)
    if isinstance(value, dict):
        return {key: _clone_for_rerun(item) for key, item in value.items()}
    detach = getattr(value, "detach", None)
    clone = getattr(value, "clone", None)
    if callable(detach) and callable(clone):
        return value.detach().clone()
    return value


def _summarize_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_summarize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _summarize_value(item) for key, item in value.items()}
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "class_name": value.__class__.__name__,
            "shape": [int(dim) for dim in shape],
            "dtype": str(getattr(value, "dtype", None)),
            "device": str(getattr(value, "device", None)),
        }
    return {"class_name": value.__class__.__name__}


def _is_av_model(diffusion_model: Any) -> bool:
    return hasattr(diffusion_model, "audio_adaln_single") and hasattr(diffusion_model, "audio_patchify_proj")


def _normalize_ltx_timestep_for_pipeline(
    diffusion_model: Any,
    timestep: Any,
    kwargs: dict[str, Any],
) -> Any:
    if not _is_av_model(diffusion_model):
        return timestep
    if isinstance(timestep, (tuple, list)) and len(timestep) == 2:
        video_timestep, audio_timestep = timestep
        kwargs["a_timestep"] = audio_timestep
        return video_timestep
    kwargs["a_timestep"] = timestep
    return timestep


def _prepare_ltx_pipeline_payload(diffusion_model: Any, inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    x = inputs["x"]
    timestep = inputs["timestep"]
    context = inputs["context"]
    attention_mask = inputs["attention_mask"]
    frame_rate = inputs["frame_rate"]
    transformer_options = dict(inputs.get("transformer_options", {}))
    keyframe_idxs = inputs.get("keyframe_idxs")
    denoise_mask = inputs.get("denoise_mask")
    kwargs = dict(inputs.get("kwargs", {}))
    timestep = _normalize_ltx_timestep_for_pipeline(diffusion_model, timestep, kwargs)

    if isinstance(x, list):
        input_dtype = x[0].dtype
        batch_size = x[0].shape[0]
    else:
        input_dtype = x.dtype
        batch_size = x.shape[0]

    merged_args = {**transformer_options, **kwargs}
    hidden, pixel_coords, additional_args = diffusion_model._process_input(
        x,
        keyframe_idxs,
        denoise_mask,
        **merged_args,
    )
    merged_args.update(additional_args)
    timestep, embedded_timestep, prompt_timestep = diffusion_model._prepare_timestep(
        timestep,
        batch_size,
        input_dtype,
        **merged_args,
    )
    merged_args["prompt_timestep"] = prompt_timestep
    context, attention_mask = diffusion_model._prepare_context(context, batch_size, hidden, attention_mask)
    attention_mask = diffusion_model._prepare_attention_mask(attention_mask, input_dtype)
    pe = diffusion_model._prepare_positional_embeddings(pixel_coords, frame_rate, input_dtype)
    self_attention_mask = diffusion_model._build_guide_self_attention_mask(
        hidden,
        transformer_options,
        merged_args,
    )

    block_payload = {
        "x": hidden,
        "context": context,
        "attention_mask": attention_mask,
        "timestep": timestep,
        "pe": pe,
        "transformer_options": transformer_options,
        "self_attention_mask": self_attention_mask,
        "prompt_timestep": prompt_timestep,
    }
    finish_payload = {
        "embedded_timestep": embedded_timestep,
        "keyframe_idxs": keyframe_idxs,
        "merged_args": merged_args,
    }
    return block_payload, finish_payload


def _ltx_transformer_block_runner(block: Any, payload: dict[str, Any]) -> dict[str, Any]:
    hidden = payload["x"]
    context = payload["context"]
    attention_mask = payload["attention_mask"]
    timestep = payload["timestep"]
    pe = payload["pe"]
    transformer_options = payload["transformer_options"]
    self_attention_mask = payload["self_attention_mask"]

    if isinstance(hidden, (list, tuple)) and len(hidden) == 2:
        vx, ax = hidden
        v_pe, av_cross_video_freq_cis = pe[0]
        a_pe, av_cross_audio_freq_cis = pe[1]
        (
            av_ca_audio_scale_shift_timestep,
            av_ca_video_scale_shift_timestep,
            av_ca_a2v_gate_noise_timestep,
            av_ca_v2a_gate_noise_timestep,
        ) = timestep[2]
        vx, ax = block(
            (vx, ax),
            v_context=context[0],
            a_context=context[1],
            attention_mask=attention_mask,
            v_timestep=timestep[0],
            a_timestep=timestep[1],
            v_pe=v_pe,
            a_pe=a_pe,
            v_cross_pe=av_cross_video_freq_cis,
            a_cross_pe=av_cross_audio_freq_cis,
            v_cross_scale_shift_timestep=av_ca_video_scale_shift_timestep,
            a_cross_scale_shift_timestep=av_ca_audio_scale_shift_timestep,
            v_cross_gate_timestep=av_ca_a2v_gate_noise_timestep,
            a_cross_gate_timestep=av_ca_v2a_gate_noise_timestep,
            transformer_options=transformer_options,
            self_attention_mask=self_attention_mask,
            v_prompt_timestep=timestep[3],
            a_prompt_timestep=timestep[4],
        )
        return {**payload, "x": [vx, ax]}

    hidden = block(
        hidden,
        context=context,
        attention_mask=attention_mask,
        timestep=timestep,
        pe=pe,
        transformer_options=transformer_options,
        self_attention_mask=self_attention_mask,
        prompt_timestep=payload.get("prompt_timestep"),
    )
    return {**payload, "x": hidden}


def _finish_ltx_pipeline_payload(diffusion_model: Any, payload: dict[str, Any], finish_payload: dict[str, Any]) -> Any:
    return diffusion_model._process_output(
        payload["x"],
        finish_payload["embedded_timestep"],
        finish_payload["keyframe_idxs"],
        **finish_payload["merged_args"],
    )


def _place_pipeline_blocks(diffusion_model: Any, scan: Any, plan: PlacementPlan) -> None:
    placement_by_index = {block.group_index: block.device for block in plan.blocks}
    for block_index, _block_name, block in runtime_blocks_from_scan(diffusion_model, scan):
        target_device = placement_by_index.get(block_index)
        if target_device is None:
            raise ValueError(f"placement is missing block {block_index}")
        to = getattr(block, "to", None)
        if callable(to):
            to(target_device)


def _run_ltx_pipeline_forward(
    diffusion_model: Any,
    scan: Any,
    plan: PlacementPlan,
    inputs_list: list[dict[str, Any]],
    *,
    call_context_factory: Callable[[], AbstractContextManager[Any]],
    split_cache_admission_policy: str,
    split_transfer_non_blocking: bool,
    pipeline_max_inflight_microbatches: int | None,
    move_modules: bool = True,
) -> tuple[list[Any], Any, float]:
    blocks = runtime_blocks_from_scan(diffusion_model, scan)
    prepared_payloads = []
    finish_payloads = []
    started = time.perf_counter()
    for inputs in inputs_list:
        block_payload, finish_payload = _prepare_ltx_pipeline_payload(diffusion_model, inputs)
        prepared_payloads.append(block_payload)
        finish_payloads.append(finish_payload)
    pipeline_outputs, run = run_pipeline_split(
        blocks,
        plan,
        prepared_payloads,
        move_value=_to_device,
        move_modules=move_modules,
        cache_admission_policy=split_cache_admission_policy,
        transfer_non_blocking=split_transfer_non_blocking,
        max_inflight_microbatches=pipeline_max_inflight_microbatches,
        call_context_factory=call_context_factory,
        block_runner=_ltx_transformer_block_runner,
    )
    outputs = [
        _finish_ltx_pipeline_payload(diffusion_model, payload, finish_payload)
        for payload, finish_payload in zip(pipeline_outputs, finish_payloads)
    ]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return outputs, run, elapsed_ms


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _pipeline_overlap_detected(run: Any) -> bool:
    if run.stage_count < 2 or run.microbatch_count < 2:
        return False
    events = {
        (event.microbatch_index, event.stage_index): event
        for event in run.events
    }
    first_stage_second_microbatch = events.get((1, 0))
    second_stage_first_microbatch = events.get((0, 1))
    if first_stage_second_microbatch is None or second_stage_first_microbatch is None:
        return False
    return (
        first_stage_second_microbatch.started_ms < second_stage_first_microbatch.finished_ms
        and second_stage_first_microbatch.started_ms < first_stage_second_microbatch.finished_ms
    )


def _compare_output_signatures(
    reference_outputs: list[Any],
    candidate_outputs: list[Any],
    *,
    max_values: int,
) -> list[dict[str, Any]]:
    comparisons = []
    for index, (reference, candidate) in enumerate(zip(reference_outputs, candidate_outputs)):
        reference_signature = collect_tensor_signatures(reference, max_values=max_values)
        candidate_signature = collect_tensor_signatures(candidate, max_values=max_values)
        comparison = compare_signature_lists(
            reference_signature,
            candidate_signature,
            mean_abs_tolerance=1e-3,
            value_abs_tolerance=1e-2,
        )
        comparisons.append(
            {
                "microbatch_index": index,
                "match": comparison["ok"],
            "comparison": comparison,
                "reference": reference_signature,
                "candidate": candidate_signature,
            }
        )
    return comparisons


def _set_value_cache_identity(value: Any, stable_identity: tuple[Any, ...] | None) -> Any:
    if not isinstance(stable_identity, tuple):
        return value
    with contextlib.suppress(Exception):
        setattr(value, "_ggufusion_stable_cache_identity", stable_identity)
    with contextlib.suppress(Exception):
        setattr(value, "_ggufusion_attention_context_cache_identity", ("stable", stable_identity))
    return value


def _make_synthetic_denoise_inputs(
    diffusion_model: Any,
    *,
    width: int,
    height: int,
    frames: int,
    audio_tokens: int,
    text_tokens: int,
    seed: int,
    device: str | torch.device,
) -> dict[str, Any]:
    if frames < 1 or height % 32 != 0 or width % 32 != 0:
        raise ValueError("frames must be >= 1 and width/height must be divisible by 32")
    latent_frames = ((frames - 1) // 8) + 1
    latent_height = height // 32
    latent_width = width // 32
    dtype = diffusion_model.dtype
    generator = torch.Generator(device="cpu").manual_seed(seed)
    video = torch.randn(
        1,
        int(diffusion_model.in_channels),
        latent_frames,
        latent_height,
        latent_width,
        generator=generator,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    audio = torch.randn(
        1,
        int(diffusion_model.num_audio_channels),
        audio_tokens,
        int(diffusion_model.audio_frequency_bins),
        generator=generator,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    context = torch.randn(
        1,
        text_tokens,
        int(diffusion_model.cross_attention_dim) + int(diffusion_model.audio_cross_attention_dim),
        generator=generator,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    context = _set_value_cache_identity(
        context,
        (
            "synthetic_denoise_context",
            int(seed),
            int(width),
            int(height),
            int(frames),
            int(audio_tokens),
            int(text_tokens),
        ),
    )
    timestep = torch.full((1,), 0.75, dtype=torch.float32, device=device)
    return {
        "x": [video, audio],
        "timestep": timestep,
        "context": context,
        "attention_mask": None,
        "frame_rate": 12,
        "transformer_options": {},
    }


class LtxSulphurSyntheticDenoise(nn.Module):
    def __init__(
        self,
        *,
        comfy_root: Path,
        unet: str,
        width: int,
        height: int,
        frames: int,
        audio_tokens: int,
        text_tokens: int,
        seed: int,
        load_on_cpu: bool,
        input_device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        nodes = _setup_comfy(comfy_root, load_on_cpu=load_on_cpu)
        loader_cls = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUFAdvanced"]
        self.model_patcher = loader_cls().load_unet(
            unet,
            dequant_dtype="default",
            patch_dtype="default",
            patch_on_device=False,
        )[0]
        self.diffusion_model = self.model_patcher.model.diffusion_model
        requested_device = input_device or os.environ.get("GGUFUSION_INPUT_DEVICE")
        if requested_device is not None:
            device = torch.device(requested_device)
        elif torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")
        self.inputs = _make_synthetic_denoise_inputs(
            self.diffusion_model,
            width=width,
            height=height,
            frames=frames,
            audio_tokens=audio_tokens,
            text_tokens=text_tokens,
            seed=seed,
            device=device,
        )
        self.input_summary = _summarize_value(self.inputs)

    def forward(self) -> Any:
        return self.forward_with_inputs(self.inputs)

    def forward_with_inputs(self, inputs: dict[str, Any]) -> Any:
        return self.diffusion_model(
            inputs["x"],
            inputs["timestep"],
            inputs["context"],
            attention_mask=inputs["attention_mask"],
            frame_rate=inputs["frame_rate"],
            transformer_options=inputs["transformer_options"],
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a synthetic one-step LTX/Sulphur GGUF denoiser forward.")
    parser.add_argument("--comfy-root", type=Path, default=DEFAULT_COMFY_ROOT)
    parser.add_argument("--unet", default="sulphur_dev-Q4_K_M.gguf")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--audio-tokens", type=int, default=1)
    parser.add_argument("--text-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260525)
    parser.add_argument("--cuda-initial-load", action="store_true")
    parser.add_argument("--grad-context", choices=["no_grad", "inference_mode", "none"], default="no_grad")
    parser.add_argument("--mode", choices=["single", "placed-single", "split", "pipeline"], default="single")
    parser.add_argument(
        "--placement-order",
        choices=["forward", "end-on-input"],
        default="forward",
        help="For split/pipeline mode, optionally place the final transformer segment back on the input device.",
    )
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--measure-runs", type=int, default=1)
    parser.add_argument("--microbatches", type=int, default=2)
    parser.add_argument("--min-pipeline-speedup", type=float, default=1.05)
    parser.add_argument("--output-signature-values", type=int, default=32)
    parser.add_argument("--device-budget-bytes", help="Comma-separated per-device memory budgets for split mode.")
    parser.add_argument(
        "--split-cache-move-scope",
        choices=["all", "kwargs", "none"],
        default="kwargs",
        help="run_forward_split cache scope for split mode.",
    )
    parser.add_argument(
        "--split-cache-max-entries",
        type=int,
        help="Optional run_forward_split cache entry cap for split mode.",
    )
    parser.add_argument(
        "--split-cache-admission-policy",
        choices=["always", "reuse-only"],
        default="always",
        help="run_forward_split/run_pipeline_split cache admission policy.",
    )
    parser.add_argument(
        "--split-transfer-non-blocking",
        action="store_true",
        help="Use non_blocking=True for cross-device split transfers when supported.",
    )
    parser.add_argument(
        "--pipeline-max-inflight-microbatches",
        type=int,
        help="Optional in-flight microbatch limit for run_pipeline_split queue backpressure.",
    )
    parser.add_argument("--output", type=Path)
    return parser


def _parse_budget_list(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _swap_two_device_plan(plan: PlacementPlan, *, strategy_suffix: str) -> PlacementPlan:
    return swap_two_device_plan(plan, strategy_suffix=strategy_suffix)


def _single_device_plan(scan: Any, topology: Any) -> PlacementPlan:
    if not topology.devices:
        raise ValueError("topology has no devices")
    device = topology.devices[0]
    blocks = [
        PlacementBlock(
            group_index=block.index,
            tensor_count=1,
            planned_bytes=block.parameter_bytes,
            device=device.logical,
        )
        for block in blocks_from_module_scan(scan)
    ]
    planned_bytes = sum(block.planned_bytes for block in blocks)
    budget_bytes = device.free_memory_bytes or device.total_memory_bytes or 0
    feasible = planned_bytes <= budget_bytes
    return PlacementPlan(
        schema="ggufusion.placement_plan.v1",
        strategy="runtime_block_single_device_v1",
        feasible=feasible,
        reason="ok" if feasible else "planned bytes exceed device budget",
        devices=[
            PlacementDevice(
                logical=device.logical,
                budget_bytes=budget_bytes,
                planned_bytes=planned_bytes,
                block_count=len(blocks),
            )
        ],
        blocks=blocks,
        boundary_count=0,
        boundary_bytes_estimate=0,
    )


def _build_split_plan(args: argparse.Namespace, scan: Any, topology: Any) -> PlacementPlan:
    plan = plan_blocks_capacity_balanced(
        blocks_from_module_scan(scan),
        topology,
        device_budget_bytes=_parse_budget_list(args.device_budget_bytes),
    )
    if args.placement_order == "end-on-input":
        plan = _swap_two_device_plan(plan, strategy_suffix="end_on_input_v1")
    return plan


def _pipeline_speedup_payload(
    *,
    serial_measurements: list[dict[str, Any]],
    pipeline_measurements: list[dict[str, Any]],
    min_speedup: float,
) -> dict[str, Any]:
    serial_values = [float(item["elapsed_ms"]) for item in serial_measurements]
    pipeline_values = [float(item["elapsed_ms"]) for item in pipeline_measurements]
    serial_mean = _mean(serial_values)
    pipeline_mean = _mean(pipeline_values)
    speedup = serial_mean / pipeline_mean if pipeline_mean > 0 else None
    return {
        "schema": "ggufusion.ltx_pipeline_timing.v1",
        "serial_elapsed_ms_mean": serial_mean,
        "pipeline_elapsed_ms_mean": pipeline_mean,
        "speedup_ratio": speedup,
        "min_speedup_ratio": min_speedup,
        "speedup_supported": speedup is not None and speedup >= min_speedup,
        "serial_measurements": serial_measurements,
        "pipeline_measurements": pipeline_measurements,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmup_runs < 0 or args.measure_runs < 1:
        raise ValueError("--warmup-runs must be >= 0 and --measure-runs must be >= 1")
    if args.microbatches < 1:
        raise ValueError("--microbatches must be >= 1")
    if args.split_cache_max_entries is not None and args.split_cache_max_entries <= 0:
        raise ValueError("--split-cache-max-entries must be >= 1")
    if args.pipeline_max_inflight_microbatches is not None and args.pipeline_max_inflight_microbatches <= 0:
        raise ValueError("--pipeline-max-inflight-microbatches must be >= 1")
    torch.manual_seed(args.seed)
    stage = "build_model"
    model = None
    scan = None
    memory_after_load: dict[str, Any] | None = None
    memory_before_forward: dict[str, Any] | None = None
    try:
        model = LtxSulphurSyntheticDenoise(
            comfy_root=args.comfy_root,
            unet=args.unet,
            width=args.width,
            height=args.height,
            frames=args.frames,
            audio_tokens=args.audio_tokens,
            text_tokens=args.text_tokens,
            seed=args.seed,
            load_on_cpu=not args.cuda_initial_load,
        )
        stage = "scan_model"
        scan = scan_model_modules(model.diffusion_model, block_patterns=[DEFAULT_BLOCK_PATTERN], module_limit=160)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            _reset_cuda_peak_stats()
        memory_after_load = _cuda_memory_snapshot()

        stage = "forward"
        topology = None
        plan = None
        if args.mode in {"placed-single", "split", "pipeline"}:
            topology = capture_topology()
            if args.mode == "placed-single":
                plan = _single_device_plan(scan, topology)
            else:
                plan = _build_split_plan(args, scan, topology)
        memory_before_forward = _cuda_memory_snapshot()
        measurements = []
        warmups = []
        output = None
        run_payload = None
        pipeline_payload = None
        if args.mode == "pipeline":
            if plan is None or topology is None:
                raise ValueError("pipeline placement was not initialized")
            base_inputs = model.inputs
            pipeline_input_batch = [
                _clone_for_rerun(base_inputs)
                for _index in range(args.microbatches)
            ]
            serial_outputs = None
            pipeline_outputs = None
            serial_runs = None
            pipeline_run = None
            serial_measurements = []
            pipeline_measurements = []
            output_comparisons = []
            _place_pipeline_blocks(model.diffusion_model, scan, plan)
            for run_index in range(args.warmup_runs + args.measure_runs):
                stage = f"pipeline_run_{run_index}"
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                with _grad_context(args.grad_context):
                    serial_started = time.perf_counter()
                    current_serial_outputs = []
                    current_serial_runs = []
                    for microbatch_input in pipeline_input_batch:
                        single_outputs, single_run, _single_elapsed_ms = _run_ltx_pipeline_forward(
                            model.diffusion_model,
                            scan,
                            plan,
                            [_clone_for_rerun(microbatch_input)],
                            call_context_factory=_grad_context_factory(args.grad_context),
                            split_cache_admission_policy=args.split_cache_admission_policy,
                            split_transfer_non_blocking=args.split_transfer_non_blocking,
                            pipeline_max_inflight_microbatches=args.pipeline_max_inflight_microbatches,
                            move_modules=False,
                        )
                        current_serial_outputs.append(single_outputs[0])
                        current_serial_runs.append(single_run)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    serial_elapsed_ms = (time.perf_counter() - serial_started) * 1000.0

                    current_pipeline_outputs, current_pipeline_run, pipeline_elapsed_ms = _run_ltx_pipeline_forward(
                        model.diffusion_model,
                        scan,
                        plan,
                        [_clone_for_rerun(item) for item in pipeline_input_batch],
                        call_context_factory=_grad_context_factory(args.grad_context),
                        split_cache_admission_policy=args.split_cache_admission_policy,
                        split_transfer_non_blocking=args.split_transfer_non_blocking,
                        pipeline_max_inflight_microbatches=args.pipeline_max_inflight_microbatches,
                        move_modules=False,
                    )
                serial_item = {
                    "run_index": run_index,
                    "elapsed_ms": serial_elapsed_ms,
                    "output_devices": [
                        _summarize_value(item)
                        for item in current_serial_outputs
                    ],
                    "runs": [run.to_json() for run in current_serial_runs],
                }
                pipeline_item = {
                    "run_index": run_index,
                    "elapsed_ms": pipeline_elapsed_ms,
                    "run": current_pipeline_run.to_json(),
                }
                if run_index < args.warmup_runs:
                    warmups.append({"serial": serial_item, "pipeline": pipeline_item})
                    if run_index == args.warmup_runs - 1 and torch.cuda.is_available():
                        _reset_cuda_peak_stats()
                else:
                    serial_measurements.append(serial_item)
                    pipeline_measurements.append(pipeline_item)
                    serial_outputs = current_serial_outputs
                    serial_runs = current_serial_runs
                    pipeline_outputs = current_pipeline_outputs
                    pipeline_run = current_pipeline_run
                    output_comparisons = _compare_output_signatures(
                        current_serial_outputs,
                        current_pipeline_outputs,
                        max_values=args.output_signature_values,
                    )
            if pipeline_outputs is None or pipeline_run is None:
                raise ValueError("pipeline forward did not produce output")
            output = pipeline_outputs[-1]
            run_payload = pipeline_run.to_json()
            timing_payload = _pipeline_speedup_payload(
                serial_measurements=serial_measurements,
                pipeline_measurements=pipeline_measurements,
                min_speedup=args.min_pipeline_speedup,
            )
            signature_match = bool(output_comparisons) and all(item["match"] for item in output_comparisons)
            overlap_detected = _pipeline_overlap_detected(pipeline_run)
            pipeline_payload = {
                "topology": topology.to_json(),
                "placement": plan.to_json(),
                "serial_baseline": {
                    "schema": "ggufusion.ltx_pipeline_serial_baseline.v1",
                    "microbatch_count": args.microbatches,
                    "last_runs": None if serial_runs is None else [run.to_json() for run in serial_runs],
                    "last_outputs": None if serial_outputs is None else [_summarize_value(item) for item in serial_outputs],
                },
                "timing": timing_payload,
                "run": run_payload,
                "output_comparisons": output_comparisons,
                "requirements": {
                    "signature_match": signature_match,
                    "pipeline_overlap_detected": overlap_detected,
                    "speedup_supported": timing_payload["speedup_supported"],
                },
            }
            measurements = pipeline_measurements
        else:
            for run_index in range(args.warmup_runs + args.measure_runs):
                stage = f"forward_run_{run_index}"
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                started = time.perf_counter()
                with _grad_context(args.grad_context):
                    if args.mode == "single":
                        output = model.forward()
                        current_run_payload = None
                    else:
                        if plan is None or topology is None:
                            raise ValueError("split placement was not initialized")
                        output, run = run_forward_split(
                            model.diffusion_model,
                            scan,
                            plan,
                            model.forward,
                            move_value=_to_device,
                            move_modules=True,
                            cache_move_scope=args.split_cache_move_scope,
                            cache_max_entries=args.split_cache_max_entries,
                            cache_admission_policy=args.split_cache_admission_policy,
                            transfer_non_blocking=args.split_transfer_non_blocking,
                        )
                        current_run_payload = run.to_json()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                item = {"run_index": run_index, "elapsed_ms": elapsed_ms, "run": current_run_payload}
                if run_index < args.warmup_runs:
                    warmups.append(item)
                    if run_index == args.warmup_runs - 1 and torch.cuda.is_available():
                        _reset_cuda_peak_stats()
                else:
                    measurements.append(item)
                    run_payload = current_run_payload
        if output is None:
            raise ValueError("forward did not produce output")
        split_payload = None
        if topology is not None and plan is not None and args.mode != "pipeline":
            split_payload = {
                "topology": topology.to_json(),
                "placement": plan.to_json(),
                "run": run_payload,
            }
        elapsed_ms = float(measurements[-1]["elapsed_ms"])

        payload = {
            "schema": "ggufusion.ltx_sulphur_synthetic_forward.v1",
            "ok": True,
            "mode": args.mode,
            "elapsed_ms": elapsed_ms,
            "params": {
                "width": args.width,
                "height": args.height,
                "frames": args.frames,
                "audio_tokens": args.audio_tokens,
                "text_tokens": args.text_tokens,
                "unet": args.unet,
                "grad_context": args.grad_context,
                "cuda_initial_load": args.cuda_initial_load,
                "placement_order": args.placement_order,
                "warmup_runs": args.warmup_runs,
                "measure_runs": args.measure_runs,
                "microbatches": args.microbatches,
                "split_cache_move_scope": args.split_cache_move_scope,
                "split_cache_max_entries": args.split_cache_max_entries,
                "split_cache_admission_policy": args.split_cache_admission_policy,
                "split_transfer_non_blocking": args.split_transfer_non_blocking,
                "pipeline_max_inflight_microbatches": args.pipeline_max_inflight_microbatches,
                "min_pipeline_speedup": args.min_pipeline_speedup,
                "output_signature_values": args.output_signature_values,
            },
            "input": model.input_summary,
            "module_scan": scan.to_json(),
            "output": _summarize_value(output),
            "warmups": warmups,
            "measurements": measurements,
            "split": split_payload,
            "pipeline": pipeline_payload,
            "cuda_memory": {
                "after_load": memory_after_load,
                "before_forward": memory_before_forward,
                "after_forward": _cuda_memory_snapshot(),
            },
        }
    except Exception as exc:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        payload = {
            "schema": "ggufusion.ltx_sulphur_synthetic_forward.v1",
            "ok": False,
            "mode": args.mode,
            "failed_stage": stage,
            "error_type": exc.__class__.__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "params": {
                "width": args.width,
                "height": args.height,
                "frames": args.frames,
                "audio_tokens": args.audio_tokens,
                "text_tokens": args.text_tokens,
                "unet": args.unet,
                "grad_context": args.grad_context,
                "cuda_initial_load": args.cuda_initial_load,
                "placement_order": args.placement_order,
                "warmup_runs": args.warmup_runs,
                "measure_runs": args.measure_runs,
                "microbatches": args.microbatches,
                "split_cache_move_scope": args.split_cache_move_scope,
                "split_cache_max_entries": args.split_cache_max_entries,
                "split_cache_admission_policy": args.split_cache_admission_policy,
                "split_transfer_non_blocking": args.split_transfer_non_blocking,
                "pipeline_max_inflight_microbatches": args.pipeline_max_inflight_microbatches,
                "min_pipeline_speedup": args.min_pipeline_speedup,
                "output_signature_values": args.output_signature_values,
            },
            "input": None if model is None else model.input_summary,
            "module_scan": None if scan is None else scan.to_json(),
            "cuda_memory": {
                "after_load": memory_after_load,
                "before_forward": memory_before_forward,
                "on_error": _cuda_memory_snapshot(),
            },
        }
        if args.output:
            _write_json(args.output, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 1
    if args.output:
        _write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
