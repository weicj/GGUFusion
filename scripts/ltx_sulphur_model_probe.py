#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any


DEFAULT_COMFY_ROOT = Path(os.environ.get("LTX_SULPHUR_COMFY_ROOT", "ComfyUI"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _setup_comfy(comfy_root: Path) -> Any:
    os.chdir(comfy_root)
    sys.path.insert(0, str(comfy_root))
    sys.argv = [
        sys.argv[0],
        "--base-directory",
        str(comfy_root),
        "--disable-auto-launch",
        "--preview-method",
        "none",
    ]
    import nodes  # type: ignore

    init_extra_nodes = getattr(nodes, "init_extra_nodes", None)
    if callable(init_extra_nodes):
        try:
            result = init_extra_nodes(init_custom_nodes=True)
        except TypeError:
            result = init_extra_nodes()
        if inspect.isawaitable(result):
            asyncio.run(result)
    return nodes


def _parameter_bytes(module: Any) -> tuple[int, int]:
    count = 0
    byte_count = 0
    parameters = getattr(module, "parameters", None)
    if not callable(parameters):
        return count, byte_count
    for param in parameters():
        numel = int(param.numel())
        count += numel
        byte_count += numel * int(param.element_size())
    return count, byte_count


def _module_names(module: Any, limit: int) -> list[dict[str, Any]]:
    named_modules = getattr(module, "named_modules", None)
    if not callable(named_modules):
        return []
    rows = []
    for index, (name, child) in enumerate(named_modules()):
        if index >= limit:
            break
        rows.append(
            {
                "name": name,
                "class_name": child.__class__.__name__,
                "child_count": len(getattr(child, "_modules", {}) or {}),
            }
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load and inspect the restored LTX/Sulphur GGUF denoiser.")
    parser.add_argument("--comfy-root", type=Path, default=DEFAULT_COMFY_ROOT)
    parser.add_argument("--unet", default="sulphur_dev-Q4_K_M.gguf")
    parser.add_argument("--dequant-dtype", default="default")
    parser.add_argument("--patch-dtype", default="default")
    parser.add_argument("--patch-on-device", action="store_true")
    parser.add_argument("--module-limit", type=int, default=80)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    nodes = _setup_comfy(args.comfy_root)

    loader_cls = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUFAdvanced"]
    model_patcher = loader_cls().load_unet(
        args.unet,
        dequant_dtype=args.dequant_dtype,
        patch_dtype=args.patch_dtype,
        patch_on_device=args.patch_on_device,
    )[0]
    base_model = model_patcher.model
    diffusion_model = base_model.diffusion_model
    param_count, param_bytes = _parameter_bytes(diffusion_model)

    transformer_blocks = getattr(diffusion_model, "transformer_blocks", None)
    block_count = len(transformer_blocks) if transformer_blocks is not None else None
    blocks = []
    if transformer_blocks is not None:
        for index, block in enumerate(transformer_blocks):
            block_params, block_bytes = _parameter_bytes(block)
            blocks.append(
                {
                    "index": index,
                    "class_name": block.__class__.__name__,
                    "parameter_count": block_params,
                    "parameter_bytes": block_bytes,
                }
            )

    payload = {
        "schema": "ggufusion.ltx_sulphur_model_probe.v1",
        "ok": True,
        "comfy_root": str(args.comfy_root),
        "unet": args.unet,
        "model_patcher_class": model_patcher.__class__.__name__,
        "load_device": str(getattr(model_patcher, "load_device", None)),
        "offload_device": str(getattr(model_patcher, "offload_device", None)),
        "base_model_class": base_model.__class__.__name__,
        "base_model_type": str(getattr(getattr(base_model, "model_type", None), "name", None)),
        "diffusion_model_class": diffusion_model.__class__.__name__,
        "diffusion_dtype": str(getattr(diffusion_model, "dtype", None)),
        "parameter_count": param_count,
        "parameter_bytes": param_bytes,
        "transformer_block_count": block_count,
        "transformer_blocks": blocks,
        "modules": _module_names(diffusion_model, args.module_limit),
    }
    if args.output:
        _write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
