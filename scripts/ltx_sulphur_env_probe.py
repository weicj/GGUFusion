#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


DEFAULT_COMFY_ROOT = Path(os.environ.get("LTX_SULPHUR_COMFY_ROOT", "ComfyUI"))
DEFAULT_PYTHON = Path(os.environ.get("LTX_SULPHUR_PYTHON", sys.executable))


@dataclass(frozen=True)
class RequiredFile:
    key: str
    role: str
    candidates: tuple[str, ...]
    size_required: bool = True


REQUIRED_FILES = [
    RequiredFile(
        key="gguf_denoiser",
        role="Sulphur/LTX GGUF denoiser loaded by UnetLoaderGGUFAdvanced",
        candidates=("models/unet/sulphur_dev-Q4_K_M.gguf",),
    ),
    RequiredFile(
        key="distilled_lora",
        role="LTX model-only LoRA used by the old benchmark path",
        candidates=("models/loras/ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors",),
    ),
    RequiredFile(
        key="text_encoder",
        role="Gemma text encoder for LTXAVTextEncoderLoader",
        candidates=("models/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",),
    ),
    RequiredFile(
        key="text_connector",
        role="LTX text embedding connector checkpoint",
        candidates=(
            "models/checkpoints/ltx-2.3-22b-dev_embeddings_connectors.safetensors",
            "models/text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors",
        ),
    ),
    RequiredFile(
        key="audio_vae",
        role="LTX audio VAE checkpoint",
        candidates=(
            "models/checkpoints/ltx-2.3-22b-dev_audio_vae.safetensors",
            "models/vae/ltx-2.3-22b-dev_audio_vae.safetensors",
        ),
    ),
    RequiredFile(
        key="video_vae",
        role="Video VAE used after denoise",
        candidates=(
            "models/vae/taeltx2_3.safetensors",
            "models/vae/ltx-2.3-22b-dev_video_vae.safetensors",
        ),
    ),
]


CORE_NODE_CLASSES = [
    "UnetLoaderGGUFAdvanced",
    "LoraLoaderModelOnly",
    "LTXAVTextEncoderLoader",
    "CLIPTextEncode",
    "LTXVConditioning",
    "EmptyLTXVLatentVideo",
    "LTXVAudioVAELoader",
    "LTXVEmptyLatentAudio",
    "LTXVConcatAVLatent",
    "LTXVScheduler",
    "CFGGuider",
    "KSamplerSelect",
    "RandomNoise",
    "SamplerCustomAdvanced",
    "LTXVSeparateAVLatent",
    "VAELoader",
    "VAEDecodeTiled",
]


BRIDGE_NODE_CLASSES = [
    "SulphurSaveConditioning",
    "SulphurLoadConditioning",
    "SulphurSaveLatentFile",
    "SulphurLoadLatentFile",
]


def _path_status(path: Path) -> dict[str, Any]:
    exists = path.exists()
    status: dict[str, Any] = {
        "path": str(path),
        "exists": exists,
        "is_file": path.is_file() if exists else False,
        "is_dir": path.is_dir() if exists else False,
    }
    if exists and path.is_file():
        try:
            status["size_bytes"] = path.stat().st_size
        except OSError:
            status["size_bytes"] = None
    return status


def _check_required_file(root: Path, spec: RequiredFile) -> dict[str, Any]:
    candidates = []
    selected = None
    for relative in spec.candidates:
        path = root / relative
        status = _path_status(path)
        status["relative"] = relative
        candidates.append(status)
        if selected is None and status["exists"] and status["is_file"]:
            size = status.get("size_bytes")
            if not spec.size_required or (isinstance(size, int) and size > 0):
                selected = status
    return {
        "key": spec.key,
        "role": spec.role,
        "ok": selected is not None,
        "selected": selected,
        "candidates": candidates,
    }


def _scan_node_names(root: Path, names: list[str]) -> dict[str, Any]:
    if not root.exists():
        return {"source": "filesystem", "available": False, "matches": {}, "error": "comfy root missing"}
    matches = {name: [] for name in names}
    for path in root.rglob("*.py"):
        parts = set(path.parts)
        if "__pycache__" in parts or ".git" in parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name in names:
            if name in text:
                matches[name].append(str(path.relative_to(root)))
    return {
        "source": "filesystem",
        "available": True,
        "matches": matches,
        "found": sorted(name for name, paths in matches.items() if paths),
        "missing": sorted(name for name, paths in matches.items() if not paths),
    }


def _run_import_probe(root: Path, python_bin: Path, names: list[str], timeout: float) -> dict[str, Any]:
    if not root.exists() or not python_bin.exists():
        return {
            "source": "python_import",
            "available": False,
            "ok": False,
            "error": "comfy root or python binary missing",
        }
    code = r"""
import json
import asyncio
import inspect
import sys
from pathlib import Path

root = Path(sys.argv[1])
names = json.loads(sys.argv[2])
sys.path.insert(0, str(root))
sys.argv = [sys.argv[0], "--disable-auto-launch", "--preview-method", "none"]
payload = {"ok": False, "registered": [], "missing": names, "direct_imports": {}, "errors": []}
try:
    import nodes
    init_extra_nodes = getattr(nodes, "init_extra_nodes", None)
    if callable(init_extra_nodes):
        try:
            result = init_extra_nodes(init_custom_nodes=True)
        except TypeError:
            result = init_extra_nodes()
        if inspect.isawaitable(result):
            asyncio.run(result)
    mapping = getattr(nodes, "NODE_CLASS_MAPPINGS", {})
    payload["registered"] = sorted(name for name in names if name in mapping)
    payload["missing"] = sorted(name for name in names if name not in mapping)
except Exception as exc:
    payload["errors"].append("nodes import: " + repr(exc))

imports = {
    "comfy_extras.nodes_lt": ["EmptyLTXVLatentVideo", "LTXVConditioning"],
    "comfy_extras.nodes_lt_audio": ["LTXAVTextEncoderLoader", "LTXVAudioVAELoader", "LTXVEmptyLatentAudio"],
}
for module_name, module_names in imports.items():
    try:
        module = __import__(module_name, fromlist=module_names)
        payload["direct_imports"][module_name] = sorted(name for name in module_names if hasattr(module, name))
    except Exception as exc:
        payload["direct_imports"][module_name] = []
        payload["errors"].append(module_name + ": " + repr(exc))
payload["ok"] = not payload["missing"] and not payload["errors"]
print(json.dumps(payload, sort_keys=True))
"""
    try:
        completed = subprocess.run(
            [str(python_bin), "-c", code, str(root), json.dumps(names)],
            cwd=root,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "source": "python_import",
            "available": True,
            "ok": False,
            "error": f"import probe timed out after {timeout}s",
            "stdout": exc.stdout,
            "stderr": exc.stderr,
        }
    try:
        parsed = json.loads(completed.stdout.strip().splitlines()[-1]) if completed.stdout.strip() else {}
    except (IndexError, json.JSONDecodeError):
        parsed = {}
    return {
        "source": "python_import",
        "available": True,
        "ok": completed.returncode == 0 and bool(parsed.get("ok")),
        "returncode": completed.returncode,
        "payload": parsed,
        "stdout_tail": "\n".join(completed.stdout.splitlines()[-20:]),
        "stderr_tail": "\n".join(completed.stderr.splitlines()[-40:]),
    }


def _legacy_workflow_manifest() -> dict[str, Any]:
    return {
        "source": "earlier Sulphur workflow benchmarks",
        "full_workflow_nodes": CORE_NODE_CLASSES + ["CreateVideo", "SaveVideo"],
        "denoise_core_chain": [
            "UnetLoaderGGUFAdvanced",
            "LoraLoaderModelOnly",
            "CFGGuider",
            "SamplerCustomAdvanced",
        ],
        "factory_target": {
            "must_wrap": "one tiny continuous denoise step around the loaded GGUF denoiser",
            "must_not_do": "split one sample into temporal segments or multiple ComfyUI workers",
            "first_forward_output": "latent/model output that can continue to LTXVSeparateAVLatent and VAE decode",
        },
        "default_params": {
            "width": 512,
            "height": 288,
            "length": 121,
            "segment_length": 65,
            "fps": 12,
            "steps": 4,
            "cfg": 1.0,
            "sampler": "euler_ancestral_cfg_pp",
            "max_shift": 4.0,
            "base_shift": 1.5,
            "terminal": 0.1,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe a ComfyUI LTX/Sulphur environment for GGUFusion readiness.")
    parser.add_argument("--comfy-root", type=Path, default=DEFAULT_COMFY_ROOT)
    parser.add_argument("--python-bin", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--skip-import-probe", action="store_true")
    parser.add_argument("--import-timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.comfy_root
    python_bin = args.python_bin
    all_nodes = CORE_NODE_CLASSES + BRIDGE_NODE_CLASSES

    root_status = _path_status(root)
    python_status = _path_status(python_bin)
    source_status = {
        "main_py": _path_status(root / "main.py"),
        "nodes_py": _path_status(root / "nodes.py"),
        "comfy_package": _path_status(root / "comfy"),
        "custom_nodes": _path_status(root / "custom_nodes"),
    }
    required_files = [_check_required_file(root, spec) for spec in REQUIRED_FILES]
    model_files_ready = all(item["ok"] for item in required_files)
    source_ready = bool(
        root_status["exists"]
        and root_status["is_dir"]
        and source_status["main_py"]["exists"]
        and source_status["nodes_py"]["exists"]
        and source_status["comfy_package"]["exists"]
    )
    python_ready = bool(python_status["exists"] and python_status["is_file"])
    filesystem_nodes = _scan_node_names(root, all_nodes)
    import_probe = None if args.skip_import_probe else _run_import_probe(root, python_bin, all_nodes, args.import_timeout)
    filesystem_found = set(filesystem_nodes.get("found", [])) if filesystem_nodes.get("available") else set()
    missing_core_filesystem_nodes = sorted(name for name in CORE_NODE_CLASSES if name not in filesystem_found)
    missing_bridge_filesystem_nodes = sorted(name for name in BRIDGE_NODE_CLASSES if name not in filesystem_found)
    filesystem_core_ready = not missing_core_filesystem_nodes if filesystem_nodes.get("available") else False
    import_registered = set()
    if import_probe and isinstance(import_probe.get("payload"), dict):
        import_registered = set(import_probe["payload"].get("registered", []))
    missing_core_import_nodes = sorted(name for name in CORE_NODE_CLASSES if name not in import_registered)
    import_core_ready = bool(import_probe and import_probe.get("available") and not missing_core_import_nodes)

    blocked_reasons = []
    if not source_ready:
        blocked_reasons.append("ComfyUI source tree is incomplete or missing")
    if not python_ready:
        blocked_reasons.append("ComfyUI Python environment is missing")
    if not model_files_ready:
        missing_models = [item["key"] for item in required_files if not item["ok"]]
        blocked_reasons.append("missing required model files: " + ",".join(missing_models))
    if source_ready and not filesystem_core_ready:
        blocked_reasons.append("core node class names not found in source: " + ",".join(missing_core_filesystem_nodes))
    if source_ready and python_ready and import_probe is not None and not import_core_ready:
        blocked_reasons.append("core ComfyUI node import probe failed: " + ",".join(missing_core_import_nodes))

    payload: dict[str, Any] = {
        "schema": "ggufusion.ltx_sulphur_env_probe.v1",
        "ok": not blocked_reasons,
        "comfy_root": root_status,
        "python": python_status,
        "source": source_status,
        "required_files": required_files,
        "nodes": {
            "core": CORE_NODE_CLASSES,
            "bridge": BRIDGE_NODE_CLASSES,
            "filesystem": filesystem_nodes,
            "import_probe": import_probe,
            "missing_core_filesystem_nodes": missing_core_filesystem_nodes,
            "missing_bridge_filesystem_nodes": missing_bridge_filesystem_nodes,
            "missing_core_import_nodes": missing_core_import_nodes,
        },
        "readiness": {
            "source_ready": source_ready,
            "python_ready": python_ready,
            "model_files_ready": model_files_ready,
            "filesystem_nodes_ready": filesystem_core_ready,
            "import_nodes_ready": import_core_ready,
            "factory_ready": not blocked_reasons,
            "blocked_reasons": blocked_reasons,
        },
        "legacy_workflow": _legacy_workflow_manifest(),
        "example_target_layout": {
            "comfy_root": "ComfyUI",
            "python": sys.executable,
            "runs": "runs",
            "reason": "override these paths for your local ComfyUI/LTX environment",
        },
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
