#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_REMOTE_HOST = os.environ.get("GGUFUSION_REMOTE_HOST", "").strip()
DEFAULT_REMOTE_WORKSPACE = os.environ.get("GGUFUSION_REMOTE_WORKSPACE", "/tmp/ggufusion-workspace")
REMOTE_HOST = DEFAULT_REMOTE_HOST
REMOTE_WORKSPACE = Path(DEFAULT_REMOTE_WORKSPACE)
REMOTE_SCRIPT = REMOTE_WORKSPACE / "scripts" / "run_sulphur_workflow_ab.py"
WORKER_ENV_PASSTHROUGH = (
    "GGUFUSION_PATCHED_LORA_BYPASS_COMPARE",
    "GGUFUSION_PATCHED_LORA_BYPASS_COMPARE_MAX_CALLS",
    "GGUFUSION_PATCHED_LORA_BYPASS_COMPUTE_DTYPE",
    "GGUFUSION_PATCHED_LORA_BYPASS_CHUNK_ROWS",
    "GGUFUSION_PATCHED_LORA_BYPASS_DELTA_MODE",
)
DEFAULT_REMOTE_COMFY_ROOT = os.environ.get("GGUFUSION_REMOTE_COMFY_ROOT", "/opt/ComfyUI")
DEFAULT_REMOTE_ARTIFACTS_ROOT = os.environ.get("GGUFUSION_REMOTE_ARTIFACTS_ROOT", "/tmp/ggufusion-artifacts")
DEFAULT_REMOTE_RUNTIME_ROOT = os.environ.get("GGUFUSION_REMOTE_RUNTIME_ROOT", "/opt/ggufusion-comfy-runtime")
REMOTE_COMFY_ROOT = Path(DEFAULT_REMOTE_COMFY_ROOT)
REMOTE_CONTROL_PYTHON = Path(os.environ.get("GGUFUSION_REMOTE_CONTROL_PYTHON", "/usr/bin/python3"))
DEFAULT_LEGACY_REMOTE_WORKER_PYTHON = os.environ.get(
    "GGUFUSION_LEGACY_REMOTE_WORKER_PYTHON",
    str(Path(DEFAULT_REMOTE_COMFY_ROOT) / ".venv" / "bin" / "python"),
)
LEGACY_REMOTE_WORKER_PYTHON = Path(DEFAULT_LEGACY_REMOTE_WORKER_PYTHON)
REMOTE_ARTIFACTS = Path(DEFAULT_REMOTE_ARTIFACTS_ROOT)
OUTPUT_DIR = REMOTE_COMFY_ROOT / "output"
PRESET_SM75_CORE = "ggufusion-sm75-core"
PRESET_CORE_FP16_PATCH0 = "ggufusion-core-fp16-patch0"
REMOTE_STABLE_WORKER_RUNTIME_ROOT = Path(DEFAULT_REMOTE_RUNTIME_ROOT)
REMOTE_STABLE_WORKER_PYTHON = REMOTE_STABLE_WORKER_RUNTIME_ROOT / ".venv" / "bin" / "python"
REMOTE_WORKER_RUNTIME_MANIFEST = REMOTE_STABLE_WORKER_RUNTIME_ROOT / "ggufusion_comfy_runtime_manifest.json"
REMOTE_WORKER_RUNTIME_REQUIREMENTS = REMOTE_COMFY_ROOT / "requirements.txt"
REMOTE_WORKER_RUNTIME_PIP_INDEX = os.environ.get("GGUFUSION_REMOTE_WORKER_PIP_INDEX", "https://pypi.org/simple")
DEFAULT_REMOTE_LAUNCH_MODE = "auto"
DEFAULT_REMOTE_PREFLIGHT_POLICY = "auto"
DEFAULT_REMOTE_PREFLIGHT_MIN_TOTAL_RAM_NO_SWAP_GIB = 18.0
DEFAULT_REMOTE_PREFLIGHT_MIN_AVAILABLE_RAM_MIB = 0
DEFAULT_REMOTE_PREFLIGHT_MIN_CGROUP_RAM_GIB = 18.0
DEFAULT_LOCAL_MODEL_ASSET_SEARCH_ROOTS = tuple(
    Path(path)
    for path in os.environ.get("GGUFUSION_LOCAL_MODEL_PATHS", "~/models").split(os.pathsep)
    if path
)

CANONICAL_3080TI_M_GPU = int(os.environ.get("GGUFUSION_SM86_GPU", "0"))
CANONICAL_2080TI_GPU = int(os.environ.get("GGUFUSION_SM75_GPU", "1"))
DEFAULT_CUDA_ARCH_OVERRIDES = f"{CANONICAL_3080TI_M_GPU}:8.6,{CANONICAL_2080TI_GPU}:7.5"


def _default_remote_worker_python_globs(
    remote_runtime_root: str | Path,
    remote_comfy_root: str | Path,
) -> tuple[str, ...]:
    runtime_root = Path(str(remote_runtime_root))
    comfy_root = Path(str(remote_comfy_root))
    runtime_parent = runtime_root.parent
    runtime_name = runtime_root.name or "ggufusion-comfy-runtime"
    extra_globs_raw = os.environ.get("GGUFUSION_REMOTE_WORKER_PYTHON_GLOBS", "")
    extra_globs = tuple(item.strip() for item in extra_globs_raw.split(os.pathsep) if item.strip())
    return (
        str(runtime_root / ".venv" / "bin" / "python"),
        str(runtime_parent / f"{runtime_name}-*" / ".venv" / "bin" / "python"),
        str(comfy_root / ".venv" / "bin" / "python"),
        *extra_globs,
    )


DEFAULT_REMOTE_WORKER_PYTHON_GLOBS = _default_remote_worker_python_globs(
    DEFAULT_REMOTE_RUNTIME_ROOT,
    DEFAULT_REMOTE_COMFY_ROOT,
)
REMOTE_WORKER_PYTHON_GLOBS = DEFAULT_REMOTE_WORKER_PYTHON_GLOBS
REMOTE_WORKER_PYTHON_PROBE = "import importlib; importlib.import_module('main')"
REMOTE_DONOR_PYTHON_PROBE = "import importlib; importlib.import_module('torch'); import pip"


DEFAULT_PROMPT = (
    "A cinematic handheld shot of a small glass greenhouse at sunrise, "
    "dew on leaves, warm light moving through mist, realistic motion, "
    "natural camera drift, detailed plants, soft shadows."
)

DEFAULT_NEGATIVE = (
    "low quality, blurry, distorted, flicker, watermark, text, logo, "
    "bad anatomy, broken motion, artifacts"
)

LTX_VIDEO_SPATIAL_ALIGNMENT = 32
LTX_VIDEO_SPATIAL_MIN = 64

HOOK_BRIDGE_MARKER_PREFIX = "# GGUFusion env-controlled hook bridge"
HOOK_BRIDGE_MARKER = "# GGUFusion env-controlled hook bridge v40"
HOOK_BRIDGE_MODULE_NAME = "ggufusion_comfy_hook_bridge"
HOOK_BRIDGE_FILENAME = f"{HOOK_BRIDGE_MODULE_NAME}.py"
COMFY_ENTRYPOINT_BOOTSTRAP = (
    "import runpy, sys; "
    "sys.argv=['main.py', *sys.argv[1:]]; "
    "import comfy.options as _ggufusion_comfy_options; "
    "_ggufusion_comfy_options.enable_args_parsing(); "
    "import comfy.cli_args as _ggufusion_comfy_cli_args; "
    f"import {HOOK_BRIDGE_MODULE_NAME} as _ggufusion_hook_bridge; "
    "runpy.run_path('main.py', run_name='__main__')"
)


def sh(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def _arg_was_provided(argv: list[str], option: str) -> bool:
    return option in argv or any(item.startswith(option + "=") for item in argv)


def _collect_provided_options(argv: list[str]) -> set[str]:
    provided: set[str] = set()
    for item in argv:
        text = str(item).strip()
        if not text.startswith("--"):
            continue
        provided.add(text.split("=", 1)[0])
    return provided


def _parse_optional_bool_flag(value: str) -> bool | None:
    normalized = str(value).strip().lower()
    if normalized == "auto":
        return None
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "--ltx-execution-graph-dynamic must be auto, true/false, 1/0, yes/no, or on/off"
    )


def apply_remote_path_overrides(args: argparse.Namespace) -> None:
    global REMOTE_HOST
    global REMOTE_WORKSPACE
    global REMOTE_SCRIPT
    global REMOTE_COMFY_ROOT
    global LEGACY_REMOTE_WORKER_PYTHON
    global REMOTE_ARTIFACTS
    global OUTPUT_DIR
    global REMOTE_STABLE_WORKER_RUNTIME_ROOT
    global REMOTE_STABLE_WORKER_PYTHON
    global REMOTE_WORKER_RUNTIME_MANIFEST
    global REMOTE_WORKER_RUNTIME_REQUIREMENTS
    global REMOTE_WORKER_PYTHON_GLOBS

    remote_host = str(getattr(args, "remote_host", "") or DEFAULT_REMOTE_HOST).strip()
    remote_workspace = str(getattr(args, "remote_workspace", "") or DEFAULT_REMOTE_WORKSPACE).strip()
    remote_comfy_root = str(getattr(args, "remote_comfy_root", "") or DEFAULT_REMOTE_COMFY_ROOT)
    remote_runtime_root = str(getattr(args, "remote_runtime_root", "") or DEFAULT_REMOTE_RUNTIME_ROOT)
    remote_artifacts_root = str(getattr(args, "remote_artifacts_root", "") or DEFAULT_REMOTE_ARTIFACTS_ROOT)

    REMOTE_HOST = remote_host
    REMOTE_WORKSPACE = Path(remote_workspace)
    REMOTE_SCRIPT = REMOTE_WORKSPACE / "scripts" / "run_sulphur_workflow_ab.py"
    REMOTE_COMFY_ROOT = Path(remote_comfy_root)
    LEGACY_REMOTE_WORKER_PYTHON = REMOTE_COMFY_ROOT / ".venv" / "bin" / "python"
    REMOTE_ARTIFACTS = Path(remote_artifacts_root)
    OUTPUT_DIR = REMOTE_COMFY_ROOT / "output"

    REMOTE_STABLE_WORKER_RUNTIME_ROOT = Path(remote_runtime_root)
    REMOTE_STABLE_WORKER_PYTHON = REMOTE_STABLE_WORKER_RUNTIME_ROOT / ".venv" / "bin" / "python"
    REMOTE_WORKER_RUNTIME_MANIFEST = REMOTE_STABLE_WORKER_RUNTIME_ROOT / "ggufusion_comfy_runtime_manifest.json"
    REMOTE_WORKER_RUNTIME_REQUIREMENTS = REMOTE_COMFY_ROOT / "requirements.txt"
    REMOTE_WORKER_PYTHON_GLOBS = _default_remote_worker_python_globs(
        REMOTE_STABLE_WORKER_RUNTIME_ROOT,
        REMOTE_COMFY_ROOT,
    )


def run_local(cmd: list[str | Path], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(part) for part in cmd], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=check)


def configured_remote_host() -> str:
    if REMOTE_HOST:
        return REMOTE_HOST
    raise RuntimeError(
        "remote host is not configured; pass --remote-host or set GGUFUSION_REMOTE_HOST before launching remote work"
    )


def running_on_remote_host() -> bool:
    return REMOTE_COMFY_ROOT.exists()


def run_remote(cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    if running_on_remote_host():
        return run_local(["bash", "-lc", cmd], check=check)
    return run_local(["ssh", configured_remote_host(), cmd], check=check)


def apply_worker_env_passthrough(env: dict[str, str], names: tuple[str, ...] | list[str]) -> None:
    for name in names:
        raw_value = os.environ.get(name)
        if raw_value is None:
            continue
        value = str(raw_value).strip()
        if not value:
            continue
        env[name] = value


def worker_env_passthrough_values(names: tuple[str, ...] | list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    apply_worker_env_passthrough(values, names)
    return values


class RemotePreflightError(RuntimeError):
    def __init__(self, message: str, *, diagnostics: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def _read_text_file(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _mib_from_kib(value: int | None) -> int | None:
    if value is None:
        return None
    return int(value // 1024)


def _mib_from_bytes(value: int | None) -> int | None:
    if value is None:
        return None
    return int(value // (1024 * 1024))


def _mib_from_gib(value: float | int) -> int:
    return int(float(value) * 1024.0)


def _parse_proc_meminfo() -> dict[str, int]:
    text = _read_text_file(Path("/proc/meminfo"))
    if not text:
        return {}
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        number_text = rest.strip().split(" ", 1)[0].strip()
        if not number_text.isdigit():
            continue
        values[key.strip()] = int(number_text)
    return values


def _current_memory_cgroup() -> tuple[str | None, str | None]:
    text = _read_text_file(Path("/proc/self/cgroup"))
    if not text:
        return None, None
    for line in text.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, relpath = parts
        if hierarchy == "0":
            return "v2", relpath or "/"
        controller_names = [item.strip() for item in controllers.split(",") if item.strip()]
        if "memory" in controller_names:
            return "v1", relpath or "/"
    return None, None


def _read_cgroup_bytes(path: Path) -> int | None:
    text = _read_text_file(path)
    if text is None:
        return None
    value = text.strip()
    if not value or value == "max" or not value.isdigit():
        return None
    return int(value)


def capture_remote_memory_snapshot() -> dict[str, Any]:
    meminfo = _parse_proc_meminfo()
    cgroup_version, cgroup_relpath = _current_memory_cgroup()
    snapshot: dict[str, Any] = {
        "mem_total_mib": _mib_from_kib(meminfo.get("MemTotal")),
        "mem_available_mib": _mib_from_kib(meminfo.get("MemAvailable")),
        "swap_total_mib": _mib_from_kib(meminfo.get("SwapTotal")),
        "swap_free_mib": _mib_from_kib(meminfo.get("SwapFree")),
        "cgroup_version": cgroup_version,
        "cgroup_path": cgroup_relpath,
    }
    if cgroup_version not in {"v1", "v2"} or cgroup_relpath is None:
        return snapshot
    cgroup_root = Path("/sys/fs/cgroup") if cgroup_version == "v2" else Path("/sys/fs/cgroup/memory")
    relpath = cgroup_relpath.lstrip("/")
    cgroup_dir = cgroup_root / relpath if relpath else cgroup_root
    current_name = "memory.current" if cgroup_version == "v2" else "memory.usage_in_bytes"
    max_name = "memory.max" if cgroup_version == "v2" else "memory.limit_in_bytes"
    current_bytes = _read_cgroup_bytes(cgroup_dir / current_name)
    max_bytes = _read_cgroup_bytes(cgroup_dir / max_name)
    snapshot.update(
        {
            "cgroup_dir": str(cgroup_dir),
            "cgroup_memory_current_mib": _mib_from_bytes(current_bytes),
            "cgroup_memory_max_mib": _mib_from_bytes(max_bytes),
            "cgroup_memory_max_is_unlimited": max_bytes is None,
        }
    )
    return snapshot


def evaluate_remote_preflight(
    snapshot: dict[str, Any],
    *,
    policy: str = DEFAULT_REMOTE_PREFLIGHT_POLICY,
    min_total_ram_no_swap_gib: float = DEFAULT_REMOTE_PREFLIGHT_MIN_TOTAL_RAM_NO_SWAP_GIB,
    min_available_ram_mib: int = DEFAULT_REMOTE_PREFLIGHT_MIN_AVAILABLE_RAM_MIB,
    min_cgroup_ram_gib: float = DEFAULT_REMOTE_PREFLIGHT_MIN_CGROUP_RAM_GIB,
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    mem_total_mib = snapshot.get("mem_total_mib")
    mem_available_mib = snapshot.get("mem_available_mib")
    swap_total_mib = snapshot.get("swap_total_mib")
    cgroup_memory_max_mib = snapshot.get("cgroup_memory_max_mib")
    if (
        min_total_ram_no_swap_gib > 0
        and isinstance(mem_total_mib, int)
        and isinstance(swap_total_mib, int)
        and swap_total_mib <= 0
    ):
        threshold_mib = _mib_from_gib(min_total_ram_no_swap_gib)
        if mem_total_mib < threshold_mib:
            issues.append(
                {
                    "code": "no_swap_total_ram_below_threshold",
                    "severity": "soft",
                    "message": (
                        f"swap_total={swap_total_mib} MiB and mem_total={mem_total_mib} MiB are below "
                        f"the no-swap threshold {threshold_mib} MiB"
                    ),
                    "observed_mib": mem_total_mib,
                    "threshold_mib": threshold_mib,
                }
            )
    cgroup_path = snapshot.get("cgroup_path")
    if isinstance(cgroup_path, str) and "dropbear.service" in cgroup_path:
        issues.append(
            {
                "code": "ssh_session_cgroup",
                "severity": "soft",
                "message": (
                    f"current launcher cgroup is {cgroup_path}; prefer --remote-launch-mode systemd-run "
                    "to detach heavy runs from the interactive SSH service"
                ),
            }
        )
    if min_available_ram_mib > 0 and isinstance(mem_available_mib, int) and mem_available_mib < int(min_available_ram_mib):
        issues.append(
            {
                "code": "mem_available_below_threshold",
                "severity": "soft",
                "message": (
                    f"mem_available={mem_available_mib} MiB is below the required minimum {int(min_available_ram_mib)} MiB"
                ),
                "observed_mib": mem_available_mib,
                "threshold_mib": int(min_available_ram_mib),
            }
        )
    if min_cgroup_ram_gib > 0 and isinstance(cgroup_memory_max_mib, int):
        threshold_mib = _mib_from_gib(min_cgroup_ram_gib)
        if cgroup_memory_max_mib < threshold_mib:
            issues.append(
                {
                    "code": "cgroup_memory_below_threshold",
                    "severity": "hard",
                    "message": (
                        f"cgroup_memory_max={cgroup_memory_max_mib} MiB is below the required minimum {threshold_mib} MiB"
                    ),
                    "observed_mib": cgroup_memory_max_mib,
                    "threshold_mib": threshold_mib,
                }
            )
    if policy not in {"off", "warn", "fail", "auto"}:
        raise ValueError(f"invalid remote preflight policy: {policy}")
    resolved_policy = policy
    if policy == "auto":
        resolved_policy = "fail" if any(issue.get("severity") == "hard" for issue in issues) else "warn"
    if policy == "off":
        resolved_policy = "off"
        issues = []
    status = "ok"
    error_message = ""
    if issues:
        if resolved_policy == "fail":
            status = "error"
            error_message = "remote preflight failed: " + "; ".join(str(issue.get("message")) for issue in issues)
        elif resolved_policy == "warn":
            status = "warn"
    return {
        "status": status,
        "policy": policy,
        "resolved_policy": resolved_policy,
        "thresholds": {
            "min_total_ram_no_swap_gib": float(min_total_ram_no_swap_gib),
            "min_available_ram_mib": int(min_available_ram_mib),
            "min_cgroup_ram_gib": float(min_cgroup_ram_gib),
        },
        "snapshot": snapshot,
        "issues": issues,
        "error_message": error_message,
    }


def collect_remote_preflight_report(args: argparse.Namespace) -> dict[str, Any]:
    return evaluate_remote_preflight(
        capture_remote_memory_snapshot(),
        policy=str(getattr(args, "remote_preflight_policy", DEFAULT_REMOTE_PREFLIGHT_POLICY)),
        min_total_ram_no_swap_gib=float(
            getattr(
                args,
                "remote_preflight_min_total_ram_no_swap_gib",
                DEFAULT_REMOTE_PREFLIGHT_MIN_TOTAL_RAM_NO_SWAP_GIB,
            )
        ),
        min_available_ram_mib=int(
            getattr(
                args,
                "remote_preflight_min_available_ram_mib",
                DEFAULT_REMOTE_PREFLIGHT_MIN_AVAILABLE_RAM_MIB,
            )
        ),
        min_cgroup_ram_gib=float(
            getattr(
                args,
                "remote_preflight_min_cgroup_ram_gib",
                DEFAULT_REMOTE_PREFLIGHT_MIN_CGROUP_RAM_GIB,
            )
        ),
    )


VIRTUAL_MODEL_ASSET_NAMES = frozenset({"pixel_space"})


def is_virtual_model_asset_name(name: str | None) -> bool:
    normalized = str(name or "").strip()
    return normalized in VIRTUAL_MODEL_ASSET_NAMES


def comfy_model_asset_path(relative_path: str | Path) -> Path:
    relative = Path(str(relative_path))
    if relative.is_absolute():
        return relative
    return REMOTE_COMFY_ROOT / "models" / relative


def collect_required_model_asset_report(
    required_assets: list[dict[str, Any]],
    *,
    scope: str = "model_assets",
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    missing_paths: list[str] = []
    for asset in required_assets:
        name = str(asset.get("name") or "").strip() or "unnamed_asset"
        relative_path = str(asset.get("relative_path") or "").strip()
        if not relative_path:
            raise ValueError(f"{scope}: asset {name} is missing relative_path")
        required_by = [str(item).strip() for item in (asset.get("required_by") or []) if str(item).strip()]
        if is_virtual_model_asset_name(relative_path):
            checks.append(
                {
                    "name": name,
                    "relative_path": relative_path,
                    "path": relative_path,
                    "exists": True,
                    "virtual": True,
                    "required_by": required_by,
                }
            )
            continue
        path = comfy_model_asset_path(relative_path)
        exists = path.is_file()
        check = {
            "name": name,
            "relative_path": relative_path,
            "path": str(path),
            "exists": exists,
            "virtual": False,
            "required_by": required_by,
        }
        checks.append(check)
        if exists:
            continue
        required_by_text = f" for {', '.join(required_by)}" if required_by else ""
        issues.append(
            {
                "code": "missing_model_asset",
                "severity": "hard",
                "asset": name,
                "relative_path": relative_path,
                "path": str(path),
                "required_by": required_by,
                "message": f"required model asset missing: {name} ({relative_path}){required_by_text}",
            }
        )
        missing_paths.append(f"{name} ({relative_path})")
    error_message = ""
    if missing_paths:
        error_message = "required model assets missing: " + "; ".join(missing_paths)
    return {
        "scope": scope,
        "status": "error" if missing_paths else "ok",
        "policy": "fail",
        "resolved_policy": "fail",
        "required_count": len(checks),
        "missing_count": len(missing_paths),
        "checks": checks,
        "issues": issues,
        "error_message": error_message,
    }


def merge_remote_preflight_reports(*reports: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    collected_issues: list[dict[str, Any]] = []
    error_messages: list[str] = []
    saw_warn = False
    saw_error = False
    for report in reports:
        if not isinstance(report, dict):
            continue
        if not merged:
            merged = dict(report)
        else:
            for key, value in report.items():
                if key in {"status", "policy", "resolved_policy", "issues", "error_message"}:
                    continue
                if key not in merged:
                    merged[key] = value
        status = str(report.get("status") or "ok").strip().lower()
        if status == "error":
            saw_error = True
        elif status == "warn":
            saw_warn = True
        collected_issues.extend(
            [issue for issue in (report.get("issues") or []) if isinstance(issue, dict)]
        )
        message = str(report.get("error_message") or "").strip()
        if message:
            error_messages.append(message)
    if not merged:
        return {
            "status": "ok",
            "policy": "off",
            "resolved_policy": "off",
            "issues": [],
            "error_message": "",
        }
    if saw_error:
        merged["status"] = "error"
        merged["resolved_policy"] = "fail"
    elif saw_warn:
        merged["status"] = "warn"
        if not str(merged.get("resolved_policy") or "").strip():
            merged["resolved_policy"] = "warn"
    else:
        merged["status"] = "ok"
    merged["issues"] = collected_issues
    merged["error_message"] = "; ".join(dict.fromkeys(error_messages))
    return merged


def normalize_local_model_asset_search_roots(search_roots: list[str | Path] | tuple[str | Path, ...] | None = None) -> list[Path]:
    roots = list(search_roots or DEFAULT_LOCAL_MODEL_ASSET_SEARCH_ROOTS)
    normalized: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        path = Path(str(root)).expanduser()
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.is_dir():
            normalized.append(path)
    return normalized


def collect_local_required_model_asset_report(
    required_assets: list[dict[str, Any]],
    *,
    search_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
    scope: str = "local_model_assets",
) -> dict[str, Any]:
    roots = normalize_local_model_asset_search_roots(search_roots)
    checks: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    missing_assets: list[str] = []
    wanted_basenames: set[str] = set()
    for asset in required_assets:
        relative_path = str(asset.get("relative_path") or "").strip()
        if not relative_path:
            continue
        if is_virtual_model_asset_name(relative_path):
            continue
        wanted_basenames.add(Path(relative_path).name)
    basename_hits: dict[str, list[str]] = {basename: [] for basename in wanted_basenames}
    for root in roots:
        root_str = str(root)
        for dirpath, _dirnames, filenames in os.walk(root_str):
            for filename in filenames:
                if filename not in wanted_basenames:
                    continue
                basename_hits.setdefault(filename, []).append(str(Path(dirpath) / filename))
    found_count = 0
    for asset in required_assets:
        name = str(asset.get("name") or "").strip() or "unnamed_asset"
        relative_path = str(asset.get("relative_path") or "").strip()
        if not relative_path:
            raise ValueError(f"{scope}: asset {name} is missing relative_path")
        required_by = [str(item).strip() for item in (asset.get("required_by") or []) if str(item).strip()]
        if is_virtual_model_asset_name(relative_path):
            checks.append(
                {
                    "name": name,
                    "relative_path": relative_path,
                    "virtual": True,
                    "exists": True,
                    "local_candidates": [relative_path],
                    "required_by": required_by,
                }
            )
            found_count += 1
            continue
        basename = Path(relative_path).name
        direct_candidates: list[str] = []
        for root in roots:
            for candidate in (root / relative_path, root / "models" / relative_path):
                if candidate.is_file():
                    candidate_str = str(candidate)
                    if candidate_str not in direct_candidates:
                        direct_candidates.append(candidate_str)
        candidates: list[str] = []
        for candidate in [*direct_candidates, *(basename_hits.get(basename) or [])]:
            if candidate not in candidates:
                candidates.append(candidate)
        exists = bool(candidates)
        check = {
            "name": name,
            "relative_path": relative_path,
            "virtual": False,
            "exists": exists,
            "local_candidates": candidates,
            "required_by": required_by,
        }
        checks.append(check)
        if exists:
            found_count += 1
            continue
        required_by_text = f" for {', '.join(required_by)}" if required_by else ""
        issues.append(
            {
                "code": "missing_local_model_asset",
                "severity": "hard",
                "asset": name,
                "relative_path": relative_path,
                "required_by": required_by,
                "message": f"required local model asset not found: {name} ({relative_path}){required_by_text}",
            }
        )
        missing_assets.append(f"{name} ({relative_path})")
    error_message = ""
    if missing_assets:
        error_message = "required local model assets not found under search roots: " + "; ".join(missing_assets)
    return {
        "scope": scope,
        "status": "error" if missing_assets else "ok",
        "search_roots": [str(root) for root in roots],
        "required_count": len(checks),
        "found_count": found_count,
        "missing_count": len(missing_assets),
        "checks": checks,
        "issues": issues,
        "error_message": error_message,
    }


def collect_remote_required_model_asset_report_via_ssh(
    required_assets: list[dict[str, Any]],
    *,
    scope: str = "remote_model_assets",
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    missing_assets: list[str] = []
    remote_paths: list[str] = []
    for asset in required_assets:
        relative_path = str(asset.get("relative_path") or "").strip()
        if not relative_path or is_virtual_model_asset_name(relative_path):
            continue
        remote_paths.append(str(comfy_model_asset_path(relative_path)))
    exists_map: dict[str, bool] = {}
    if remote_paths:
        script = (
            "import json, sys; "
            "from pathlib import Path; "
            "paths = json.loads(sys.argv[1]); "
            "print(json.dumps({path: Path(path).is_file() for path in paths}))"
        )
        completed = run_remote(sh([REMOTE_CONTROL_PYTHON, "-c", script, json.dumps(remote_paths)]))
        stdout = str(getattr(completed, "stdout", "") or "").strip()
        exists_map = json.loads(stdout) if stdout else {}
    found_count = 0
    for asset in required_assets:
        name = str(asset.get("name") or "").strip() or "unnamed_asset"
        relative_path = str(asset.get("relative_path") or "").strip()
        if not relative_path:
            raise ValueError(f"{scope}: asset {name} is missing relative_path")
        required_by = [str(item).strip() for item in (asset.get("required_by") or []) if str(item).strip()]
        if is_virtual_model_asset_name(relative_path):
            checks.append(
                {
                    "name": name,
                    "relative_path": relative_path,
                    "path": relative_path,
                    "exists": True,
                    "virtual": True,
                    "required_by": required_by,
                }
            )
            found_count += 1
            continue
        path = str(comfy_model_asset_path(relative_path))
        exists = bool(exists_map.get(path))
        checks.append(
            {
                "name": name,
                "relative_path": relative_path,
                "path": path,
                "exists": exists,
                "virtual": False,
                "required_by": required_by,
            }
        )
        if exists:
            found_count += 1
            continue
        required_by_text = f" for {', '.join(required_by)}" if required_by else ""
        issues.append(
            {
                "code": "missing_remote_model_asset",
                "severity": "hard",
                "asset": name,
                "relative_path": relative_path,
                "path": path,
                "required_by": required_by,
                "message": f"required remote model asset not found: {name} ({relative_path}){required_by_text}",
            }
        )
        missing_assets.append(f"{name} ({relative_path})")
    error_message = ""
    if missing_assets:
        error_message = "required remote model assets not found: " + "; ".join(missing_assets)
    return {
        "scope": scope,
        "status": "error" if missing_assets else "ok",
        "host": REMOTE_HOST,
        "required_count": len(checks),
        "found_count": found_count,
        "missing_count": len(missing_assets),
        "checks": checks,
        "issues": issues,
        "error_message": error_message,
    }


def _parse_systemctl_show(stdout: str) -> dict[str, str]:
    state: dict[str, str] = {}
    for line in stdout.splitlines():
        key, sep, value = line.partition("=")
        if not sep:
            continue
        state[key.strip()] = value.strip()
    return state


def inspect_systemd_unit(unit_name: str) -> dict[str, str]:
    completed = subprocess.run(
        ["systemctl", "show", "--property=LoadState", "--property=ActiveState", "--no-pager", "--", unit_name],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    stdout = str(getattr(completed, "stdout", "") or "")
    returncode = int(getattr(completed, "returncode", 0) or 0)
    state = _parse_systemctl_show(stdout)
    state["returncode"] = str(returncode)
    state["output_tail"] = stdout[-2000:]
    return state


def stop_gpu0_conflict_service() -> dict[str, Any]:
    service = os.environ.get("GGUFUSION_GPU0_CONFLICT_SERVICE", "").strip()
    if not service:
        return {"stopped": False, "reason": "unit_not_configured"}
    state = inspect_systemd_unit(service)
    event: dict[str, Any] = {
        "service": service,
        "load_state": state.get("LoadState", ""),
        "active_state": state.get("ActiveState", ""),
        "inspect_returncode": int(state.get("returncode", "0") or 0),
    }
    if state.get("LoadState") == "not-found":
        event["stopped"] = False
        event["reason"] = "unit_not_found"
        return event
    if state.get("ActiveState") not in {"active", "activating", "reloading"}:
        event["stopped"] = False
        event["reason"] = "unit_not_active"
        return event
    completed = subprocess.run(
        ["systemctl", "stop", "--", service],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    stdout = str(getattr(completed, "stdout", "") or "")
    returncode = int(getattr(completed, "returncode", 0) or 0)
    event.update(
        {
            "stopped": returncode == 0,
            "stop_returncode": returncode,
            "stop_output_tail": stdout[-2000:],
            "reason": "stopped" if returncode == 0 else "stop_failed",
        }
    )
    return event


def restart_gpu0_conflict_service_if_needed(stop_event: dict[str, Any] | None) -> None:
    if not isinstance(stop_event, dict) or not stop_event.get("stopped"):
        return
    subprocess.run(
        ["systemctl", "start", "--", stop_event["service"]],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def add_remote_preflight_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--remote-preflight-only",
        action="store_true",
        help="Only collect and persist remote preflight diagnostics, then exit without launching workflow workers.",
    )
    parser.add_argument(
        "--remote-preflight-policy",
        choices=["off", "warn", "fail", "auto"],
        default=DEFAULT_REMOTE_PREFLIGHT_POLICY,
        help=(
            "Remote workflow preflight policy. auto fails only on hard blockers such as no-swap low-RAM "
            "or a too-small cgroup memory ceiling, and otherwise degrades to warn."
        ),
    )
    parser.add_argument(
        "--remote-preflight-min-total-ram-no-swap-gib",
        type=float,
        default=DEFAULT_REMOTE_PREFLIGHT_MIN_TOTAL_RAM_NO_SWAP_GIB,
        help="Fail or warn when swap is disabled and system RAM is below this threshold.",
    )
    parser.add_argument(
        "--remote-preflight-min-available-ram-mib",
        type=int,
        default=DEFAULT_REMOTE_PREFLIGHT_MIN_AVAILABLE_RAM_MIB,
        help="Optional available-RAM threshold used by remote preflight. Zero disables this soft check.",
    )
    parser.add_argument(
        "--remote-preflight-min-cgroup-ram-gib",
        type=float,
        default=DEFAULT_REMOTE_PREFLIGHT_MIN_CGROUP_RAM_GIB,
        help="Optional cgroup memory ceiling threshold used by remote preflight when a finite limit is present.",
    )


def add_remote_launch_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--remote-launch-mode",
        choices=["auto", "systemd-run", "direct"],
        default=DEFAULT_REMOTE_LAUNCH_MODE,
        help=(
            "How the local launcher enters the remote host. auto prefers systemd-run when available so the "
            "remote workflow runs outside the SSH session cgroup."
        ),
    )
    parser.add_argument(
        "--remote-low-ram-vram-policy",
        choices=["off", "auto", "gpu-only"],
        default="auto",
        help=(
            "When remote preflight detects a no-swap low-RAM host and --comfy-vram-mode was not explicitly set, "
            "auto currently upgrades auto->gpu-only to prefer controlled GPU OOM over global host OOM."
        ),
    )
    parser.add_argument(
        "--remote-low-ram-text-device-policy",
        choices=["off", "auto"],
        default="auto",
        help=(
            "When remote preflight detects a no-swap low-RAM host, effective Comfy VRAM mode becomes gpu-only, "
            "and exactly one optimized Sulphur GPU is active, auto routes the text encoder to a same-arch sibling GPU "
            "unless --text-device or --text-encoder-physical-gpu was explicitly set."
        ),
    )
    parser.add_argument(
        "--remote-low-ram-vae-device-policy",
        choices=["off", "auto"],
        default="auto",
        help=(
            "When remote preflight detects a no-swap low-RAM host, effective Comfy VRAM mode becomes gpu-only, "
            "and exactly one optimized Sulphur GPU is active, auto routes VAE loading to a same-arch sibling GPU "
            "to reduce main UNet GPU residency pressure."
        ),
    )
    parser.add_argument(
        "--remote-low-ram-unet-dtype-policy",
        choices=["off", "auto"],
        default="auto",
        help=(
            "When remote preflight detects a no-swap low-RAM host, effective Comfy VRAM mode becomes gpu-only, "
            "a single optimized Sulphur GPU is active, sibling text/VAE placement is effective, and "
            "--force-unet-dtype was not explicitly set, auto promotes the UNet dtype to float16 on sm80+ "
            "to reduce main-GPU working-set pressure."
        ),
    )


def _sanitize_systemd_unit_component(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value).strip()).strip("-")
    if not normalized:
        return "run"
    return normalized[:120]


def build_remote_entry_command(
    args: argparse.Namespace,
    effective_argv: list[str],
    *,
    remote_script: Path,
    remote_control_python: Path = REMOTE_CONTROL_PYTHON,
) -> str:
    remote_env = worker_env_passthrough_values(WORKER_ENV_PASSTHROUGH)
    env_pairs = [f"{name}={value}" for name, value in remote_env.items()]
    direct_cmd = sh(["env", *env_pairs, remote_control_python, remote_script, "--remote", *effective_argv])
    launch_mode = str(getattr(args, "remote_launch_mode", DEFAULT_REMOTE_LAUNCH_MODE) or DEFAULT_REMOTE_LAUNCH_MODE)
    unit_basis = getattr(args, "run_id", "") or f"{remote_script.stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    unit_name = f"ggufusion-{_sanitize_systemd_unit_component(remote_script.stem)}-{_sanitize_systemd_unit_component(unit_basis)}"
    systemd_env_args: list[str] = []
    for name, value in remote_env.items():
        systemd_env_args.extend(["--setenv", f"{name}={value}"])
    systemd_cmd = sh(
        [
            "systemd-run",
            "--quiet",
            "--wait",
            "--pipe",
            "--collect",
            "--service-type=exec",
            "--unit",
            unit_name,
            "--property",
            f"WorkingDirectory={REMOTE_WORKSPACE}",
            *systemd_env_args,
            remote_control_python,
            remote_script,
            "--remote",
            *effective_argv,
        ]
    )
    if launch_mode == "direct":
        return direct_cmd
    if launch_mode == "systemd-run":
        return systemd_cmd
    return f"if command -v systemd-run >/dev/null 2>&1; then {systemd_cmd}; else {direct_cmd}; fi"


def resolve_remote_low_ram_runtime_policy(
    args: argparse.Namespace,
    *,
    provided_options: set[str] | None,
    preflight: dict[str, Any],
) -> dict[str, Any]:
    policy = str(getattr(args, "remote_low_ram_vram_policy", "auto") or "auto")
    explicit_vram_mode = bool(provided_options and "--comfy-vram-mode" in provided_options)
    issue_codes = {
        str(issue.get("code"))
        for issue in (preflight.get("issues") or [])
        if isinstance(issue, dict) and issue.get("code")
    }
    low_ram_host = "no_swap_total_ram_below_threshold" in issue_codes
    result: dict[str, Any] = {
        "requested_policy": policy,
        "applied": False,
        "reason": "",
        "explicit_vram_mode": explicit_vram_mode,
        "preflight_issue_codes": sorted(issue_codes),
        "original_comfy_vram_mode": str(getattr(args, "comfy_vram_mode", "")),
        "effective_comfy_vram_mode": str(getattr(args, "comfy_vram_mode", "")),
    }
    if policy not in {"off", "auto", "gpu-only"}:
        raise ValueError(f"invalid remote low-ram vram policy: {policy}")
    if policy == "off":
        result["reason"] = "policy_off"
        return result
    if explicit_vram_mode:
        result["reason"] = "explicit_comfy_vram_mode"
        return result
    if str(getattr(args, "comfy_vram_mode", "")) != "auto":
        result["reason"] = "non_auto_comfy_vram_mode"
        result["effective_comfy_vram_mode"] = str(getattr(args, "comfy_vram_mode", ""))
        return result
    if not low_ram_host:
        result["reason"] = "no_low_ram_signal"
        return result
    args.comfy_vram_mode = "gpu-only"
    result["applied"] = True
    result["reason"] = "low_ram_host_no_swap"
    result["effective_comfy_vram_mode"] = "gpu-only"
    return result


def resolve_remote_low_ram_text_device_policy(
    args: argparse.Namespace,
    *,
    provided_options: set[str] | None,
    preflight: dict[str, Any],
    optimized_gpu_indices: set[int],
) -> dict[str, Any]:
    policy = str(getattr(args, "remote_low_ram_text_device_policy", "auto") or "auto")
    explicit_text_device = bool(
        provided_options
        and ("--text-device" in provided_options or "--text-encoder-physical-gpu" in provided_options)
    )
    issue_codes = {
        str(issue.get("code"))
        for issue in (preflight.get("issues") or [])
        if isinstance(issue, dict) and issue.get("code")
    }
    result: dict[str, Any] = {
        "requested_policy": policy,
        "applied": False,
        "reason": "",
        "explicit_text_device": explicit_text_device,
        "preflight_issue_codes": sorted(issue_codes),
        "original_text_device": str(getattr(args, "text_device", "")),
        "effective_text_device": str(getattr(args, "text_device", "")),
        "original_text_encoder_physical_gpu": int(getattr(args, "text_encoder_physical_gpu", 1)),
        "effective_text_encoder_physical_gpu": int(getattr(args, "text_encoder_physical_gpu", 1)),
        "selected_gpu": None,
    }
    if policy not in {"off", "auto"}:
        raise ValueError(f"invalid remote low-ram text-device policy: {policy}")
    if policy == "off":
        result["reason"] = "policy_off"
        return result
    if explicit_text_device:
        result["reason"] = "explicit_text_device"
        return result
    if "no_swap_total_ram_below_threshold" not in issue_codes:
        result["reason"] = "no_low_ram_signal"
        return result
    if str(getattr(args, "comfy_vram_mode", "")) != "gpu-only":
        result["reason"] = "effective_vram_mode_not_gpu_only"
        return result
    if len(optimized_gpu_indices) != 1:
        result["reason"] = "optimized_gpu_count_not_one"
        return result
    candidate_gpu = _select_same_arch_sibling_gpu(args, optimized_gpu_indices=optimized_gpu_indices)
    if candidate_gpu is None:
        result["reason"] = "no_same_arch_sibling_gpu"
        return result
    args.text_device = "ggufusion_cuda1"
    args.text_encoder_physical_gpu = int(candidate_gpu)
    result["applied"] = True
    result["reason"] = "low_ram_host_gpu_only_same_arch_sibling"
    result["effective_text_device"] = "ggufusion_cuda1"
    result["effective_text_encoder_physical_gpu"] = int(candidate_gpu)
    result["selected_gpu"] = int(candidate_gpu)
    return result


def resolve_remote_low_ram_vae_device_policy(
    args: argparse.Namespace,
    *,
    preflight: dict[str, Any],
    optimized_gpu_indices: set[int],
) -> dict[str, Any]:
    policy = str(getattr(args, "remote_low_ram_vae_device_policy", "auto") or "auto")
    issue_codes = {
        str(issue.get("code"))
        for issue in (preflight.get("issues") or [])
        if isinstance(issue, dict) and issue.get("code")
    }
    result: dict[str, Any] = {
        "requested_policy": policy,
        "applied": False,
        "reason": "",
        "preflight_issue_codes": sorted(issue_codes),
        "effective_vae_device": str(getattr(args, "_ggufusion_vae_device", "")),
        "selected_gpu": None,
    }
    if policy not in {"off", "auto"}:
        raise ValueError(f"invalid remote low-ram vae-device policy: {policy}")
    if policy == "off":
        result["reason"] = "policy_off"
        return result
    if "no_swap_total_ram_below_threshold" not in issue_codes:
        result["reason"] = "no_low_ram_signal"
        return result
    if str(getattr(args, "comfy_vram_mode", "")) != "gpu-only":
        result["reason"] = "effective_vram_mode_not_gpu_only"
        return result
    candidate_gpu = _select_same_arch_sibling_gpu(args, optimized_gpu_indices=optimized_gpu_indices)
    if candidate_gpu is None:
        result["reason"] = "no_same_arch_sibling_gpu"
        return result
    setattr(args, "_ggufusion_vae_device", "cuda:1")
    setattr(args, "_ggufusion_vae_physical_gpu", int(candidate_gpu))
    result["applied"] = True
    result["reason"] = "low_ram_host_gpu_only_same_arch_sibling"
    result["effective_vae_device"] = "cuda:1"
    result["selected_gpu"] = int(candidate_gpu)
    return result


def resolve_remote_low_ram_unet_dtype_policy(
    args: argparse.Namespace,
    *,
    provided_options: set[str] | None,
    preflight: dict[str, Any],
    optimized_gpu_indices: set[int],
    text_device_policy: dict[str, Any],
    vae_device_policy: dict[str, Any],
) -> dict[str, Any]:
    policy = str(getattr(args, "remote_low_ram_unet_dtype_policy", "auto") or "auto")
    explicit_force_unet_dtype = bool(provided_options and "--force-unet-dtype" in provided_options)
    requested_dtype = str(getattr(args, "force_unet_dtype", "") or "").strip()
    issue_codes = {
        str(issue.get("code"))
        for issue in (preflight.get("issues") or [])
        if isinstance(issue, dict) and issue.get("code")
    }
    selected_gpu = next(iter(sorted(optimized_gpu_indices))) if len(optimized_gpu_indices) == 1 else None
    selected_cuda_arch = worker_cuda_arch(args, gpu=selected_gpu) if selected_gpu is not None else ""
    result: dict[str, Any] = {
        "requested_policy": policy,
        "applied": False,
        "reason": "",
        "explicit_force_unet_dtype": explicit_force_unet_dtype,
        "preflight_issue_codes": sorted(issue_codes),
        "original_force_unet_dtype": requested_dtype,
        "effective_force_unet_dtype": requested_dtype,
        "selected_gpu": selected_gpu,
        "selected_cuda_arch": selected_cuda_arch,
    }
    if policy not in {"off", "auto"}:
        raise ValueError(f"invalid remote low-ram unet-dtype policy: {policy}")
    if policy == "off":
        result["reason"] = "policy_off"
        return result
    if explicit_force_unet_dtype or requested_dtype:
        result["reason"] = "explicit_force_unet_dtype"
        return result
    if "no_swap_total_ram_below_threshold" not in issue_codes:
        result["reason"] = "no_low_ram_signal"
        return result
    if str(getattr(args, "comfy_vram_mode", "")) != "gpu-only":
        result["reason"] = "effective_vram_mode_not_gpu_only"
        return result
    if len(optimized_gpu_indices) != 1 or selected_gpu is None:
        result["reason"] = "optimized_gpu_count_not_one"
        return result
    if str(text_device_policy.get("effective_text_device") or "") != "ggufusion_cuda1":
        result["reason"] = "effective_text_device_not_sibling"
        return result
    if str(vae_device_policy.get("effective_vae_device") or "") != "cuda:1":
        result["reason"] = "effective_vae_device_not_sibling"
        return result
    arch_major = _cuda_arch_major(selected_cuda_arch)
    if arch_major is None:
        result["reason"] = "unknown_cuda_arch"
        return result
    if arch_major < 8:
        result["reason"] = "sm80_plus_required"
        return result
    setattr(args, "_ggufusion_force_unet_dtype", "float16")
    setattr(args, "_ggufusion_force_unet_dtype_reason", "low_ram_gpu_only_sibling_sm80_plus_default")
    result["applied"] = True
    result["reason"] = "low_ram_gpu_only_sibling_sm80_plus_default"
    result["effective_force_unet_dtype"] = "float16"
    return result


def resolve_between_prompts_memory_reset_policy(
    args: argparse.Namespace,
    *,
    preflight: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requested = str(getattr(args, "between_prompts_memory_reset", "auto") or "auto")
    if preflight is None:
        candidate = getattr(args, "_remote_preflight", None)
        preflight = candidate if isinstance(candidate, dict) else {}
    issue_codes = {
        str(issue.get("code"))
        for issue in (preflight.get("issues") or [])
        if isinstance(issue, dict) and issue.get("code")
    }
    mapping = {
        "off": (False, False),
        "free": (False, True),
        "unload": (True, False),
        "unload+free": (True, True),
    }
    low_ram_host = "no_swap_total_ram_below_threshold" in issue_codes
    if requested == "auto":
        if low_ram_host:
            effective = "unload+free"
            reason = "low_ram_host_no_swap"
        else:
            effective = "off"
            reason = "no_low_ram_signal"
    else:
        if requested not in mapping:
            raise ValueError(f"invalid between-prompts memory reset policy: {requested}")
        effective = requested
        reason = "explicit_policy"
    unload_models, free_memory = mapping[effective]
    result = {
        "requested_policy": requested,
        "effective_policy": effective,
        "applied": effective != "off",
        "reason": reason,
        "effective_comfy_vram_mode": str(getattr(args, "comfy_vram_mode", "")),
        "preflight_issue_codes": sorted(issue_codes),
        "unload_models": unload_models,
        "free_memory": free_memory,
    }
    setattr(args, "_between_prompts_memory_reset_policy", result)
    return result


def sync_remote_workspace_sources(*script_names: str) -> None:
    remote_host = configured_remote_host()
    run_remote(
        "mkdir -p "
        f"{shlex.quote(str(REMOTE_WORKSPACE / 'scripts'))} "
        f"{shlex.quote(str(REMOTE_WORKSPACE / 'src' / 'ggufusion'))}"
    )
    local_root = Path(__file__).resolve().parents[1]
    local_scripts = local_root / "scripts"
    local_package = local_root / "src" / "ggufusion"
    for script_name in script_names:
        script_path = local_scripts / script_name
        if not script_path.is_file():
            raise FileNotFoundError(f"missing local script for remote sync: {script_path}")
    run_local(
        [
            "rsync",
            "-a",
            "--delete",
            "--exclude=__pycache__",
            "--exclude=*.pyc",
            f"{local_scripts}/",
            f"{remote_host}:{REMOTE_WORKSPACE / 'scripts'}/",
        ]
    )
    run_local(
        [
            "rsync",
            "-a",
            "--delete",
            "--exclude=__pycache__",
            "--exclude=*.pyc",
            f"{local_package}/",
            f"{remote_host}:{REMOTE_WORKSPACE / 'src' / 'ggufusion'}/",
        ]
    )
    if script_names:
        for script_name in script_names:
            run_local(
                [
                    "rsync",
                    "-a",
                    str(local_scripts / script_name),
                    f"{remote_host}:{REMOTE_WORKSPACE / 'scripts'}/",
                ]
            )
        pycache_root = REMOTE_WORKSPACE / "scripts" / "__pycache__"
        rm_targets = " ".join(
            str(pycache_root / f"{Path(name).stem}*.pyc") for name in script_names
        )
        run_remote(
            f"if [ -d {shlex.quote(str(pycache_root))} ]; then rm -f {rm_targets}; fi"
        )


def sync_to_remote() -> None:
    sync_remote_workspace_sources(
        "run_sulphur_workflow_ab.py",
        "ltx_sulphur_comfy_sampler_probe.py",
        "ggufusion_comfy_hook_bridge.py",
    )


def remote_worker_python_candidates(explicit: str | Path | None = None) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()

    def add(path: str | Path | None) -> None:
        if path is None:
            return
        text = str(path).strip()
        if not text or text in seen:
            return
        seen.add(text)
        candidates.append(Path(text))

    add(explicit)
    add(LEGACY_REMOTE_WORKER_PYTHON)
    for pattern in REMOTE_WORKER_PYTHON_GLOBS:
        for matched in sorted(glob.glob(pattern), reverse=True):
            add(matched)
    return candidates


def _probe_python_snippet(python_path: Path, snippet: str, *, cwd: Path | None = None) -> tuple[bool, str]:
    if not python_path.exists():
        return False, "not found"
    if not os.access(python_path, os.X_OK):
        return False, "not executable"
    completed = subprocess.run(
        [str(python_path), "-c", snippet],
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = (completed.stdout or "").strip()
    if completed.returncode == 0:
        return True, output or "ok"
    tail = output[-2000:] if output else "no output"
    return False, f"rc={completed.returncode}: {tail}"


def _probe_remote_python_snippet(python_path: Path, snippet: str, *, cwd: Path | None = None) -> tuple[bool, str]:
    remote_cwd = cwd or REMOTE_COMFY_ROOT
    command = f"cd {sh([remote_cwd])} && {sh([python_path, '-c', snippet])}"
    completed = run_remote(command, check=False)
    output = (completed.stdout or "").strip()
    if completed.returncode == 0:
        return True, output or "ok"
    tail = output[-2000:] if output else "no output"
    return False, f"rc={completed.returncode}: {tail}"


def probe_remote_worker_python(python_path: Path) -> tuple[bool, str]:
    return _probe_remote_python_snippet(python_path, REMOTE_WORKER_PYTHON_PROBE, cwd=REMOTE_COMFY_ROOT)


def probe_remote_worker_donor_python(python_path: Path) -> tuple[bool, str]:
    return _probe_remote_python_snippet(python_path, REMOTE_DONOR_PYTHON_PROBE)


def remote_worker_runtime_requirements_hash() -> str:
    if not REMOTE_WORKER_RUNTIME_REQUIREMENTS.exists():
        return ""
    digest = hashlib.sha256()
    digest.update(REMOTE_WORKER_RUNTIME_REQUIREMENTS.read_bytes())
    return digest.hexdigest()


def stable_remote_worker_runtime_is_current() -> bool:
    if not REMOTE_WORKER_RUNTIME_MANIFEST.exists():
        return False
    try:
        manifest = json.loads(REMOTE_WORKER_RUNTIME_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        manifest.get("python") == str(REMOTE_STABLE_WORKER_PYTHON)
        and manifest.get("requirements") == str(REMOTE_WORKER_RUNTIME_REQUIREMENTS)
        and manifest.get("requirements_hash") == remote_worker_runtime_requirements_hash()
    )


def resolve_remote_worker_donor_python() -> Path:
    failures: list[str] = []
    for candidate in remote_worker_python_candidates():
        ok, detail = probe_remote_worker_donor_python(candidate)
        if ok:
            return candidate
        failures.append(f"{candidate}: {detail}")
    failure_text = "\n".join(failures[-8:]) if failures else "no candidates"
    raise RuntimeError(f"no donor python with torch+pip found:\n{failure_text}")


def clone_remote_worker_venv(donor_venv: Path, target_venv: Path) -> str:
    link_copy = subprocess.run(
        ["cp", "-al", str(donor_venv), str(target_venv)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if link_copy.returncode == 0:
        return "hardlink"
    full_copy = subprocess.run(
        ["cp", "-a", str(donor_venv), str(target_venv)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if full_copy.returncode == 0:
        return "copy"
    link_tail = (link_copy.stdout or "")[-2000:] or "no output"
    full_tail = (full_copy.stdout or "")[-2000:] or "no output"
    raise RuntimeError(
        "failed to clone donor venv: "
        f"cp -al rc={link_copy.returncode}: {link_tail}; "
        f"cp -a rc={full_copy.returncode}: {full_tail}"
    )


def bootstrap_stable_remote_worker_runtime() -> Path:
    if not REMOTE_WORKER_RUNTIME_REQUIREMENTS.exists():
        raise RuntimeError(f"missing ComfyUI requirements file: {REMOTE_WORKER_RUNTIME_REQUIREMENTS}")
    donor_python = resolve_remote_worker_donor_python()
    donor_venv = donor_python.parent.parent
    staging_root = REMOTE_STABLE_WORKER_RUNTIME_ROOT.with_name(
        f"{REMOTE_STABLE_WORKER_RUNTIME_ROOT.name}.staging-{os.getpid()}"
    )
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    try:
        clone_mode = clone_remote_worker_venv(donor_venv, staging_root / ".venv")
        staging_python = staging_root / ".venv" / "bin" / "python"
        install = subprocess.run(
            [
                str(staging_python),
                "-m",
                "pip",
                "install",
                "--index-url",
                REMOTE_WORKER_RUNTIME_PIP_INDEX,
                "-r",
                str(REMOTE_WORKER_RUNTIME_REQUIREMENTS),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if install.returncode != 0:
            tail = (install.stdout or "")[-4000:] or "no output"
            raise RuntimeError(f"pip install failed rc={install.returncode}: {tail}")
        manifest = {
            "python": str(REMOTE_STABLE_WORKER_PYTHON),
            "requirements": str(REMOTE_WORKER_RUNTIME_REQUIREMENTS),
            "requirements_hash": remote_worker_runtime_requirements_hash(),
            "donor_python": str(donor_python),
            "clone_mode": clone_mode,
            "pip_index": REMOTE_WORKER_RUNTIME_PIP_INDEX,
            "bootstrapped_at_ms": now_ms(),
        }
        if REMOTE_STABLE_WORKER_RUNTIME_ROOT.exists():
            shutil.rmtree(REMOTE_STABLE_WORKER_RUNTIME_ROOT)
        staging_root.replace(REMOTE_STABLE_WORKER_RUNTIME_ROOT)
        REMOTE_WORKER_RUNTIME_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return REMOTE_STABLE_WORKER_PYTHON
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        raise


def resolve_stable_remote_worker_python() -> tuple[Path | None, list[str]]:
    failures: list[str] = []
    stable_runtime_current = stable_remote_worker_runtime_is_current()
    ok, detail = probe_remote_worker_python(REMOTE_STABLE_WORKER_PYTHON)
    if ok:
        if not stable_runtime_current:
            failures.append(f"{REMOTE_STABLE_WORKER_PYTHON}: usable existing runtime with stale-or-missing manifest")
        return REMOTE_STABLE_WORKER_PYTHON, failures
    if stable_runtime_current:
        failures.append(f"{REMOTE_STABLE_WORKER_PYTHON}: {detail}")
    try:
        bootstrapped = bootstrap_stable_remote_worker_runtime()
    except Exception as exc:
        failures.append(f"{REMOTE_STABLE_WORKER_PYTHON}: bootstrap failed: {exc}")
        return None, failures
    ok, detail = probe_remote_worker_python(bootstrapped)
    if ok:
        return bootstrapped, failures
    failures.append(f"{bootstrapped}: {detail}")
    return None, failures


def resolve_remote_worker_python(explicit: str | Path | None = None) -> Path:
    explicit_text = str(explicit or "").strip()
    if explicit_text:
        explicit_path = Path(explicit_text)
        ok, detail = probe_remote_worker_python(explicit_path)
        if ok:
            return explicit_path
        raise RuntimeError(f"explicit remote worker python is not usable: {explicit_path}: {detail}")

    failures: list[str] = []
    stable_path, stable_failures = resolve_stable_remote_worker_python()
    if stable_path is not None:
        return stable_path
    failures.extend(stable_failures)
    for candidate in remote_worker_python_candidates():
        if candidate == REMOTE_STABLE_WORKER_PYTHON:
            continue
        ok, detail = probe_remote_worker_python(candidate)
        if ok:
            return candidate
        failures.append(f"{candidate}: {detail}")
    failure_text = "\n".join(failures[-8:]) if failures else "no candidates"
    raise RuntimeError(
        "no usable remote ComfyUI worker python found; checked candidates for "
        f"{REMOTE_COMFY_ROOT}:\n{failure_text}"
    )


def current_remote_worker_python(args: argparse.Namespace) -> Path:
    cached = getattr(args, "_resolved_remote_worker_python", "")
    if cached:
        return Path(str(cached))
    explicit = str(getattr(args, "worker_python", "") or "").strip()
    if explicit:
        return Path(explicit)
    return LEGACY_REMOTE_WORKER_PYTHON


def now_ms() -> int:
    return int(time.time() * 1000)


def request_json(base_url: str, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 30) -> Any:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        if not body:
            return None
        return json.loads(body.decode("utf-8"))


def free_worker_memory(
    base_url: str,
    *,
    unload_models: bool,
    free_memory: bool,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    started_ms = now_ms()
    payload = {
        "unload_models": bool(unload_models),
        "free_memory": bool(free_memory),
    }
    response = request_json(base_url, "POST", "/api/free", payload=payload, timeout=timeout_s)
    return {
        "started_ms": started_ms,
        "finished_ms": now_ms(),
        "unload_models": payload["unload_models"],
        "free_memory": payload["free_memory"],
        "response": response,
    }


def get_worker_queue_state(base_url: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
    payload = request_json(base_url, "GET", "/queue", timeout=timeout_s)
    return payload if isinstance(payload, dict) else {}


def wait_worker_idle(
    base_url: str,
    *,
    proc: subprocess.Popen[Any] | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
    timeout_s: float = 30.0,
    consecutive_idle_polls: int = 2,
    poll_interval_s: float = 0.5,
) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    idle_polls = 0
    last_state: dict[str, Any] | None = None
    last_error: Exception | None = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            _raise_worker_exit(
                proc,
                context="worker idle wait",
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                extra_detail=repr(last_error) if last_error is not None else None,
            )
        try:
            state = get_worker_queue_state(base_url, timeout_s=min(10.0, max(1.0, poll_interval_s * 4.0)))
        except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
            last_error = exc
            idle_polls = 0
            time.sleep(poll_interval_s)
            continue
        last_state = state
        queue_running = state.get("queue_running") or []
        queue_pending = state.get("queue_pending") or []
        if not queue_running and not queue_pending:
            idle_polls += 1
            if idle_polls >= max(1, consecutive_idle_polls):
                return state
        else:
            idle_polls = 0
        time.sleep(poll_interval_s)
    detail = f"; last_state={json.dumps(last_state, ensure_ascii=False)}" if last_state is not None else ""
    if last_error is not None:
        detail += f"; last_error={last_error!r}"
    raise TimeoutError(f"worker did not become idle within {timeout_s}s{detail}")


def history_execution_sec(history: dict[str, Any]) -> float | None:
    started = None
    ended = None
    for item in history.get("status", {}).get("messages", []):
        if not isinstance(item, list) or len(item) != 2:
            continue
        event, payload = item
        if event == "execution_start":
            started = payload.get("timestamp")
        elif event == "execution_success":
            ended = payload.get("timestamp")
    if started is None or ended is None:
        return None
    return round((ended - started) / 1000.0, 3)


def resolve_ltx_video_spatial_dims(
    width: int,
    height: int,
    *,
    alignment: int = LTX_VIDEO_SPATIAL_ALIGNMENT,
    minimum: int = LTX_VIDEO_SPATIAL_MIN,
) -> dict[str, Any]:
    requested_width = int(width)
    requested_height = int(height)
    if alignment <= 0:
        raise ValueError("LTX spatial alignment must be > 0")
    if requested_width < minimum or requested_height < minimum:
        raise ValueError(f"LTX width/height must be >= {minimum}")
    effective_width = requested_width - (requested_width % alignment)
    effective_height = requested_height - (requested_height % alignment)
    if effective_width < minimum or effective_height < minimum:
        raise ValueError(
            f"LTX width/height must remain >= {minimum} after alignment {alignment}"
        )
    return {
        "requested_width": requested_width,
        "requested_height": requested_height,
        "effective_width": effective_width,
        "effective_height": effective_height,
        "alignment": alignment,
        "adjusted": effective_width != requested_width or effective_height != requested_height,
    }


def make_prompt(
    args: argparse.Namespace,
    *,
    label: str,
    length: int,
    seed: int,
    prompt_text: str | None = None,
    negative_text: str | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    prefix = f"video/ggufusion_ab_{label}_{time.strftime('%Y%m%d_%H%M%S')}"
    model_source = ["3", 0] if args.lora_strength != 0 else ["1", 0]
    prompt_text = args.prompt if prompt_text is None else prompt_text
    negative_text = args.negative if negative_text is None else negative_text
    spatial_dims = resolve_ltx_video_spatial_dims(args.width, args.height)
    text_device = args.text_device
    if text_device == "ggufusion_cuda1":
        text_device = "default"
    prompt: dict[str, Any] = {
        "1": {
            "class_type": "UnetLoaderGGUFAdvanced",
            "inputs": {
                "unet_name": args.unet,
                "dequant_dtype": args.dequant_dtype,
                "patch_dtype": args.patch_dtype,
                "patch_on_device": False,
            },
        },
        "2": {
            "class_type": "LTXAVTextEncoderLoader",
            "inputs": {"text_encoder": args.text_encoder, "ckpt_name": args.text_connector, "device": text_device},
        },
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_text}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative_text}},
        "6": {
            "class_type": "LTXVConditioning",
            "inputs": {"positive": ["4", 0], "negative": ["5", 0], "frame_rate": args.fps},
        },
        "7": {
            "class_type": "EmptyLTXVLatentVideo",
            "inputs": {
                "width": spatial_dims["effective_width"],
                "height": spatial_dims["effective_height"],
                "length": length,
                "batch_size": 1,
            },
        },
        "8": {"class_type": "LTXVAudioVAELoader", "inputs": {"ckpt_name": args.audio_vae}},
        "9": {
            "class_type": "LTXVEmptyLatentAudio",
            "inputs": {"frames_number": length, "frame_rate": int(round(args.fps)), "batch_size": 1, "audio_vae": ["8", 0]},
        },
        "10": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["7", 0], "audio_latent": ["9", 0]}},
        "11": {
            "class_type": "LTXVScheduler",
            "inputs": {
                "steps": args.steps,
                "max_shift": args.max_shift,
                "base_shift": args.base_shift,
                "stretch": True,
                "terminal": args.terminal,
                "latent": ["10", 0],
            },
        },
        "12": {
            "class_type": "CFGGuider",
            "inputs": {"model": model_source, "positive": ["6", 0], "negative": ["6", 1], "cfg": args.cfg},
        },
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": args.sampler}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "15": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {"noise": ["14", 0], "guider": ["12", 0], "sampler": ["13", 0], "sigmas": ["11", 0], "latent_image": ["10", 0]},
        },
        "16": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["15", 0]}},
        "17": {"class_type": "VAELoader", "inputs": {"vae_name": args.video_vae}},
        "18": {
            "class_type": "VAEDecodeTiled",
            "inputs": {"samples": ["16", 0], "vae": ["17", 0], "tile_size": args.vae_tile, "overlap": 64, "temporal_size": args.vae_temporal, "temporal_overlap": 4},
        },
        "20": {"class_type": "CreateVideo", "inputs": {"images": ["18", 0], "fps": args.fps}},
        "21": {"class_type": "SaveVideo", "inputs": {"video": ["20", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"}},
    }
    if args.lora_strength != 0:
        prompt["3"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": args.lora, "strength_model": args.lora_strength},
        }
    return prompt, prefix, spatial_dims


def _minimal_gguf_init_module_text() -> str:
    return (
        "# only import if running as a custom node\n"
        "try:\n"
        "    import comfy.utils\n"
        "except ImportError:\n"
        "    pass\n"
        "else:\n"
        "    from .nodes import NODE_CLASS_MAPPINGS\n"
        "    NODE_DISPLAY_NAME_MAPPINGS = {k:v.TITLE for k,v in NODE_CLASS_MAPPINGS.items()}\n"
        "    __all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']\n"
    )


def install_hook_bridge() -> None:
    init_path = REMOTE_COMFY_ROOT / "custom_nodes" / "ComfyUI-GGUF" / "__init__.py"
    original_init_text = init_path.read_text(encoding="utf-8")
    sanitized_init_text = original_init_text
    marker_index = sanitized_init_text.find(HOOK_BRIDGE_MARKER_PREFIX)
    if marker_index >= 0:
        sanitized_init_text = sanitized_init_text[:marker_index].rstrip()
    if "NODE_CLASS_MAPPINGS" not in sanitized_init_text:
        sanitized_init_text = _minimal_gguf_init_module_text().rstrip()
    if sanitized_init_text != original_init_text.rstrip():
        backup_path = init_path.with_suffix(".py.ggufusion-bak")
        if not backup_path.exists():
            backup_path.write_text(original_init_text, encoding="utf-8")
        init_path.write_text(sanitized_init_text + "\n", encoding="utf-8")
    bridge = r'''

# GGUFusion env-controlled hook bridge v40
try:
    import atexit
    import functools
    import importlib.util
    import json
    import logging
    import os
    import signal
    import sys
    import time

    if (
        os.environ.get("GGUFUSION_COMFY_TIMING") == "1"
        or os.environ.get("GGUFUSION_COMFY_HOOKS") == "1"
        or os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
        or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
        or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
    ):
        _workspace = os.environ.get("GGUFUSION_WORKSPACE", "/tmp/ggufusion-workspace")
        for _path in (os.path.join(_workspace, "src"), os.path.join(_workspace, "scripts")):
            if _path not in sys.path:
                sys.path.insert(0, _path)
        _comfy_root = os.getcwd()
        _utils_dir = os.path.join(_comfy_root, "utils")
        _utils_init = os.path.join(_utils_dir, "__init__.py")
        if os.path.isfile(_utils_init):
            _utils_spec = importlib.util.spec_from_file_location(
                "utils",
                _utils_init,
                submodule_search_locations=[_utils_dir],
            )
            if _utils_spec is not None and _utils_spec.loader is not None:
                _utils_module = importlib.util.module_from_spec(_utils_spec)
                sys.modules["utils"] = _utils_module
                _utils_spec.loader.exec_module(_utils_module)
        _existing_utils = sys.modules.get("utils")
        if _existing_utils is not None and not hasattr(_existing_utils, "__path__"):
            sys.modules.pop("utils", None)

        _rec = None
        _states = {}
        _restores = []
        _gguf_hook_retry_state = {
            "schema": "ggufusion.gguf_hook_retry.v1",
            "enabled": (
                os.environ.get("GGUFUSION_COMFY_HOOKS") == "1"
                or os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
                or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
                or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
            ),
            "attempts": 0,
            "successful_groups": [],
            "pending_groups": [],
            "last_reason": None,
            "last_attempt_at_ms": None,
            "last_success_at_ms": None,
        }
        _allow_direct_linear_cold_build_env = os.environ.get("GGUFUSION_DIRECT_LINEAR_ALLOW_COLD_BUILD")
        _allow_direct_linear_cold_build_default = (
            _allow_direct_linear_cold_build_env not in {"0", "false", "False", "no", "NO"}
        )
        _timing = {
            "schema": "ggufusion.comfy_timing.v1",
            "sampler_custom_advanced_calls": 0,
            "sampler_custom_advanced_wall_ms": 0.0,
            "sampler_custom_advanced_cuda_ms": 0.0,
            "sampler_custom_advanced_last": None,
            "cfg_guider_sample_calls": 0,
            "cfg_guider_sample_wall_ms": 0.0,
            "cfg_guider_sample_cuda_ms": 0.0,
            "cfg_guider_sample_last": None,
            "cfg_guider_inner_sample_calls": 0,
            "cfg_guider_inner_sample_wall_ms": 0.0,
            "cfg_guider_inner_sample_cuda_ms": 0.0,
            "cfg_guider_inner_sample_last": None,
            "sampler_phases": {},
            "sampler_phase_events": [],
            "partially_load_events": [],
            "sync_cuda": os.environ.get("GGUFUSION_COMFY_TIMING_SYNC") == "1",
        }
        _node_timing = {
            "schema": "ggufusion.comfy_node_timing.v1",
            "sync_cuda": os.environ.get("GGUFUSION_COMFY_TIMING_SYNC") == "1",
            "calls": 0,
            "total_wall_ms": 0.0,
            "by_class": {},
            "by_node": {},
            "by_prompt": {},
            "last": [],
        }
        _patched_cast_cache_profile_transition = {
            "enabled": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_PROFILE_FIRST_PROMPT") == "1",
            "first_prompt_id": None,
            "plan_built_at_prompt_id": None,
            "attempts": 0,
        }

        def _record_timing_bucket(bucket, key, elapsed_ms, status=None):
            if key is None:
                key = "unknown"
            key = str(key)
            entry = bucket.setdefault(key, {"calls": 0, "total_wall_ms": 0.0, "last_wall_ms": None})
            entry["calls"] += 1
            entry["total_wall_ms"] += elapsed_ms
            entry["last_wall_ms"] = elapsed_ms
            if status is not None:
                entry["last_status"] = status

        def _record_sampler_phase(name, elapsed_ms, status=None, detail=None):
            _record_timing_bucket(_timing["sampler_phases"], name, elapsed_ms, status)
            event = {
                "name": str(name),
                "elapsed_ms": elapsed_ms,
                "status": status,
            }
            if detail is not None:
                event["detail"] = detail
            _timing["sampler_phase_events"].append(event)
            if len(_timing["sampler_phase_events"]) > 256:
                del _timing["sampler_phase_events"][:-256]

        def _safe_model_detail(model_patcher):
            try:
                model = getattr(model_patcher, "model", None)
                inner = getattr(model, "model", None)
                loaded_size = getattr(model_patcher, "loaded_size", None)
                model_size = getattr(model_patcher, "model_size", None)
                current_device = getattr(model_patcher, "current_loaded_device", None)
                return {
                    "patcher_id": id(model_patcher),
                    "model_id": id(model),
                    "inner_model_id": id(inner),
                    "class": type(model_patcher).__name__,
                    "model_class": type(inner).__name__ if inner is not None else None,
                    "load_device": str(getattr(model_patcher, "load_device", None)),
                    "offload_device": str(getattr(model_patcher, "offload_device", None)),
                    "current_device": str(current_device()) if callable(current_device) else None,
                    "loaded_size": loaded_size() if callable(loaded_size) else None,
                    "model_size": model_size() if callable(model_size) else None,
                    "is_dynamic": bool(model_patcher.is_dynamic()) if hasattr(model_patcher, "is_dynamic") else None,
                }
            except Exception as exc:
                return {"detail_error": repr(exc)}

        def _record_partially_load_event(phase_name, model_patcher, device_to, extra_memory, force_patch_weights, elapsed_ms, status, result, before_detail):
            after_detail = _safe_model_detail(model_patcher)
            event = {
                "phase": str(phase_name),
                "elapsed_ms": elapsed_ms,
                "status": status,
                "device_to": str(device_to),
                "extra_memory": float(extra_memory) if isinstance(extra_memory, (int, float)) else repr(extra_memory),
                "force_patch_weights": bool(force_patch_weights),
                "result": result if result is None or isinstance(result, (int, float, str, bool)) else repr(result),
                "before": before_detail,
                "after": after_detail,
            }
            _timing["partially_load_events"].append(event)
            if len(_timing["partially_load_events"]) > 64:
                del _timing["partially_load_events"][:-64]

        def _record_node_timing(prompt_id, node_id, class_type, elapsed_ms, status=None):
            prompt_key = str(prompt_id) if prompt_id is not None else "unknown"
            node_key = str(node_id) if node_id is not None else "unknown"
            class_key = str(class_type) if class_type is not None else "unknown"
            _node_timing["calls"] += 1
            _node_timing["total_wall_ms"] += elapsed_ms
            _record_timing_bucket(_node_timing["by_class"], class_key, elapsed_ms, status)
            _record_timing_bucket(_node_timing["by_node"], node_key, elapsed_ms, status)
            _node_timing["by_node"][node_key]["class_type"] = class_key
            prompt_entry = _node_timing["by_prompt"].setdefault(
                prompt_key,
                {"calls": 0, "total_wall_ms": 0.0, "by_class": {}, "by_node": {}},
            )
            prompt_entry["calls"] += 1
            prompt_entry["total_wall_ms"] += elapsed_ms
            _record_timing_bucket(prompt_entry["by_class"], class_key, elapsed_ms, status)
            _record_timing_bucket(prompt_entry["by_node"], node_key, elapsed_ms, status)
            prompt_entry["by_node"][node_key]["class_type"] = class_key
            _node_timing["last"].append(
                {
                    "prompt_id": prompt_key,
                    "node_id": node_key,
                    "class_type": class_key,
                    "elapsed_ms": elapsed_ms,
                    "status": status,
                }
            )
            if len(_node_timing["last"]) > 128:
                del _node_timing["last"][:-128]

        def _maybe_sync_cuda():
            if not _timing["sync_cuda"]:
                return
            try:
                import torch as _torch
                _cuda = getattr(_torch, "cuda", None)
                _sync = getattr(_cuda, "synchronize", None)
                if callable(_sync):
                    _sync()
            except Exception:
                pass

        def _patched_cast_cache_free_bytes_by_device():
            try:
                import ltx_sulphur_comfy_sampler_probe as _ggf
            except Exception:
                return {}
            try:
                snapshot = _ggf._cuda_memory_snapshot()
            except Exception:
                return {}
            if not isinstance(snapshot, dict) or not snapshot.get("available"):
                return {}
            devices = snapshot.get("devices")
            if not isinstance(devices, list):
                return {}
            free_bytes_by_device = {}
            for item in devices:
                if not isinstance(item, dict):
                    continue
                logical = item.get("logical")
                free_bytes = item.get("free_bytes")
                if logical is None or not isinstance(free_bytes, (int, float)):
                    continue
                free_bytes_by_device[str(logical)] = int(free_bytes)
            return free_bytes_by_device

        def _maybe_finalize_patched_cast_cache_profile(prompt_id):
            if not _patched_cast_cache_profile_transition["enabled"] or prompt_id is None:
                return
            prompt_key = str(prompt_id)
            first_prompt_id = _patched_cast_cache_profile_transition["first_prompt_id"]
            if first_prompt_id is None:
                _patched_cast_cache_profile_transition["first_prompt_id"] = prompt_key
                return
            if prompt_key == first_prompt_id:
                return
            if _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] is not None:
                return
            state = _states.get("gguf_patched_cast_cache")
            if state is None:
                _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] = prompt_key
                return
            if getattr(state, "admission_plan_built", False):
                _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] = prompt_key
                return
            _patched_cast_cache_profile_transition["attempts"] += 1
            try:
                if hasattr(state, "set_profiling_enabled"):
                    state.set_profiling_enabled(False)
                if getattr(state, "auto_budget", False) and hasattr(state, "apply_auto_budget"):
                    state.apply_auto_budget(
                        enabled=True,
                        free_bytes_by_device=_patched_cast_cache_free_bytes_by_device(),
                        reserve_bytes=int(getattr(state, "auto_budget_reserve_bytes", 0) or 0),
                        max_extra_bytes_per_device=getattr(state, "auto_budget_max_extra_bytes_per_device", None),
                    )
                if hasattr(state, "build_admission_plan"):
                    state.build_admission_plan()
                _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] = prompt_key
                if _rec is not None:
                    _rec.mark(
                        "gguf_patched_cast_cache.admission_plan_built",
                        {
                            "first_prompt_id": first_prompt_id,
                            "measured_prompt_id": prompt_key,
                            "attempts": _patched_cast_cache_profile_transition["attempts"],
                            "plan": getattr(state, "_admission_plan_payload", lambda: None)(),
                        },
                    )
            except Exception:
                logging.exception("GGUFusion patched cast cache admission build failed before prompt %s", prompt_key)

        def _install_execution_node_timing():
            try:
                import execution as _execution

                _original_execute_node = getattr(_execution, "execute", None)
                if _original_execute_node is None or getattr(_original_execute_node, "_ggufusion_node_timed", False):
                    return

                @functools.wraps(_original_execute_node)
                async def _timed_execute_node(*args, **kwargs):
                    _maybe_install_pending_gguf_hooks("execution_before", allow_direct_linear_cold_build=False)
                    _dynprompt = kwargs.get("dynprompt")
                    if _dynprompt is None and len(args) > 1:
                        _dynprompt = args[1]
                    _node_id = kwargs.get("current_item")
                    if _node_id is None and len(args) > 3:
                        _node_id = args[3]
                    _prompt_id = kwargs.get("prompt_id")
                    if _prompt_id is None and len(args) > 6:
                        _prompt_id = args[6]
                    _class_type = None
                    try:
                        if _dynprompt is not None and _node_id is not None:
                            _node = _dynprompt.get_node(_node_id)
                            if isinstance(_node, dict):
                                _class_type = _node.get("class_type")
                    except Exception:
                        _class_type = None
                    _status = None
                    _maybe_finalize_patched_cast_cache_profile(_prompt_id)
                    _maybe_sync_cuda()
                    _started = time.perf_counter()
                    try:
                        _result = await _original_execute_node(*args, **kwargs)
                        try:
                            if isinstance(_result, tuple) and len(_result) > 0:
                                _status = getattr(_result[0], "name", str(_result[0]))
                        except Exception:
                            _status = None
                        return _result
                    finally:
                        _maybe_sync_cuda()
                        _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                        _record_node_timing(_prompt_id, _node_id, _class_type, _elapsed_ms, _status)
                        _maybe_install_pending_gguf_hooks("execution_after", allow_direct_linear_cold_build=False)

                _timed_execute_node._ggufusion_node_timed = True
                _execution.execute = _timed_execute_node
            except Exception:
                logging.exception("GGUFusion execution node timing hook install failed")

        class _JsonState:
            def __init__(self, payload):
                self.payload = payload

            def to_json(self):
                return dict(self.payload)

        def _add_state(name, pair):
            _restore, _state = pair
            _restores.append(_restore)
            _states[name] = _state

        _states["gguf_hook_retry"] = _JsonState(_gguf_hook_retry_state)

        def _state_installed(state):
            return bool(getattr(state, "installed", False))

        def _state_has_activity(state):
            if state is None:
                return False
            if _state_installed(state):
                return True
            if not bool(getattr(state, "enabled", True)):
                return True
            activity_fields = (
                "calls",
                "load_calls",
                "hits",
                "misses",
                "stores",
                "entry_count",
                "profile_calls",
                "total_calls",
            )
            for field in activity_fields:
                value = getattr(state, field, None)
                if isinstance(value, (int, float)) and value > 0:
                    return True
            entries = getattr(state, "entries", None)
            if isinstance(entries, dict) and entries:
                return True
            items = getattr(state, "items", None)
            if isinstance(items, dict) and items:
                return True
            return False

        def _state_unavailable_for_later(state):
            skips = getattr(state, "skips", None)
            if isinstance(skips, dict):
                retryable = (
                    "gguf_ops_module_not_loaded",
                    "gguf_dequant_module_not_loaded",
                    "gguf_nodes_module_not_loaded",
                )
                if any(skips.get(reason) for reason in retryable):
                    return True
            return False

        def _remember_gguf_install_result(name, restore, state, *, required):
            _states[name] = state
            resolved = (
                _state_installed(state)
                or _state_has_activity(state)
                or not required
                or not _state_unavailable_for_later(state)
            )
            if resolved:
                _restores.append(restore)
            if resolved:
                if name not in _gguf_hook_retry_state["successful_groups"]:
                    _gguf_hook_retry_state["successful_groups"].append(name)
            elif required and _state_unavailable_for_later(state):
                if name not in _gguf_hook_retry_state["pending_groups"]:
                    _gguf_hook_retry_state["pending_groups"].append(name)
            else:
                try:
                    restore()
                except Exception:
                    logging.exception("GGUFusion unused restore failed for %s", name)

        def _compact_gguf_pending_groups():
            installed = set(_gguf_hook_retry_state["successful_groups"])
            pending = []
            for name in _gguf_hook_retry_state["pending_groups"]:
                if name not in installed and name not in pending:
                    pending.append(name)
            _gguf_hook_retry_state["pending_groups"] = pending

        def _gguf_dequant_cache_install_args(_ggf):
            return {
                "enabled": os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE") == "1",
                "max_bytes_per_device": int(
                    os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_MAX_BYTES_PER_DEVICE", str(2 * 1024 * 1024 * 1024))
                ),
                "min_bytes": int(os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_MIN_BYTES", "1")),
                "max_tensor_bytes": None
                if not os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_MAX_TENSOR_BYTES")
                else int(os.environ["GGUFUSION_GGUF_DEQUANT_CACHE_MAX_TENSOR_BYTES"]),
                "record_entries": os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_RECORD_ENTRIES") == "1",
                "top_entries": int(os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_TOP_ENTRIES", "20")),
                "runtime_reserve_bytes": int(
                    os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_RUNTIME_RESERVE_BYTES", "0")
                ),
            }

        def _gguf_patched_cast_cache_install_args(_ggf):
            return {
                "enabled": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE") == "1",
                "max_bytes_per_device": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MAX_BYTES_PER_DEVICE", str(2 * 1024 * 1024 * 1024))
                ),
                "min_bytes": int(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MIN_BYTES", "1")),
                "max_tensor_bytes": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MAX_TENSOR_BYTES")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_MAX_TENSOR_BYTES"]),
                "record_entries": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_RECORD_ENTRIES", "1") != "0",
                "top_entries": int(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_TOP_ENTRIES", "20")),
                "admission_policy": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_ADMISSION_POLICY", "first-fit"),
                "admission_score": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_ADMISSION_SCORE", "cast-ms"),
                "min_cast_ms_per_mib": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MIN_CAST_MS_PER_MIB")
                else float(os.environ["GGUFUSION_PATCHED_CAST_CACHE_MIN_CAST_MS_PER_MIB"]),
                "target_cast_ms_coverage": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_TARGET_CAST_MS_COVERAGE")
                else float(os.environ["GGUFUSION_PATCHED_CAST_CACHE_TARGET_CAST_MS_COVERAGE"]),
                "profiling_enabled": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_PROFILE_FIRST_PROMPT") == "1",
                "shape_filter": _ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER")),
                "enable_cold_replacement": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_COLD_REPLACEMENT") == "1",
                "evict_after_hits": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS")
                else int(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS")),
                "evict_after_hits_require_budget_exhaustion": (
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS_REQUIRE_BUDGET_EXHAUSTION") == "1"
                ),
                "pool_shape_filtered_cuda_dequant": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_POOL_SHAPE_FILTERED_CUDA_DEQUANT") == "1",
                "pool_rejected_cuda_dequant": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_POOL_REJECTED_CUDA_DEQUANT") == "1",
                "auto_budget": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET") == "1",
                "auto_budget_reserve_bytes": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_RESERVE_BYTES", str(1 * 1024 * 1024 * 1024))
                ),
                "auto_budget_max_extra_bytes_per_device": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_MAX_EXTRA_BYTES_PER_DEVICE")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_MAX_EXTRA_BYTES_PER_DEVICE"]),
                "runtime_reserve_bytes": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_RUNTIME_RESERVE_BYTES", str(1024 * 1024 * 1024))
                ),
                "shape_filter_auto_promote_after_skips": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS"]),
                "shape_filter_auto_promote_max_shapes": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES"]),
                "disable_low_reuse_shapes": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_DISABLE_LOW_REUSE_SHAPES") == "1",
                "low_reuse_shape_miss_threshold": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_LOW_REUSE_MISS_THRESHOLD", "0")
                ),
                "low_reuse_shape_zero_hit_window": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_LOW_REUSE_ZERO_HIT_WINDOW", "0")
                ),
            }

        def _gguf_core_hooks_enabled():
            return os.environ.get("GGUFUSION_COMFY_HOOKS") == "1"

        def _gguf_profile_hooks_requested():
            return (
                os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
                or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
                or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
            )

        def _install_available_gguf_hooks(reason, *, allow_direct_linear_cold_build=None):
            if not _gguf_core_hooks_enabled() and not _gguf_profile_hooks_requested():
                return
            if _rec is None:
                return
            try:
                import ltx_sulphur_comfy_sampler_probe as _ggf
            except Exception:
                logging.exception("GGUFusion GGUF hook retry import failed")
                return
            _gguf_hook_retry_state["attempts"] += 1
            _gguf_hook_retry_state["last_reason"] = reason
            _gguf_hook_retry_state["last_attempt_at_ms"] = int(time.time() * 1000)
            if allow_direct_linear_cold_build is None:
                allow_direct_linear_cold_build = _allow_direct_linear_cold_build_default

            if _gguf_core_hooks_enabled():
                constant_state = _states.get("gguf_dequant_constant_cache")
                constant_payload = getattr(constant_state, "payload", None)
                if not isinstance(constant_payload, dict):
                    constant_payload = {
                        "schema": "ggufusion.gguf_dequant_constant_cache.retry.v1",
                        "installed": False,
                        "skips": {},
                    }
                if not constant_payload.get("installed"):
                    dequant_module = _ggf._find_gguf_dequant_module()
                    if dequant_module is None:
                        skips = constant_payload.setdefault("skips", {})
                        skips["gguf_dequant_module_not_loaded"] = skips.get("gguf_dequant_module_not_loaded", 0) + 1
                        if "gguf_dequant_constant_cache" not in _gguf_hook_retry_state["pending_groups"]:
                            _gguf_hook_retry_state["pending_groups"].append("gguf_dequant_constant_cache")
                    else:
                        _restores.append(_ggf._install_gguf_dequant_constant_cache(_rec, enabled=True))
                        constant_payload["installed"] = True
                        constant_payload["dequant_module"] = getattr(dequant_module, "__name__", None)
                        if "gguf_dequant_constant_cache" not in _gguf_hook_retry_state["successful_groups"]:
                            _gguf_hook_retry_state["successful_groups"].append("gguf_dequant_constant_cache")
                    _states["gguf_dequant_constant_cache"] = _JsonState(constant_payload)

            required_hooks = []
            if _gguf_core_hooks_enabled():
                required_hooks.extend(
                    [
                        "gguf_cast_device_fastpath",
                        "gguf_q4k_cuda_dequant",
                        "gguf_q5k_cuda_dequant",
                        "gguf_q6k_cuda_dequant",
                        "gguf_dequant_cache",
                        "gguf_patched_cast_cache",
                    ]
                )
            if _gguf_core_hooks_enabled() and os.environ.get("GGUFUSION_ENABLE_DIRECT_LINEAR") == "1":
                required_hooks.extend(["gguf_q4k_direct_linear", "gguf_q5k_direct_linear", "gguf_q6k_direct_linear"])
            if os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH") == "1":
                required_hooks.append("ltx_attention_fastpath")
            if os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH") == "1":
                required_hooks.append("ltx_execution_graph")
            if os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1":
                required_hooks.append("gguf_dequant_profile")
            if os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1":
                required_hooks.append("gguf_linear_profile")
            if os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1":
                required_hooks.append("gguf_materialization_profile")
            if os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1":
                required_hooks.append("gguf_load_deferred_sync")
            if os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1":
                required_hooks.append("gguf_async_weight_transfer")
            if os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1":
                required_hooks.append("gguf_patched_lora_bypass_linear")
            if os.environ.get("GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL") == "1":
                required_hooks.append("ltx_attention_sequence_parallel")

            def _needs_install(name):
                state = _states.get(name)
                return (
                    name in required_hooks
                    and name not in _gguf_hook_retry_state["successful_groups"]
                    and not _state_has_activity(state)
                )

            if _needs_install("gguf_cast_device_fastpath"):
                _remember_gguf_install_result(
                    "gguf_cast_device_fastpath",
                    *_ggf._install_gguf_cast_device_fastpath(
                        _rec,
                        enabled=os.environ.get("GGUFUSION_GGUF_CAST_DEVICE_FASTPATH", "1") != "0",
                    ),
                    required=True,
                )
            if _needs_install("gguf_q4k_cuda_dequant"):
                _remember_gguf_install_result(
                    "gguf_q4k_cuda_dequant",
                    *_ggf._install_gguf_q4k_cuda_dequant(_rec, enabled=True),
                    required=True,
                )
            if _needs_install("gguf_q5k_cuda_dequant"):
                _remember_gguf_install_result(
                    "gguf_q5k_cuda_dequant",
                    *_ggf._install_gguf_q5k_cuda_dequant(_rec, enabled=True),
                    required=True,
                )
            if _needs_install("gguf_q6k_cuda_dequant"):
                _remember_gguf_install_result(
                    "gguf_q6k_cuda_dequant",
                    *_ggf._install_gguf_q6k_cuda_dequant(_rec, enabled=True),
                    required=True,
                )
            if _needs_install("gguf_q4k_direct_linear"):
                _remember_gguf_install_result(
                    "gguf_q4k_direct_linear",
                    *_ggf._install_gguf_q4k_direct_linear(
                        _rec,
                        enabled=True,
                        rows_per_block=int(os.environ.get("GGUFUSION_Q4K_ROWS_PER_BLOCK", "16")),
                        dequant_mode=os.environ.get("GGUFUSION_Q4K_DEQUANT_MODE", "half"),
                        shape_filter=_ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER")),
                        shape_filter_auto_promote_after_skips=(
                            None
                            if os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS") is None
                            else int(os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS", "0"))
                        ),
                        shape_filter_auto_promote_max_shapes=(
                            None
                            if os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES") is None
                            else int(os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES", "0"))
                        ),
                        allow_cold_build=bool(allow_direct_linear_cold_build),
                    ),
                    required=True,
                )
            if _needs_install("gguf_q5k_direct_linear"):
                _remember_gguf_install_result(
                    "gguf_q5k_direct_linear",
                    *_ggf._install_gguf_q5k_direct_linear(
                        _rec,
                        enabled=True,
                        rows_per_block=int(os.environ.get("GGUFUSION_Q5K_ROWS_PER_BLOCK", "16")),
                        shape_filter=_ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_Q5K_SHAPE_FILTER")),
                        allow_cold_build=bool(allow_direct_linear_cold_build),
                    ),
                    required=True,
                )
            if _needs_install("gguf_q6k_direct_linear"):
                _remember_gguf_install_result(
                    "gguf_q6k_direct_linear",
                    *_ggf._install_gguf_q6k_direct_linear(
                        _rec,
                        enabled=True,
                        rows_per_block=int(os.environ.get("GGUFUSION_Q6K_ROWS_PER_BLOCK", "16")),
                        shape_filter=_ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_Q6K_SHAPE_FILTER")),
                        allow_cold_build=bool(allow_direct_linear_cold_build),
                    ),
                    required=True,
                )
            if _needs_install("ltx_attention_fastpath"):
                _remember_gguf_install_result(
                    "ltx_attention_fastpath",
                    *_ggf._install_ltx_attention_fastpath(
                        _rec,
                        enabled=True,
                        backend=os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH_BACKEND", "auto"),
                        sdpa_kernel=os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH_SDPA_KERNEL", "auto"),
                        min_tokens=int(os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH_MIN_TOKENS", "16")),
                    ),
                    required=True,
                )
            if _needs_install("ltx_execution_graph"):
                _remember_gguf_install_result(
                    "ltx_execution_graph",
                    *_ggf._install_ltx_execution_graph(
                        _rec,
                        enabled=True,
                        backend=os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_BACKEND", "torch_compile"),
                        mode=os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_MODE", "reduce-overhead"),
                        fullgraph=os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_FULLGRAPH") == "1",
                        dynamic=_ggf._parse_optional_bool_flag(
                            os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_DYNAMIC", "auto")
                        ),
                        dynamic_runtime_fallback=(
                            os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_DYNAMIC_RUNTIME_FALLBACK", "0") == "1"
                        ),
                    ),
                    required=True,
                )
            if _needs_install("ltx_attention_sequence_parallel"):
                _remember_gguf_install_result(
                    "ltx_attention_sequence_parallel",
                    *_ggf._install_ltx_attention_sequence_parallel(
                        _rec,
                        enabled=True,
                        devices=_ggf._parse_device_csv(os.environ.get("GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL_DEVICES", "")),
                        min_tokens=int(os.environ.get("GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL_MIN_TOKENS", "16")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_dequant_cache"):
                _remember_gguf_install_result(
                    "gguf_dequant_cache",
                    *_ggf._install_gguf_dequant_cache(_rec, **_gguf_dequant_cache_install_args(_ggf)),
                    required=True,
                )
            if _needs_install("gguf_patched_cast_cache"):
                _remember_gguf_install_result(
                    "gguf_patched_cast_cache",
                    *_ggf._install_gguf_patched_cast_cache(_rec, **_gguf_patched_cast_cache_install_args(_ggf)),
                    required=True,
                )
            if _needs_install("gguf_dequant_profile"):
                _remember_gguf_install_result(
                    "gguf_dequant_profile",
                    *_ggf._install_gguf_dequant_profile(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE_TOP_ENTRIES", "20")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_linear_profile"):
                _remember_gguf_install_result(
                    "gguf_linear_profile",
                    *_ggf._install_gguf_linear_profile(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE_TOP_ENTRIES", "20")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_materialization_profile"):
                _remember_gguf_install_result(
                    "gguf_materialization_profile",
                    *_ggf._install_gguf_materialization_profile(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE_TOP_ENTRIES", "20")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_load_deferred_sync"):
                _remember_gguf_install_result(
                    "gguf_load_deferred_sync",
                    *_ggf._install_gguf_load_deferred_sync(
                        _rec,
                        enabled=True,
                    ),
                    required=True,
                )
            if _needs_install("gguf_async_weight_transfer"):
                _remember_gguf_install_result(
                    "gguf_async_weight_transfer",
                    *_ggf._install_gguf_async_weight_transfer(
                        _rec,
                        enabled=True,
                    ),
                    required=True,
                )
            if _needs_install("gguf_patched_lora_bypass_linear"):
                _remember_gguf_install_result(
                    "gguf_patched_lora_bypass_linear",
                    *_ggf._install_gguf_patched_lora_bypass_linear(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR_TOP_ENTRIES", "20")),
                        delta_mode=os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DELTA_MODE", "factorized"),
                        direct_base=os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE") == "1",
                        direct_base_rows_per_block=int(os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_ROWS_PER_BLOCK", "16")),
                        direct_base_dequant_mode=os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_DEQUANT_MODE", "half"),
                        spec_cache_max_bytes=None
                        if not os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_SPEC_CACHE_MAX_BYTES")
                        else int(os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_SPEC_CACHE_MAX_BYTES")),
                    ),
                    required=True,
                )
            _compact_gguf_pending_groups()
            if not _gguf_hook_retry_state["pending_groups"]:
                _gguf_hook_retry_state["last_success_at_ms"] = int(time.time() * 1000)

        def _maybe_install_pending_gguf_hooks(reason, *, allow_direct_linear_cold_build=None):
            if not _gguf_core_hooks_enabled() and not _gguf_profile_hooks_requested():
                return
            if _gguf_hook_retry_state["attempts"] == 0 or _gguf_hook_retry_state["pending_groups"]:
                _install_available_gguf_hooks(
                    reason,
                    allow_direct_linear_cold_build=allow_direct_linear_cold_build,
                )

        _resident_guard_controller = None

        def _install_aimdo_multi_device_init():
            state = {
                "schema": "ggufusion.aimdo_multi_device_init.v1",
                "enabled": bool(os.environ.get("GGUFUSION_AIMDO_DEVICES")),
                "requested": os.environ.get("GGUFUSION_AIMDO_DEVICES"),
                "attempts": 0,
                "success": False,
                "devices": [],
                "lib_rebind_installed": False,
                "lib_rebind_attempts": 0,
                "lib_rebind_successes": 0,
                "lib_rebound_modules": [],
                "model_vbar_guard_installed": False,
                "wrapped_control_methods": [],
                "fallbacks": {},
            }

            def _patch_aimdo_model_vbar_guard(module):
                original_reset = getattr(module, "vbars_reset_watermark_limits", None)
                if not callable(original_reset) or getattr(original_reset, "_ggufusion_aimdo_guarded", False):
                    return

                @functools.wraps(original_reset)
                def _guarded_reset(*args, __original=original_reset, **kwargs):
                    aimdo_lib = getattr(module, "lib", None)
                    aimdo_control = getattr(module, "control", None)
                    devctxs = getattr(aimdo_control, "devctxs", None) if aimdo_control is not None else None
                    if aimdo_lib is None or not devctxs:
                        state["fallbacks"]["model_vbar_reset_skipped_uninitialized"] = (
                            state["fallbacks"].get("model_vbar_reset_skipped_uninitialized", 0) + 1
                        )
                        return None
                    return __original(*args, **kwargs)

                _guarded_reset._ggufusion_aimdo_guarded = True
                setattr(module, "vbars_reset_watermark_limits", _guarded_reset)
                state["model_vbar_guard_installed"] = True

            def _rebind_aimdo_lib_modules(_aimdo_control):
                state["lib_rebind_attempts"] += 1
                if getattr(_aimdo_control, "lib", None) is None:
                    state["fallbacks"]["rebind_no_lib"] = state["fallbacks"].get("rebind_no_lib", 0) + 1
                    return False
                rebound = []
                for module_name in ("comfy_aimdo.model_vbar", "comfy_aimdo.vram_buffer", "comfy_aimdo.host_buffer"):
                    module = sys.modules.get(module_name)
                    if module is None:
                        continue
                    try:
                        importlib.reload(module)
                        rebound.append(module_name)
                    except Exception:
                        state["fallbacks"][f"rebind_reload_failed:{module_name}"] = (
                            state["fallbacks"].get(f"rebind_reload_failed:{module_name}", 0) + 1
                        )
                        if hasattr(module, "lib"):
                            try:
                                setattr(module, "lib", _aimdo_control.lib)
                                rebound.append(module_name)
                            except Exception:
                                state["fallbacks"][f"rebind_set_failed:{module_name}"] = (
                                    state["fallbacks"].get(f"rebind_set_failed:{module_name}", 0) + 1
                                )
                    if module_name == "comfy_aimdo.model_vbar":
                        try:
                            _patch_aimdo_model_vbar_guard(module)
                        except Exception:
                            state["fallbacks"]["model_vbar_guard_exception"] = (
                                state["fallbacks"].get("model_vbar_guard_exception", 0) + 1
                            )
                if rebound:
                    state["lib_rebound_modules"] = sorted(set(state["lib_rebound_modules"]) | set(rebound))
                state["lib_rebind_successes"] += 1
                return True

            def _wrap_aimdo_control(_aimdo_control):
                for method_name in ("init", "init_device", "init_devices"):
                    original = getattr(_aimdo_control, method_name, None)
                    if not callable(original) or getattr(original, "_ggufusion_aimdo_rebind_wrapped", False):
                        continue

                    @functools.wraps(original)
                    def _wrapped(*args, __original=original, **kwargs):
                        result = __original(*args, **kwargs)
                        try:
                            _rebind_aimdo_lib_modules(_aimdo_control)
                        except Exception:
                            state["fallbacks"]["rebind_exception"] = state["fallbacks"].get("rebind_exception", 0) + 1
                            logging.exception("GGUFusion aimdo lib rebind failed")
                        return result

                    _wrapped._ggufusion_aimdo_rebind_wrapped = True
                    setattr(_aimdo_control, method_name, _wrapped)
                    state["wrapped_control_methods"].append(method_name)
                state["lib_rebind_installed"] = True

            requested = state["requested"]
            try:
                import comfy_aimdo.control as _aimdo_control
                import comfy_aimdo.model_vbar as _aimdo_model_vbar

                _patch_aimdo_model_vbar_guard(_aimdo_model_vbar)

                _wrap_aimdo_control(_aimdo_control)
                _rebind_aimdo_lib_modules(_aimdo_control)

                if not state["enabled"] or not requested:
                    return state

                import comfy.memory_management as _memory_management
                import comfy.model_patcher as _model_patcher

                devices = [int(item.strip()) for item in requested.split(",") if item.strip()]
                state["devices"] = devices
                if len(devices) <= 1:
                    state["fallbacks"]["single_device_request"] = state["fallbacks"].get("single_device_request", 0) + 1
                state["attempts"] += 1
                try:
                    _aimdo_control.deinit()
                except Exception:
                    state["fallbacks"]["deinit_exception"] = state["fallbacks"].get("deinit_exception", 0) + 1
                    logging.exception("GGUFusion aimdo deinit before multi-device init failed")
                if not _aimdo_control.init():
                    state["fallbacks"]["init_failed"] = state["fallbacks"].get("init_failed", 0) + 1
                    return state
                init_devices = devices
                if os.environ.get("GGUFUSION_TEXT_ENCODER_DISABLE_DYNAMIC") == "1":
                    init_devices = devices[:1]
                    state["fallbacks"]["text_encoder_disable_dynamic_single_aimdo"] = (
                        state["fallbacks"].get("text_encoder_disable_dynamic_single_aimdo", 0) + 1
                    )
                if not _aimdo_control.init_devices(init_devices):
                    state["fallbacks"]["init_devices_failed"] = state["fallbacks"].get("init_devices_failed", 0) + 1
                    return state

                _rebind_aimdo_lib_modules(_aimdo_control)

                _model_patcher.CoreModelPatcher = _model_patcher.ModelPatcherDynamic
                _memory_management.aimdo_enabled = True
                state["success"] = True
                state["initialized_devices"] = init_devices
                logging.warning("GGUFusion aimdo device init enabled for devices: %s", init_devices)
            except Exception:
                state["fallbacks"]["exception"] = state["fallbacks"].get("exception", 0) + 1
                logging.exception("GGUFusion aimdo multi-device init failed")
            return state

        def _clone_conditioning_result(result):
            try:
                if not isinstance(result, tuple) or len(result) != 1:
                    return result
                conds = result[0]
                if not isinstance(conds, list):
                    return result
                cloned = []
                for item in conds:
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                        cloned.append([item[0], dict(item[1])])
                    else:
                        cloned.append(item)
                return (cloned,)
            except Exception:
                return result

        def _conditioning_tensor_identities(tensor, meta=None):
            stable_identity = getattr(tensor, "_ggufusion_stable_cache_identity", None)
            attention_identity = getattr(tensor, "_ggufusion_attention_context_cache_identity", None)
            if not isinstance(stable_identity, tuple) and isinstance(meta, dict):
                meta_stable = meta.get("_ggufusion_stable_cache_identity")
                if isinstance(meta_stable, tuple):
                    stable_identity = meta_stable
            if not isinstance(attention_identity, tuple) and isinstance(meta, dict):
                meta_attention = meta.get("_ggufusion_attention_context_cache_identity")
                if isinstance(meta_attention, tuple):
                    attention_identity = meta_attention
            return stable_identity, attention_identity

        def _apply_conditioning_tensor_identities(tensor, stable_identity, attention_identity):
            try:
                if isinstance(stable_identity, tuple):
                    setattr(tensor, "_ggufusion_stable_cache_identity", stable_identity)
                if isinstance(attention_identity, tuple):
                    setattr(tensor, "_ggufusion_attention_context_cache_identity", attention_identity)
                elif isinstance(stable_identity, tuple):
                    setattr(tensor, "_ggufusion_attention_context_cache_identity", ("stable", stable_identity))
            except Exception:
                pass
            return tensor

        def _annotate_conditioning_result(result, stable_identity):
            try:
                if not isinstance(stable_identity, tuple) or not isinstance(result, tuple) or len(result) != 1:
                    return result
                conds = result[0]
                if not isinstance(conds, list):
                    return result
                structured_indices = [
                    index
                    for index, item in enumerate(conds)
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict)
                ]
                multi_entry = len(structured_indices) > 1
                annotated = []
                for index, item in enumerate(conds):
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                        entry_identity = stable_identity + (int(index),) if multi_entry else stable_identity
                        tensor = _apply_conditioning_tensor_identities(item[0], entry_identity, ("stable", entry_identity))
                        meta = dict(item[1])
                        meta["_ggufusion_stable_cache_identity"] = entry_identity
                        meta["_ggufusion_attention_context_cache_identity"] = ("stable", entry_identity)
                        annotated.append([tensor, meta])
                    else:
                        annotated.append(item)
                return (annotated,)
            except Exception:
                logging.exception("GGUFusion conditioning identity annotate failed")
                return result

        def _move_conditioning_result(result, target_device):
            try:
                if not target_device or not isinstance(result, tuple) or len(result) != 1:
                    return result
                conds = result[0]
                if not isinstance(conds, list):
                    return result
                moved = []
                changed = False
                for item in conds:
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                        tensor = item[0]
                        meta = dict(item[1])
                        tensor_stable_identity, tensor_attention_identity = _conditioning_tensor_identities(tensor, meta)
                        if hasattr(tensor, "to") and str(getattr(tensor, "device", "")) != str(target_device):
                            tensor = tensor.to(target_device)
                            tensor = _apply_conditioning_tensor_identities(
                                tensor,
                                tensor_stable_identity,
                                tensor_attention_identity,
                            )
                            changed = True
                        for key, value in list(meta.items()):
                            if hasattr(value, "to") and str(getattr(value, "device", "")) != str(target_device):
                                moved_value = value.to(target_device)
                                if key in {
                                    "_ggufusion_stable_cache_identity",
                                    "_ggufusion_attention_context_cache_identity",
                                }:
                                    meta[key] = value
                                else:
                                    value_stable_identity, value_attention_identity = _conditioning_tensor_identities(value)
                                    meta[key] = _apply_conditioning_tensor_identities(
                                        moved_value,
                                        value_stable_identity,
                                        value_attention_identity,
                                    )
                                changed = True
                            elif isinstance(value, list):
                                new_values = []
                                value_changed = False
                                for sub_value in value:
                                    if hasattr(sub_value, "to") and str(getattr(sub_value, "device", "")) != str(target_device):
                                        moved_sub_value = sub_value.to(target_device)
                                        sub_stable_identity, sub_attention_identity = _conditioning_tensor_identities(sub_value)
                                        new_values.append(
                                            _apply_conditioning_tensor_identities(
                                                moved_sub_value,
                                                sub_stable_identity,
                                                sub_attention_identity,
                                            )
                                        )
                                        value_changed = True
                                    else:
                                        new_values.append(sub_value)
                                if value_changed:
                                    meta[key] = new_values
                                    changed = True
                        moved.append([tensor, meta])
                    else:
                        moved.append(item)
                return (moved,) if changed else result
            except Exception:
                logging.exception("GGUFusion conditioning device move failed")
                return result

        def _stable_clip_cache_key(clip, text):
            tokenizer = getattr(clip, "tokenizer", None)
            cond_stage_model = getattr(clip, "cond_stage_model", None)
            patcher = getattr(clip, "patcher", None)
            model_options = getattr(patcher, "model_options", None)
            return (
                type(clip).__module__,
                type(clip).__qualname__,
                type(tokenizer).__module__,
                type(tokenizer).__qualname__,
                id(tokenizer),
                type(cond_stage_model).__module__,
                type(cond_stage_model).__qualname__,
                id(cond_stage_model),
                repr(getattr(clip, "layer_idx", None)),
                repr(sorted((getattr(clip, "tokenizer_options", {}) or {}).items())),
                repr(model_options),
                id(getattr(clip, "apply_hooks_to_conds", None)),
                str(text),
            )

        def gguf_clip_release_excluded_models(clip):
            patcher = getattr(clip, "patcher", None)
            if patcher is None:
                return []
            return [patcher]

        def _is_cuda_oom_exception(exc):
            try:
                text = repr(exc).lower()
                return "outofmemoryerror" in text or "out of memory" in text or "cuda" in text and "memory" in text
            except Exception:
                return False

        def _install_clip_text_encode_cache():
            state = {
                "schema": "ggufusion.clip_text_encode_cache.v1",
                "enabled": os.environ.get("GGUFUSION_CLIP_ENCODE_CACHE") == "1",
                "hits": 0,
                "misses": 0,
                "stores": 0,
                "conditioning_moves": 0,
                "device_context_switches": 0,
                "fallbacks": {},
                "entries": 0,
                "key_mode": "stable_clip_components",
            }
            if not state["enabled"]:
                return None, state
            try:
                import nodes as _nodes

                _cls = getattr(_nodes, "CLIPTextEncode", None)
                _original_encode = getattr(_cls, "encode", None) if _cls is not None else None
                if _original_encode is None or getattr(_original_encode, "_ggufusion_clip_cached", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state
                _cache = {}

                def _fallback(reason):
                    state["fallbacks"][reason] = state["fallbacks"].get(reason, 0) + 1

                def _encode_with_clip_device(self, clip, text):
                    clip_device = None
                    try:
                        clip_device = getattr(getattr(clip, "patcher", None), "load_device", None)
                    except Exception:
                        clip_device = None
                    if clip_device is not None and getattr(clip_device, "type", None) == "cuda":
                        import torch as _torch
                        state["device_context_switches"] += 1
                        with _torch.cuda.device(clip_device):
                            return _original_encode(self, clip, text)
                    return _original_encode(self, clip, text)

                @functools.wraps(_original_encode)
                def _cached_encode(self, clip, text):
                    try:
                        forced_hooks = getattr(getattr(clip, "patcher", None), "forced_hooks", None)
                        if forced_hooks is not None or getattr(clip, "use_clip_schedule", False):
                            _fallback("scheduled_or_hooked_clip")
                            return _encode_with_clip_device(self, clip, text)
                        key = _stable_clip_cache_key(clip, text)
                        cached = _cache.get(key)
                        if cached is not None:
                            state["hits"] += 1
                            return _clone_conditioning_result(cached)
                        state["misses"] += 1
                        excluded_models = gguf_clip_release_excluded_models(clip)
                        if _resident_guard_controller is not None and os.environ.get("GGUFUSION_SKIP_RESIDENT_RELEASE_FOR_CLIP") != "1":
                            try:
                                _resident_guard_controller.get("release_for_clip", lambda **_kwargs: None)(
                                    exclude_models=excluded_models
                                )
                            except Exception:
                                _fallback("resident_release_exception")
                                logging.exception("GGUFusion resident GGUF release before CLIP encode failed")
                        try:
                            result = _encode_with_clip_device(self, clip, text)
                        except Exception as exc:
                            if _resident_guard_controller is None or not _is_cuda_oom_exception(exc):
                                raise
                            _fallback("resident_retry_after_oom")
                            try:
                                _resident_guard_controller.get("release_for_clip_oom", lambda **_kwargs: None)(
                                    exclude_models=excluded_models
                                )
                            except Exception:
                                _fallback("resident_oom_release_exception")
                                logging.exception("GGUFusion resident GGUF full release after CLIP OOM failed")
                                raise
                            result = _encode_with_clip_device(self, clip, text)
                        result = _annotate_conditioning_result(result, ("clip_text_encode",) + tuple(key))
                        output_device = os.environ.get("GGUFUSION_CONDITIONING_OUTPUT_DEVICE")
                        if output_device:
                            moved = _move_conditioning_result(result, output_device)
                            if moved is not result:
                                state["conditioning_moves"] += 1
                            result = moved
                        result = _annotate_conditioning_result(result, ("clip_text_encode",) + tuple(key))
                        _cache[key] = _clone_conditioning_result(result)
                        state["stores"] += 1
                        state["entries"] = len(_cache)
                        return _clone_conditioning_result(result)
                    except Exception:
                        _fallback("exception")
                        logging.exception("GGUFusion CLIPTextEncode cache fallback")
                        return _encode_with_clip_device(self, clip, text)

                _cached_encode._ggufusion_clip_cached = True
                _cls.encode = _cached_encode

                def _restore():
                    _cls.encode = _original_encode

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion CLIPTextEncode cache install failed")
                return None, state

        def _install_unet_loader_cache():
            state = {
                "schema": "ggufusion.unet_loader_cache.v1",
                "enabled": os.environ.get("GGUFUSION_UNET_LOADER_CACHE") == "1",
                "hits": 0,
                "misses": 0,
                "stores": 0,
                "fallbacks": {},
                "entries": 0,
            }
            if not state["enabled"]:
                return None, state
            try:
                _cls = None
                _source = None
                for _module_name, _module in list(sys.modules.items()):
                    if not _module_name.endswith(".nodes") and _module_name != "nodes":
                        continue
                    _mappings = getattr(_module, "NODE_CLASS_MAPPINGS", None)
                    if not isinstance(_mappings, dict):
                        continue
                    _candidate = _mappings.get("UnetLoaderGGUFAdvanced") or _mappings.get("UnetLoaderGGUF")
                    if _candidate is not None:
                        _cls = _candidate
                        _source = _module_name
                        break
                if _cls is None:
                    try:
                        from custom_nodes.ComfyUI_GGUF import nodes as _gguf_nodes  # type: ignore
                    except Exception:
                        _gguf_nodes = None
                    _mappings = getattr(_gguf_nodes, "NODE_CLASS_MAPPINGS", {}) if _gguf_nodes is not None else {}
                    _cls = _mappings.get("UnetLoaderGGUFAdvanced") or _mappings.get("UnetLoaderGGUF")
                    _source = "custom_nodes.ComfyUI_GGUF.nodes"
                _original_load_unet = getattr(_cls, "load_unet", None) if _cls is not None else None
                if _original_load_unet is None or getattr(_original_load_unet, "_ggufusion_unet_cached", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state
                state["source_module"] = _source
                state["class_name"] = getattr(_cls, "__name__", repr(_cls))
                _cache = {}

                @functools.wraps(_original_load_unet)
                def _cached_load_unet(self, unet_name, dequant_dtype=None, patch_dtype=None, patch_on_device=None):
                    try:
                        key = (str(unet_name), str(dequant_dtype), str(patch_dtype), bool(patch_on_device))
                        cached = _cache.get(key)
                        if cached is not None:
                            state["hits"] += 1
                            return cached
                        state["misses"] += 1
                        result = _original_load_unet(self, unet_name, dequant_dtype, patch_dtype, patch_on_device)
                        _cache[key] = result
                        state["stores"] += 1
                        state["entries"] = len(_cache)
                        return result
                    except Exception:
                        state["fallbacks"]["exception"] = state["fallbacks"].get("exception", 0) + 1
                        logging.exception("GGUFusion UnetLoaderGGUF cache fallback")
                        return _original_load_unet(self, unet_name, dequant_dtype, patch_dtype, patch_on_device)

                _cached_load_unet._ggufusion_unet_cached = True
                _cls.load_unet = _cached_load_unet

                def _restore():
                    _cls.load_unet = _original_load_unet

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion UnetLoaderGGUF cache install failed")
                return None, state

        def _install_ltxav_text_encoder_device_override():
            state = {
                "schema": "ggufusion.text_encoder_device_override.v2",
                "enabled": bool(os.environ.get("GGUFUSION_TEXT_ENCODER_DEVICE")),
                "target": os.environ.get("GGUFUSION_TEXT_ENCODER_DEVICE"),
                "calls": 0,
                "overrides": 0,
                "load_clip_calls": 0,
                "load_clip_overrides": 0,
                "clip_type_overrides": {},
                "fallbacks": {},
            }
            target = state["target"]
            if not state["enabled"] or not target:
                return None, state
            try:
                import torch as _torch
                import comfy.sd as _comfy_sd
                restores = []
                force_text_device = os.environ.get("GGUFUSION_FORCE_TEXT_ENCODER_DEVICE") == "1"
                forced_clip_types = {
                    item.strip().lower()
                    for item in os.environ.get("GGUFUSION_TEXT_ENCODER_CLIP_TYPES", "").split(",")
                    if item.strip()
                }

                def _clip_type_name(clip_type):
                    name = getattr(clip_type, "name", None)
                    if name:
                        return str(name).lower()
                    return str(clip_type).split(".")[-1].lower()

                def _should_override_clip_type(clip_type):
                    name = _clip_type_name(clip_type)
                    if force_text_device and not forced_clip_types:
                        return True
                    return name in forced_clip_types

                _original_load_clip = getattr(_comfy_sd, "load_clip", None)
                if _original_load_clip is not None and not getattr(_original_load_clip, "_ggufusion_text_device_override", False):
                    @functools.wraps(_original_load_clip)
                    def _load_clip_override(ckpt_paths, embedding_directory=None, clip_type=_comfy_sd.CLIPType.STABLE_DIFFUSION, model_options={}, disable_dynamic=False):
                        try:
                            state["load_clip_calls"] += 1
                            if not _should_override_clip_type(clip_type):
                                return _original_load_clip(ckpt_paths, embedding_directory, clip_type, model_options, disable_dynamic)
                            options = dict(model_options or {})
                            torch_device = _torch.device(target)
                            options["load_device"] = torch_device
                            options["offload_device"] = torch_device
                            state["load_clip_overrides"] += 1
                            clip_type_name = _clip_type_name(clip_type)
                            state["clip_type_overrides"][clip_type_name] = state["clip_type_overrides"].get(clip_type_name, 0) + 1
                            force_non_dynamic = os.environ.get("GGUFUSION_TEXT_ENCODER_DISABLE_DYNAMIC") == "1"
                            if force_non_dynamic:
                                state["fallbacks"]["disable_dynamic_text_encoder"] = state["fallbacks"].get("disable_dynamic_text_encoder", 0) + 1
                            return _original_load_clip(ckpt_paths, embedding_directory, clip_type, options, disable_dynamic or force_non_dynamic)
                        except Exception:
                            state["fallbacks"]["load_clip_override_exception"] = state["fallbacks"].get("load_clip_override_exception", 0) + 1
                            logging.exception("GGUFusion comfy.sd.load_clip text-device override failed")
                        return _original_load_clip(ckpt_paths, embedding_directory, clip_type, model_options, disable_dynamic)

                    _load_clip_override._ggufusion_text_device_override = True
                    _comfy_sd.load_clip = _load_clip_override
                    restores.append(lambda: setattr(_comfy_sd, "load_clip", _original_load_clip))

                try:
                    import comfy_extras.nodes_lt_audio as _lt_audio
                except Exception:
                    _lt_audio = None
                _cls = getattr(_lt_audio, "LTXAVTextEncoderLoader", None) if _lt_audio is not None else None
                _original_execute = getattr(_cls, "execute", None) if _cls is not None else None
                if _original_execute is None or getattr(_original_execute, "_ggufusion_text_device_override", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return (lambda: [restore() for restore in restores]) if restores else None, state

                @functools.wraps(_original_execute)
                def _execute_override(cls, text_encoder, ckpt_name, device="default"):
                    state["calls"] += 1
                    if os.environ.get("GGUFUSION_FORCE_TEXT_ENCODER_DEVICE") == "1":
                        try:
                            clip_type = _lt_audio.comfy.sd.CLIPType.LTXV
                            clip_path1 = _lt_audio.folder_paths.get_full_path_or_raise("text_encoders", text_encoder)
                            clip_path2 = _lt_audio.folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
                            torch_device = _torch.device(target)
                            model_options = {
                                "load_device": torch_device,
                                "offload_device": torch_device,
                            }
                            clip = _lt_audio.comfy.sd.load_clip(
                                ckpt_paths=[clip_path1, clip_path2],
                                embedding_directory=_lt_audio.folder_paths.get_folder_paths("embeddings"),
                                clip_type=clip_type,
                                model_options=model_options,
                            )
                            state["overrides"] += 1
                            return _lt_audio.io.NodeOutput(clip)
                        except Exception:
                            state["fallbacks"]["override_exception"] = state["fallbacks"].get("override_exception", 0) + 1
                            logging.exception("GGUFusion LTXAV text encoder device override failed")
                    return _original_execute(text_encoder, ckpt_name, device)

                _execute_override._ggufusion_text_device_override = True
                _cls.execute = classmethod(_execute_override)

                def _restore():
                    _cls.execute = _original_execute
                    for restore in restores:
                        restore()

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion LTXAV text encoder device override install failed")
                return None, state

        def _install_vae_device_override():
            state = {
                "schema": "ggufusion.vae_device_override.v1",
                "enabled": bool(os.environ.get("GGUFUSION_VAE_DEVICE")),
                "target": os.environ.get("GGUFUSION_VAE_DEVICE"),
                "calls": 0,
                "overrides": 0,
                "explicit_device_bypass": 0,
                "fallbacks": {},
            }
            target = state["target"]
            if not state["enabled"] or not target:
                return None, state
            try:
                import torch as _torch
                import comfy.sd as _comfy_sd

                _original_init = getattr(_comfy_sd.VAE, "__init__", None)
                if _original_init is None or getattr(_original_init, "_ggufusion_vae_device_override", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state

                @functools.wraps(_original_init)
                def _init_override(self, sd=None, device=None, config=None, dtype=None, metadata=None):
                    state["calls"] += 1
                    selected_device = device
                    if selected_device is None:
                        try:
                            selected_device = _torch.device(target)
                            state["overrides"] += 1
                        except Exception:
                            state["fallbacks"]["device_parse_exception"] = state["fallbacks"].get("device_parse_exception", 0) + 1
                            logging.exception("GGUFusion VAE device override parse failed")
                            selected_device = device
                    else:
                        state["explicit_device_bypass"] += 1
                    return _original_init(self, sd=sd, device=selected_device, config=config, dtype=dtype, metadata=metadata)

                _init_override._ggufusion_vae_device_override = True
                _comfy_sd.VAE.__init__ = _init_override

                def _restore():
                    _comfy_sd.VAE.__init__ = _original_init

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion VAE device override install failed")
                return None, state

        def _install_unet_dtype_override():
            state = {
                "schema": "ggufusion.unet_dtype_override.v1",
                "enabled": bool(os.environ.get("GGUFUSION_FORCE_UNET_DTYPE")),
                "target": os.environ.get("GGUFUSION_FORCE_UNET_DTYPE"),
                "calls": 0,
                "overrides": 0,
                "fallbacks": {},
                "last": [],
            }
            target = state["target"]
            if not state["enabled"] or not target:
                return None, state
            try:
                import torch as _torch
                import comfy.sd as _comfy_sd

                dtype = getattr(_torch, str(target), None)
                if dtype is None:
                    state["fallbacks"]["unknown_dtype"] = state["fallbacks"].get("unknown_dtype", 0) + 1
                    return None, state

                _original_load_diffusion = getattr(_comfy_sd, "load_diffusion_model_state_dict", None)
                if _original_load_diffusion is None or getattr(_original_load_diffusion, "_ggufusion_unet_dtype_override", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state

                @functools.wraps(_original_load_diffusion)
                def _load_diffusion_dtype_override(sd, model_options={}, *args, **kwargs):
                    state["calls"] += 1
                    options = dict(model_options or {})
                    previous = options.get("dtype", options.get("weight_dtype"))
                    options["dtype"] = dtype
                    state["overrides"] += 1
                    state["last"].append({"target": str(dtype), "previous": str(previous)})
                    if len(state["last"]) > 16:
                        del state["last"][:-16]
                    return _original_load_diffusion(sd, model_options=options, *args, **kwargs)

                _load_diffusion_dtype_override._ggufusion_unet_dtype_override = True
                _comfy_sd.load_diffusion_model_state_dict = _load_diffusion_dtype_override

                def _restore():
                    _comfy_sd.load_diffusion_model_state_dict = _original_load_diffusion

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion UNet dtype override install failed")
                return None, state

        def _install_resident_gguf_guard():
            state = {
                "schema": "ggufusion.resident_gguf_guard.v2",
                "enabled": os.environ.get("GGUFUSION_RESIDENT_GGUF_GUARD") == "1",
                "protected_unload_calls": 0,
                "protected_clone_detaches": 0,
                "allowed_unloads": 0,
                "clip_releases": 0,
                "clip_release_unloaded": 0,
                "clip_release_partial": 0,
                "clip_release_skipped": 0,
                "clip_oom_releases": 0,
                "clip_release_target_free_mib": float(os.environ.get("GGUFUSION_RESIDENT_CLIP_TARGET_FREE_MIB", "1536")),
                "clip_release_mode": os.environ.get("GGUFUSION_RESIDENT_CLIP_RELEASE_MODE", "oom-only"),
                "clip_release_max_models_per_call": max(
                    0, int(os.environ.get("GGUFUSION_RESIDENT_CLIP_RELEASE_MAX_MODELS_PER_CALL", "0") or "0")
                ),
                "clip_release_cooldown_ms": max(0, int(os.environ.get("GGUFUSION_RESIDENT_CLIP_RELEASE_COOLDOWN_MS", "0") or "0")),
                "max_protected_models": int(os.environ.get("GGUFUSION_RESIDENT_GGUF_MAX_PROTECTED_MODELS", "0") or "0"),
                "clip_release_calls_total": 0,
                "clip_release_calls_executed": 0,
                "clip_release_calls_skipped_cooldown": 0,
                "clip_release_calls_skipped_no_gguf_loaded": 0,
                "clip_release_calls_noop": 0,
                "clip_release_scanned_models_total": 0,
                "clip_release_actioned_models_total": 0,
                "clip_release_last_called_at_ms": 0,
                "clip_release_last_elapsed_ms": 0.0,
                "clip_release_last_reason": "",
                "clip_release_last_target_free": None,
                "clip_release_last_effective_free_before": None,
                "clip_release_last_effective_free_after": None,
                "clip_release_last_scanned_models": 0,
                "clip_release_last_actioned_models": 0,
                "clip_release_last_total_loaded_models": 0,
                "clip_release_last_loaded_model_classes": [],
                "protected_model_ids": [],
                "cap_unprotected_models": 0,
                "allowed_unloads_by_cap": 0,
                "protect_enabled": True,
                "fallbacks": {},
                "last": [],
            }
            if not state["enabled"]:
                return [], state, None
            restores = []
            _protected_model_ids = set()

            def _remember(kind, detail):
                entry = {"kind": kind}
                entry.update(detail)
                state["last"].append(entry)
                if len(state["last"]) > 64:
                    del state["last"][:-64]

            def _is_gguf_model(model):
                try:
                    if model is None:
                        return False
                    if type(model).__name__ == "GGUFModelPatcher":
                        return True
                    inner = getattr(model, "model", None)
                    if inner is not None and "LTXAV" in type(inner).__name__ and type(model).__name__.startswith("GGUF"):
                        return True
                except Exception:
                    return False
                return False

            def _as_model_list(models):
                if isinstance(models, (list, tuple)):
                    return list(models)
                return [models]

            def _unique_models(models):
                seen = set()
                unique = []
                for model in models:
                    ident = id(model)
                    if ident in seen:
                        continue
                    seen.add(ident)
                    unique.append(model)
                return unique

            def _select_protected_models(requested_models, current_loaded):
                cap = int(state.get("max_protected_models") or 0)
                requested_gguf = _unique_models([model for model in requested_models if _is_gguf_model(model)])
                existing_gguf = _unique_models(
                    [
                        getattr(loaded, "model", None)
                        for loaded in current_loaded
                        if _is_gguf_model(getattr(loaded, "model", None))
                    ]
                )
                if cap <= 0:
                    return _unique_models(requested_gguf + existing_gguf), []
                selected = requested_gguf[-cap:]
                remaining = max(0, cap - len(selected))
                if remaining:
                    selected = _unique_models(selected + list(reversed(existing_gguf))[:remaining])
                selected_ids = {id(model) for model in selected}
                unprotected = [model for model in existing_gguf if id(model) not in selected_ids]
                return selected, unprotected

            def _release_for_clip(force_full=False, exclude_models=None):
                _started = time.perf_counter()
                _call_ts_ms = int(time.time() * 1000)
                try:
                    import torch as _torch
                    import comfy.model_management as _model_management

                    def _loaded_size_bytes(model):
                        try:
                            size = model.loaded_size() if hasattr(model, "loaded_size") else None
                        except Exception:
                            return 0
                        return int(size or 0)

                    def _effective_free_bytes(device):
                        free_mem = 0
                        cuda_free_mem = None
                        try:
                            if device is not None and hasattr(_torch, "cuda"):
                                with _torch.cuda.device(device):
                                    cuda_free_mem = int(_torch.cuda.mem_get_info()[0])
                        except Exception:
                            cuda_free_mem = None
                        try:
                            free_mem = _model_management.get_free_memory(device) if device is not None else 0
                        except Exception:
                            free_mem = 0
                        effective_free = cuda_free_mem if cuda_free_mem is not None else int(free_mem)
                        return int(effective_free), int(free_mem), cuda_free_mem

                    released = 0
                    partial = 0
                    skipped = 0
                    scanned_models = 0
                    actioned_models = 0
                    effective_free_before = None
                    effective_free_after = None

                    state["clip_release_calls_total"] += 1
                    state["clip_release_last_reason"] = "clip_oom_retry" if force_full else "clip_miss"
                    cooldown_ms = max(0, int(state.get("clip_release_cooldown_ms") or 0))
                    last_called_at_ms = int(state.get("clip_release_last_called_at_ms") or 0)
                    release_mode = str(state.get("clip_release_mode", "oom-only"))
                    if not force_full and release_mode == "oom-only":
                        state["clip_release_calls_noop"] += 1
                        _remember(
                            "clip_release_skip_mode",
                            {
                                "mode": release_mode,
                                "reason": "clip_miss_oom_only",
                            },
                        )
                        return
                    if not force_full and cooldown_ms > 0 and last_called_at_ms > 0:
                        since_last_ms = _call_ts_ms - last_called_at_ms
                        if since_last_ms >= 0 and since_last_ms < cooldown_ms:
                            state["clip_release_calls_skipped_cooldown"] += 1
                            _remember(
                                "clip_release_cooldown_skip",
                                {
                                    "cooldown_ms": cooldown_ms,
                                    "since_last_ms": since_last_ms,
                                    "remaining_ms": cooldown_ms - since_last_ms,
                                },
                            )
                            return

                    current_loaded = list(getattr(_model_management, "current_loaded_models", []))
                    excluded_models = _unique_models(
                        [model for model in _as_model_list(exclude_models) if _is_gguf_model(model)]
                    )
                    excluded_model_ids = {id(model) for model in excluded_models}
                    loaded_model_classes = []
                    for loaded in current_loaded:
                        model = getattr(loaded, "model", None)
                        if model is None:
                            continue
                        model_name = type(model).__name__
                        inner = getattr(model, "model", None)
                        if inner is not None:
                            model_name = f"{model_name}->{type(inner).__name__}"
                        loaded_model_classes.append(model_name)
                    state["clip_release_last_total_loaded_models"] = len(current_loaded)
                    state["clip_release_last_loaded_model_classes"] = loaded_model_classes[:16]

                    gguf_loaded = [
                        loaded
                        for loaded in current_loaded
                        if _is_gguf_model(getattr(loaded, "model", None))
                        and id(getattr(loaded, "model", None)) not in excluded_model_ids
                    ]
                    if not gguf_loaded:
                        state["clip_release_calls_skipped_no_gguf_loaded"] += 1
                        state["clip_release_calls_noop"] += 1
                        state["clip_release_last_reason"] = "clip_miss_no_gguf_loaded"
                        state["clip_release_last_scanned_models"] = 0
                        state["clip_release_last_actioned_models"] = 0
                        state["clip_release_last_effective_free_before"] = None
                        state["clip_release_last_effective_free_after"] = None
                        _remember(
                            "clip_release_skip_no_gguf_loaded",
                            {
                                "reason": "no_gguf_loaded_at_release_point",
                                "loaded_model_classes": loaded_model_classes[:8],
                                "loaded_model_count": len(current_loaded),
                                "excluded_model_count": len(excluded_models),
                            },
                        )
                        return

                    state["protect_enabled"] = False
                    state["clip_releases"] += 1
                    state["clip_release_calls_executed"] += 1
                    state["clip_release_last_called_at_ms"] = _call_ts_ms
                    if force_full:
                        state["clip_oom_releases"] += 1
                    target_free = max(0, int(float(state.get("clip_release_target_free_mib", 1024)) * 1024 * 1024))
                    state["clip_release_last_target_free"] = target_free
                    max_models_per_call = max(0, int(state.get("clip_release_max_models_per_call") or 0))
                    if max_models_per_call > 0 and len(gguf_loaded) > max_models_per_call:
                        gguf_loaded = sorted(
                            gguf_loaded,
                            key=lambda loaded: _loaded_size_bytes(getattr(loaded, "model", None)),
                            reverse=True,
                        )[:max_models_per_call]
                        _remember(
                            "clip_release_model_cap",
                            {
                                "total_gguf_models": len([loaded for loaded in current_loaded if _is_gguf_model(getattr(loaded, "model", None))]),
                                "scanned_models": len(gguf_loaded),
                                "max_models_per_call": max_models_per_call,
                            },
                        )
                    scanned_models = len(gguf_loaded)
                    state["clip_release_scanned_models_total"] += scanned_models
                    observe_device = None
                    if gguf_loaded:
                        observe_device = getattr(gguf_loaded[0], "device", None) or getattr(getattr(gguf_loaded[0], "model", None), "load_device", None)
                        effective_free_before, _free_before, _cuda_before = _effective_free_bytes(observe_device)
                    for loaded in gguf_loaded:
                        model = getattr(loaded, "model", None)
                        before = _loaded_size_bytes(model)
                        if before and before > 0:
                            try:
                                device = getattr(loaded, "device", None) or getattr(model, "load_device", None)
                                effective_free, free_mem, cuda_free_mem = _effective_free_bytes(device)
                                if effective_free_before is None:
                                    effective_free_before = effective_free
                                if force_full or release_mode == "full":
                                    memory_to_free = 1e32
                                else:
                                    memory_to_free = max(0, target_free - effective_free)
                                if memory_to_free != 1e32 and before is not None and before <= memory_to_free:
                                    memory_to_free = max(0, before - (256 * 1024 * 1024))
                                if memory_to_free <= 0:
                                    skipped += 1
                                    _remember(
                                        "clip_release_skip",
                                        {
                                            "model_id": id(model),
                                            "loaded_size": before,
                                            "free_memory": int(free_mem),
                                            "cuda_free_memory": cuda_free_mem,
                                            "target_free": target_free,
                                        },
                                    )
                                    continue
                                actioned_models += 1
                                if loaded.model_unload(memory_to_free):
                                    try:
                                        _model_management.current_loaded_models.remove(loaded)
                                    except ValueError:
                                        pass
                                    released += 1
                                    kind = "clip_release_full_oom" if force_full else "clip_release_full"
                                else:
                                    partial += 1
                                    kind = "clip_release_partial"
                                _remember(
                                    kind,
                                    {
                                        "model_id": id(model),
                                        "loaded_size": before,
                                        "memory_to_free": int(memory_to_free),
                                        "free_memory_before": int(free_mem),
                                        "cuda_free_memory_before": cuda_free_mem,
                                        "loaded_size_after": model.loaded_size() if hasattr(model, "loaded_size") else None,
                                    },
                                )
                            except Exception as exc:
                                state["fallbacks"]["clip_release_unload_exception"] = state["fallbacks"].get("clip_release_unload_exception", 0) + 1
                                _remember("clip_release_error", {"model_id": id(model), "error": repr(exc)})
                    if observe_device is not None:
                        effective_free_after, _free_after, _cuda_after = _effective_free_bytes(observe_device)
                    state["clip_release_actioned_models_total"] += actioned_models
                    state["clip_release_last_scanned_models"] = scanned_models
                    state["clip_release_last_actioned_models"] = actioned_models
                    state["clip_release_last_effective_free_before"] = effective_free_before
                    state["clip_release_last_effective_free_after"] = effective_free_after
                    state["clip_release_unloaded"] += released
                    state["clip_release_partial"] += partial
                    state["clip_release_skipped"] += skipped
                    if actioned_models == 0:
                        state["clip_release_calls_noop"] += 1
                        _remember(
                            "clip_release_noop",
                            {
                                "reason": "no_actionable_model",
                                "scanned_models": scanned_models,
                                "released": released,
                                "partial": partial,
                                "skipped": skipped,
                                "effective_free_before": effective_free_before,
                                "effective_free_after": effective_free_after,
                                "target_free": target_free,
                            },
                        )
                    elif released == 0 and partial == 0:
                        state["clip_release_calls_noop"] += 1
                        _remember(
                            "clip_release_noop",
                            {
                                "reason": "no_effective_unload",
                                "scanned_models": scanned_models,
                                "actioned_models": actioned_models,
                                "released": released,
                                "partial": partial,
                                "skipped": skipped,
                                "effective_free_before": effective_free_before,
                                "effective_free_after": effective_free_after,
                                "target_free": target_free,
                            },
                        )
                    try:
                        _model_management.soft_empty_cache()
                    except Exception:
                        pass
                    try:
                        if hasattr(_torch, "cuda"):
                            _torch.cuda.empty_cache()
                    except Exception:
                        pass
                except Exception:
                    state["fallbacks"]["clip_release_exception"] = state["fallbacks"].get("clip_release_exception", 0) + 1
                    logging.exception("GGUFusion resident GGUF clip release failed")
                finally:
                    state["clip_release_last_elapsed_ms"] = (time.perf_counter() - _started) * 1000.0
                    state["protect_enabled"] = True

            try:
                import comfy.model_management as _model_management
                _loaded_cls = getattr(_model_management, "LoadedModel", None)
                _original_model_unload = getattr(_loaded_cls, "model_unload", None) if _loaded_cls is not None else None
                if _original_model_unload is not None and not getattr(_original_model_unload, "_ggufusion_resident_guarded", False):
                    @functools.wraps(_original_model_unload)
                    def _guarded_model_unload(self, memory_to_free=None, unpatch_weights=True):
                        try:
                            model = getattr(self, "model", None)
                            if state.get("protect_enabled", True) and _is_gguf_model(model):
                                if int(state.get("max_protected_models") or 0) > 0 and id(model) not in _protected_model_ids:
                                    state["allowed_unloads_by_cap"] += 1
                                    _remember(
                                        "model_unload_allowed_by_cap",
                                        {
                                            "model_id": id(model),
                                            "memory_to_free": memory_to_free if isinstance(memory_to_free, (int, float)) else repr(memory_to_free),
                                            "unpatch_weights": bool(unpatch_weights),
                                        },
                                    )
                                    return _original_model_unload(self, memory_to_free, unpatch_weights)
                                loaded_size = model.loaded_size() if hasattr(model, "loaded_size") else None
                                state["protected_unload_calls"] += 1
                                _remember(
                                    "model_unload_skip",
                                    {
                                        "model_id": id(model),
                                        "loaded_size": loaded_size,
                                        "memory_to_free": memory_to_free if isinstance(memory_to_free, (int, float)) else repr(memory_to_free),
                                        "unpatch_weights": bool(unpatch_weights),
                                    },
                                )
                                return False
                            state["allowed_unloads"] += 1
                        except Exception:
                            state["fallbacks"]["model_unload_exception"] = state["fallbacks"].get("model_unload_exception", 0) + 1
                        return _original_model_unload(self, memory_to_free, unpatch_weights)

                    _guarded_model_unload._ggufusion_resident_guarded = True
                    _loaded_cls.model_unload = _guarded_model_unload
                    restores.append(lambda: setattr(_loaded_cls, "model_unload", _original_model_unload))
            except Exception:
                state["fallbacks"]["model_unload_install_exception"] = state["fallbacks"].get("model_unload_install_exception", 0) + 1
                logging.exception("GGUFusion resident GGUF guard model_unload install failed")

            try:
                import comfy.model_management as _model_management
                _original_load_models_gpu = getattr(_model_management, "load_models_gpu", None)
                if _original_load_models_gpu is not None and not getattr(_original_load_models_gpu, "_ggufusion_resident_guarded", False):
                    @functools.wraps(_original_load_models_gpu)
                    def _guarded_load_models_gpu(models, memory_required=0, force_patch_weights=False, minimum_memory_required=None, force_full_load=False):
                        nonlocal _protected_model_ids
                        try:
                            current_loaded = getattr(_model_management, "current_loaded_models", [])
                            requested_models = _as_model_list(models)
                            protected_models, unprotected_models = _select_protected_models(requested_models, current_loaded)
                            _protected_model_ids = {id(model) for model in protected_models}
                            state["protected_model_ids"] = sorted(_protected_model_ids)
                            state["cap_unprotected_models"] += len(unprotected_models)
                            if protected_models:
                                existing = list(requested_models)
                                for protected in protected_models:
                                    if protected not in existing:
                                        existing.append(protected)
                                models = existing
                        except Exception:
                            state["fallbacks"]["keep_loaded_exception"] = state["fallbacks"].get("keep_loaded_exception", 0) + 1
                        return _original_load_models_gpu(models, memory_required, force_patch_weights, minimum_memory_required, force_full_load)

                    _guarded_load_models_gpu._ggufusion_resident_guarded = True
                    _model_management.load_models_gpu = _guarded_load_models_gpu
                    restores.append(lambda: setattr(_model_management, "load_models_gpu", _original_load_models_gpu))
            except Exception:
                state["fallbacks"]["load_models_gpu_install_exception"] = state["fallbacks"].get("load_models_gpu_install_exception", 0) + 1
                logging.exception("GGUFusion resident GGUF guard load_models_gpu install failed")

            controller = {
                "release_for_clip": _release_for_clip,
                "release_for_clip_oom": lambda **kwargs: _release_for_clip(force_full=True, **kwargs),
            }
            return restores, state, controller

        def _install_sampler_phase_timing():
            restores = []

            def _wrap_func(owner, attr, phase_name):
                original = getattr(owner, attr, None)
                if original is None or getattr(original, "_ggufusion_phase_timed", False):
                    return

                @functools.wraps(original)
                def _wrapped(*args, **kwargs):
                    _maybe_sync_cuda()
                    is_partially_load = attr == "partially_load"
                    before_detail = _safe_model_detail(args[0]) if is_partially_load and args else None
                    result = None
                    started = time.perf_counter()
                    status = "ok"
                    try:
                        result = original(*args, **kwargs)
                        return result
                    except Exception:
                        status = "exception"
                        raise
                    finally:
                        _maybe_sync_cuda()
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        _record_sampler_phase(phase_name, elapsed_ms, status)
                        if is_partially_load and args:
                            _record_partially_load_event(
                                phase_name,
                                args[0],
                                args[1] if len(args) > 1 else kwargs.get("device_to"),
                                args[2] if len(args) > 2 else kwargs.get("extra_memory", 0),
                                kwargs.get("force_patch_weights", args[3] if len(args) > 3 else False),
                                elapsed_ms,
                                status,
                                result,
                                before_detail,
                            )

                _wrapped._ggufusion_phase_timed = True
                setattr(owner, attr, _wrapped)
                restores.append(lambda owner=owner, attr=attr, original=original: setattr(owner, attr, original))

            try:
                import comfy.sampler_helpers as _sampler_helpers
                import comfy.model_management as _model_management
                import comfy.model_patcher as _model_patcher

                _wrap_func(_sampler_helpers, "prepare_model_patcher", "sampler.prepare_model_patcher")
                _wrap_func(_sampler_helpers, "prepare_sampling", "sampler.prepare_sampling")
                _wrap_func(_sampler_helpers, "cleanup_models", "sampler.cleanup_models")
                _wrap_func(_model_management, "load_models_gpu", "model_management.load_models_gpu")

                _patcher_cls = getattr(_model_patcher, "ModelPatcher", None)
                if _patcher_cls is not None:
                    _wrap_func(_patcher_cls, "pre_run", "model_patcher.pre_run")
                    _wrap_func(_patcher_cls, "cleanup", "model_patcher.cleanup")
                    _wrap_func(_patcher_cls, "partially_load", "model_patcher.partially_load")
                _dynamic_cls = getattr(_model_patcher, "ModelPatcherDynamic", None)
                if _dynamic_cls is not None:
                    _wrap_func(_dynamic_cls, "partially_load", "model_patcher_dynamic.partially_load")
                    _wrap_func(_dynamic_cls, "load", "model_patcher_dynamic.load")
            except Exception:
                logging.exception("GGUFusion sampler phase timing hook install failed")

            return restores

        def _install_sampler_timing():
            try:
                import torch as _torch
                import comfy.samplers as _comfy_samplers
                from comfy_extras import nodes_custom_sampler as _sampler_nodes

                def _sync_cuda():
                    if not _timing["sync_cuda"]:
                        return
                    _cuda = getattr(_torch, "cuda", None)
                    _sync = getattr(_cuda, "synchronize", None)
                    if callable(_sync):
                        try:
                            _sync()
                        except Exception:
                            pass

                _sampler_cls = getattr(_sampler_nodes, "SamplerCustomAdvanced", None)
                if _sampler_cls is not None:
                    _original_execute_attr = getattr(_sampler_cls, "execute", None)
                    _original_execute = getattr(_original_execute_attr, "__func__", _original_execute_attr)
                else:
                    _original_execute = None

                if _original_execute is not None:
                    @functools.wraps(_original_execute)
                    def _timed_execute(cls, noise, guider, sampler, sigmas, latent_image):
                        _sync_cuda()
                        _started = time.perf_counter()
                        try:
                            return _original_execute(cls, noise, guider, sampler, sigmas, latent_image)
                        finally:
                            _sync_cuda()
                            _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                            _timing["sampler_custom_advanced_calls"] += 1
                            _timing["sampler_custom_advanced_wall_ms"] += _elapsed_ms
                            _timing["sampler_custom_advanced_cuda_ms"] += _elapsed_ms
                            _timing["sampler_custom_advanced_last"] = {
                                "elapsed_ms": _elapsed_ms,
                                "sigmas": None if sigmas is None else int(getattr(sigmas, "shape", [0])[-1]),
                            }

                    _sampler_cls.execute = classmethod(_timed_execute)
                    _sampler_cls.sample = _sampler_cls.execute

                _guider_cls = getattr(_comfy_samplers, "CFGGuider", None)
                _original_sample = getattr(_guider_cls, "sample", None) if _guider_cls is not None else None
                if _original_sample is not None:
                    @functools.wraps(_original_sample)
                    def _timed_cfg_sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                        _sync_cuda()
                        _started = time.perf_counter()
                        try:
                            return _original_sample(self, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed)
                        finally:
                            _sync_cuda()
                            _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                            _timing["cfg_guider_sample_calls"] += 1
                            _timing["cfg_guider_sample_wall_ms"] += _elapsed_ms
                            _timing["cfg_guider_sample_cuda_ms"] += _elapsed_ms
                            _timing["cfg_guider_sample_last"] = {
                                "elapsed_ms": _elapsed_ms,
                                "sigmas": None if sigmas is None else int(getattr(sigmas, "shape", [0])[-1]),
                            }

                    _guider_cls.sample = _timed_cfg_sample

                _original_inner_sample = getattr(_guider_cls, "inner_sample", None) if _guider_cls is not None else None
                if _original_inner_sample is not None:
                    @functools.wraps(_original_inner_sample)
                    def _timed_cfg_inner_sample(self, *args, **kwargs):
                        _sync_cuda()
                        _started = time.perf_counter()
                        try:
                            return _original_inner_sample(self, *args, **kwargs)
                        finally:
                            _sync_cuda()
                            _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                            _sigmas = kwargs.get("sigmas")
                            if _sigmas is None and len(args) > 4:
                                _sigmas = args[4]
                            _timing["cfg_guider_inner_sample_calls"] += 1
                            _timing["cfg_guider_inner_sample_wall_ms"] += _elapsed_ms
                            _timing["cfg_guider_inner_sample_cuda_ms"] += _elapsed_ms
                            _timing["cfg_guider_inner_sample_last"] = {
                                "elapsed_ms": _elapsed_ms,
                                "sigmas": None if _sigmas is None else int(getattr(_sigmas, "shape", [0])[-1]),
                            }

                    _guider_cls.inner_sample = _timed_cfg_inner_sample
            except Exception:
                logging.exception("GGUFusion sampler timing hook install failed")

        _install_sampler_timing()
        _restores.extend(_install_sampler_phase_timing())
        _install_execution_node_timing()

        _state_path = os.environ.get("GGUFUSION_COMFY_HOOK_STATE")

        def _dump_hook_state(*_args):
            if not _state_path:
                return
            payload = {
                "pid": os.getpid(),
                "events": getattr(_rec, "events", []),
                "states": {
                    name: state.to_json() if hasattr(state, "to_json") else repr(state)
                    for name, state in _states.items()
                },
                "timing": dict(_timing),
                "node_timing": _node_timing,
            }
            os.makedirs(os.path.dirname(_state_path), exist_ok=True)
            with open(_state_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)

        atexit.register(_dump_hook_state)
        signal.signal(signal.SIGTERM, lambda signum, frame: (_dump_hook_state(), sys.exit(0)))

    if os.environ.get("GGUFUSION_COMFY_TIMING") == "1" or os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":
        _states["aimdo_multi_device_init"] = _JsonState(_install_aimdo_multi_device_init())

    if os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":
        _workspace = os.environ.get("GGUFUSION_WORKSPACE", "/tmp/ggufusion-workspace")
        for _path in (os.path.join(_workspace, "src"), os.path.join(_workspace, "scripts")):
            if _path not in sys.path:
                sys.path.insert(0, _path)
        _comfy_root = os.getcwd()
        _utils_dir = os.path.join(_comfy_root, "utils")
        _utils_init = os.path.join(_utils_dir, "__init__.py")
        if os.path.isfile(_utils_init):
            _utils_spec = importlib.util.spec_from_file_location(
                "utils",
                _utils_init,
                submodule_search_locations=[_utils_dir],
            )
            if _utils_spec is not None and _utils_spec.loader is not None:
                _utils_module = importlib.util.module_from_spec(_utils_spec)
                sys.modules["utils"] = _utils_module
                _utils_spec.loader.exec_module(_utils_module)
        _existing_utils = sys.modules.get("utils")
        if _existing_utils is not None and not hasattr(_existing_utils, "__path__"):
            sys.modules.pop("utils", None)
        import ltx_sulphur_comfy_sampler_probe as _ggf

        _rec = _ggf.DiagnosticRecorder(enabled=True, sync_cuda=False, include_memory=False)

        _clip_restore, _clip_state = _install_clip_text_encode_cache()
        if _clip_restore is not None:
            _restores.append(_clip_restore)
        _states["clip_text_encode_cache"] = _JsonState(_clip_state)
        _unet_restore, _unet_state = _install_unet_loader_cache()
        if _unet_restore is not None:
            _restores.append(_unet_restore)
        _states["unet_loader_cache"] = _JsonState(_unet_state)
        _text_device_restore, _text_device_state = _install_ltxav_text_encoder_device_override()
        if _text_device_restore is not None:
            _restores.append(_text_device_restore)
        _states["ltxav_text_encoder_device_override"] = _JsonState(_text_device_state)
        _vae_device_restore, _vae_device_state = _install_vae_device_override()
        if _vae_device_restore is not None:
            _restores.append(_vae_device_restore)
        _states["vae_device_override"] = _JsonState(_vae_device_state)
        _unet_dtype_restore, _unet_dtype_state = _install_unet_dtype_override()
        if _unet_dtype_restore is not None:
            _restores.append(_unet_dtype_restore)
        _states["unet_dtype_override"] = _JsonState(_unet_dtype_state)
        _resident_restores, _resident_state, _resident_guard_controller = _install_resident_gguf_guard()
        _restores.extend(_resident_restores)
        _states["resident_gguf_guard"] = _JsonState(_resident_state)
        _maybe_install_pending_gguf_hooks(
            "initial",
            allow_direct_linear_cold_build=_allow_direct_linear_cold_build_default,
        )

    if (
        os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
        or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
        or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
    ):
        import ltx_sulphur_comfy_sampler_probe as _ggf_profile
        if _rec is None:
            _rec = _ggf_profile.DiagnosticRecorder(enabled=True, sync_cuda=False, include_memory=False)
        _maybe_install_pending_gguf_hooks(
            "profile_initial",
            allow_direct_linear_cold_build=_allow_direct_linear_cold_build_default,
        )

    if "_states" in locals():
        logging.warning("GGUFusion Comfy hooks installed: %s", sorted(_states))
except Exception:
    try:
        logging.exception("GGUFusion Comfy hook install failed")
    except Exception:
        pass
'''
    bridge_path = REMOTE_WORKSPACE / "scripts" / HOOK_BRIDGE_FILENAME
    bridge_path.parent.mkdir(parents=True, exist_ok=True)
    sibling_bridge_path = Path(__file__).resolve().with_name(HOOK_BRIDGE_FILENAME)
    if sibling_bridge_path.is_file():
        try:
            if sibling_bridge_path.resolve() != bridge_path.resolve():
                bridge_path.write_text(sibling_bridge_path.read_text(encoding="utf-8").rstrip() + "\n", encoding="utf-8")
        except FileNotFoundError:
            bridge_path.write_text(bridge.lstrip() + "\n", encoding="utf-8")
    else:
        bridge_path.write_text(bridge.lstrip() + "\n", encoding="utf-8")

class GpuMonitor:
    def __init__(self, path: Path, interval: float = 0.5) -> None:
        self.path = path
        self.interval = interval
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "GpuMonitor":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "bash",
                "-lc",
                (
                    "while true; do "
                    "ts=$(date +%s%3N); "
                    "nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,power.draw "
                    "--format=csv,noheader,nounits | sed 's/, /,/g' | awk -v ts=\"$ts\" '{print ts \",\" $0}'; "
                    f"sleep {self.interval}; "
                    "done"
                ),
            ],
            stdout=self.path.open("w", encoding="utf-8"),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)


def summarize_monitor(path: Path, gpu_index: int, start_ms: int, end_ms: int) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    if not path.exists():
        return {"sample_count": 0}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            ts = int(parts[0])
            idx = int(parts[1])
        except ValueError:
            continue
        if idx != gpu_index or ts < start_ms or ts > end_ms:
            continue
        try:
            samples.append({"mem_mib": float(parts[3]), "util_pct": float(parts[4]), "power_w": float(parts[5])})
        except ValueError:
            continue
    if not samples:
        return {"sample_count": 0}
    return {
        "sample_count": len(samples),
        "peak_mem_mib": max(item["mem_mib"] for item in samples),
        "avg_mem_mib": round(sum(item["mem_mib"] for item in samples) / len(samples), 1),
        "peak_util_pct": max(item["util_pct"] for item in samples),
        "avg_util_pct": round(sum(item["util_pct"] for item in samples) / len(samples), 1),
        "avg_power_w": round(sum(item["power_w"] for item in samples) / len(samples), 1),
    }


def state_payload(result: dict[str, Any], name: str) -> dict[str, Any]:
    states = ((result.get("hook_state") or {}).get("states") or {})
    payload = states.get(name) if isinstance(states, dict) else None
    return payload if isinstance(payload, dict) else {}


def _coerce_patch_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def gguf_clip_release_excluded_models(clip: Any) -> list[Any]:
    patcher = getattr(clip, "patcher", None)
    if patcher is None:
        return []
    return [patcher]


def summarize_gguf_patch_path(result: dict[str, Any]) -> dict[str, Any]:
    patch_counts: list[int] = []
    observed_entry_count = 0
    sources: list[str] = []
    inferred_from_activity = False
    inferred_from_contract = False
    for source_name in ("gguf_linear_profile", "gguf_materialization_profile"):
        payload = state_payload(result, source_name)
        top_entries = payload.get("top_entries") if isinstance(payload, dict) else None
        if not isinstance(top_entries, list):
            continue
        if top_entries:
            sources.append(source_name)
        for item in top_entries:
            if not isinstance(item, dict):
                continue
            observed_entry_count += 1
            patch_count = _coerce_patch_count(item.get("patch_count"))
            if patch_count is not None:
                patch_counts.append(patch_count)
    unique_patch_counts = sorted(set(patch_counts))
    classification = "unknown"
    max_patch_count = None
    if unique_patch_counts:
        max_patch_count = max(unique_patch_counts)
        classification = "patch0" if max_patch_count <= 0 else "patched"
    if classification == "unknown":
        for source_name, activity_keys in (
            ("gguf_patched_cast_cache", ("hits", "stores", "evictions")),
            ("gguf_patched_lora_bypass_linear", ("calls",)),
        ):
            payload = state_payload(result, source_name)
            if not payload.get("enabled"):
                continue
            top_entries = payload.get("top_entries")
            if isinstance(top_entries, list) and top_entries:
                sources.append(source_name)
                observed_entry_count += len([item for item in top_entries if isinstance(item, dict)])
                classification = "patched"
                inferred_from_activity = True
                break
            if any(int(payload.get(key) or 0) > 0 for key in activity_keys):
                sources.append(source_name)
                classification = "patched"
                inferred_from_activity = True
                break
    preset = str(((result.get("params") or {}).get("optimization_preset") or "")).strip().lower()
    contract_expected_patch0 = preset == PRESET_CORE_FP16_PATCH0
    if classification == "unknown" and contract_expected_patch0:
        lora_strength = ((result.get("params") or {}).get("lora_strength"))
        if _coerce_patch_count(lora_strength) == 0:
            classification = "patch0"
            inferred_from_contract = True
            sources.append("params.lora_strength")
    contract_status = "n/a"
    if contract_expected_patch0:
        if classification == "patch0":
            contract_status = "met"
        elif classification == "patched":
            contract_status = "missed"
        else:
            contract_status = "unknown"
    return {
        "schema": "ggufusion.gguf_patch_path.v1",
        "preset": preset or None,
        "classification": classification,
        "top_entry_patch_counts": unique_patch_counts,
        "max_patch_count": max_patch_count,
        "observed_top_entry_count": observed_entry_count,
        "nonzero_top_entry_count": sum(1 for value in patch_counts if value > 0),
        "sources": sources,
        "inferred_from_activity": inferred_from_activity,
        "inferred_from_contract": inferred_from_contract,
        "contract_expected_patch0": contract_expected_patch0,
        "contract_status": contract_status,
    }


def format_gguf_patch_path_summary(summary: dict[str, Any]) -> str:
    classification = str(summary.get("classification") or "unknown")
    max_patch_count = summary.get("max_patch_count")
    if classification == "patch0":
        text = "patch0"
    elif classification == "patched":
        if max_patch_count is None:
            text = "patched(inferred)" if summary.get("inferred_from_activity") else "patched"
        else:
            text = f"patched(max={max_patch_count})"
    else:
        text = "unknown"
    patch_counts = summary.get("top_entry_patch_counts") or []
    if patch_counts:
        text += f", counts={patch_counts}"
    if summary.get("inferred_from_contract"):
        text += ", inferred=contract"
    elif summary.get("inferred_from_activity"):
        text += ", inferred=activity"
    if summary.get("contract_expected_patch0"):
        text += f", contract={summary.get('contract_status')}"
    observed = int(summary.get("observed_top_entry_count") or 0)
    if observed > 0:
        text += f", entries={observed}"
    return text


def collect_output_sanity(prefix: str) -> dict[str, Any]:
    prefix_path = Path(prefix)
    output_subdir = OUTPUT_DIR / prefix_path.parent
    pattern = prefix_path.name + "*"
    files: list[dict[str, Any]] = []
    if not output_subdir.exists():
        return {
            "prefix": prefix,
            "output_dir": str(output_subdir),
            "exists": False,
            "file_count": 0,
            "files": [],
            "error": "output_dir_missing",
        }
    for path in sorted(output_subdir.glob(pattern)):
        if not path.is_file():
            continue
        item: dict[str, Any] = {
            "path": str(path),
            "name": path.name,
            "suffix": path.suffix,
            "size_bytes": path.stat().st_size,
        }
        ffprobe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration,size:stream=codec_type,codec_name,width,height,nb_frames",
                "-of",
                "json",
                str(path),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        item["ffprobe_returncode"] = ffprobe.returncode
        if ffprobe.returncode == 0:
            try:
                item["ffprobe"] = json.loads(ffprobe.stdout)
            except json.JSONDecodeError:
                item["ffprobe_error"] = "invalid_json"
                item["ffprobe_output_tail"] = ffprobe.stdout[-1000:]
        else:
            item["ffprobe_output_tail"] = ffprobe.stdout[-1000:]
        files.append(item)
    return {
        "prefix": prefix,
        "output_dir": str(output_subdir),
        "exists": bool(files),
        "file_count": len(files),
        "files": files,
    }


class WorkerLifecycleError(RuntimeError):
    def __init__(self, message: str, *, diagnostics: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def tail_text_file(path: Path | None, *, max_chars: int = 4000) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text:
        return None
    tail = text[-max_chars:]
    return tail


def worker_process_diagnostics(
    proc: subprocess.Popen[Any] | None,
    *,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    if proc is not None:
        diagnostics["returncode"] = proc.returncode
        diagnostics["pid"] = proc.pid
    stdout_tail = tail_text_file(stdout_path)
    stderr_tail = tail_text_file(stderr_path)
    if stdout_path is not None:
        diagnostics["stdout_path"] = str(stdout_path)
    if stderr_path is not None:
        diagnostics["stderr_path"] = str(stderr_path)
    if stdout_tail is not None:
        diagnostics["stdout_tail"] = stdout_tail
    if stderr_tail is not None:
        diagnostics["stderr_tail"] = stderr_tail
    if proc is not None and isinstance(proc.returncode, int) and proc.returncode < 0:
        oom_details = detect_recent_oom_kill(proc.pid)
        if oom_details:
            diagnostics["oom_kill"] = oom_details
    return diagnostics


def _raise_worker_exit(
    proc: subprocess.Popen[Any] | None,
    *,
    context: str,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
    extra_detail: str | None = None,
) -> None:
    diagnostics = worker_process_diagnostics(proc, stdout_path=stdout_path, stderr_path=stderr_path)
    rc = diagnostics.get("returncode")
    detail = f"; {extra_detail}" if extra_detail else ""
    oom_kill = diagnostics.get("oom_kill")
    if isinstance(oom_kill, dict) and oom_kill.get("detected"):
        detail += "; oom_kill_detected=1"
    stderr_tail = diagnostics.get("stderr_tail")
    if isinstance(stderr_tail, str) and stderr_tail.strip():
        detail += f"; stderr_tail={stderr_tail!r}"
    raise WorkerLifecycleError(
        f"worker exited during {context} rc={rc}{detail}",
        diagnostics=diagnostics,
    )


def detect_recent_oom_kill(pid: int, *, lookback_s: int = 300) -> dict[str, Any]:
    if pid <= 0:
        return {}
    since_text = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(max(0.0, time.time() - float(lookback_s))))
    completed = subprocess.run(
        ["journalctl", "-k", "--since", since_text, "--no-pager"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = completed.stdout or ""
    pid_markers = (
        f"pid={pid}",
        f"process {pid} ",
        f"process {pid}(",
        f"[{pid}]",
    )
    matched_lines = [
        line
        for line in output.splitlines()
        if any(marker in line for marker in pid_markers)
        or ("Out of memory:" in line and f" {pid} " in line)
    ]
    oom_lines = [
        line
        for line in matched_lines
        if "oom-kill:" in line or "Out of memory:" in line or "invoked oom-killer" in line
    ]
    if not oom_lines:
        return {}
    return {
        "detected": True,
        "pid": pid,
        "since": since_text,
        "journal_tail": oom_lines[-20:],
    }


def wait_server(base_url: str, proc: subprocess.Popen[Any], timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    last_error = "not started"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"worker exited early rc={proc.returncode}: {last_error}")
        try:
            request_json(base_url, "GET", "/system_stats", timeout=5)
            return
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(1)
    raise TimeoutError(f"worker did not start on {base_url}: {last_error}")


def queue_prompt(
    base_url: str,
    prompt: dict[str, Any],
    client_id: str,
    timeout_s: float,
    *,
    proc: subprocess.Popen[Any] | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
) -> dict[str, Any]:
    start = time.time()
    start_ms = now_ms()
    queued = request_json(base_url, "POST", "/prompt", {"prompt": prompt, "client_id": client_id}, timeout=60)
    prompt_id = queued["prompt_id"]
    deadline = start + timeout_s
    history = None
    last_poll_error = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            _raise_worker_exit(
                proc,
                context=f"prompt {prompt_id} history wait",
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                extra_detail=last_poll_error,
            )
        try:
            data = request_json(base_url, "GET", f"/history/{prompt_id}", timeout=30)
        except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
            last_poll_error = repr(exc)
            if proc is not None and proc.poll() is not None:
                _raise_worker_exit(
                    proc,
                    context=f"prompt {prompt_id} history poll",
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                    extra_detail=last_poll_error,
                )
            time.sleep(1)
            continue
        if data and prompt_id in data:
            history = data[prompt_id]
            break
        time.sleep(1)
    end_ms = now_ms()
    if history is None:
        if proc is not None and proc.poll() is not None:
            _raise_worker_exit(
                proc,
                context=f"prompt {prompt_id} timeout",
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                extra_detail=last_poll_error,
            )
        detail = f"; last history poll error: {last_poll_error}" if last_poll_error else ""
        raise TimeoutError(f"prompt {prompt_id} timed out after {timeout_s}s{detail}")
    status = history.get("status", {})
    if status.get("status_str") != "success":
        raise RuntimeError(f"prompt {prompt_id} failed: {json.dumps(status, ensure_ascii=False)}")
    return {
        "prompt_id": prompt_id,
        "elapsed_sec": round(time.time() - start, 3),
        "execution_sec": history_execution_sec(history),
        "start_ms": start_ms,
        "end_ms": end_ms,
    }


def manage_worker_history(
    base_url: str,
    *,
    clear: bool = False,
    delete_prompt_ids: list[str] | tuple[str, ...] | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    prompt_ids = [str(item).strip() for item in (delete_prompt_ids or []) if str(item).strip()]
    if not clear and not prompt_ids:
        return {
            "started_ms": now_ms(),
            "finished_ms": now_ms(),
            "clear": False,
            "delete_prompt_ids": [],
            "attempted_endpoints": [],
            "endpoint": None,
            "response": None,
            "noop": True,
        }
    payload: dict[str, Any] = {}
    if clear:
        payload["clear"] = True
    if prompt_ids:
        payload["delete"] = prompt_ids
    attempted_endpoints: list[str] = []
    last_http_error: urllib.error.HTTPError | None = None
    started_ms = now_ms()
    for path in ("/history", "/api/history"):
        attempted_endpoints.append(path)
        try:
            response = request_json(base_url, "POST", path, payload=payload, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            last_http_error = exc
            if exc.code in {404, 405} and path != "/api/history":
                continue
            raise
        return {
            "started_ms": started_ms,
            "finished_ms": now_ms(),
            "clear": bool(clear),
            "delete_prompt_ids": prompt_ids,
            "attempted_endpoints": attempted_endpoints,
            "endpoint": path,
            "response": response,
            "noop": False,
        }
    if last_http_error is not None:
        raise last_http_error
    raise RuntimeError("worker history management failed without a usable endpoint")


def delete_worker_history(
    base_url: str,
    *,
    prompt_id: str,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    return manage_worker_history(
        base_url,
        delete_prompt_ids=[prompt_id],
        timeout_s=timeout_s,
    )


def write_group_progress(group_dir: Path, payload: dict[str, Any]) -> None:
    (group_dir / "group_progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def queue_prompt_with_partial(
    base_url: str,
    prompt: dict[str, Any],
    client_id: str,
    timeout_s: float,
    *,
    proc: subprocess.Popen[Any] | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
) -> dict[str, Any]:
    try:
        return queue_prompt(
            base_url,
            prompt,
            client_id,
            timeout_s,
            proc=proc,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
    except Exception as exc:
        payload = {
            "error": {
                "type": exc.__class__.__name__,
                "message": str(exc),
            },
        }
        diagnostics = getattr(exc, "diagnostics", None)
        if isinstance(diagnostics, dict) and diagnostics:
            payload["error"]["diagnostics"] = diagnostics
        return payload


def start_worker(args: argparse.Namespace, *, group_dir: Path, label: str, gpu: int, port: int, optimized: bool) -> subprocess.Popen[Any]:
    log_dir = group_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cuda_arch = worker_cuda_arch(args, gpu=gpu)
    worker_force_unet_dtype = resolve_worker_force_unet_dtype(args, gpu=gpu, optimized=optimized)
    resident_clip_policy = resolve_resident_clip_release_policy(args, gpu=gpu, optimized=optimized)
    visible_devices = str(gpu)
    if optimized:
        extra_visible_devices: list[str] = []
        if args.text_device == "ggufusion_cuda1":
            extra_visible_devices.append(str(args.text_encoder_physical_gpu))
        vae_physical_gpu = getattr(args, "_ggufusion_vae_physical_gpu", None)
        if vae_physical_gpu is not None:
            extra_visible_devices.append(str(int(vae_physical_gpu)))
        if extra_visible_devices:
            deduped = [str(gpu)]
            for item in extra_visible_devices:
                if item not in deduped:
                    deduped.append(item)
            visible_devices = ",".join(deduped)
    env = {
        "CUDA_VISIBLE_DEVICES": visible_devices,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
        "PYTHONPATH": f"{REMOTE_WORKSPACE / 'src'}:{REMOTE_WORKSPACE / 'scripts'}",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_CUDA_ARCH_LIST": cuda_arch,
    }
    effective_force_unet_dtype = str(worker_force_unet_dtype.get("effective_force_unet_dtype", "") or "")
    if optimized:
        env.update(
            {
                "GGUFUSION_COMFY_HOOKS": "1",
                "GGUFUSION_WORKSPACE": str(REMOTE_WORKSPACE),
                "GGUFUSION_COMFY_HOOK_STATE": str(group_dir / "hook_state.json"),
            }
        )
        if args.clip_encode_cache:
            env["GGUFUSION_CLIP_ENCODE_CACHE"] = "1"
        if args.unet_loader_cache:
            env["GGUFUSION_UNET_LOADER_CACHE"] = "1"
        if args.resident_gguf_guard:
            env["GGUFUSION_RESIDENT_GGUF_GUARD"] = "1"
            env["GGUFUSION_RESIDENT_GGUF_MAX_PROTECTED_MODELS"] = str(args.resident_gguf_max_protected_models)
            env["GGUFUSION_RESIDENT_CLIP_TARGET_FREE_MIB"] = str(
                resident_clip_policy.get("effective_target_free_mib", args.resident_clip_target_free_mib)
            )
            env["GGUFUSION_RESIDENT_CLIP_RELEASE_MODE"] = str(
                resident_clip_policy.get("effective_mode", args.resident_clip_release_mode)
            )
            env["GGUFUSION_RESIDENT_CLIP_RELEASE_MAX_MODELS_PER_CALL"] = str(
                args.resident_clip_release_max_models_per_call
            )
            env["GGUFUSION_RESIDENT_CLIP_RELEASE_COOLDOWN_MS"] = str(args.resident_clip_release_cooldown_ms)
        if effective_force_unet_dtype:
            env["GGUFUSION_FORCE_UNET_DTYPE"] = effective_force_unet_dtype
        if args.ltx_attention_fastpath:
            env["GGUFUSION_LTX_ATTENTION_FASTPATH"] = "1"
            env["GGUFUSION_LTX_ATTENTION_FASTPATH_BACKEND"] = args.ltx_attention_fastpath_backend
            env["GGUFUSION_LTX_ATTENTION_FASTPATH_SDPA_KERNEL"] = args.ltx_attention_fastpath_sdpa_kernel
            env["GGUFUSION_LTX_ATTENTION_FASTPATH_MIN_TOKENS"] = str(args.ltx_attention_fastpath_min_tokens)
            if args.ltx_attention_fastpath_auto_sdpa_max_cost_units is not None:
                env["GGUFUSION_LTX_ATTENTION_FASTPATH_AUTO_SDPA_MAX_COST_UNITS"] = str(
                    args.ltx_attention_fastpath_auto_sdpa_max_cost_units
                )
        if args.ltx_execution_graph:
            env["GGUFUSION_LTX_EXECUTION_GRAPH"] = "1"
            env["GGUFUSION_LTX_EXECUTION_GRAPH_BACKEND"] = args.ltx_execution_graph_backend
            env["GGUFUSION_LTX_EXECUTION_GRAPH_MODE"] = args.ltx_execution_graph_mode
            if args.ltx_execution_graph_fullgraph:
                env["GGUFUSION_LTX_EXECUTION_GRAPH_FULLGRAPH"] = "1"
            if args.ltx_execution_graph_dynamic is not None:
                env["GGUFUSION_LTX_EXECUTION_GRAPH_DYNAMIC"] = "1" if args.ltx_execution_graph_dynamic else "0"
            if args.ltx_execution_graph_dynamic_runtime_fallback:
                env["GGUFUSION_LTX_EXECUTION_GRAPH_DYNAMIC_RUNTIME_FALLBACK"] = "1"
        if args.ltx_attention_sequence_parallel:
            env["GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL"] = "1"
            env["GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL_DEVICES"] = args.ltx_attention_sequence_parallel_devices
            env["GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL_MIN_TOKENS"] = str(
                args.ltx_attention_sequence_parallel_min_tokens
            )
        if args.text_device == "ggufusion_cuda1":
            env["GGUFUSION_TEXT_ENCODER_DEVICE"] = "cuda:1"
            env["GGUFUSION_FORCE_TEXT_ENCODER_DEVICE"] = "1"
            env["GGUFUSION_SKIP_RESIDENT_RELEASE_FOR_CLIP"] = "1"
            env["GGUFUSION_CONDITIONING_OUTPUT_DEVICE"] = "cuda:0"
            env["GGUFUSION_TEXT_ENCODER_DISABLE_DYNAMIC"] = "1"
        vae_device = str(getattr(args, "_ggufusion_vae_device", "") or "")
        if vae_device:
            env["GGUFUSION_VAE_DEVICE"] = vae_device
    else:
        env.update(
            {
                "GGUFUSION_COMFY_TIMING": "1",
                "GGUFUSION_WORKSPACE": str(REMOTE_WORKSPACE),
                "GGUFUSION_COMFY_HOOK_STATE": str(group_dir / "hook_state.json"),
            }
        )
        if effective_force_unet_dtype:
            env["GGUFUSION_COMFY_HOOKS"] = "1"
            env["GGUFUSION_FORCE_UNET_DTYPE"] = effective_force_unet_dtype
    direct_linear_enabled = any(
        [
            args.direct_linear,
            args.direct_linear_bf16_native,
            args.direct_linear_f16_native,
            args.q4k_shape_filter,
            args.q5k_shape_filter,
            args.q6k_shape_filter,
            args.q4k_rows_per_block is not None,
            args.q5k_rows_per_block is not None,
            args.q6k_rows_per_block is not None,
        ]
    )
    if optimized and direct_linear_enabled:
        env["GGUFUSION_ENABLE_DIRECT_LINEAR"] = "1"
    if optimized and args.direct_linear_bf16_native:
        env["GGUFUSION_DIRECT_LINEAR_BF16_NATIVE"] = "1"
    if optimized and args.direct_linear_f16_native:
        env["GGUFUSION_DIRECT_LINEAR_F16_NATIVE"] = "1"
        env["GGUFUSION_DIRECT_LINEAR_AUTOCAST_F16"] = "1"
    if optimized and args.patched_lora_bypass_linear:
        env["GGUFUSION_PATCHED_LORA_BYPASS_LINEAR"] = "1"
        env["GGUFUSION_PATCHED_LORA_BYPASS_LINEAR_TOP_ENTRIES"] = str(args.patched_lora_bypass_linear_top_entries)
        env["GGUFUSION_PATCHED_LORA_BYPASS_DELTA_MODE"] = str(args.patched_lora_bypass_delta_mode)
        env["GGUFUSION_PATCHED_LORA_BYPASS_SPEC_UNSUPPORTED_CACHE"] = (
            "1" if args.patched_lora_bypass_spec_unsupported_cache else "0"
        )
        spec_cache_budget = args.patched_lora_bypass_spec_cache_max_bytes
        if spec_cache_budget is not None:
            env["GGUFUSION_PATCHED_LORA_BYPASS_SPEC_CACHE_MAX_BYTES"] = str(spec_cache_budget)
    if optimized and args.patched_lora_bypass_direct_base:
        env["GGUFUSION_PATCHED_LORA_BYPASS_LINEAR"] = "1"
        env["GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE"] = "1"
        env["GGUFUSION_PATCHED_LORA_BYPASS_LINEAR_TOP_ENTRIES"] = str(args.patched_lora_bypass_linear_top_entries)
        env["GGUFUSION_PATCHED_LORA_BYPASS_DELTA_MODE"] = str(args.patched_lora_bypass_delta_mode)
        env["GGUFUSION_PATCHED_LORA_BYPASS_SPEC_UNSUPPORTED_CACHE"] = (
            "1" if args.patched_lora_bypass_spec_unsupported_cache else "0"
        )
        if args.patched_lora_bypass_structural_cache_key is not False:
            env["GGUFUSION_PATCHED_LORA_BYPASS_STRUCTURAL_CACHE_KEY"] = "1"
        env["GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_SKIP_CACHE"] = (
            "1" if args.patched_lora_bypass_direct_base_skip_cache else "0"
        )
        env["GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_SKIP_CACHE_MAX_ITEMS"] = str(
            max(1, int(args.patched_lora_bypass_direct_base_skip_cache_max_items))
        )
        env["GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_ROWS_PER_BLOCK"] = str(
            args.patched_lora_bypass_direct_base_rows_per_block
        )
        env["GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_DEQUANT_MODE"] = (
            args.patched_lora_bypass_direct_base_dequant_mode
        )
        # Keep GPU LoRA prepared-spec cache bounded by default when direct-base is enabled;
        # avoids unlimited accumulation of up/down tensors across many layers.
        spec_cache_budget = args.patched_lora_bypass_spec_cache_max_bytes
        if spec_cache_budget is None:
            spec_cache_budget = 64 * 1024 * 1024
        env["GGUFUSION_PATCHED_LORA_BYPASS_SPEC_CACHE_MAX_BYTES"] = str(spec_cache_budget)
    if optimized and _patched_lora_bypass_install_requested(args) and args.patched_lora_bypass_structural_cache_key is True:
        env["GGUFUSION_PATCHED_LORA_BYPASS_STRUCTURAL_CACHE_KEY"] = "1"
    if optimized and not args.direct_linear_weight_view_cache:
        env["GGUFUSION_DIRECT_LINEAR_WEIGHT_VIEW_CACHE"] = "0"
    if optimized and not args.direct_linear_bias_cache:
        env["GGUFUSION_DIRECT_LINEAR_BIAS_CACHE"] = "0"
    if optimized and args.q4k_shape_filter:
        env["GGUFUSION_Q4K_SHAPE_FILTER"] = args.q4k_shape_filter
    if optimized and args.q4k_shape_filter_auto_promote_after_skips is not None:
        env["GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS"] = str(
            args.q4k_shape_filter_auto_promote_after_skips
        )
    if optimized and args.q4k_shape_filter_auto_promote_max_shapes is not None:
        env["GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES"] = str(
            args.q4k_shape_filter_auto_promote_max_shapes
        )
    if optimized and args.q5k_shape_filter:
        env["GGUFUSION_Q5K_SHAPE_FILTER"] = args.q5k_shape_filter
    if optimized and args.q6k_shape_filter:
        env["GGUFUSION_Q6K_SHAPE_FILTER"] = args.q6k_shape_filter
    if optimized and args.q4k_rows_per_block is not None:
        env["GGUFUSION_Q4K_ROWS_PER_BLOCK"] = str(args.q4k_rows_per_block)
    if optimized and args.q5k_rows_per_block is not None:
        env["GGUFUSION_Q5K_ROWS_PER_BLOCK"] = str(args.q5k_rows_per_block)
    if optimized and args.q6k_rows_per_block is not None:
        env["GGUFUSION_Q6K_ROWS_PER_BLOCK"] = str(args.q6k_rows_per_block)
    if optimized and args.patched_cast_cache:
        env["GGUFUSION_PATCHED_CAST_CACHE"] = "1"
        env["GGUFUSION_PATCHED_CAST_CACHE_MAX_BYTES_PER_DEVICE"] = str(args.patched_cast_cache_max_bytes_per_device)
        env["GGUFUSION_PATCHED_CAST_CACHE_MIN_BYTES"] = str(args.patched_cast_cache_min_bytes)
        env["GGUFUSION_PATCHED_CAST_CACHE_RECORD_ENTRIES"] = "1" if args.patched_cast_cache_record_entries else "0"
        env["GGUFUSION_PATCHED_CAST_CACHE_TOP_ENTRIES"] = str(args.patched_cast_cache_top_entries)
        env["GGUFUSION_PATCHED_CAST_CACHE_ADMISSION_POLICY"] = args.patched_cast_cache_admission_policy
        env["GGUFUSION_PATCHED_CAST_CACHE_ADMISSION_SCORE"] = args.patched_cast_cache_admission_score
        if args.patched_cast_cache_min_cast_ms_per_mib is not None:
            env["GGUFUSION_PATCHED_CAST_CACHE_MIN_CAST_MS_PER_MIB"] = str(args.patched_cast_cache_min_cast_ms_per_mib)
        if args.patched_cast_cache_target_cast_ms_coverage is not None:
            env["GGUFUSION_PATCHED_CAST_CACHE_TARGET_CAST_MS_COVERAGE"] = str(
                args.patched_cast_cache_target_cast_ms_coverage
            )
        if args.patched_cast_cache_admission_policy == "profile":
            env["GGUFUSION_PATCHED_CAST_CACHE_PROFILE_FIRST_PROMPT"] = "1"
        if args.patched_cast_cache_max_tensor_bytes is not None:
            env["GGUFUSION_PATCHED_CAST_CACHE_MAX_TENSOR_BYTES"] = str(args.patched_cast_cache_max_tensor_bytes)
        if args.patched_cast_cache_shape_filter:
            env["GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER"] = args.patched_cast_cache_shape_filter
        if args.patched_cast_cache_shape_filter_auto_promote_after_skips is not None:
            env["GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS"] = str(
                args.patched_cast_cache_shape_filter_auto_promote_after_skips
            )
        if args.patched_cast_cache_shape_filter_auto_promote_max_shapes is not None:
            env["GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES"] = str(
                args.patched_cast_cache_shape_filter_auto_promote_max_shapes
            )
        if args.patched_cast_cache_evict_after_hits is not None:
            env["GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS"] = str(args.patched_cast_cache_evict_after_hits)
        if args.patched_cast_cache_evict_after_hits_require_budget_exhaustion:
            env["GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS_REQUIRE_BUDGET_EXHAUSTION"] = "1"
        if args.patched_cast_cache_cold_replacement:
            env["GGUFUSION_PATCHED_CAST_CACHE_COLD_REPLACEMENT"] = "1"
        if args.patched_cast_cache_pool_shape_filtered_cuda_dequant:
            env["GGUFUSION_PATCHED_CAST_CACHE_POOL_SHAPE_FILTERED_CUDA_DEQUANT"] = "1"
        if args.patched_cast_cache_pool_rejected_cuda_dequant:
            env["GGUFUSION_PATCHED_CAST_CACHE_POOL_REJECTED_CUDA_DEQUANT"] = "1"
        if args.patched_cast_cache_auto_budget:
            env["GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET"] = "1"
            env["GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_RESERVE_BYTES"] = str(
                args.patched_cast_cache_auto_budget_reserve_bytes
            )
            if args.patched_cast_cache_auto_budget_max_extra_bytes_per_device is not None:
                env["GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_MAX_EXTRA_BYTES_PER_DEVICE"] = str(
                    args.patched_cast_cache_auto_budget_max_extra_bytes_per_device
                )
        env["GGUFUSION_PATCHED_CAST_CACHE_RUNTIME_RESERVE_BYTES"] = str(
            args.patched_cast_cache_runtime_reserve_bytes
        )
        if args.patched_cast_cache_disable_low_reuse_shapes:
            env["GGUFUSION_PATCHED_CAST_CACHE_DISABLE_LOW_REUSE_SHAPES"] = "1"
            env["GGUFUSION_PATCHED_CAST_CACHE_LOW_REUSE_MISS_THRESHOLD"] = str(
                args.patched_cast_cache_low_reuse_miss_threshold
            )
            env["GGUFUSION_PATCHED_CAST_CACHE_LOW_REUSE_ZERO_HIT_WINDOW"] = str(
                args.patched_cast_cache_low_reuse_zero_hit_window
            )
    if optimized and args.gguf_dequant_cache:
        env["GGUFUSION_GGUF_DEQUANT_CACHE"] = "1"
        env["GGUFUSION_GGUF_DEQUANT_CACHE_MAX_BYTES_PER_DEVICE"] = str(args.gguf_dequant_cache_max_bytes_per_device)
        env["GGUFUSION_GGUF_DEQUANT_CACHE_MIN_BYTES"] = str(args.gguf_dequant_cache_min_bytes)
        env["GGUFUSION_GGUF_DEQUANT_CACHE_TOP_ENTRIES"] = str(args.gguf_dequant_cache_top_entries)
        env["GGUFUSION_GGUF_DEQUANT_CACHE_RUNTIME_RESERVE_BYTES"] = str(
            args.gguf_dequant_cache_runtime_reserve_bytes
        )
        if args.gguf_dequant_cache_max_tensor_bytes is not None:
            env["GGUFUSION_GGUF_DEQUANT_CACHE_MAX_TENSOR_BYTES"] = str(args.gguf_dequant_cache_max_tensor_bytes)
        if args.gguf_dequant_cache_record_entries:
            env["GGUFUSION_GGUF_DEQUANT_CACHE_RECORD_ENTRIES"] = "1"
    if args.gguf_dequant_profile:
        env["GGUFUSION_GGUF_DEQUANT_PROFILE"] = "1"
        env["GGUFUSION_GGUF_DEQUANT_PROFILE_TOP_ENTRIES"] = str(args.gguf_dequant_profile_top_entries)
    if args.gguf_linear_profile:
        env["GGUFUSION_GGUF_LINEAR_PROFILE"] = "1"
        env["GGUFUSION_GGUF_LINEAR_PROFILE_TOP_ENTRIES"] = str(args.gguf_linear_profile_top_entries)
    if optimized and not args.gguf_cast_device_fastpath:
        env["GGUFUSION_GGUF_CAST_DEVICE_FASTPATH"] = "0"
    if args.gguf_materialization_profile:
        env["GGUFUSION_GGUF_MATERIALIZATION_PROFILE"] = "1"
        env["GGUFUSION_GGUF_MATERIALIZATION_PROFILE_TOP_ENTRIES"] = str(args.gguf_materialization_profile_top_entries)
    if optimized and args.gguf_load_deferred_sync:
        env["GGUFUSION_GGUF_LOAD_DEFERRED_SYNC"] = "1"
    if optimized and args.gguf_async_weight_transfer:
        env["GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER"] = "1"
    if optimized:
        apply_worker_env_passthrough(env, WORKER_ENV_PASSTHROUGH)
    stdout = (log_dir / f"{label}.stdout.log").open("w", encoding="utf-8")
    stderr = (log_dir / f"{label}.stderr.log").open("w", encoding="utf-8")
    cmd = [
        "env",
        *[f"{k}={v}" for k, v in env.items()],
        str(current_remote_worker_python(args)),
        "-c",
        COMFY_ENTRYPOINT_BOOTSTRAP,
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--disable-auto-launch",
        "--preview-method",
        "none",
        "--database-url",
        "sqlite:///:memory:",
        "--temp-directory",
        str(group_dir / "temp"),
    ]
    vram_mode_flag = {
        "highvram": "--highvram",
        "gpu-only": "--gpu-only",
        "lowvram": "--lowvram",
        "novram": "--novram",
    }.get(args.comfy_vram_mode)
    if vram_mode_flag is not None:
        cmd.append(vram_mode_flag)
    if args.disable_dynamic_vram:
        cmd.append("--disable-dynamic-vram")
    if args.disable_async_offload:
        cmd.append("--disable-async-offload")
    if args.reserve_vram_gb is not None:
        cmd.extend(["--reserve-vram", str(args.reserve_vram_gb)])
    return subprocess.Popen(cmd, cwd=REMOTE_COMFY_ROOT, stdout=stdout, stderr=stderr)


def stop_worker(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def reset_gpus_between_groups(args: argparse.Namespace, run_dir: Path, completed_result: dict[str, Any]) -> list[dict[str, Any]]:
    reset_indices = [int(item.strip()) for item in args.between_group_gpu_reset.split(",") if item.strip()]
    events: list[dict[str, Any]] = []
    if not reset_indices:
        return events
    for gpu_index in reset_indices:
        event: dict[str, Any] = {
            "after_label": completed_result.get("label"),
            "gpu_index": gpu_index,
            "started_ms": now_ms(),
        }
        cmd = ["nvidia-smi", "--gpu-reset", "-i", str(gpu_index)]
        completed = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        event.update(
            {
                "finished_ms": now_ms(),
                "returncode": completed.returncode,
                "output_tail": completed.stdout[-2000:],
            }
        )
        events.append(event)
        (run_dir / "between_group_events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"between-group GPU reset failed for GPU {gpu_index}: {completed.stdout}")
    return events


def run_group(
    args: argparse.Namespace,
    *,
    run_dir: Path,
    gpu_name: str,
    gpu: int,
    port: int,
    optimized: bool,
    provided_options: set[str] | None = None,
) -> dict[str, Any]:
    label = f"{gpu_name}_{'optimized' if optimized else 'original'}"
    group_dir = run_dir / label
    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / "temp").mkdir(parents=True, exist_ok=True)
    (group_dir / "logs").mkdir(parents=True, exist_ok=True)
    hook_expected = True
    proc: subprocess.Popen[Any] | None = None
    warmup: dict[str, Any] | None = None
    measured: dict[str, Any] | None = None
    warm_prompt: dict[str, Any] | None = None
    warm_prefix = ""
    measure_prompt: dict[str, Any] | None = None
    measure_prefix = ""
    group_error: dict[str, Any] | None = None
    runtime_contract_restore = apply_patch0_runtime_contract(
        args,
        gpu=gpu,
        optimized=optimized,
        provided_options=provided_options,
    )
    between_prompts_memory_reset_policy = resolve_between_prompts_memory_reset_policy(args)
    between_prompts_memory_reset_event: dict[str, Any] | None = None
    between_prompts_memory_reset_error: dict[str, Any] | None = None
    warmup_history_cleanup: dict[str, Any] | None = None
    warmup_history_cleanup_error: dict[str, Any] | None = None
    measured_history_cleanup: dict[str, Any] | None = None
    measured_history_cleanup_error: dict[str, Any] | None = None
    worker_policy = resolve_worker_force_unet_dtype(args, gpu=gpu, optimized=optimized)
    resident_clip_policy = resolve_resident_clip_release_policy(args, gpu=gpu, optimized=optimized)
    runtime_contract = current_runtime_contract_snapshot(args, gpu=gpu, optimized=optimized)
    stdout_path = group_dir / "logs" / f"{label}.stdout.log"
    stderr_path = group_dir / "logs" / f"{label}.stderr.log"
    try:
        proc = start_worker(args, group_dir=group_dir, label=label, gpu=gpu, port=port, optimized=optimized)
        base_url = f"http://127.0.0.1:{port}"
        wait_server(base_url, proc, timeout_s=args.worker_timeout)

        enable_profile_warmup = bool(
            optimized
            and args.patched_cast_cache
            and str(getattr(args, "patched_cast_cache_admission_policy", "first-fit")) == "profile"
        )
        measured_seed = args.seed + 1

        warm_prompt, warm_prefix, warm_spatial_dims = make_prompt(
            args, label=f"{label}_warmup", length=args.warmup_length, seed=args.seed
        )
        measure_prompt, measure_prefix, measure_spatial_dims = make_prompt(
            args,
            label=f"{label}_measured",
            length=args.length,
            seed=measured_seed,
            prompt_text=args.measured_prompt or args.prompt,
            negative_text=args.measured_negative or args.negative,
        )
        (group_dir / "warmup_prompt.json").write_text(json.dumps(warm_prompt, indent=2), encoding="utf-8")
        (group_dir / "measured_prompt.json").write_text(json.dumps(measure_prompt, indent=2), encoding="utf-8")

        warmup = queue_prompt_with_partial(
            base_url,
            warm_prompt,
            f"{label}-warmup",
            timeout_s=args.prompt_timeout,
            proc=proc,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
        if warmup.get("error") is None:
            warmup_prompt_id = str(warmup.get("prompt_id") or "").strip()
            if warmup_prompt_id:
                try:
                    warmup_history_cleanup = delete_worker_history(base_url, prompt_id=warmup_prompt_id)
                except Exception as exc:
                    warmup_history_cleanup_error = {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    }
            write_group_progress(
                group_dir,
                {
                    "phase": "after_warmup",
                    "label": label,
                    "warmup": warmup,
                    "history_management": {
                        "warmup_cleanup": warmup_history_cleanup,
                        "warmup_cleanup_error": warmup_history_cleanup_error,
                    },
                },
            )
            if between_prompts_memory_reset_policy.get("applied"):
                try:
                    between_prompts_memory_reset_event = free_worker_memory(
                        base_url,
                        unload_models=bool(between_prompts_memory_reset_policy.get("unload_models")),
                        free_memory=bool(between_prompts_memory_reset_policy.get("free_memory")),
                    )
                except Exception as exc:
                    between_prompts_memory_reset_error = {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    }
                    measured = {"error": {"type": "Skipped", "message": "between_prompts_memory_reset_failed"}}
                else:
                    measured = queue_prompt_with_partial(
                        base_url,
                        measure_prompt,
                        f"{label}-measured",
                        timeout_s=args.prompt_timeout,
                        proc=proc,
                        stdout_path=stdout_path,
                        stderr_path=stderr_path,
                    )
            else:
                measured = queue_prompt_with_partial(
                    base_url,
                    measure_prompt,
                    f"{label}-measured",
                    timeout_s=args.prompt_timeout,
                    proc=proc,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                )
        else:
            measured = {"error": {"type": "Skipped", "message": "warmup_failed"}}
        if measured is not None and measured.get("error") is None:
            measured_prompt_id = str(measured.get("prompt_id") or "").strip()
            if measured_prompt_id:
                try:
                    measured_history_cleanup = delete_worker_history(base_url, prompt_id=measured_prompt_id)
                except Exception as exc:
                    measured_history_cleanup_error = {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    }
        write_group_progress(
            group_dir,
            {
                "phase": "after_measured" if measured is not None and measured.get("error") is None else "after_error",
                "label": label,
                "warmup": warmup,
                "measured": measured,
                "between_prompts_memory_reset": {
                    "policy": between_prompts_memory_reset_policy,
                    "event": between_prompts_memory_reset_event,
                    "error": between_prompts_memory_reset_error,
                },
                "history_management": {
                    "warmup_cleanup": warmup_history_cleanup,
                    "warmup_cleanup_error": warmup_history_cleanup_error,
                    "measured_cleanup": measured_history_cleanup,
                    "measured_cleanup_error": measured_history_cleanup_error,
                },
            },
        )
        if (
            warmup.get("error") is not None
            or measured.get("error") is not None
            or between_prompts_memory_reset_error is not None
        ):
            group_error = {
                "type": "PromptExecutionError",
                "warmup_error": warmup.get("error"),
                "measured_error": measured.get("error"),
                "between_prompts_memory_reset_error": between_prompts_memory_reset_error,
            }

        hook_state = None
        if hook_expected:
            if group_error is None:
                wait_worker_idle(
                    base_url,
                    proc=proc,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                )
            stop_worker(proc)
            proc = None
            hook_path = group_dir / "hook_state.json"
            if hook_path.exists():
                hook_state = json.loads(hook_path.read_text(encoding="utf-8"))

        result = {
            "label": label,
            "gpu": gpu,
            "gpu_name": gpu_name,
            "optimized": optimized,
            "port": port,
            "params": {
                "width": measure_spatial_dims["effective_width"],
                "height": measure_spatial_dims["effective_height"],
                "requested_width": measure_spatial_dims["requested_width"],
                "requested_height": measure_spatial_dims["requested_height"],
                "spatial_alignment": measure_spatial_dims["alignment"],
                "spatial_dims_adjusted": measure_spatial_dims["adjusted"],
                "length": args.length,
                "warmup_length": args.warmup_length,
                "fps": args.fps,
                "steps": args.steps,
                "cfg": args.cfg,
                "seed": args.seed,
                "measured_seed": measured_seed,
                "lora_strength": args.lora_strength,
                "force_unet_dtype": args.force_unet_dtype,
                "optimization_preset": args.optimization_preset,
                "profile_warmup_enabled": enable_profile_warmup,
            },
            "input_normalization": {
                "warmup_spatial": warm_spatial_dims,
                "measured_spatial": measure_spatial_dims,
            },
            "between_prompts_memory_reset": {
                "policy": between_prompts_memory_reset_policy,
                "event": between_prompts_memory_reset_event,
                "error": between_prompts_memory_reset_error,
            },
            "history_management": {
                "warmup_cleanup": warmup_history_cleanup,
                "warmup_cleanup_error": warmup_history_cleanup_error,
                "measured_cleanup": measured_history_cleanup,
                "measured_cleanup_error": measured_history_cleanup_error,
            },
            "runtime_contract": runtime_contract,
            "worker_policy": worker_policy,
            "resident_clip_policy": resident_clip_policy,
            "warmup": warmup,
            "measured": measured,
            "warmup_prefix": warm_prefix,
            "measured_prefix": measure_prefix,
            "output_sanity": collect_output_sanity(measure_prefix),
            "hook_state": hook_state,
            "artifact_dir": str(group_dir),
        }
        result["gguf_patch_path"] = summarize_gguf_patch_path(result)
        if group_error is not None:
            result["error"] = group_error
        (group_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if group_error is not None:
            raise RuntimeError(json.dumps(group_error, ensure_ascii=False))
        return result
    finally:
        stop_worker(proc)
        _restore_runtime_contract_state(args, runtime_contract_restore)


def write_report(run_dir: Path, results: list[dict[str, Any]], monitor_path: Path) -> None:
    by_label = {item["label"]: item for item in results}

    def measured_timing_ms(result: dict[str, Any], key: str) -> float | None:
        timing = ((result.get("hook_state") or {}).get("timing") or {})
        last = timing.get(f"{key}_last") or {}
        value = last.get("elapsed_ms")
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
        total = timing.get(f"{key}_wall_ms")
        calls = timing.get(f"{key}_calls")
        if isinstance(total, (int, float)) and isinstance(calls, int) and calls > 0:
            return float(total) / calls
        return None

    def fmt_ms(value: float | None) -> str:
        return "n/a" if value is None else f"{value / 1000.0:.3f}s"

    def fmt_sec(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}s"

    def fmt_speedup(orig_value: float | None, opt_value: float | None) -> str:
        if orig_value is None or opt_value is None or opt_value <= 0:
            return "n/a"
        return f"{orig_value / opt_value:.3f}x"

    def measured_elapsed_sec(result: dict[str, Any]) -> float | None:
        measured = result.get("measured")
        if not isinstance(measured, dict):
            return None
        value = measured.get("elapsed_sec")
        return float(value) if isinstance(value, (int, float)) and float(value) > 0 else None

    def top_node_classes(result: dict[str, Any], limit: int = 8) -> list[tuple[str, dict[str, Any]]]:
        node_timing = ((result.get("hook_state") or {}).get("node_timing") or {})
        by_prompt = node_timing.get("by_prompt") or {}
        if not isinstance(by_prompt, dict) or not by_prompt:
            by_class = node_timing.get("by_class") or {}
        else:
            measured_prompt_id = ((result.get("measured") or {}).get("prompt_id"))
            prompt_data = by_prompt.get(measured_prompt_id) if measured_prompt_id is not None else None
            if not isinstance(prompt_data, dict):
                prompt_items = [
                    (prompt_id, data)
                    for prompt_id, data in by_prompt.items()
                    if isinstance(data, dict) and isinstance(data.get("total_wall_ms"), (int, float))
                ]
                prompt_items.sort(key=lambda item: float(item[1].get("total_wall_ms") or 0.0), reverse=True)
                prompt_data = prompt_items[0][1] if prompt_items else {}
            by_class = prompt_data.get("by_class") or {}
        if not isinstance(by_class, dict):
            return []
        items = [
            (name, data)
            for name, data in by_class.items()
            if isinstance(data, dict) and isinstance(data.get("total_wall_ms"), (int, float))
        ]
        items.sort(key=lambda item: float(item[1].get("total_wall_ms") or 0.0), reverse=True)
        return items[:limit]

    def top_sampler_phases(result: dict[str, Any], limit: int = 10) -> list[tuple[str, dict[str, Any]]]:
        phases = (((result.get("hook_state") or {}).get("timing") or {}).get("sampler_phases") or {})
        if not isinstance(phases, dict):
            return []
        items = [
            (name, data)
            for name, data in phases.items()
            if isinstance(data, dict) and isinstance(data.get("total_wall_ms"), (int, float))
        ]
        items.sort(key=lambda item: float(item[1].get("total_wall_ms") or 0.0), reverse=True)
        return items[:limit]

    lines = [
        "# GGUFusion Sulphur/LTX full workflow A/B",
        "",
        f"Run dir: `{run_dir}`",
        "",
        "| GPU | full workflow 加速 | core sampler 加速 | denoise inner 加速 | 原始 full | 优化 full | 原始 inner | 优化 inner | 原始峰值显存 | 优化峰值显存 | hook 状态 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for gpu_name in ("3080ti_m", "2080ti"):
        orig = by_label.get(f"{gpu_name}_original")
        opt = by_label.get(f"{gpu_name}_optimized")
        if not orig or not opt:
            continue
        orig_wall_sec = measured_elapsed_sec(orig)
        opt_wall_sec = measured_elapsed_sec(opt)
        orig_core_ms = measured_timing_ms(orig, "cfg_guider_sample")
        opt_core_ms = measured_timing_ms(opt, "cfg_guider_sample")
        orig_inner_ms = measured_timing_ms(orig, "cfg_guider_inner_sample")
        opt_inner_ms = measured_timing_ms(opt, "cfg_guider_inner_sample")
        orig_mon = orig.get("gpu_monitor", {})
        opt_mon = opt.get("gpu_monitor", {})
        hook_state = opt.get("hook_state") or {}
        states = hook_state.get("states", {}) if isinstance(hook_state, dict) else {}
        q4 = states.get("gguf_q4k_direct_linear", {}) if isinstance(states, dict) else {}
        q4_dequant = states.get("gguf_q4k_cuda_dequant", {}) if isinstance(states, dict) else {}
        clip_cache = states.get("clip_text_encode_cache", {}) if isinstance(states, dict) else {}
        unet_cache = states.get("unet_loader_cache", {}) if isinstance(states, dict) else {}
        resident_guard = states.get("resident_gguf_guard", {}) if isinstance(states, dict) else {}
        unet_dtype = states.get("unet_dtype_override", {}) if isinstance(states, dict) else {}
        if q4:
            hook_note = f"dequant_calls={q4_dequant.get('calls')}, direct_linear=installed,calls={q4.get('calls')}"
        else:
            hook_note = f"dequant_calls={q4_dequant.get('calls')}, direct_linear=off"
        if isinstance(clip_cache, dict) and clip_cache.get("enabled"):
            hook_note += f", clip_cache_hits={clip_cache.get('hits')},misses={clip_cache.get('misses')}"
        if isinstance(unet_cache, dict) and unet_cache.get("enabled"):
            hook_note += f", unet_cache_hits={unet_cache.get('hits')},misses={unet_cache.get('misses')}"
        if isinstance(resident_guard, dict) and resident_guard.get("enabled"):
            hook_note += (
                f", resident_guard=on,protected_unloads={resident_guard.get('protected_unload_calls')},"
                f"allowed_unloads={resident_guard.get('allowed_unloads')}"
            )
        if isinstance(unet_dtype, dict) and unet_dtype.get("enabled"):
            hook_note += f", unet_dtype={unet_dtype.get('target')},overrides={unet_dtype.get('overrides')}"
        async_weight = states.get("gguf_async_weight_transfer", {}) if isinstance(states, dict) else {}
        if isinstance(async_weight, dict) and async_weight.get("enabled"):
            hook_note += (
                f", async_weight={async_weight.get('non_blocking_transfers')}"
                f"/{async_weight.get('quantized_transfers')},"
                f"tensor_to={async_weight.get('tensor_to_non_blocking_calls')}"
                f"/{async_weight.get('tensor_to_cuda_calls')}"
            )
        patch_path = result.get("gguf_patch_path") or summarize_gguf_patch_path(result)
        if isinstance(patch_path, dict):
            hook_note += f", patch_path={format_gguf_patch_path_summary(patch_path)}"
        wall_speedup = fmt_speedup(orig_wall_sec, opt_wall_sec)
        lines.append(
            f"| {gpu_name} | {wall_speedup} | "
            f"{fmt_speedup(orig_core_ms, opt_core_ms)} | {fmt_speedup(orig_inner_ms, opt_inner_ms)} | "
            f"{fmt_sec(orig_wall_sec)} | {fmt_sec(opt_wall_sec)} | "
            f"{fmt_ms(orig_inner_ms)} | {fmt_ms(opt_inner_ms)} | "
            f"{orig_mon.get('peak_mem_mib', 'n/a')} MiB | {opt_mon.get('peak_mem_mib', 'n/a')} MiB | {hook_note} |"
        )
    lines.extend(["", f"GPU monitor: `{monitor_path}`", ""])
    lines.extend(["## 执行错误摘要", ""])
    error_rows = []
    for result in results:
        group_error = result.get("error")
        measured_error = None
        measured = result.get("measured")
        if isinstance(measured, dict):
            measured_error = measured.get("error")
        warmup = result.get("warmup")
        warmup_error = warmup.get("error") if isinstance(warmup, dict) else None
        if group_error or measured_error or warmup_error:
            error_rows.append((result.get("label"), group_error, warmup_error, measured_error))
    if not error_rows:
        lines.extend(["- 无", ""])
    else:
        lines.extend(
            [
                "| label | group_error | warmup_error | measured_error |",
                "| --- | --- | --- | --- |",
            ]
        )
        for label, group_error, warmup_error, measured_error in error_rows:
            lines.append(
                f"| {label} | "
                f"`{json.dumps(group_error, ensure_ascii=False) if group_error is not None else 'n/a'}` | "
                f"`{json.dumps(warmup_error, ensure_ascii=False) if warmup_error is not None else 'n/a'}` | "
                f"`{json.dumps(measured_error, ensure_ascii=False) if measured_error is not None else 'n/a'}` |"
            )
        lines.append("")
    lines.extend(
        [
            "## 输入归一化",
            "",
            "口径：LTX `EmptyLTXVLatentVideo` 的 latent 空间分辨率按 `32` 对齐，当前 harness 会在下发 prompt 前显式向下归一化到 `32` 的整数倍，并记录 requested/effective，避免把隐式取整误当成真实边界。",
            "",
            "| label | requested | effective | adjusted | alignment |",
            "| --- | --- | --- | --- | ---: |",
        ]
    )
    for result in results:
        params = result.get("params") or {}
        requested_width = params.get("requested_width", params.get("width", "n/a"))
        requested_height = params.get("requested_height", params.get("height", "n/a"))
        effective_width = params.get("width", "n/a")
        effective_height = params.get("height", "n/a")
        adjusted = params.get("spatial_dims_adjusted", False)
        alignment = params.get("spatial_alignment", "n/a")
        lines.append(
            f"| {result['label']} | {requested_width}x{requested_height} | "
            f"{effective_width}x{effective_height} | {adjusted} | {alignment} |"
        )
    lines.append("")
    lines.extend(
        [
            "## 输出有效性",
            "",
            "口径：按 measured prompt 的 `filename_prefix` 在 ComfyUI output 目录查找产物，并尽量用 `ffprobe` 记录可解码元数据；这是轻量 sanity，不替代人工画质检查。",
            "",
            "| label | exists | files | size | duration | video | path |",
            "| --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for result in results:
        sanity = result.get("output_sanity") or {}
        files = sanity.get("files") if isinstance(sanity, dict) else []
        first = files[0] if isinstance(files, list) and files else {}
        ffprobe = first.get("ffprobe") if isinstance(first, dict) else {}
        fmt = ffprobe.get("format") if isinstance(ffprobe, dict) else {}
        streams = ffprobe.get("streams") if isinstance(ffprobe, dict) else []
        video_stream = {}
        if isinstance(streams, list):
            for stream in streams:
                if isinstance(stream, dict) and stream.get("codec_type") == "video":
                    video_stream = stream
                    break
        duration = fmt.get("duration") if isinstance(fmt, dict) else None
        video_desc = "n/a"
        if video_stream:
            video_desc = (
                f"{video_stream.get('codec_name', 'unknown')} "
                f"{video_stream.get('width', '?')}x{video_stream.get('height', '?')} "
                f"frames={video_stream.get('nb_frames', '?')}"
            )
        lines.append(
            f"| {result['label']} | {bool(sanity.get('exists')) if isinstance(sanity, dict) else False} | "
            f"{sanity.get('file_count', 0) if isinstance(sanity, dict) else 0} | "
            f"{first.get('size_bytes', 'n/a') if isinstance(first, dict) else 'n/a'} | "
            f"{duration or 'n/a'} | {video_desc} | "
            f"`{first.get('path', 'n/a') if isinstance(first, dict) else 'n/a'}` |"
        )
    lines.append("")
    lines.extend(
        [
            "## 节点级耗时 Top Classes",
            "",
            "口径：优先展示 measured prompt 内 class 聚合；默认不强制 CUDA synchronize，因此用于归因，不当作单独性能结论。",
            "",
        ]
    )
    for result in results:
        top_items = top_node_classes(result)
        if not top_items:
            continue
        lines.extend([f"### {result['label']}", "", "| class_type | calls | total | last |", "| --- | ---: | ---: | ---: |"])
        for class_type, data in top_items:
            total_ms = float(data.get("total_wall_ms") or 0.0)
            last_ms = data.get("last_wall_ms")
            last_text = "n/a" if not isinstance(last_ms, (int, float)) else f"{float(last_ms) / 1000.0:.3f}s"
            lines.append(
                f"| {class_type} | {data.get('calls', 'n/a')} | {total_ms / 1000.0:.3f}s | {last_text} |"
            )
        lines.append("")
    lines.extend(["## Sampler 分段耗时", "", "口径：hook 聚合 sampler/model management 关键函数耗时，用于定位 `CFGGuider.sample - inner_sample` 的外围开销。", ""])
    for result in results:
        phase_items = top_sampler_phases(result)
        if not phase_items:
            continue
        lines.extend([f"### {result['label']}", "", "| phase | calls | total | last |", "| --- | ---: | ---: | ---: |"])
        for phase, data in phase_items:
            total_ms = float(data.get("total_wall_ms") or 0.0)
            last_ms = data.get("last_wall_ms")
            last_text = "n/a" if not isinstance(last_ms, (int, float)) else f"{float(last_ms) / 1000.0:.3f}s"
            lines.append(f"| {phase} | {data.get('calls', 'n/a')} | {total_ms / 1000.0:.3f}s | {last_text} |")
        lines.append("")
    lines.extend(
        [
            "## GGUF 热路径 Profile",
            "",
            "口径：显式打开 `--gguf-dequant-profile` / `--gguf-linear-profile` 时记录，用于定位 sm75 denoise 热路径差距；profile wrapper 本身可能轻微扰动性能。",
            "",
        ]
    )
    for result in results:
        dequant_profile = state_payload(result, "gguf_dequant_profile")
        linear_profile = state_payload(result, "gguf_linear_profile")
        if not dequant_profile and not linear_profile:
            continue
        lines.extend([f"### {result['label']}", ""])
        patch_path = result.get("gguf_patch_path") or summarize_gguf_patch_path(result)
        if isinstance(patch_path, dict):
            lines.extend([f"- patch path: `{format_gguf_patch_path_summary(patch_path)}`", ""])
        if dequant_profile:
            lines.extend(
                [
                    f"- dequant total: calls `{dequant_profile.get('total_calls', 'n/a')}`, "
                    f"elapsed `{float(dequant_profile.get('total_elapsed_ms') or 0.0) / 1000.0:.3f}s`, "
                    f"input `{int(dequant_profile.get('total_input_bytes') or 0) / (1024 ** 3):.3f}GiB`",
                    "",
                    "| function | calls | total | avg | input |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for item in dequant_profile.get("top_functions") or []:
                lines.append(
                    f"| {item.get('function')} | {item.get('calls')} | "
                    f"{float(item.get('elapsed_ms') or 0.0) / 1000.0:.3f}s | "
                    f"{float(item.get('avg_elapsed_ms') or 0.0):.3f}ms | "
                    f"{int(item.get('input_bytes') or 0) / (1024 ** 3):.3f}GiB |"
                )
            lines.append("")
        if linear_profile:
            lines.extend(
                [
                    f"- linear total: calls `{linear_profile.get('total_calls', 'n/a')}`, "
                    f"total `{float(linear_profile.get('total_ms') or 0.0) / 1000.0:.3f}s`, "
                    f"cast `{float(linear_profile.get('total_cast_ms') or 0.0) / 1000.0:.3f}s`, "
                    f"linear `{float(linear_profile.get('total_linear_ms') or 0.0) / 1000.0:.3f}s`",
                    "",
                    "| weight | input | calls | total | cast | linear | device |",
                    "| --- | --- | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for item in linear_profile.get("top_entries") or []:
                lines.append(
                    f"| {item.get('weight_type')} | `{item.get('input_shape')}` | {item.get('calls')} | "
                    f"{float(item.get('total_ms') or 0.0) / 1000.0:.3f}s | "
                    f"{float(item.get('cast_ms') or 0.0) / 1000.0:.3f}s | "
                    f"{float(item.get('linear_ms') or 0.0) / 1000.0:.3f}s | {item.get('device')} |"
                )
            lines.append("")
    lines.extend(
        [
            "## Patched LoRA Bypass",
            "",
            "口径：打开 `--patched-lora-bypass-linear` 时记录，关注 spec 准备开销、cache 命中和 adapter 合并执行模式。",
            "",
        ]
    )
    for result in results:
        lora_profile = state_payload(result, "gguf_patched_lora_bypass_linear")
        if not lora_profile:
            continue
        lines.extend([f"### {result['label']}", ""])
        lines.extend(
            [
                f"- calls `{lora_profile.get('calls', 'n/a')}`, adapters `{lora_profile.get('adapter_count', 'n/a')}`, "
                f"total `{float(lora_profile.get('total_ms') or 0.0) / 1000.0:.3f}s`, "
                f"spec `{float(lora_profile.get('spec_ms') or 0.0) / 1000.0:.3f}s`, "
                f"adapter `{float(lora_profile.get('adapter_ms') or 0.0) / 1000.0:.3f}s`",
                f"- cache: local hit/miss `{lora_profile.get('spec_local_cache_hits', 'n/a')}`/`{lora_profile.get('spec_local_cache_misses', 'n/a')}`, "
                f"global hit/miss `{lora_profile.get('spec_cache_hits', 'n/a')}`/`{lora_profile.get('spec_cache_misses', 'n/a')}`, "
                f"spec_key calls `{lora_profile.get('spec_key_calls', 'n/a')}`, "
                f"spec_key `{float(lora_profile.get('spec_key_ms') or 0.0):.3f}ms`",
                f"- adapter mode: fused `{lora_profile.get('adapter_fused_calls', 'n/a')}`, "
                f"sequential `{lora_profile.get('adapter_sequential_calls', 'n/a')}`, "
                f"none `{lora_profile.get('adapter_none_calls', 'n/a')}`, "
                f"fused_mat cache hit/miss `{lora_profile.get('adapter_fused_mat_cache_hits', 'n/a')}`/`{lora_profile.get('adapter_fused_mat_cache_misses', 'n/a')}`",
                "",
                "| weight | input | adapters | ranks | base | adapter | calls | total | spec | adapter_ms |",
                "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in lora_profile.get("top_entries") or []:
            lines.append(
                f"| {item.get('weight_type')} | `{item.get('input_shape')}` | {item.get('adapter_count')} | "
                f"`{item.get('ranks')}` | {item.get('base_mode')} | {item.get('adapter_mode')} | {item.get('calls')} | "
                f"{float(item.get('total_ms') or 0.0) / 1000.0:.3f}s | "
                f"{float(item.get('spec_ms') or 0.0) / 1000.0:.3f}s | "
                f"{float(item.get('adapter_ms') or 0.0) / 1000.0:.3f}s |"
            )
        lines.append("")
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_remote_main(args: argparse.Namespace, *, provided_options: set[str] | None = None) -> int:
    args.cuda_arch_overrides = parse_cuda_arch_overrides(args.cuda_arch_overrides)
    optimized_gpu_indices = sulphur_optimized_gpu_indices_from_order(args.order)
    validate_explicit_neutral_args(args, provided_options=provided_options)
    validate_feature_dependency_args(args, provided_options=provided_options)
    validate_optimized_only_args(
        args,
        has_optimized_groups=bool(optimized_gpu_indices),
        provided_options=provided_options,
    )
    validate_arch_sensitive_args(args, gpu_indices=optimized_gpu_indices)
    validate_text_device_args(
        args,
        gpu_indices=optimized_gpu_indices,
        provided_options=provided_options,
    )
    args._resolved_remote_worker_python = str(resolve_remote_worker_python(args.worker_python))
    install_hook_bridge()
    run_id = args.run_id or "sulphur_workflow_ab_" + time.strftime("%Y%m%d_%H%M%S")
    run_dir = REMOTE_ARTIFACTS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    monitor_path = run_dir / "gpu_samples.csv"
    preflight = collect_remote_preflight_report(args)
    args._remote_preflight = preflight
    (run_dir / "remote_preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    runtime_policy = resolve_remote_low_ram_runtime_policy(
        args,
        provided_options=provided_options,
        preflight=preflight,
    )
    text_device_policy = resolve_remote_low_ram_text_device_policy(
        args,
        provided_options=provided_options,
        preflight=preflight,
        optimized_gpu_indices=optimized_gpu_indices,
    )
    vae_device_policy = resolve_remote_low_ram_vae_device_policy(
        args,
        preflight=preflight,
        optimized_gpu_indices=optimized_gpu_indices,
    )
    unet_dtype_policy = resolve_remote_low_ram_unet_dtype_policy(
        args,
        provided_options=provided_options,
        preflight=preflight,
        optimized_gpu_indices=optimized_gpu_indices,
        text_device_policy=text_device_policy,
        vae_device_policy=vae_device_policy,
    )
    between_prompts_memory_reset_policy = resolve_between_prompts_memory_reset_policy(args, preflight=preflight)
    gpu0_service_stop: dict[str, Any] | None = None
    if args.remote_preflight_only:
        summary = {
            "run_dir": str(run_dir),
            "results": [],
            "monitor_path": str(monitor_path),
            "between_group_events": [],
            "status": "error" if preflight.get("status") == "error" else "ok",
            "error": preflight.get("error_message") if preflight.get("status") == "error" else None,
            "remote_preflight": preflight,
            "runtime_policy": runtime_policy,
            "text_device_policy": text_device_policy,
            "vae_device_policy": vae_device_policy,
            "unet_dtype_policy": unet_dtype_policy,
            "between_prompts_memory_reset_policy": between_prompts_memory_reset_policy,
            "gpu0_service_stop": gpu0_service_stop,
            "preflight_only": True,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 1 if preflight.get("status") == "error" else 0
    if preflight.get("status") == "error":
        summary = {
            "run_dir": str(run_dir),
            "results": [],
            "monitor_path": str(monitor_path),
            "between_group_events": [],
            "status": "error",
            "error": preflight.get("error_message") or "remote preflight failed",
            "remote_preflight": preflight,
            "runtime_policy": runtime_policy,
            "text_device_policy": text_device_policy,
            "vae_device_policy": vae_device_policy,
            "unet_dtype_policy": unet_dtype_policy,
            "between_prompts_memory_reset_policy": between_prompts_memory_reset_policy,
            "gpu0_service_stop": gpu0_service_stop,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 1

    stopped_gpu0_service = False
    if args.free_gpu0:
        gpu0_service_stop = stop_gpu0_conflict_service()
        stopped_gpu0_service = bool(gpu0_service_stop.get("stopped"))
        if stopped_gpu0_service:
            time.sleep(3)
    results: list[dict[str, Any]] = []
    run_error: str | None = None
    try:
        plans = {
            "3080ti_m": ("3080ti_m", CANONICAL_3080TI_M_GPU, args.base_port),
            "2080ti": ("2080ti", CANONICAL_2080TI_GPU, args.base_port + 10),
        }
        serial_order: list[tuple[str, bool]] = []
        for token in args.order.split(","):
            item = token.strip().lower()
            if not item:
                continue
            if item not in {"3080ti_m_original", "3080ti_m_optimized", "2080ti_original", "2080ti_optimized"}:
                raise ValueError(f"invalid order item: {token}")
            gpu_key, mode = item.rsplit("_", 1)
            serial_order.append((gpu_key, mode == "optimized"))
        if not serial_order:
            raise ValueError("--order cannot be empty")
        between_group_events: list[dict[str, Any]] = []
        with GpuMonitor(monitor_path, interval=args.monitor_interval):
            for index, (gpu_key, optimized) in enumerate(serial_order):
                name, gpu, port = plans[gpu_key]
                label = f"{name}_{'optimized' if optimized else 'original'}"
                try:
                    result = run_group(
                        args,
                        run_dir=run_dir,
                        gpu_name=name,
                        gpu=gpu,
                        port=port + (1 if optimized else 0),
                        optimized=optimized,
                        provided_options=provided_options,
                    )
                except Exception as exc:
                    run_error = f"{label}: {exc}"
                    result_path = run_dir / label / "result.json"
                    if result_path.exists():
                        try:
                            result = json.loads(result_path.read_text(encoding="utf-8"))
                        except Exception:
                            result = {
                                "label": label,
                                "gpu": gpu,
                                "gpu_name": name,
                                "optimized": optimized,
                                "error": {
                                    "type": exc.__class__.__name__,
                                    "message": str(exc),
                                },
                                "artifact_dir": str(run_dir / label),
                            }
                    else:
                        result = {
                            "label": label,
                            "gpu": gpu,
                            "gpu_name": name,
                            "optimized": optimized,
                            "error": {
                                "type": exc.__class__.__name__,
                                "message": str(exc),
                            },
                            "artifact_dir": str(run_dir / label),
                        }
                measured = result.get("measured") if isinstance(result, dict) else None
                start_ms = measured.get("start_ms") if isinstance(measured, dict) else None
                end_ms = measured.get("end_ms") if isinstance(measured, dict) else None
                if isinstance(start_ms, int) and isinstance(end_ms, int):
                    result["gpu_monitor"] = summarize_monitor(
                        monitor_path,
                        int(result["gpu"]),
                        start_ms,
                        end_ms,
                    )
                results.append(result)
                (run_dir / "partial_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                if run_error is not None:
                    break
                if index + 1 < len(serial_order):
                    if args.between_group_gpu_reset:
                        between_group_events.extend(reset_gpus_between_groups(args, run_dir, result))
                    if args.between_group_sleep > 0:
                        time.sleep(args.between_group_sleep)
        summary = {
            "run_dir": str(run_dir),
            "results": results,
            "monitor_path": str(monitor_path),
            "between_group_events": between_group_events,
            "status": "error" if run_error else "ok",
            "error": run_error,
            "remote_preflight": preflight,
            "runtime_policy": runtime_policy,
            "text_device_policy": text_device_policy,
            "vae_device_policy": vae_device_policy,
            "unet_dtype_policy": unet_dtype_policy,
            "between_prompts_memory_reset_policy": between_prompts_memory_reset_policy,
            "gpu0_service_stop": gpu0_service_stop,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_report(run_dir, results, monitor_path)
        print(json.dumps(summary, indent=2))
        return 1 if run_error else 0
    finally:
        if stopped_gpu0_service and args.restart_gpu0:
            restart_gpu0_conflict_service_if_needed(gpu0_service_stop)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", action="store_true", help="Run benchmark on the remote host.")
    add_remote_launch_args(parser)
    parser.add_argument(
        "--remote-host",
        default=DEFAULT_REMOTE_HOST,
        help="Remote host used for sync and execution when not already running on that machine.",
    )
    parser.add_argument(
        "--remote-workspace",
        default=DEFAULT_REMOTE_WORKSPACE,
        help="Remote GGUFusion workspace where scripts and src are synchronized before execution.",
    )
    parser.add_argument(
        "--remote-comfy-root",
        default=DEFAULT_REMOTE_COMFY_ROOT,
        help="Remote ComfyUI root used by the workflow runner.",
    )
    parser.add_argument(
        "--remote-runtime-root",
        default=DEFAULT_REMOTE_RUNTIME_ROOT,
        help="Remote stable worker runtime root used when --worker-python is not explicitly set.",
    )
    parser.add_argument(
        "--remote-artifacts-root",
        default=DEFAULT_REMOTE_ARTIFACTS_ROOT,
        help="Remote artifact root where workflow outputs and summaries are written.",
    )
    parser.add_argument(
        "--worker-python",
        default="",
        help="Optional remote worker python override used to boot ComfyUI on a remote host.",
    )
    parser.add_argument("--run-id")
    parser.add_argument(
        "--optimization-preset",
        choices=["", PRESET_SM75_CORE, PRESET_CORE_FP16_PATCH0],
        default="",
        help=(
            "Optional GGUFusion preset. ggufusion-sm75-core enables only the repeat-validated "
            "2080 Ti/sm75 GGUF denoiser dtype fast path; ggufusion-core-fp16-patch0 is the "
            "explicit patch_count=0 core benchmark contract, including no-LoRA fp16 defaults "
            "and warm-resident prompt-to-prompt residency."
        ),
    )
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--length", type=int, default=61)
    parser.add_argument("--warmup-length", type=int, default=17)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3401)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--max-shift", type=float, default=4.0)
    parser.add_argument("--base-shift", type=float, default=1.5)
    parser.add_argument("--terminal", type=float, default=0.1)
    parser.add_argument("--sampler", default="euler_ancestral_cfg_pp")
    parser.add_argument("--vae-tile", type=int, default=512)
    parser.add_argument("--vae-temporal", type=int, default=32)
    parser.add_argument("--unet", default="sulphur_dev-Q4_K_M.gguf")
    parser.add_argument("--lora", default="ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors")
    parser.add_argument("--lora-strength", type=float, default=0.5)
    parser.add_argument("--text-encoder", default="gemma_3_12B_it_fp4_mixed.safetensors")
    parser.add_argument("--text-connector", default="ltx-2.3-22b-dev_embeddings_connectors.safetensors")
    parser.add_argument("--text-device", choices=["default", "cpu", "ggufusion_cuda1"], default="default")
    parser.add_argument(
        "--text-encoder-physical-gpu",
        type=int,
        default=1,
        help="Physical GPU exposed as logical cuda:1 when --text-device=ggufusion_cuda1.",
    )
    parser.add_argument("--ltx-attention-fastpath", action="store_true")
    parser.add_argument("--ltx-attention-fastpath-backend", choices=["auto", "sdpa"], default="auto")
    parser.add_argument(
        "--ltx-attention-fastpath-sdpa-kernel",
        choices=["auto", "flash", "mem_efficient", "math"],
        default="auto",
    )
    parser.add_argument("--ltx-attention-fastpath-min-tokens", type=int, default=16)
    parser.add_argument(
        "--ltx-attention-fastpath-auto-sdpa-max-cost-units",
        type=float,
        default=None,
        help=(
            "Optional FLOP-proxy gate for auto backend: when estimated attention cost units are <= this value, "
            "prefer SDPA over optimized_attention for that shape."
        ),
    )
    parser.add_argument("--ltx-attention-sequence-parallel", action="store_true")
    parser.add_argument(
        "--ltx-attention-sequence-parallel-devices",
        default="cuda:0,cuda:1",
        help="Comma-separated logical CUDA devices for LTX sequence-parallel attention.",
    )
    parser.add_argument("--ltx-attention-sequence-parallel-min-tokens", type=int, default=16)
    parser.add_argument("--ltx-execution-graph", action="store_true")
    parser.add_argument("--ltx-execution-graph-backend", choices=["torch_compile"], default="torch_compile")
    parser.add_argument("--ltx-execution-graph-mode", default="reduce-overhead")
    parser.add_argument("--ltx-execution-graph-fullgraph", action="store_true")
    parser.add_argument(
        "--ltx-execution-graph-dynamic",
        type=_parse_optional_bool_flag,
        default=None,
    )
    parser.add_argument("--ltx-execution-graph-dynamic-runtime-fallback", action="store_true")
    parser.add_argument("--audio-vae", default="ltx-2.3-22b-dev_audio_vae.safetensors")
    parser.add_argument("--video-vae", default="taeltx2_3.safetensors")
    parser.add_argument("--dequant-dtype", default="default")
    parser.add_argument("--patch-dtype", default="default")
    parser.add_argument(
        "--force-unet-dtype",
        choices=["", "float16", "bfloat16", "float32"],
        default="",
        help="Experimental: override Comfy diffusion model dtype through model_options. Empty keeps Comfy default.",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative", default=DEFAULT_NEGATIVE)
    parser.add_argument("--measured-prompt", help="Optional measured-run prompt text. Use to force Comfy to recompute text conditioning after warmup.")
    parser.add_argument("--measured-negative", help="Optional measured-run negative prompt text. Use to force Comfy to recompute text conditioning after warmup.")
    parser.add_argument("--base-port", type=int, default=19188)
    parser.add_argument("--worker-timeout", type=float, default=600)
    parser.add_argument("--prompt-timeout", type=float, default=3600)
    parser.add_argument("--monitor-interval", type=float, default=0.5)
    add_remote_preflight_args(parser)
    parser.add_argument("--comfy-vram-mode", choices=["auto", "highvram", "gpu-only", "lowvram", "novram"], default="auto")
    parser.add_argument("--disable-dynamic-vram", action="store_true")
    parser.add_argument("--disable-async-offload", action="store_true")
    parser.add_argument("--reserve-vram-gb", type=float)
    parser.add_argument(
        "--between-group-sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep between serial order groups. Useful for checking thermal/power-state interference between original and optimized runs.",
    )
    parser.add_argument(
        "--between-group-gpu-reset",
        default="",
        help="Comma-separated physical GPU indices to reset between serial groups with nvidia-smi --gpu-reset. Diagnostic only; fails if the GPU is busy or reset is unsupported.",
    )
    parser.add_argument(
        "--between-prompts-memory-reset",
        choices=["off", "free", "unload", "unload+free", "auto"],
        default="auto",
        help=(
            "Comfy /api/free policy after warmup and before measured prompt. auto enables unload+free on "
            "no-swap low-RAM remote hosts to normalize the second prompt memory state."
        ),
    )
    parser.add_argument("--cuda-arch", default="8.6")
    parser.add_argument(
        "--cuda-arch-overrides",
        default=DEFAULT_CUDA_ARCH_OVERRIDES,
        help="Physical GPU index to TORCH_CUDA_ARCH_LIST mapping.",
    )
    parser.add_argument(
        "--order",
        default="3080ti_m_original,3080ti_m_optimized,2080ti_original,2080ti_optimized",
        help="Comma-separated serial run order.",
    )
    parser.add_argument(
        "--free-gpu0",
        action="store_true",
        default=True,
        help="Temporarily stop the systemd unit identified by GGUFUSION_GPU0_CONFLICT_SERVICE on the worker.",
    )
    parser.add_argument("--no-free-gpu0", action="store_false", dest="free_gpu0")
    parser.add_argument("--restart-gpu0", action="store_true", default=True)
    parser.add_argument("--no-restart-gpu0", action="store_false", dest="restart_gpu0")
    parser.add_argument(
        "--direct-linear",
        action="store_true",
        help="Experimental: install Q4/Q5/Q6 direct-linear wrappers. Default is off for real workflow A/B because current bf16 real workflow path falls back or regresses.",
    )
    parser.add_argument(
        "--direct-linear-bf16-native",
        action="store_true",
        help="Experimental: allow Q4/Q5/Q6 direct-linear hooks to consume bfloat16 inputs natively.",
    )
    parser.add_argument(
        "--direct-linear-f16-native",
        action="store_true",
        help="Experimental: allow Q4/Q5/Q6 direct-linear hooks to consume float16 inputs natively.",
    )
    parser.add_argument(
        "--patched-lora-bypass-linear",
        action="store_true",
        help="Experimental: bypass patched GGUF LoRA weight materialization with base+delta execution.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base",
        action="store_true",
        help="Experimental: run patched LoRA base path through packed direct kernels (Q4/Q5/Q6) when possible.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base-rows-per-block",
        type=int,
        default=16,
        help="CUDA rows-per-block for patched LoRA direct-base kernels.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base-dequant-mode",
        choices=["half", "float", "torch"],
        default="half",
        help="Q4_K dequant mode for patched LoRA direct-base path.",
    )
    parser.add_argument(
        "--patched-lora-bypass-delta-mode",
        choices=["factorized", "dense"],
        default="factorized",
        help="LoRA delta execution mode: factorized uses down/up chain, dense materializes delta weight once and reuses it.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base-skip-cache",
        dest="patched_lora_bypass_direct_base_skip_cache",
        action="store_true",
        help="Enable direct-base miss skip-cache (default on): repeated miss signatures bypass direct probing.",
    )
    parser.add_argument(
        "--no-patched-lora-bypass-direct-base-skip-cache",
        dest="patched_lora_bypass_direct_base_skip_cache",
        action="store_false",
        help="Disable direct-base miss skip-cache for same-code A/B.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base-skip-cache-max-items",
        type=int,
        default=256,
        help="Max cached direct-base miss signatures per process.",
    )
    parser.add_argument(
        "--patched-lora-bypass-spec-cache-max-bytes",
        type=int,
        help="Optional byte budget for patched LoRA prepared-spec cache.",
    )
    parser.add_argument(
        "--patched-lora-bypass-spec-unsupported-cache",
        dest="patched_lora_bypass_spec_unsupported_cache",
        action="store_true",
        help="Enable fast negative cache for unsupported LoRA patch shapes/types (default on).",
    )
    parser.add_argument(
        "--no-patched-lora-bypass-spec-unsupported-cache",
        dest="patched_lora_bypass_spec_unsupported_cache",
        action="store_false",
        help="Disable unsupported LoRA spec negative cache for same-code A/B.",
    )
    parser.add_argument(
        "--patched-lora-bypass-structural-cache-key",
        dest="patched_lora_bypass_structural_cache_key",
        action="store_true",
        help="Use structural LoRA patch signatures for prepared-spec cache keys (shape/dtype based, not tensor identity).",
    )
    parser.add_argument(
        "--no-patched-lora-bypass-structural-cache-key",
        dest="patched_lora_bypass_structural_cache_key",
        action="store_false",
        help="Disable structural LoRA patch signatures even when direct-base bypass is enabled.",
    )
    parser.set_defaults(patched_lora_bypass_structural_cache_key=None)
    parser.set_defaults(patched_lora_bypass_direct_base_skip_cache=True)
    parser.set_defaults(patched_lora_bypass_spec_unsupported_cache=True)
    parser.add_argument(
        "--patched-lora-bypass-linear-top-entries",
        type=int,
        default=20,
        help="Top patched LoRA bypass profiling entries to keep in hook state.",
    )
    parser.add_argument(
        "--direct-linear-weight-view-cache",
        action="store_true",
        help="Enable direct-linear packed weight block-view cache (default on).",
    )
    parser.add_argument(
        "--no-direct-linear-weight-view-cache",
        action="store_false",
        dest="direct_linear_weight_view_cache",
        help="Disable direct-linear packed weight block-view cache for same-code A/B.",
    )
    parser.add_argument(
        "--direct-linear-bias-cache",
        action="store_true",
        help="Enable direct-linear float32 bias cache (default on).",
    )
    parser.add_argument(
        "--no-direct-linear-bias-cache",
        action="store_false",
        dest="direct_linear_bias_cache",
        help="Disable direct-linear float32 bias cache for same-code A/B.",
    )
    parser.set_defaults(direct_linear_weight_view_cache=True)
    parser.set_defaults(direct_linear_bias_cache=True)
    parser.add_argument("--q4k-shape-filter", help="Experimental direct-linear Q4_K out:in allowlist, or safe6.")
    parser.add_argument("--q4k-shape-filter-auto-promote-after-skips", type=int)
    parser.add_argument("--q4k-shape-filter-auto-promote-max-shapes", type=int)
    parser.add_argument("--q5k-shape-filter", help="Experimental direct-linear Q5_K out:in allowlist.")
    parser.add_argument("--q6k-shape-filter", help="Experimental direct-linear Q6_K out:in allowlist.")
    parser.add_argument("--q4k-rows-per-block", type=int, help="Experimental Q4_K direct-linear rows per CUDA block.")
    parser.add_argument("--q5k-rows-per-block", type=int, help="Experimental Q5_K direct-linear rows per CUDA block.")
    parser.add_argument("--q6k-rows-per-block", type=int, help="Experimental Q6_K direct-linear rows per CUDA block.")
    parser.add_argument("--patched-cast-cache", action="store_true")
    parser.add_argument("--patched-cast-cache-max-bytes-per-device", type=int, default=2 * 1024 * 1024 * 1024)
    parser.add_argument("--patched-cast-cache-min-bytes", type=int, default=1)
    parser.add_argument("--patched-cast-cache-max-tensor-bytes", type=int)
    parser.add_argument("--patched-cast-cache-record-entries", action="store_true", default=True)
    parser.add_argument("--no-patched-cast-cache-record-entries", dest="patched_cast_cache_record_entries", action="store_false")
    parser.add_argument("--patched-cast-cache-top-entries", type=int, default=20)
    parser.add_argument(
        "--patched-cast-cache-admission-policy",
        choices=["first-fit", "profile"],
        default="first-fit",
    )
    parser.add_argument(
        "--patched-cast-cache-admission-score",
        choices=["cast-ms", "cast-ms-per-byte", "bytes"],
        default="cast-ms",
    )
    parser.add_argument("--patched-cast-cache-min-cast-ms-per-mib", type=float)
    parser.add_argument("--patched-cast-cache-target-cast-ms-coverage", type=float)
    parser.add_argument("--patched-cast-cache-shape-filter")
    parser.add_argument("--patched-cast-cache-shape-filter-auto-promote-after-skips", type=int)
    parser.add_argument("--patched-cast-cache-shape-filter-auto-promote-max-shapes", type=int)
    parser.add_argument("--patched-cast-cache-evict-after-hits", type=int)
    parser.add_argument("--patched-cast-cache-evict-after-hits-require-budget-exhaustion", action="store_true")
    parser.add_argument("--patched-cast-cache-cold-replacement", action="store_true")
    parser.add_argument("--patched-cast-cache-pool-shape-filtered-cuda-dequant", action="store_true")
    parser.add_argument("--patched-cast-cache-pool-rejected-cuda-dequant", action="store_true")
    parser.add_argument("--patched-cast-cache-auto-budget", action="store_true")
    parser.add_argument("--patched-cast-cache-auto-budget-reserve-bytes", type=int, default=1 * 1024 * 1024 * 1024)
    parser.add_argument("--patched-cast-cache-auto-budget-max-extra-bytes-per-device", type=int)
    parser.add_argument("--patched-cast-cache-runtime-reserve-bytes", type=int, default=1 * 1024 * 1024 * 1024)
    parser.add_argument("--patched-cast-cache-disable-low-reuse-shapes", action="store_true")
    parser.add_argument("--patched-cast-cache-low-reuse-miss-threshold", type=int, default=32)
    parser.add_argument("--patched-cast-cache-low-reuse-zero-hit-window", type=int, default=32)
    parser.add_argument(
        "--gguf-dequant-profile",
        action="store_true",
        help="Diagnostic: profile GGUF dequant function wall time inside the real workflow hook path.",
    )
    parser.add_argument("--gguf-dequant-profile-top-entries", type=int, default=20)
    parser.add_argument(
        "--gguf-linear-profile",
        action="store_true",
        help="Diagnostic: profile GGUF cast_bias_weight plus torch linear wall time inside the real workflow hook path.",
    )
    parser.add_argument("--gguf-linear-profile-top-entries", type=int, default=20)
    parser.add_argument("--gguf-dequant-cache", action="store_true")
    parser.add_argument("--gguf-dequant-cache-max-bytes-per-device", type=int, default=2 * 1024 * 1024 * 1024)
    parser.add_argument("--gguf-dequant-cache-min-bytes", type=int, default=1)
    parser.add_argument("--gguf-dequant-cache-max-tensor-bytes", type=int)
    parser.add_argument("--gguf-dequant-cache-record-entries", action="store_true")
    parser.add_argument("--gguf-dequant-cache-top-entries", type=int, default=20)
    parser.add_argument("--gguf-dequant-cache-runtime-reserve-bytes", type=int, default=0)
    parser.add_argument("--gguf-cast-device-fastpath", action="store_true", default=True)
    parser.add_argument("--no-gguf-cast-device-fastpath", action="store_false", dest="gguf_cast_device_fastpath")
    parser.add_argument(
        "--gguf-materialization-profile",
        action="store_true",
        help="Diagnostic: split GGUF materialization into get_weight, patch movement, LoRA calculate_weight, and cast_to timing.",
    )
    parser.add_argument("--gguf-materialization-profile-top-entries", type=int, default=20)
    parser.add_argument(
        "--gguf-load-deferred-sync",
        action="store_true",
        help="Experimental: defer per-module CUDA synchronize calls inside ComfyUI-GGUF GGUFModelPatcher.load to one final sync.",
    )
    parser.add_argument(
        "--gguf-async-weight-transfer",
        action="store_true",
        help="Experimental: transfer ComfyUI-GGUF packed quantized weights with non_blocking=True when the target device supports it.",
    )
    parser.add_argument(
        "--unet-loader-cache",
        action="store_true",
        help="Experimental: reuse identical ComfyUI-GGUF UnetLoaderGGUF outputs inside a warm worker. Default is off until it proves it reduces prepare/load overhead.",
    )
    parser.add_argument(
        "--clip-encode-cache",
        action="store_true",
        default=False,
        help="Enable CLIPTextEncode cache in optimized mode. Default off for stable A/B comparability.",
    )
    parser.add_argument(
        "--resident-gguf-guard",
        action="store_true",
        help="Experimental: protect already loaded ComfyUI-GGUF denoisers from prompt-to-prompt unloads. Use with --unet-loader-cache.",
    )
    parser.add_argument(
        "--resident-gguf-max-protected-models",
        type=int,
        default=0,
        help="0 keeps all resident GGUF models protected; positive values protect only the most recent requested GGUF models.",
    )
    parser.add_argument("--resident-clip-target-free-mib", type=float, default=1536.0)
    parser.add_argument("--resident-clip-release-mode", choices=["oom-only", "full", "partial"], default="oom-only")
    parser.add_argument(
        "--resident-clip-release-max-models-per-call",
        type=int,
        default=0,
        help="When >0, clip-release scans at most N resident GGUF models per call.",
    )
    parser.add_argument(
        "--resident-clip-release-cooldown-ms",
        type=int,
        default=0,
        help="When >0, skip non-OOM clip-release calls within this cooldown window.",
    )
    return parser


def apply_preset_defaults(args: argparse.Namespace, argv: list[str]) -> None:
    if args.optimization_preset not in {PRESET_SM75_CORE, PRESET_CORE_FP16_PATCH0}:
        return
    if not _arg_was_provided(argv, "--force-unet-dtype") and not args.force_unet_dtype:
        args.force_unet_dtype = "float16"
    if not _arg_was_provided(argv, "--ltx-execution-graph-dynamic") and args.ltx_execution_graph_dynamic is None:
        args.ltx_execution_graph_dynamic = False
    if (
        args.optimization_preset == PRESET_CORE_FP16_PATCH0
        and not _arg_was_provided(argv, "--lora-strength")
    ):
        args.lora_strength = 0.0
    if (
        args.optimization_preset == PRESET_CORE_FP16_PATCH0
        and not _arg_was_provided(argv, "--between-prompts-memory-reset")
        and str(getattr(args, "between_prompts_memory_reset", "auto") or "auto").strip().lower() == "auto"
    ):
        args.between_prompts_memory_reset = "off"
    if args.optimization_preset == PRESET_CORE_FP16_PATCH0:
        if not _arg_was_provided(argv, "--remote-low-ram-vram-policy"):
            args.remote_low_ram_vram_policy = "off"
        if not _arg_was_provided(argv, "--remote-low-ram-text-device-policy"):
            args.remote_low_ram_text_device_policy = "off"
        if not _arg_was_provided(argv, "--remote-low-ram-vae-device-policy"):
            args.remote_low_ram_vae_device_policy = "off"
        if not _arg_was_provided(argv, "--remote-low-ram-unet-dtype-policy"):
            args.remote_low_ram_unet_dtype_policy = "off"


def parse_cuda_arch_overrides(raw: str | dict[int, str] | None) -> dict[int, str]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return {int(index): str(arch).strip() for index, arch in raw.items() if str(arch).strip()}
    result: dict[int, str] = {}
    for item in [part.strip() for part in str(raw).split(",") if part.strip()]:
        index_text, arch = item.split(":", 1)
        result[int(index_text)] = arch.strip()
    return result


def _cuda_arch_major(arch: str) -> int | None:
    value = str(arch).strip()
    if not value:
        return None
    major_text = value.split(".", 1)[0].strip()
    if not major_text.isdigit():
        return None
    return int(major_text)


def _select_same_arch_sibling_gpu(
    args: argparse.Namespace,
    *,
    optimized_gpu_indices: set[int],
) -> int | None:
    if len(optimized_gpu_indices) != 1:
        return None
    cuda_arch_overrides = parse_cuda_arch_overrides(getattr(args, "cuda_arch_overrides", None))
    optimized_gpu = next(iter(sorted(optimized_gpu_indices)))
    source_arch = str(cuda_arch_overrides.get(optimized_gpu) or getattr(args, "cuda_arch", ""))
    source_arch_major = _cuda_arch_major(source_arch)
    for gpu_index, arch in sorted(cuda_arch_overrides.items()):
        gpu_index = int(gpu_index)
        if gpu_index == optimized_gpu:
            continue
        if source_arch_major is not None and _cuda_arch_major(str(arch)) == source_arch_major:
            return gpu_index
    return None


def _selected_cuda_arches(args: argparse.Namespace, *, gpu_indices: set[int] | None = None) -> set[str]:
    if gpu_indices == set():
        return set()
    gpu_arches: set[str] = set()
    overrides = getattr(args, "cuda_arch_overrides", {}) or {}
    if gpu_indices is None:
        gpu_arches.add(str(args.cuda_arch).strip())
        if isinstance(overrides, dict):
            gpu_arches.update(str(value).strip() for value in overrides.values() if str(value).strip())
        return {item for item in gpu_arches if item}
    for gpu_index in sorted(gpu_indices):
        arch_value = None
        if isinstance(overrides, dict):
            arch_value = overrides.get(gpu_index)
        if arch_value is None:
            arch_value = args.cuda_arch
        arch_text = str(arch_value).strip()
        if arch_text:
            gpu_arches.add(arch_text)
    return gpu_arches


def _options_include_any(provided_options: set[str] | None, *names: str) -> bool:
    return provided_options is not None and any(name in provided_options for name in names)


def _patch0_runtime_contract_active(args: argparse.Namespace, *, optimized: bool) -> bool:
    return optimized and str(getattr(args, "optimization_preset", "") or "").strip() == PRESET_CORE_FP16_PATCH0


def _capture_runtime_contract_state(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "text_device": str(getattr(args, "text_device", "")),
        "text_encoder_physical_gpu": int(getattr(args, "text_encoder_physical_gpu", 1)),
        "patched_cast_cache": bool(getattr(args, "patched_cast_cache", False)),
        "comfy_vram_mode": str(getattr(args, "comfy_vram_mode", "")),
        "remote_low_ram_vram_policy": str(getattr(args, "remote_low_ram_vram_policy", "")),
        "remote_low_ram_text_device_policy": str(getattr(args, "remote_low_ram_text_device_policy", "")),
        "remote_low_ram_vae_device_policy": str(getattr(args, "remote_low_ram_vae_device_policy", "")),
        "remote_low_ram_unet_dtype_policy": str(getattr(args, "remote_low_ram_unet_dtype_policy", "")),
    }


def _restore_runtime_contract_state(args: argparse.Namespace, state: dict[str, Any]) -> None:
    for key, value in state.items():
        setattr(args, key, value)


def apply_patch0_runtime_contract(
    args: argparse.Namespace,
    *,
    gpu: int,
    optimized: bool,
    provided_options: set[str] | None = None,
) -> dict[str, Any]:
    snapshot = _capture_runtime_contract_state(args)
    if not _patch0_runtime_contract_active(args, optimized=optimized):
        return snapshot

    if not _options_include_any(provided_options, "--comfy-vram-mode"):
        args.comfy_vram_mode = "auto"
    if not _options_include_any(provided_options, "--patched-cast-cache"):
        args.patched_cast_cache = False
    if not _options_include_any(provided_options, "--text-device", "--text-encoder-physical-gpu"):
        sibling_gpu = _select_same_arch_sibling_gpu(args, optimized_gpu_indices={int(gpu)})
        if sibling_gpu is not None:
            args.text_device = "ggufusion_cuda1"
            args.text_encoder_physical_gpu = int(sibling_gpu)
    validate_text_device_args(args, gpu_indices={int(gpu)}, provided_options=provided_options)
    return snapshot


def current_runtime_contract_snapshot(args: argparse.Namespace, *, gpu: int, optimized: bool) -> dict[str, Any]:
    return {
        "optimization_preset": str(getattr(args, "optimization_preset", "") or "") or None,
        "optimization_preset_active": _patch0_runtime_contract_active(args, optimized=optimized),
        "gpu": int(gpu),
        "force_unet_dtype": str(getattr(args, "force_unet_dtype", "") or ""),
        "between_prompts_memory_reset": str(getattr(args, "between_prompts_memory_reset", "") or ""),
        "lora_strength": float(getattr(args, "lora_strength", 0.0) or 0.0),
        "text_device": str(getattr(args, "text_device", "") or ""),
        "text_encoder_physical_gpu": int(getattr(args, "text_encoder_physical_gpu", 1)),
        "comfy_vram_mode": str(getattr(args, "comfy_vram_mode", "") or ""),
        "patched_cast_cache": bool(getattr(args, "patched_cast_cache", False)),
        "remote_low_ram_vram_policy": str(getattr(args, "remote_low_ram_vram_policy", "") or ""),
        "remote_low_ram_text_device_policy": str(getattr(args, "remote_low_ram_text_device_policy", "") or ""),
        "remote_low_ram_vae_device_policy": str(getattr(args, "remote_low_ram_vae_device_policy", "") or ""),
        "remote_low_ram_unet_dtype_policy": str(getattr(args, "remote_low_ram_unet_dtype_policy", "") or ""),
    }


def worker_cuda_arch(args: argparse.Namespace, *, gpu: int) -> str:
    overrides = getattr(args, "cuda_arch_overrides", {}) or {}
    if isinstance(overrides, dict):
        arch_value = overrides.get(int(gpu))
        if arch_value is not None:
            arch_text = str(arch_value).strip()
            if arch_text:
                return arch_text
    return str(getattr(args, "cuda_arch", "") or "").strip()


_WORKER_GPU_TOTAL_MIB_CACHE: dict[int, int | None] = {}


def worker_gpu_total_mib(*, gpu: int) -> int | None:
    gpu_index = int(gpu)
    if gpu_index in _WORKER_GPU_TOTAL_MIB_CACHE:
        return _WORKER_GPU_TOTAL_MIB_CACHE[gpu_index]
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if completed.returncode == 0:
            lines = [line.strip() for line in str(completed.stdout or "").splitlines() if line.strip()]
            if lines:
                value = int(lines[0])
                _WORKER_GPU_TOTAL_MIB_CACHE[gpu_index] = value
                return value
    except Exception:
        pass
    _WORKER_GPU_TOTAL_MIB_CACHE[gpu_index] = None
    return None


def resolve_worker_force_unet_dtype(
    args: argparse.Namespace,
    *,
    gpu: int,
    optimized: bool,
) -> dict[str, Any]:
    requested_dtype = str(getattr(args, "force_unet_dtype", "") or "").strip()
    automatic_dtype = str(getattr(args, "_ggufusion_force_unet_dtype", "") or "").strip()
    cuda_arch = worker_cuda_arch(args, gpu=gpu)
    arch_major = _cuda_arch_major(cuda_arch)
    result: dict[str, Any] = {
        "schema": "ggufusion.worker_force_unet_dtype.v1",
        "gpu": int(gpu),
        "cuda_arch": cuda_arch,
        "optimized": bool(optimized),
        "requested_force_unet_dtype": requested_dtype,
        "effective_force_unet_dtype": requested_dtype,
        "automatic_force_unet_dtype": automatic_dtype,
        "auto_sm75_core_applied": False,
        "auto_low_ram_sm80_plus_applied": False,
        "reason": "requested_force_unet_dtype" if requested_dtype else "none",
    }
    if not optimized:
        result["reason"] = "requested_force_unet_dtype" if requested_dtype else "original_group"
        return result
    if requested_dtype:
        return result
    if automatic_dtype:
        result.update(
            {
                "effective_force_unet_dtype": automatic_dtype,
                "auto_low_ram_sm80_plus_applied": True,
                "reason": str(
                    getattr(args, "_ggufusion_force_unet_dtype_reason", "") or "automatic_force_unet_dtype"
                ),
            }
        )
        return result
    if arch_major is None:
        result["reason"] = "unknown_cuda_arch"
        return result
    if arch_major < 8:
        result.update(
            {
                "effective_force_unet_dtype": "float16",
                "auto_sm75_core_applied": True,
                "reason": "sm75_optimized_default",
            }
        )
        return result
    result["reason"] = "sm80_plus_no_default_override"
    return result


def resolve_resident_clip_release_policy(
    args: argparse.Namespace,
    *,
    gpu: int,
    optimized: bool,
) -> dict[str, Any]:
    requested_mode = str(getattr(args, "resident_clip_release_mode", "oom-only") or "oom-only").strip()
    requested_target_free_mib = float(getattr(args, "resident_clip_target_free_mib", 1536.0) or 0.0)
    gpu_total_mib = worker_gpu_total_mib(gpu=gpu)
    result: dict[str, Any] = {
        "schema": "ggufusion.resident_clip_release_policy.v1",
        "gpu": int(gpu),
        "gpu_total_mib": gpu_total_mib,
        "optimized": bool(optimized),
        "requested_mode": requested_mode,
        "effective_mode": requested_mode,
        "requested_target_free_mib": requested_target_free_mib,
        "effective_target_free_mib": requested_target_free_mib,
        "auto_promoted_for_low_vram_patched_lora_bypass": False,
        "reason": "requested_mode",
    }
    if not bool(getattr(args, "resident_gguf_guard", False)):
        result["reason"] = "resident_guard_disabled"
        return result
    if not optimized:
        result["reason"] = "original_group"
        return result
    if str(getattr(args, "text_device", "") or "").strip() == "ggufusion_cuda1":
        result["reason"] = "sibling_text_device"
        return result
    if not _patched_lora_bypass_install_requested(args):
        result["reason"] = "patched_lora_bypass_disabled"
        return result
    if requested_mode != "oom-only":
        result["reason"] = "explicit_non_default_mode"
        return result
    if gpu_total_mib is None:
        result["reason"] = "gpu_total_unknown"
        return result
    if gpu_total_mib > 16384:
        result["reason"] = "gpu_total_above_low_vram_threshold"
        return result
    result.update(
        {
            "effective_mode": "partial",
            "effective_target_free_mib": max(requested_target_free_mib, 2560.0),
            "auto_promoted_for_low_vram_patched_lora_bypass": True,
            "reason": "low_vram_same_device_text_patched_lora_bypass",
        }
    )
    return result


def validate_arch_sensitive_args(args: argparse.Namespace, *, gpu_indices: set[int] | None = None) -> None:
    gpu_arches = _selected_cuda_arches(args, gpu_indices=gpu_indices)
    if not gpu_arches:
        return
    arch_majors = {_cuda_arch_major(arch) for arch in gpu_arches}
    arch_majors.discard(None)
    min_arch_major = min(arch_majors) if arch_majors else None
    if args.force_unet_dtype == "bfloat16" and min_arch_major is not None and min_arch_major < 8:
        raise ValueError(
            "--force-unet-dtype bfloat16 requires sm80+ GPU support; current configured CUDA arch set includes "
            f"{sorted(gpu_arches)}"
        )
    if args.direct_linear_bf16_native and min_arch_major is not None and min_arch_major < 8:
        raise ValueError(
            "--direct-linear-bf16-native requires sm80+ GPU support; current configured CUDA arch set includes "
            f"{sorted(gpu_arches)}"
        )


def _direct_linear_optimized_args_active(args: argparse.Namespace) -> bool:
    return any(
        [
            bool(getattr(args, "direct_linear", False)),
            bool(getattr(args, "direct_linear_bf16_native", False)),
            bool(getattr(args, "direct_linear_f16_native", False)),
            getattr(args, "q4k_shape_filter", None),
            getattr(args, "q4k_shape_filter_auto_promote_after_skips", None) is not None,
            getattr(args, "q4k_shape_filter_auto_promote_max_shapes", None) is not None,
            getattr(args, "q5k_shape_filter", None),
            getattr(args, "q6k_shape_filter", None),
            getattr(args, "q4k_rows_per_block", None) is not None,
            getattr(args, "q5k_rows_per_block", None) is not None,
            getattr(args, "q6k_rows_per_block", None) is not None,
            getattr(args, "direct_linear_weight_view_cache", True) is False,
            getattr(args, "direct_linear_bias_cache", True) is False,
        ]
    )


def _direct_linear_install_requested(args: argparse.Namespace) -> bool:
    return any(
        [
            bool(getattr(args, "direct_linear", False)),
            bool(getattr(args, "direct_linear_bf16_native", False)),
            bool(getattr(args, "direct_linear_f16_native", False)),
            getattr(args, "q4k_shape_filter", None),
            getattr(args, "q5k_shape_filter", None),
            getattr(args, "q6k_shape_filter", None),
            getattr(args, "q4k_rows_per_block", None) is not None,
            getattr(args, "q5k_rows_per_block", None) is not None,
            getattr(args, "q6k_rows_per_block", None) is not None,
        ]
    )


def _patched_cast_cache_optimized_args_active(args: argparse.Namespace) -> bool:
    return any(
        [
            bool(getattr(args, "patched_cast_cache", False)),
            getattr(args, "patched_cast_cache_max_tensor_bytes", None) is not None,
            getattr(args, "patched_cast_cache_shape_filter", None),
            getattr(args, "patched_cast_cache_shape_filter_auto_promote_after_skips", None) is not None,
            getattr(args, "patched_cast_cache_shape_filter_auto_promote_max_shapes", None) is not None,
            getattr(args, "patched_cast_cache_evict_after_hits", None) is not None,
            bool(getattr(args, "patched_cast_cache_evict_after_hits_require_budget_exhaustion", False)),
            bool(getattr(args, "patched_cast_cache_cold_replacement", False)),
            bool(getattr(args, "patched_cast_cache_pool_shape_filtered_cuda_dequant", False)),
            bool(getattr(args, "patched_cast_cache_pool_rejected_cuda_dequant", False)),
            bool(getattr(args, "patched_cast_cache_auto_budget", False)),
            getattr(args, "patched_cast_cache_auto_budget_max_extra_bytes_per_device", None) is not None,
            bool(getattr(args, "patched_cast_cache_disable_low_reuse_shapes", False)),
        ]
    )


def _patched_cast_cache_install_requested(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "patched_cast_cache", False))


def _patched_lora_bypass_optimized_args_active(args: argparse.Namespace) -> bool:
    return any(
        [
            bool(getattr(args, "patched_lora_bypass_linear", False)),
            bool(getattr(args, "patched_lora_bypass_direct_base", False)),
            getattr(args, "patched_lora_bypass_spec_cache_max_bytes", None) is not None,
            getattr(args, "patched_lora_bypass_spec_unsupported_cache", True) is False,
            getattr(args, "patched_lora_bypass_structural_cache_key", None) is not None,
        ]
    )


def _patched_lora_bypass_install_requested(args: argparse.Namespace) -> bool:
    return any(
        [
            bool(getattr(args, "patched_lora_bypass_linear", False)),
            bool(getattr(args, "patched_lora_bypass_direct_base", False)),
        ]
    )


def active_optimized_only_args(
    args: argparse.Namespace,
    *,
    provided_options: set[str] | None = None,
) -> list[str]:
    def _option_provided(*names: str) -> bool:
        return provided_options is not None and any(name in provided_options for name in names)

    active: list[str] = []
    optimization_preset = str(getattr(args, "optimization_preset", "")).strip().lower()
    if (optimization_preset and optimization_preset != "manual") or _option_provided("--optimization-preset"):
        active.append("--optimization-preset")
    if bool(getattr(args, "clip_encode_cache", False)):
        active.append("--clip-encode-cache")
    if bool(getattr(args, "unet_loader_cache", False)):
        active.append("--unet-loader-cache")
    if bool(getattr(args, "resident_gguf_guard", False)):
        active.append("--resident-gguf-guard")
    if (
        str(getattr(args, "text_device", "")).strip()
        and str(getattr(args, "text_device", "")).strip() != "default"
    ) or _option_provided("--text-device"):
        active.append("--text-device")
    if str(getattr(args, "text_encoder_device", "")).strip() or _option_provided("--text-encoder-device"):
        active.append("--text-encoder-device")
    if bool(getattr(args, "ltx_attention_fastpath", False)):
        active.append("--ltx-attention-fastpath")
    if bool(getattr(args, "ltx_execution_graph", False)):
        active.append("--ltx-execution-graph")
    if bool(getattr(args, "ltx_attention_sequence_parallel", False)):
        active.append("--ltx-attention-sequence-parallel")
    if _direct_linear_optimized_args_active(args):
        active.append("direct-linear options")
    if _patched_cast_cache_optimized_args_active(args):
        active.append("patched-cast-cache options")
    if _patched_lora_bypass_optimized_args_active(args):
        active.append("patched-lora-bypass options")
    if bool(getattr(args, "gguf_dequant_cache", False)):
        active.append("--gguf-dequant-cache")
    if bool(getattr(args, "gguf_load_deferred_sync", False)):
        active.append("--gguf-load-deferred-sync")
    if bool(getattr(args, "gguf_async_weight_transfer", False)):
        active.append("--gguf-async-weight-transfer")
    if getattr(args, "gguf_cast_device_fastpath", True) is False:
        active.append("--no-gguf-cast-device-fastpath")
    elif _option_provided("--gguf-cast-device-fastpath"):
        active.append("--gguf-cast-device-fastpath")
    return active


def validate_optimized_only_args(
    args: argparse.Namespace,
    *,
    has_optimized_groups: bool,
    provided_options: set[str] | None = None,
) -> None:
    if has_optimized_groups:
        return
    active = active_optimized_only_args(args, provided_options=provided_options)
    if not active:
        return
    order_text = str(getattr(args, "order", "")).strip() or "<empty>"
    active_text = ", ".join(active)
    raise ValueError(
        "optimized-only arguments require at least one *_optimized group in --order; "
        f"current order {order_text!r} would make these settings a silent no-op: {active_text}"
    )


def validate_feature_dependency_args(
    args: argparse.Namespace,
    *,
    provided_options: set[str] | None = None,
) -> None:
    def _option_provided(*names: str) -> bool:
        return provided_options is not None and any(name in provided_options for name in names)

    sequence_parallel_devices = [
        item.strip()
        for item in str(getattr(args, "ltx_attention_sequence_parallel_devices", "cuda:0,cuda:1")).split(",")
        if item.strip()
    ]
    if not str(getattr(args, "text_encoder_device", "")).strip():
        default_clip_types = ""
        if hasattr(args, "clip_l") and hasattr(args, "t5"):
            default_clip_types = "flux"
        elif hasattr(args, "high_unet") and hasattr(args, "low_unet"):
            default_clip_types = "wan"
        if default_clip_types and (
            str(getattr(args, "text_encoder_clip_types", default_clip_types)) != default_clip_types
            or _option_provided("--text-encoder-clip-types")
        ):
            raise ValueError("--text-encoder-clip-types requires --text-encoder-device")
    if not getattr(args, "ltx_attention_fastpath", False):
        if (
            getattr(args, "ltx_attention_fastpath_backend", "auto") != "auto"
            or _option_provided("--ltx-attention-fastpath-backend")
            or getattr(args, "ltx_attention_fastpath_sdpa_kernel", "auto") != "auto"
            or _option_provided("--ltx-attention-fastpath-sdpa-kernel")
            or int(getattr(args, "ltx_attention_fastpath_min_tokens", 16)) != 16
            or _option_provided("--ltx-attention-fastpath-min-tokens")
            or getattr(args, "ltx_attention_fastpath_auto_sdpa_max_cost_units", None) is not None
        ):
            raise ValueError(
                "LTX attention fastpath sub-arguments require --ltx-attention-fastpath to be enabled"
            )
    else:
        if int(getattr(args, "ltx_attention_fastpath_min_tokens", 16)) <= 0:
            raise ValueError("--ltx-attention-fastpath-min-tokens must be > 0")
        auto_sdpa_max_cost_units = getattr(args, "ltx_attention_fastpath_auto_sdpa_max_cost_units", None)
        if auto_sdpa_max_cost_units is not None:
            if float(auto_sdpa_max_cost_units) < 0.0:
                raise ValueError("--ltx-attention-fastpath-auto-sdpa-max-cost-units must be >= 0")
            if str(getattr(args, "ltx_attention_fastpath_backend", "auto")) != "auto":
                raise ValueError(
                    "LTX attention fastpath auto SDPA cost gate requires "
                    "--ltx-attention-fastpath-backend auto"
                )
    if not getattr(args, "ltx_execution_graph", False):
        if (
            getattr(args, "ltx_execution_graph_backend", "torch_compile") != "torch_compile"
            or _option_provided("--ltx-execution-graph-backend")
            or getattr(args, "ltx_execution_graph_mode", "reduce-overhead") != "reduce-overhead"
            or _option_provided("--ltx-execution-graph-mode")
            or bool(getattr(args, "ltx_execution_graph_fullgraph", False))
            or getattr(args, "ltx_execution_graph_dynamic", None) is True
            or _option_provided("--ltx-execution-graph-dynamic")
            or bool(getattr(args, "ltx_execution_graph_dynamic_runtime_fallback", False))
        ):
            raise ValueError(
                "LTX execution graph sub-arguments require --ltx-execution-graph to be enabled"
            )
    else:
        if bool(getattr(args, "ltx_execution_graph_dynamic_runtime_fallback", False)) and getattr(
            args, "ltx_execution_graph_dynamic", None
        ) is not True:
            raise ValueError(
                "LTX execution graph dynamic runtime fallback requires "
                "--ltx-execution-graph-dynamic true"
            )
    if not getattr(args, "ltx_attention_sequence_parallel", False):
        if (
            str(getattr(args, "ltx_attention_sequence_parallel_devices", "cuda:0,cuda:1")) != "cuda:0,cuda:1"
            or _option_provided("--ltx-attention-sequence-parallel-devices")
            or int(getattr(args, "ltx_attention_sequence_parallel_min_tokens", 16)) != 16
            or _option_provided("--ltx-attention-sequence-parallel-min-tokens")
        ):
            raise ValueError(
                "LTX sequence-parallel sub-arguments require --ltx-attention-sequence-parallel to be enabled"
            )
    else:
        if len(sequence_parallel_devices) < 2:
            raise ValueError(
                "LTX sequence-parallel requires --ltx-attention-sequence-parallel-devices with at least two devices"
            )
        if int(getattr(args, "ltx_attention_sequence_parallel_min_tokens", 16)) <= 0:
            raise ValueError("--ltx-attention-sequence-parallel-min-tokens must be > 0")
    if bool(getattr(args, "text_encoder_disable_dynamic", False)) and not str(
        getattr(args, "text_encoder_device", "")
    ).strip():
        raise ValueError("--text-encoder-disable-dynamic requires --text-encoder-device")
    if not bool(getattr(args, "resident_gguf_guard", False)):
        if (
            int(getattr(args, "resident_gguf_max_protected_models", 0)) != 0
            or _option_provided("--resident-gguf-max-protected-models")
            or float(getattr(args, "resident_clip_target_free_mib", 1536.0)) != 1536.0
            or _option_provided("--resident-clip-target-free-mib")
            or str(getattr(args, "resident_clip_release_mode", "oom-only")) != "oom-only"
            or _option_provided("--resident-clip-release-mode")
            or int(getattr(args, "resident_clip_release_max_models_per_call", 0)) != 0
            or _option_provided("--resident-clip-release-max-models-per-call")
            or int(getattr(args, "resident_clip_release_cooldown_ms", 0)) != 0
            or _option_provided("--resident-clip-release-cooldown-ms")
        ):
            raise ValueError("resident GGUF sub-arguments require --resident-gguf-guard")
    else:
        if int(getattr(args, "resident_gguf_max_protected_models", 0)) < 0:
            raise ValueError("resident GGUF max-protected-models must be >= 0")
        if float(getattr(args, "resident_clip_target_free_mib", 1536.0)) < 0.0:
            raise ValueError("resident clip target-free-mib must be >= 0")
        if int(getattr(args, "resident_clip_release_max_models_per_call", 0)) < 0:
            raise ValueError("resident clip release max-models-per-call must be >= 0")
        if int(getattr(args, "resident_clip_release_cooldown_ms", 0)) < 0:
            raise ValueError("resident clip release cooldown-ms must be >= 0")
    if not bool(getattr(args, "gguf_dequant_cache", False)):
        if (
            int(getattr(args, "gguf_dequant_cache_max_bytes_per_device", 2 * 1024 * 1024 * 1024))
            != 2 * 1024 * 1024 * 1024
            or _option_provided("--gguf-dequant-cache-max-bytes-per-device")
            or int(getattr(args, "gguf_dequant_cache_min_bytes", 1)) != 1
            or _option_provided("--gguf-dequant-cache-min-bytes")
            or getattr(args, "gguf_dequant_cache_max_tensor_bytes", None) is not None
            or bool(getattr(args, "gguf_dequant_cache_record_entries", False))
            or int(getattr(args, "gguf_dequant_cache_top_entries", 20)) != 20
            or _option_provided("--gguf-dequant-cache-top-entries")
            or int(getattr(args, "gguf_dequant_cache_runtime_reserve_bytes", 0)) != 0
            or _option_provided("--gguf-dequant-cache-runtime-reserve-bytes")
        ):
            raise ValueError("GGUF dequant cache sub-arguments require --gguf-dequant-cache")
    else:
        if int(getattr(args, "gguf_dequant_cache_max_bytes_per_device", 2 * 1024 * 1024 * 1024)) <= 0:
            raise ValueError("GGUF dequant cache max-bytes-per-device must be > 0")
        if int(getattr(args, "gguf_dequant_cache_min_bytes", 1)) < 1:
            raise ValueError("GGUF dequant cache min-bytes must be >= 1")
        if getattr(args, "gguf_dequant_cache_max_tensor_bytes", None) is not None and int(
            getattr(args, "gguf_dequant_cache_max_tensor_bytes")
        ) <= 0:
            raise ValueError("GGUF dequant cache max-tensor-bytes must be > 0")
        if int(getattr(args, "gguf_dequant_cache_top_entries", 20)) < 0:
            raise ValueError("GGUF dequant cache top-entries must be >= 0")
        if int(getattr(args, "gguf_dequant_cache_runtime_reserve_bytes", 0)) < 0:
            raise ValueError("GGUF dequant cache runtime-reserve-bytes must be >= 0")
    if not bool(getattr(args, "gguf_dequant_profile", False)) and (
        int(getattr(args, "gguf_dequant_profile_top_entries", 20)) != 20
        or _option_provided("--gguf-dequant-profile-top-entries")
    ):
        raise ValueError("GGUF dequant profile sub-arguments require --gguf-dequant-profile")
    if bool(getattr(args, "gguf_dequant_profile", False)) and int(
        getattr(args, "gguf_dequant_profile_top_entries", 20)
    ) < 0:
        raise ValueError("GGUF dequant profile top-entries must be >= 0")
    if not bool(getattr(args, "gguf_linear_profile", False)) and (
        int(getattr(args, "gguf_linear_profile_top_entries", 20)) != 20
        or _option_provided("--gguf-linear-profile-top-entries")
    ):
        raise ValueError("GGUF linear profile sub-arguments require --gguf-linear-profile")
    if bool(getattr(args, "gguf_linear_profile", False)) and int(getattr(args, "gguf_linear_profile_top_entries", 20)) < 0:
        raise ValueError("GGUF linear profile top-entries must be >= 0")
    if not bool(getattr(args, "gguf_materialization_profile", False)) and (
        int(getattr(args, "gguf_materialization_profile_top_entries", 20)) != 20
        or _option_provided("--gguf-materialization-profile-top-entries")
    ):
        raise ValueError("GGUF materialization profile sub-arguments require --gguf-materialization-profile")
    if bool(getattr(args, "gguf_materialization_profile", False)) and int(
        getattr(args, "gguf_materialization_profile_top_entries", 20)
    ) < 0:
        raise ValueError("GGUF materialization profile top-entries must be >= 0")
    if not _patched_cast_cache_install_requested(args):
        if (
            int(getattr(args, "patched_cast_cache_max_bytes_per_device", 2 * 1024 * 1024 * 1024))
            != 2 * 1024 * 1024 * 1024
            or _option_provided("--patched-cast-cache-max-bytes-per-device")
            or int(getattr(args, "patched_cast_cache_min_bytes", 1)) != 1
            or _option_provided("--patched-cast-cache-min-bytes")
            or getattr(args, "patched_cast_cache_max_tensor_bytes", None) is not None
            or not bool(getattr(args, "patched_cast_cache_record_entries", True))
            or _option_provided("--no-patched-cast-cache-record-entries")
            or int(getattr(args, "patched_cast_cache_top_entries", 20)) != 20
            or _option_provided("--patched-cast-cache-top-entries")
            or str(getattr(args, "patched_cast_cache_admission_policy", "first-fit")) != "first-fit"
            or _option_provided("--patched-cast-cache-admission-policy")
            or str(getattr(args, "patched_cast_cache_admission_score", "cast-ms")) != "cast-ms"
            or _option_provided("--patched-cast-cache-admission-score")
            or getattr(args, "patched_cast_cache_min_cast_ms_per_mib", None) is not None
            or getattr(args, "patched_cast_cache_target_cast_ms_coverage", None) is not None
            or bool(getattr(args, "patched_cast_cache_shape_filter", ""))
            or _option_provided("--patched-cast-cache-shape-filter")
            or getattr(args, "patched_cast_cache_shape_filter_auto_promote_after_skips", None) is not None
            or getattr(args, "patched_cast_cache_shape_filter_auto_promote_max_shapes", None) is not None
            or getattr(args, "patched_cast_cache_evict_after_hits", None) is not None
            or bool(getattr(args, "patched_cast_cache_evict_after_hits_require_budget_exhaustion", False))
            or bool(getattr(args, "patched_cast_cache_cold_replacement", False))
            or bool(getattr(args, "patched_cast_cache_pool_shape_filtered_cuda_dequant", False))
            or bool(getattr(args, "patched_cast_cache_pool_rejected_cuda_dequant", False))
            or bool(getattr(args, "patched_cast_cache_auto_budget", False))
            or int(getattr(args, "patched_cast_cache_auto_budget_reserve_bytes", 1 * 1024 * 1024 * 1024))
            != 1 * 1024 * 1024 * 1024
            or _option_provided("--patched-cast-cache-auto-budget-reserve-bytes")
            or getattr(args, "patched_cast_cache_auto_budget_max_extra_bytes_per_device", None) is not None
            or int(getattr(args, "patched_cast_cache_runtime_reserve_bytes", 1 * 1024 * 1024 * 1024))
            != 1 * 1024 * 1024 * 1024
            or _option_provided("--patched-cast-cache-runtime-reserve-bytes")
            or bool(getattr(args, "patched_cast_cache_disable_low_reuse_shapes", False))
            or int(getattr(args, "patched_cast_cache_low_reuse_miss_threshold", 32)) != 32
            or _option_provided("--patched-cast-cache-low-reuse-miss-threshold")
            or int(getattr(args, "patched_cast_cache_low_reuse_zero_hit_window", 32)) != 32
            or _option_provided("--patched-cast-cache-low-reuse-zero-hit-window")
        ):
            raise ValueError("patched-cast-cache sub-arguments require --patched-cast-cache")
    else:
        if int(getattr(args, "patched_cast_cache_max_bytes_per_device", 2 * 1024 * 1024 * 1024)) <= 0:
            raise ValueError("patched-cast-cache max-bytes-per-device must be > 0")
        if int(getattr(args, "patched_cast_cache_min_bytes", 1)) < 1:
            raise ValueError("patched-cast-cache min-bytes must be >= 1")
        if int(getattr(args, "patched_cast_cache_top_entries", 20)) < 0:
            raise ValueError("patched-cast-cache top-entries must be >= 0")
        if float(getattr(args, "patched_cast_cache_min_cast_ms_per_mib", 0.0) or 0.0) < 0.0:
            raise ValueError("patched-cast-cache min-cast-ms-per-mib must be >= 0")
        target_cast_ms_coverage = getattr(args, "patched_cast_cache_target_cast_ms_coverage", None)
        if target_cast_ms_coverage is not None and not (0.0 <= float(target_cast_ms_coverage) <= 1.0):
            raise ValueError("patched-cast-cache target-cast-ms-coverage must be within [0, 1]")
        if getattr(args, "patched_cast_cache_max_tensor_bytes", None) is not None and int(
            getattr(args, "patched_cast_cache_max_tensor_bytes")
        ) <= 0:
            raise ValueError("patched-cast-cache max-tensor-bytes must be > 0")
        if (
            getattr(args, "patched_cast_cache_shape_filter_auto_promote_after_skips", None) is not None
            or getattr(args, "patched_cast_cache_shape_filter_auto_promote_max_shapes", None) is not None
        ) and not bool(getattr(args, "patched_cast_cache_shape_filter", "")):
            raise ValueError(
                "patched-cast-cache shape auto-promote arguments require --patched-cast-cache-shape-filter"
            )
        if getattr(args, "patched_cast_cache_shape_filter_auto_promote_after_skips", None) is not None and int(
            getattr(args, "patched_cast_cache_shape_filter_auto_promote_after_skips")
        ) <= 0:
            raise ValueError("patched-cast-cache shape auto-promote after-skips must be > 0")
        if getattr(args, "patched_cast_cache_shape_filter_auto_promote_max_shapes", None) is not None and int(
            getattr(args, "patched_cast_cache_shape_filter_auto_promote_max_shapes")
        ) <= 0:
            raise ValueError("patched-cast-cache shape auto-promote max-shapes must be > 0")
        if getattr(args, "patched_cast_cache_evict_after_hits", None) is not None and int(
            getattr(args, "patched_cast_cache_evict_after_hits")
        ) <= 0:
            raise ValueError("patched-cast-cache evict-after-hits must be > 0")
        if bool(getattr(args, "patched_cast_cache_evict_after_hits_require_budget_exhaustion", False)) and getattr(
            args, "patched_cast_cache_evict_after_hits", None
        ) is None:
            raise ValueError(
                "patched-cast-cache budget-exhaustion eviction requires --patched-cast-cache-evict-after-hits"
            )
        if not bool(getattr(args, "patched_cast_cache_auto_budget", False)) and (
            int(getattr(args, "patched_cast_cache_auto_budget_reserve_bytes", 1 * 1024 * 1024 * 1024))
            != 1 * 1024 * 1024 * 1024
            or _option_provided("--patched-cast-cache-auto-budget-reserve-bytes")
            or getattr(args, "patched_cast_cache_auto_budget_max_extra_bytes_per_device", None) is not None
        ):
            raise ValueError(
                "patched-cast-cache auto-budget sub-arguments require --patched-cast-cache-auto-budget"
            )
        if bool(getattr(args, "patched_cast_cache_auto_budget", False)):
            if int(getattr(args, "patched_cast_cache_auto_budget_reserve_bytes", 1 * 1024 * 1024 * 1024)) <= 0:
                raise ValueError("patched-cast-cache auto-budget reserve-bytes must be > 0")
            if getattr(args, "patched_cast_cache_auto_budget_max_extra_bytes_per_device", None) is not None and int(
                getattr(args, "patched_cast_cache_auto_budget_max_extra_bytes_per_device")
            ) <= 0:
                raise ValueError("patched-cast-cache auto-budget max-extra-bytes-per-device must be > 0")
        if int(getattr(args, "patched_cast_cache_runtime_reserve_bytes", 1 * 1024 * 1024 * 1024)) < 0:
            raise ValueError("patched-cast-cache runtime-reserve-bytes must be >= 0")
        if not bool(getattr(args, "patched_cast_cache_disable_low_reuse_shapes", False)) and (
            int(getattr(args, "patched_cast_cache_low_reuse_miss_threshold", 32)) != 32
            or _option_provided("--patched-cast-cache-low-reuse-miss-threshold")
            or int(getattr(args, "patched_cast_cache_low_reuse_zero_hit_window", 32)) != 32
            or _option_provided("--patched-cast-cache-low-reuse-zero-hit-window")
        ):
            raise ValueError(
                "patched-cast-cache low-reuse thresholds require --patched-cast-cache-disable-low-reuse-shapes"
            )
        if bool(getattr(args, "patched_cast_cache_disable_low_reuse_shapes", False)):
            if int(getattr(args, "patched_cast_cache_low_reuse_miss_threshold", 32)) <= 0:
                raise ValueError("patched-cast-cache low-reuse miss-threshold must be > 0")
            if int(getattr(args, "patched_cast_cache_low_reuse_zero_hit_window", 32)) <= 0:
                raise ValueError("patched-cast-cache low-reuse zero-hit-window must be > 0")
        if bool(getattr(args, "patched_cast_cache_pool_shape_filtered_cuda_dequant", False)) and not bool(
            getattr(args, "patched_cast_cache_shape_filter", "")
        ):
            raise ValueError(
                "patched-cast-cache shape-filtered CUDA dequant pooling requires "
                "--patched-cast-cache-shape-filter"
            )
    if not _patched_lora_bypass_install_requested(args):
        if (
            int(getattr(args, "patched_lora_bypass_linear_top_entries", 20)) != 20
            or _option_provided("--patched-lora-bypass-linear-top-entries")
            or str(getattr(args, "patched_lora_bypass_delta_mode", "factorized")) != "factorized"
            or _option_provided("--patched-lora-bypass-delta-mode")
            or getattr(args, "patched_lora_bypass_spec_cache_max_bytes", None) is not None
            or _option_provided("--patched-lora-bypass-spec-cache-max-bytes")
            or getattr(args, "patched_lora_bypass_spec_unsupported_cache", True) is not True
            or _option_provided(
                "--patched-lora-bypass-spec-unsupported-cache",
                "--no-patched-lora-bypass-spec-unsupported-cache",
            )
            or getattr(args, "patched_lora_bypass_structural_cache_key", None) is not None
            or _option_provided(
                "--patched-lora-bypass-structural-cache-key",
                "--no-patched-lora-bypass-structural-cache-key",
            )
        ):
            raise ValueError(
                "patched-lora-bypass sub-arguments require --patched-lora-bypass-linear or "
                "--patched-lora-bypass-direct-base"
            )
    elif int(getattr(args, "patched_lora_bypass_linear_top_entries", 20)) < 0:
        raise ValueError("patched-lora-bypass linear top-entries must be >= 0")
    if _patched_lora_bypass_install_requested(args) and getattr(args, "patched_lora_bypass_spec_cache_max_bytes", None) is not None:
        if int(getattr(args, "patched_lora_bypass_spec_cache_max_bytes")) <= 0:
            raise ValueError("patched-lora-bypass spec-cache max-bytes must be > 0")
    if not bool(getattr(args, "patched_lora_bypass_direct_base", False)):
        if (
            int(getattr(args, "patched_lora_bypass_direct_base_rows_per_block", 16)) != 16
            or _option_provided("--patched-lora-bypass-direct-base-rows-per-block")
            or str(getattr(args, "patched_lora_bypass_direct_base_dequant_mode", "half")) != "half"
            or _option_provided("--patched-lora-bypass-direct-base-dequant-mode")
            or getattr(args, "patched_lora_bypass_direct_base_skip_cache", True) is not True
            or _option_provided(
                "--patched-lora-bypass-direct-base-skip-cache",
                "--no-patched-lora-bypass-direct-base-skip-cache",
            )
            or int(getattr(args, "patched_lora_bypass_direct_base_skip_cache_max_items", 256)) != 256
            or _option_provided("--patched-lora-bypass-direct-base-skip-cache-max-items")
        ):
            raise ValueError(
                "patched-lora direct-base sub-arguments require --patched-lora-bypass-direct-base"
            )
    else:
        if not 1 <= int(getattr(args, "patched_lora_bypass_direct_base_rows_per_block", 16)) <= 16:
            raise ValueError("patched-lora direct-base rows-per-block must be in [1, 16]")
        if int(getattr(args, "patched_lora_bypass_direct_base_skip_cache_max_items", 256)) <= 0:
            raise ValueError("patched-lora direct-base skip-cache max-items must be > 0")
    if not _direct_linear_install_requested(args):
        if (
            _option_provided("--q4k-shape-filter")
            or _option_provided("--q5k-shape-filter")
            or _option_provided("--q6k-shape-filter")
            or getattr(args, "q4k_shape_filter_auto_promote_after_skips", None) is not None
            or getattr(args, "q4k_shape_filter_auto_promote_max_shapes", None) is not None
        ):
            raise ValueError(
                "direct-linear auxiliary arguments require an active direct-linear path such as "
                "--direct-linear, native dtype, shape filter, or rows-per-block"
            )
        if (
            not bool(getattr(args, "patched_lora_bypass_direct_base", False))
            and (
                getattr(args, "direct_linear_weight_view_cache", True) is False
                or _option_provided(
                    "--direct-linear-weight-view-cache",
                    "--no-direct-linear-weight-view-cache",
                )
                or getattr(args, "direct_linear_bias_cache", True) is False
                or _option_provided(
                    "--direct-linear-bias-cache",
                    "--no-direct-linear-bias-cache",
                )
            )
        ):
            raise ValueError(
                "direct-linear cache auxiliary arguments require an active direct-linear path or "
                "--patched-lora-bypass-direct-base"
            )
    else:
        if getattr(args, "q4k_rows_per_block", None) is not None and not 1 <= int(getattr(args, "q4k_rows_per_block")) <= 16:
            raise ValueError("q4k rows-per-block must be in [1, 16]")
        if getattr(args, "q5k_rows_per_block", None) is not None and not 1 <= int(getattr(args, "q5k_rows_per_block")) <= 16:
            raise ValueError("q5k rows-per-block must be in [1, 16]")
        if getattr(args, "q6k_rows_per_block", None) is not None and not 1 <= int(getattr(args, "q6k_rows_per_block")) <= 16:
            raise ValueError("q6k rows-per-block must be in [1, 16]")
        if (
            getattr(args, "q4k_shape_filter_auto_promote_after_skips", None) is not None
            or getattr(args, "q4k_shape_filter_auto_promote_max_shapes", None) is not None
        ) and not getattr(args, "q4k_shape_filter", None):
            raise ValueError("q4k shape auto-promote arguments require --q4k-shape-filter")
        if getattr(args, "q4k_shape_filter_auto_promote_after_skips", None) is not None and int(
            getattr(args, "q4k_shape_filter_auto_promote_after_skips")
        ) <= 0:
            raise ValueError("q4k shape auto-promote after-skips must be > 0")
        if getattr(args, "q4k_shape_filter_auto_promote_max_shapes", None) is not None and int(
            getattr(args, "q4k_shape_filter_auto_promote_max_shapes")
        ) <= 0:
            raise ValueError("q4k shape auto-promote max-shapes must be > 0")


def validate_explicit_neutral_args(
    args: argparse.Namespace,
    *,
    provided_options: set[str] | None = None,
) -> None:
    def _option_provided(*names: str) -> bool:
        return provided_options is not None and any(name in provided_options for name in names)

    if _option_provided("--optimization-preset"):
        preset = str(getattr(args, "optimization_preset", "")).strip().lower()
        if preset in {"", "manual"}:
            raise ValueError("--optimization-preset must name a non-default preset when provided explicitly")
    if _option_provided("--force-unet-dtype") and not str(getattr(args, "force_unet_dtype", "")).strip():
        raise ValueError("--force-unet-dtype must be non-empty when provided explicitly")
    if _option_provided("--text-device") and str(getattr(args, "text_device", "")).strip().lower() == "default":
        raise ValueError("--text-device default is implicit; omit the flag or choose a non-default device")
    if _option_provided("--text-encoder-device") and not str(getattr(args, "text_encoder_device", "")).strip():
        raise ValueError("--text-encoder-device must be non-empty when provided explicitly")
    if _option_provided("--text-encoder-clip-types") and not str(getattr(args, "text_encoder_clip_types", "")).strip():
        raise ValueError("--text-encoder-clip-types must be non-empty when provided explicitly")


def validate_loader_surface_args(
    args: argparse.Namespace,
    *,
    has_original_groups: bool,
    has_optimized_groups: bool,
    provided_options: set[str] | None = None,
) -> None:
    if not hasattr(args, "original_loader"):
        return

    def _option_provided(*names: str) -> bool:
        return provided_options is not None and any(name in provided_options for name in names)

    original_loader = str(getattr(args, "original_loader", "")).strip().lower()
    gguf_loader_surface_active = bool(has_optimized_groups or (has_original_groups and original_loader == "gguf"))
    safetensors_loader_surface_active = bool(has_original_groups and original_loader == "safetensors")

    if not gguf_loader_surface_active:
        if (
            bool(getattr(args, "patch_on_device", False))
            or str(getattr(args, "dequant_dtype", "default")).strip().lower() != "default"
            or _option_provided("--dequant-dtype")
            or str(getattr(args, "patch_dtype", "default")).strip().lower() != "default"
            or _option_provided("--patch-dtype")
        ):
            raise ValueError(
                "GGUF loader arguments require at least one GGUF loader run surface "
                "(optimized group or original-loader=gguf original group)"
            )
    if not safetensors_loader_surface_active:
        if str(getattr(args, "weight_dtype", "default")).strip().lower() != "default" or _option_provided(
            "--weight-dtype"
        ):
            raise ValueError(
                "weight-dtype requires at least one safetensors original-loader run surface"
            )


def order_has_optimized_item(order: str) -> bool:
    return any(token.strip().lower().endswith("_optimized") for token in str(order).split(",") if token.strip())


def order_has_original_item(order: str) -> bool:
    return any(token.strip().lower().endswith("_original") for token in str(order).split(",") if token.strip())


def sulphur_optimized_gpu_indices_from_order(order: str) -> set[int]:
    mapping = {"3080ti_m": CANONICAL_3080TI_M_GPU, "2080ti": CANONICAL_2080TI_GPU}
    result: set[int] = set()
    for token in str(order).split(","):
        item = token.strip().lower()
        if not item or not item.endswith("_optimized"):
            continue
        gpu_key, _mode = item.rsplit("_", 1)
        gpu_index = mapping.get(gpu_key)
        if gpu_index is not None:
            result.add(gpu_index)
    return result


def validate_text_device_args(
    args: argparse.Namespace,
    *,
    gpu_indices: set[int] | None = None,
    provided_options: set[str] | None = None,
) -> None:
    def _option_provided(*names: str) -> bool:
        return provided_options is not None and any(name in provided_options for name in names)

    if getattr(args, "text_device", "") != "ggufusion_cuda1":
        if int(getattr(args, "text_encoder_physical_gpu", 1)) != 1 or _option_provided(
            "--text-encoder-physical-gpu"
        ):
            raise ValueError("--text-encoder-physical-gpu requires --text-device ggufusion_cuda1")
        return
    if gpu_indices is not None and not gpu_indices:
        raise ValueError("--text-device ggufusion_cuda1 requires at least one optimized Sulphur group in --order")
    target_gpu_indices = gpu_indices if gpu_indices is not None else {int(getattr(args, "gpu", 0))}
    text_gpu = int(getattr(args, "text_encoder_physical_gpu", -1))
    conflicting = sorted(gpu for gpu in target_gpu_indices if int(gpu) == text_gpu)
    if conflicting:
        conflict_text = ",".join(str(item) for item in conflicting)
        raise ValueError(
            "--text-device ggufusion_cuda1 requires --text-encoder-physical-gpu to differ from the optimized UNet GPU; "
            f"conflicting GPU indices: {conflict_text}"
        )


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    provided_options = _collect_provided_options(effective_argv)
    args = build_parser().parse_args(effective_argv)
    apply_remote_path_overrides(args)
    apply_preset_defaults(args, effective_argv)
    args.cuda_arch_overrides = parse_cuda_arch_overrides(args.cuda_arch_overrides)
    optimized_gpu_indices = sulphur_optimized_gpu_indices_from_order(args.order)
    validate_explicit_neutral_args(args, provided_options=provided_options)
    validate_feature_dependency_args(args, provided_options=provided_options)
    validate_optimized_only_args(
        args,
        has_optimized_groups=bool(optimized_gpu_indices),
        provided_options=provided_options,
    )
    validate_arch_sensitive_args(args, gpu_indices=optimized_gpu_indices)
    validate_text_device_args(
        args,
        gpu_indices=optimized_gpu_indices,
        provided_options=provided_options,
    )
    if not args.remote:
        sync_to_remote()
        remote_cmd = build_remote_entry_command(args, effective_argv, remote_script=REMOTE_SCRIPT)
        completed = run_remote(remote_cmd, check=False)
        print(completed.stdout, end="")
        return completed.returncode
    return run_remote_main(args, provided_options=provided_options)


if __name__ == "__main__":
    raise SystemExit(main())
