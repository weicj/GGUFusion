#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import textwrap
from typing import Any, Callable


DEFAULT_REMOTE_HOST = os.environ.get("GGUFUSION_REMOTE_HOST", "").strip()
DEFAULT_REMOTE_WORKSPACE = os.environ.get("GGUFUSION_REMOTE_WORKSPACE", "/tmp/ggufusion-workspace")
REPO_ROOT = Path(__file__).resolve().parents[1]
CRITICAL_REMOTE_SCRIPT_FILES = (
    "run_model_workflow_ab.py",
    "run_sulphur_workflow_ab.py",
    "ltx_sulphur_comfy_sampler_probe.py",
    "ggufusion_comfy_hook_bridge.py",
)
DEFAULT_PORT_BASE = 19318
DEFAULT_PORTS_PER_RUN = 2
DEFAULT_REMOTE_PORT_SEARCH_PAIRS = 64
DEFAULT_BETWEEN_PROMPTS_MEMORY_RESET = "auto"
DEFAULT_FORCE_UNET_DTYPE = "float16"
DEFAULT_DEQUANT_DTYPE = "default"
DEFAULT_PATCH_DTYPE = "default"
DEFAULT_WAN_LORA_STRENGTH = 1.0
DEFAULT_REMOTE_COMFY_ROOT = os.environ.get("GGUFUSION_REMOTE_COMFY_ROOT", "/opt/ComfyUI")
DEFAULT_REMOTE_RUNTIME_ROOT = os.environ.get("GGUFUSION_REMOTE_RUNTIME_ROOT", "/opt/ggufusion-comfy-runtime")
DEFAULT_REMOTE_ARTIFACTS_ROOT = os.environ.get("GGUFUSION_REMOTE_ARTIFACTS_ROOT", "/tmp/ggufusion-artifacts")
OPTIMIZATION_PRESETS = ("none", "ggufusion-core-fp16-patch0")
PATCH0_PRESET = "ggufusion-core-fp16-patch0"
PATCH0_VALIDATED_COMFY_SERIES = "ComfyUI 0.27.x"
DEFAULT_REMOTE_LAUNCH_MODE = "auto"


def run_local_command(cmd: list[str]) -> None:
    completed = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.stdout:
        sys.stdout.write(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(cmd)}")


def shell_quote(value: str | Path) -> str:
    return shlex.quote(str(value))


def sanitize_unit_component(value: str, *, fallback: str = "run") -> str:
    text = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(value).strip()).strip("-")
    return text[:80] or fallback


def configured_remote_host(remote_host: str) -> str:
    value = str(remote_host or "").strip()
    if value:
        return value
    raise ValueError(
        "remote host is not configured; pass --remote-host or set GGUFUSION_REMOTE_HOST before running remote A/B work"
    )


def option_explicitly_provided(argv: list[str], *names: str) -> bool:
    options = set(names)
    return any(token in options for token in argv)


def _dedupe_nonempty(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        value = str(raw or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def resolve_requested_port_base(port_base: int, gpu: int, *, port_base_explicit: bool) -> int:
    base = int(port_base)
    if port_base_explicit:
        return base
    return base + (max(int(gpu), 0) * DEFAULT_PORTS_PER_RUN)


def select_available_port_base(
    requested_port_base: int,
    *,
    ports_per_run: int = DEFAULT_PORTS_PER_RUN,
    search_pairs: int = DEFAULT_REMOTE_PORT_SEARCH_PAIRS,
    ports_available: Callable[[tuple[int, ...]], bool],
) -> int:
    if ports_per_run <= 0:
        raise ValueError("ports_per_run must be positive")
    if search_pairs <= 0:
        raise ValueError("search_pairs must be positive")
    candidate = int(requested_port_base)
    last_ports: tuple[int, ...] = ()
    for _ in range(search_pairs):
        ports = tuple(candidate + offset for offset in range(ports_per_run))
        if ports_available(ports):
            return candidate
        last_ports = ports
        candidate += ports_per_run
    if last_ports:
        raise RuntimeError(
            f"no free remote port range found after probing {search_pairs} candidates starting from {requested_port_base}; "
            f"last checked ports were {last_ports}"
        )
    raise RuntimeError("failed to resolve remote port base")


def remote_tcp_ports_available(remote_host: str, ports: tuple[int, ...]) -> bool:
    remote_host = configured_remote_host(remote_host)
    requested_ports = tuple(int(port) for port in ports)
    script = textwrap.dedent(
        f"""
        python3 - <<'PY'
        import socket
        import sys
        ports = {requested_ports!r}
        sockets = []
        try:
            for port in ports:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", int(port)))
                sockets.append(sock)
        except OSError:
            sys.exit(17)
        finally:
            for sock in sockets:
                sock.close()
        sys.exit(0)
        PY
        """
    ).strip()
    completed = subprocess.run(
        ["ssh", remote_host, f"bash -lc {shell_quote(script)}"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode == 0:
        return True
    if completed.returncode == 17:
        return False
    output = (completed.stdout or "").strip()
    raise RuntimeError(
        f"failed to probe remote ports {requested_ports} on {remote_host}: "
        f"rc={completed.returncode} output={output!r}"
    )


def resolve_remote_port_base(
    remote_host: str,
    requested_port_base: int,
    *,
    ports_per_run: int = DEFAULT_PORTS_PER_RUN,
    search_pairs: int = DEFAULT_REMOTE_PORT_SEARCH_PAIRS,
) -> int:
    return select_available_port_base(
        requested_port_base,
        ports_per_run=ports_per_run,
        search_pairs=search_pairs,
        ports_available=lambda ports: remote_tcp_ports_available(remote_host, ports),
    )


def remote_glob_existing_dirs(
    remote_host: str,
    patterns: list[str],
    *,
    exclude_substrings: tuple[str, ...] = (),
) -> list[str]:
    remote_host = configured_remote_host(remote_host)
    requested_patterns = _dedupe_nonempty(patterns)
    script = textwrap.dedent(
        f"""
        python3 - <<'PY'
        import glob
        import json
        import os
        patterns = {requested_patterns!r}
        exclude_substrings = {tuple(str(item) for item in exclude_substrings)!r}
        out = []
        seen = set()
        for pattern in patterns:
            for path in sorted(glob.glob(pattern), reverse=True):
                if not os.path.isdir(path):
                    continue
                if any(token and token in path for token in exclude_substrings):
                    continue
                if path in seen:
                    continue
                seen.add(path)
                out.append(path)
        print(json.dumps(out))
        PY
        """
    ).strip()
    completed = subprocess.run(
        ["ssh", remote_host, f"bash -lc {shell_quote(script)}"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        output = (completed.stdout or "").strip()
        raise RuntimeError(
            f"failed to glob remote runtime roots on {remote_host}: rc={completed.returncode} output={output!r}"
        )
    output = (completed.stdout or "").strip()
    if not output:
        return []
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid remote glob output from {remote_host}: {output!r}") from exc
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected remote glob payload from {remote_host}: {payload!r}")
    return [str(item).strip() for item in payload if str(item).strip()]


def patch0_original_runtime_patterns(shared_runtime_root: str) -> list[str]:
    patterns: list[str] = []
    root_text = str(shared_runtime_root or "").strip()
    if root_text:
        root = Path(root_text)
        parent = root.parent
        name = root.name
        if "cu130-align" in name:
            patterns.append(str(parent / name.replace("cu130-align", "cu130-*")))
        patterns.append(str(parent / "ggufusion-comfy-runtime-cu130-*"))
    return _dedupe_nonempty(patterns)


def patch0_optimized_runtime_patterns(shared_runtime_root: str) -> list[str]:
    patterns: list[str] = []
    root_text = str(shared_runtime_root or "").strip()
    if root_text:
        root = Path(root_text)
        parent = root.parent
        name = root.name
        if "cu130-align" in name:
            patterns.append(root_text)
        patterns.append(str(parent / "ggufusion-comfy-runtime-cu130-align-*"))
        patterns.append(str(parent / "ggufusion-comfy-runtime-cu130-*"))
    return _dedupe_nonempty(patterns)


def maybe_apply_patch0_mixrt_runtime_overrides(
    payload: dict[str, Any],
    *,
    remote_host: str,
    shared_runtime_explicit: bool,
    original_runtime_explicit: bool,
    optimized_runtime_explicit: bool,
) -> list[str]:
    if str(payload.get("optimization_preset") or "").strip().lower() != PATCH0_PRESET:
        return []
    messages: list[str] = []
    shared_root = str(payload.get("remote_runtime_root") or "").strip()

    if not original_runtime_explicit:
        candidates = remote_glob_existing_dirs(
            remote_host,
            patch0_original_runtime_patterns(shared_root),
            exclude_substrings=("align",),
        )
        if candidates:
            selected = candidates[0]
            current = str(payload.get("original_remote_runtime_root") or "").strip()
            if current != selected:
                payload["original_remote_runtime_root"] = selected
                messages.append(f"patch0 original lane runtime auto-selected: {selected}")

    if not optimized_runtime_explicit and not shared_runtime_explicit:
        candidates = remote_glob_existing_dirs(
            remote_host,
            patch0_optimized_runtime_patterns(shared_root),
        )
        if candidates:
            selected = candidates[0]
            current = str(payload.get("optimized_remote_runtime_root") or "").strip()
            if current != selected:
                payload["optimized_remote_runtime_root"] = selected
                messages.append(f"patch0 optimized lane runtime auto-selected: {selected}")

    return messages


def sync_remote_workspace(remote_host: str, remote_workspace: str) -> None:
    remote_host = configured_remote_host(remote_host)
    remote_workspace = str(remote_workspace).strip() or DEFAULT_REMOTE_WORKSPACE
    remote_scripts = f"{remote_host}:{remote_workspace}/scripts/"
    remote_src = f"{remote_host}:{remote_workspace}/src/"
    run_local_command(
        [
            "ssh",
            remote_host,
            "mkdir",
            "-p",
            f"{remote_workspace}/scripts",
            f"{remote_workspace}/src",
        ]
    )
    run_local_command(
        [
            "rsync",
            "-a",
            "--exclude=__pycache__/",
            "--exclude=*.pyc",
            f"{REPO_ROOT / 'scripts'}/",
            remote_scripts,
        ]
    )
    run_local_command(
        [
            "rsync",
            "-a",
            "--delete",
            "--exclude=__pycache__/",
            "--exclude=*.pyc",
            f"{REPO_ROOT / 'src'}/",
            remote_src,
        ]
    )
    for filename in CRITICAL_REMOTE_SCRIPT_FILES:
        run_local_command(
            [
                "rsync",
                "-a",
                str(REPO_ROOT / "scripts" / filename),
                remote_scripts,
            ]
        )
    pycache_patterns = " -o ".join(f"-name '{name.removesuffix('.py')}*.pyc'" for name in CRITICAL_REMOTE_SCRIPT_FILES)
    run_local_command(
        [
            "ssh",
            remote_host,
            (
                "if [ -d {pycache} ]; then "
                "find {pycache} -maxdepth 1 -type f \\( {patterns} \\) -delete 2>/dev/null || true; "
                "fi"
            ).format(
                pycache=f"{remote_workspace}/scripts/__pycache__",
                patterns=pycache_patterns,
            ),
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare baseline and GGUFusion ComfyUI workflows on a remote host."
    )
    parser.add_argument("--family", choices=["flux", "wan", "krea2"], required=True)
    parser.add_argument("--gpu", type=int, required=True, help="Physical GPU index on the remote host.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--remote-host",
        default=DEFAULT_REMOTE_HOST,
        help="Remote host used for sync and execution when not already running on that machine.",
    )
    parser.add_argument(
        "--remote-workspace",
        default=DEFAULT_REMOTE_WORKSPACE,
        help="Remote GGUFusion workspace where scripts/src are synchronized before execution.",
    )
    parser.add_argument(
        "--optimization-preset",
        choices=OPTIMIZATION_PRESETS,
        default="none",
        help=(
            "Named workflow optimization preset. "
            "ggufusion-core-fp16-patch0 reproduces the current patch_count=0 fast path "
            f"validated against the {PATCH0_VALIDATED_COMFY_SERIES} lane by forcing the fp16 "
            "optimized lane, disabling between-prompt reset, and turning off the default Wan "
            "LoRA stack."
        ),
    )
    parser.add_argument("--port-base", type=int, default=DEFAULT_PORT_BASE)
    parser.add_argument("--monitor-interval", type=float, default=0.5)
    parser.add_argument("--worker-timeout", type=float, default=600.0)
    parser.add_argument("--prompt-timeout", type=float, default=3600.0)
    parser.add_argument(
        "--remote-launch-mode",
        choices=["auto", "systemd-run", "direct"],
        default=DEFAULT_REMOTE_LAUNCH_MODE,
        help=(
            "How the outer remote workflow wrapper enters the heavy remote Python run. "
            "auto prefers systemd-run when available so the whole remote workflow job is "
            "not pinned under the interactive SSH service cgroup."
        ),
    )
    parser.add_argument(
        "--between-prompts-memory-reset",
        choices=["off", "free", "unload", "unload+free", "auto"],
        default=None,
    )
    parser.add_argument("--force-unet-dtype", default=None)
    parser.add_argument("--dequant-dtype", default=DEFAULT_DEQUANT_DTYPE)
    parser.add_argument("--patch-dtype", default=DEFAULT_PATCH_DTYPE)
    parser.add_argument(
        "--patched-lora-bypass-linear",
        action="store_true",
        help="Enable patched LoRA bypass on the optimized remote lane.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base",
        action="store_true",
        help="Enable patched LoRA direct-base packed kernel path on the optimized remote lane.",
    )
    parser.add_argument(
        "--patched-lora-bypass-linear-top-entries",
        type=int,
        default=20,
        help="Top patched LoRA bypass profile entries retained by the remote worker.",
    )
    parser.add_argument(
        "--patched-lora-bypass-delta-mode",
        choices=["factorized", "dense"],
        default="factorized",
        help="LoRA bypass delta execution mode forwarded to the remote GGUFusion worker.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base-rows-per-block",
        type=int,
        default=16,
        help="Rows-per-block for patched LoRA direct-base kernels on the remote worker.",
    )
    parser.add_argument(
        "--patched-lora-bypass-direct-base-dequant-mode",
        choices=["half", "float", "torch"],
        default="half",
        help="Q4_K dequant mode for patched LoRA direct-base path on the remote worker.",
    )
    parser.add_argument(
        "--wan-lora-strength",
        type=float,
        default=None,
        help=(
            "Strength applied to the default Wan2.2 LightX2V LoRA pair. "
            "Set to 0 to keep the workflow on the patch_count=0 base-model path."
        ),
    )
    parser.add_argument("--seed", type=int, default=3401)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument(
        "--remote-comfy-root",
        default=DEFAULT_REMOTE_COMFY_ROOT,
        help=(
            "Remote ComfyUI root used by the underlying workflow runner. "
            f"The current patch0 fast path is validated against a {PATCH0_VALIDATED_COMFY_SERIES} lane."
        ),
    )
    parser.add_argument(
        "--remote-runtime-root",
        default=DEFAULT_REMOTE_RUNTIME_ROOT,
        help="Remote stable worker runtime root used when --worker-python is not explicitly set.",
    )
    parser.add_argument(
        "--original-remote-runtime-root",
        default="",
        help="Optional remote runtime root override used only for the original lane.",
    )
    parser.add_argument(
        "--optimized-remote-runtime-root",
        default="",
        help="Optional remote runtime root override used only for the optimized lane.",
    )
    parser.add_argument(
        "--remote-artifacts-root",
        default=DEFAULT_REMOTE_ARTIFACTS_ROOT,
        help="Remote artifact root where A/B outputs and summaries are written.",
    )
    parser.add_argument(
        "--worker-python",
        default="",
        help="Optional remote worker python override passed through to the workflow runner.",
    )
    parser.add_argument(
        "--original-worker-python",
        default="",
        help="Optional remote worker python override used only for the original lane.",
    )
    parser.add_argument(
        "--optimized-worker-python",
        default="",
        help="Optional remote worker python override used only for the optimized lane.",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--length", type=int)
    parser.add_argument("--warmup-length", type=int)
    parser.add_argument(
        "--print-resolved-config",
        action="store_true",
        help="Print the resolved payload and preset contract before any remote action.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve family defaults + preset contract locally and exit without syncing or running remote work.",
    )
    parser.add_argument(
        "--require-preset-alignment",
        action="store_true",
        help=(
            "Fail fast when the resolved payload drifts away from the selected optimization preset contract. "
            "Useful for locking patch0 fast-path reproduction runs to their validated switches."
        ),
    )
    parser.add_argument("--prompt")
    parser.add_argument("--negative")
    parser.add_argument("--measured-prompt")
    parser.add_argument("--measured-negative")
    parser.add_argument(
        "--disable-stable-optimized-bundle",
        action="store_true",
        help="Do not enable the cache/dequant/resident optimized hook bundle.",
    )
    parser.add_argument(
        "--patched-cast-cache-admission-policy",
        choices=["first-fit", "profile"],
        default="first-fit",
        help="Admission policy for the optimized patched cast cache lane.",
    )
    parser.add_argument(
        "--patched-cast-cache-admission-score",
        choices=["cast-ms", "cast-ms-per-byte", "bytes"],
        default="cast-ms",
        help="Admission score used by the optimized patched cast cache lane.",
    )
    parser.add_argument(
        "--patched-cast-cache-max-bytes-per-device",
        type=int,
        default=2 * 1024 * 1024 * 1024,
        help="Per-device patched cast cache budget for the optimized lane.",
    )
    parser.add_argument("--patched-cast-cache-max-tensor-bytes", type=int)
    parser.add_argument(
        "--patched-cast-cache-top-entries",
        type=int,
        default=20,
        help="Top patched cast cache entries retained in diagnostics.",
    )
    parser.add_argument("--patched-cast-cache-min-cast-ms-per-mib", type=float)
    parser.add_argument("--patched-cast-cache-target-cast-ms-coverage", type=float)
    parser.add_argument("--patched-cast-cache-auto-budget", action="store_true")
    parser.add_argument(
        "--patched-cast-cache-auto-budget-reserve-bytes",
        type=int,
        default=1 * 1024 * 1024 * 1024,
    )
    parser.add_argument("--patched-cast-cache-auto-budget-max-extra-bytes-per-device", type=int)
    parser.add_argument(
        "--patched-cast-cache-runtime-reserve-bytes",
        type=int,
        default=1 * 1024 * 1024 * 1024,
    )
    return parser


def apply_family_defaults(payload: dict[str, Any]) -> None:
    family = payload["family"]
    if family == "flux":
        payload.setdefault("width", 512)
        payload.setdefault("height", 512)
        payload.setdefault("steps", 4)
        payload.setdefault("length", 1)
        payload.setdefault("warmup_length", 1)
        payload.setdefault(
            "prompt",
            "A cinematic photograph of a glass greenhouse at sunrise, mist, detailed plants, soft natural light, shallow depth of field, high detail.",
        )
        payload.setdefault(
            "negative",
            "low quality, blurry, distorted, watermark, text, logo",
        )
        payload.setdefault(
            "measured_prompt",
            "A cinematic photograph of a glass greenhouse at sunrise, mist, detailed plants, soft natural light, shallow depth of field, realistic texture, high detail.",
        )
        payload.setdefault(
            "measured_negative",
            "low quality, blurry, distorted, watermark, text, logo, compression artifacts",
        )
    elif family == "wan":
        payload.setdefault("width", 320)
        payload.setdefault("height", 320)
        payload.setdefault("steps", 4)
        payload.setdefault("length", 17)
        payload.setdefault("warmup_length", 17)
        payload.setdefault(
            "prompt",
            "A cinematic handheld video of a glass greenhouse at sunrise, mist moving through detailed plants, natural camera drift, realistic lighting.",
        )
        payload.setdefault(
            "negative",
            "low quality, blurry, static, bad motion, watermark, text, logo, distorted, artifacts",
        )
        payload.setdefault(
            "measured_prompt",
            "A cinematic handheld video of a glass greenhouse at sunrise, mist moving through detailed plants, natural camera drift, realistic lighting, subtle motion detail.",
        )
        payload.setdefault(
            "measured_negative",
            "low quality, blurry, static, bad motion, watermark, text, logo, distorted, artifacts, flicker",
        )
    elif family == "krea2":
        payload.setdefault("width", 512)
        payload.setdefault("height", 512)
        payload.setdefault("steps", 4)
        payload.setdefault("length", 1)
        payload.setdefault("warmup_length", 1)
        payload.setdefault(
            "prompt",
            "A cinematic photograph of a glass greenhouse at sunrise, mist, detailed plants, soft natural light, shallow depth of field, high detail.",
        )
        payload.setdefault(
            "negative",
            "low quality, blurry, distorted, watermark, text, logo",
        )
        payload.setdefault(
            "measured_prompt",
            "A cinematic photograph of a glass greenhouse at sunrise, mist, detailed plants, soft natural light, shallow depth of field, realistic texture, high detail.",
        )
        payload.setdefault(
            "measured_negative",
            "low quality, blurry, distorted, watermark, text, logo, compression artifacts",
        )
    else:
        raise ValueError(f"unsupported family: {family}")


def apply_optimization_preset(payload: dict[str, Any], preset: str) -> None:
    if preset == "none":
        return
    if preset == PATCH0_PRESET:
        payload.setdefault("force_unet_dtype", DEFAULT_FORCE_UNET_DTYPE)
        payload.setdefault("between_prompts_memory_reset", "off")
        if payload["family"] == "wan":
            payload.setdefault("wan_lora_strength", 0.0)
        return
    raise ValueError(f"unsupported optimization preset: {preset}")


def apply_runtime_defaults(payload: dict[str, Any]) -> None:
    payload.setdefault("between_prompts_memory_reset", DEFAULT_BETWEEN_PROMPTS_MEMORY_RESET)
    payload.setdefault("force_unet_dtype", DEFAULT_FORCE_UNET_DTYPE)
    payload.setdefault("dequant_dtype", DEFAULT_DEQUANT_DTYPE)
    payload.setdefault("patch_dtype", DEFAULT_PATCH_DTYPE)
    if payload["family"] == "wan":
        payload.setdefault("wan_lora_strength", DEFAULT_WAN_LORA_STRENGTH)


def _coerce_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def build_optimization_contract(payload: dict[str, Any]) -> dict[str, Any]:
    preset = str(payload.get("optimization_preset") or "").strip().lower()
    family = str(payload.get("family") or "").strip().lower() or None
    contract: dict[str, Any] = {
        "schema": "ggufusion.optimization_contract.v1",
        "preset": preset or None,
        "family": family,
        "active": preset == PATCH0_PRESET,
        "intent": None,
        "expected_patch_path": None,
        "validated_remote_comfy_series": None,
        "payload_alignment": "inactive",
        "resolved_payload": {
            "force_unet_dtype": payload.get("force_unet_dtype"),
            "between_prompts_memory_reset": payload.get("between_prompts_memory_reset"),
            "dequant_dtype": payload.get("dequant_dtype"),
            "patch_dtype": payload.get("patch_dtype"),
            "wan_lora_strength": payload.get("wan_lora_strength") if family == "wan" else None,
        },
        "optimized_lane_runtime_contract": None,
        "deviations": [],
        "notes": [],
    }
    if preset != PATCH0_PRESET:
        return contract

    deviations: list[dict[str, Any]] = []
    force_unet_dtype = str(payload.get("force_unet_dtype") or "").strip().lower()
    if force_unet_dtype != DEFAULT_FORCE_UNET_DTYPE:
        deviations.append(
            {
                "field": "force_unet_dtype",
                "expected": DEFAULT_FORCE_UNET_DTYPE,
                "actual": payload.get("force_unet_dtype"),
                "impact": "validated fp16 fast path no longer holds as-is",
            }
        )
    memory_reset = str(payload.get("between_prompts_memory_reset") or "").strip().lower()
    if memory_reset != "off":
        deviations.append(
            {
                "field": "between_prompts_memory_reset",
                "expected": "off",
                "actual": payload.get("between_prompts_memory_reset"),
                "impact": "between-prompt reset or unload can pollute the hot path",
            }
        )

    wan_lora_strength = None
    expected_patch_path = "patch0"
    if family == "wan":
        wan_lora_strength = _coerce_optional_float(payload.get("wan_lora_strength"))
        if wan_lora_strength != 0.0:
            deviations.append(
                {
                    "field": "wan_lora_strength",
                    "expected": 0.0,
                    "actual": payload.get("wan_lora_strength"),
                    "impact": "leaves the patch_count=0 base-model lane and re-enters patched LoRA execution",
                }
            )
            expected_patch_path = "patched"
        contract["resolved_payload"]["wan_lora_strength"] = wan_lora_strength

    contract["intent"] = "patch_count=0 base-model fp16 fast path"
    contract["expected_patch_path"] = expected_patch_path
    contract["validated_remote_comfy_series"] = PATCH0_VALIDATED_COMFY_SERIES
    contract["payload_alignment"] = "aligned" if not deviations else "overridden"
    contract["optimized_lane_runtime_contract"] = {
        "text_device_policy": "same_arch_sibling_gpu_if_present",
        "comfy_vram_mode": "auto",
        "vae_device_policy": "default",
        "patched_cast_cache": False,
    }
    contract["deviations"] = deviations
    contract["notes"] = [
        "This preset only hardens the denoiser hot path contract.",
        "The optimized lane keeps between-prompts reset disabled unless the caller explicitly overrides it.",
        "The Wan reference lane falls back to unload+free by default so the baseline stays runnable on smaller GPUs.",
        "It intentionally does not force gpu-only VRAM mode.",
        "It intentionally keeps VAE on the default device path.",
    ]
    return contract


def build_remote_program(payload: dict[str, Any]) -> str:
    payload_json = json.dumps(payload, ensure_ascii=True)
    contract_json = json.dumps(build_optimization_contract(payload), ensure_ascii=True)
    return textwrap.dedent(
        f"""
        import json
        import sys
        import time
        import argparse
        import contextlib
        import fcntl
        import glob
        import os
        import shutil
        import subprocess
        import traceback
        from pathlib import Path

        PAYLOAD = json.loads({payload_json!r})
        PRESET_CONTRACT = json.loads({contract_json!r})
        remote_workspace = str(PAYLOAD.get("remote_workspace") or {DEFAULT_REMOTE_WORKSPACE!r})
        sys.path.insert(0, str(Path(remote_workspace) / "scripts"))
        import run_sulphur_workflow_ab as mod

        def _apply_remote_path_overrides():
            override_args = argparse.Namespace(
                remote_host=PAYLOAD.get("remote_host") or {DEFAULT_REMOTE_HOST!r},
                remote_workspace=remote_workspace,
                remote_comfy_root=PAYLOAD.get("remote_comfy_root") or {DEFAULT_REMOTE_COMFY_ROOT!r},
                remote_runtime_root=PAYLOAD.get("remote_runtime_root") or {DEFAULT_REMOTE_RUNTIME_ROOT!r},
                remote_artifacts_root=PAYLOAD.get("remote_artifacts_root") or {DEFAULT_REMOTE_ARTIFACTS_ROOT!r},
            )
            mod.apply_remote_path_overrides(override_args)

        _apply_remote_path_overrides()

        def dims(width: int, height: int):
            return {{
                "requested_width": width,
                "requested_height": height,
                "effective_width": width,
                "effective_height": height,
                "alignment": 1,
                "adjusted": False,
            }}

        def make_flux_prompt(args, *, label: str, length: int, seed: int, prompt_text=None, negative_text=None):
            prefix = f"ggufusion_flux_ab_{{label}}_{{time.strftime('%Y%m%d_%H%M%S')}}"
            prompt_text = args.prompt if prompt_text is None else prompt_text
            negative_text = args.negative if negative_text is None else negative_text
            prompt = {{
                "1": {{
                    "class_type": "UnetLoaderGGUFAdvanced",
                    "inputs": {{
                        "unet_name": args.unet,
                        "dequant_dtype": args.dequant_dtype,
                        "patch_dtype": args.patch_dtype,
                        "patch_on_device": False,
                    }},
                }},
                "2": {{
                    "class_type": "DualCLIPLoader",
                    "inputs": {{
                        "clip_name1": args.text_encoder,
                        "clip_name2": args.text_connector,
                        "type": "flux",
                        "device": "default",
                    }},
                }},
                "3": {{"class_type": "VAELoader", "inputs": {{"vae_name": args.video_vae}}}},
                "4": {{
                    "class_type": "EmptySD3LatentImage",
                    "inputs": {{"width": args.width, "height": args.height, "batch_size": 1}},
                }},
                "5": {{
                    "class_type": "CLIPTextEncode",
                    "inputs": {{"clip": ["2", 0], "text": prompt_text}},
                }},
                "6": {{
                    "class_type": "ConditioningZeroOut",
                    "inputs": {{"conditioning": ["5", 0]}},
                }},
                "7": {{
                    "class_type": "KSampler",
                    "inputs": {{
                        "model": ["1", 0],
                        "positive": ["5", 0],
                        "negative": ["6", 0],
                        "latent_image": ["4", 0],
                        "seed": seed,
                        "steps": args.steps,
                        "cfg": args.cfg,
                        "sampler_name": args.sampler,
                        "scheduler": "simple",
                        "denoise": 1.0,
                    }},
                }},
                "8": {{
                    "class_type": "VAEDecode",
                    "inputs": {{"samples": ["7", 0], "vae": ["3", 0]}},
                }},
                "9": {{
                    "class_type": "SaveImage",
                    "inputs": {{"images": ["8", 0], "filename_prefix": prefix}},
                }},
            }}
            return prompt, prefix, dims(args.width, args.height)

        def make_wan_prompt(args, *, label: str, length: int, seed: int, prompt_text=None, negative_text=None):
            prefix = f"video/ggufusion_wan22_ab_{{label}}_{{time.strftime('%Y%m%d_%H%M%S')}}"
            prompt_text = args.prompt if prompt_text is None else prompt_text
            negative_text = args.negative if negative_text is None else negative_text
            prompt = {{
                "1": {{
                    "class_type": "UnetLoaderGGUFAdvanced",
                    "inputs": {{
                        "unet_name": "Wan2.2-T2V-A14B-HighNoise-Q4_K_S.gguf",
                        "dequant_dtype": args.dequant_dtype,
                        "patch_dtype": args.patch_dtype,
                        "patch_on_device": False,
                    }},
                }},
                "2": {{
                    "class_type": "UnetLoaderGGUFAdvanced",
                    "inputs": {{
                        "unet_name": "Wan2.2-T2V-A14B-LowNoise-Q4_K_S.gguf",
                        "dequant_dtype": args.dequant_dtype,
                        "patch_dtype": args.patch_dtype,
                        "patch_on_device": False,
                    }},
                }},
                "3": {{
                    "class_type": "CLIPLoader",
                    "inputs": {{
                        "clip_name": args.text_encoder,
                        "type": "wan",
                        "device": "default",
                    }},
                }},
                "4": {{"class_type": "VAELoader", "inputs": {{"vae_name": args.video_vae}}}},
                "5": {{
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {{
                        "model": ["1", 0],
                        "lora_name": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
                        "strength_model": args.wan_lora_strength,
                    }},
                }},
                "6": {{
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {{
                        "model": ["2", 0],
                        "lora_name": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
                        "strength_model": args.wan_lora_strength,
                    }},
                }},
                "7": {{
                    "class_type": "ModelSamplingSD3",
                    "inputs": {{"model": ["5", 0], "shift": 5.0}},
                }},
                "8": {{
                    "class_type": "ModelSamplingSD3",
                    "inputs": {{"model": ["6", 0], "shift": 5.0}},
                }},
                "9": {{
                    "class_type": "CLIPTextEncode",
                    "inputs": {{"clip": ["3", 0], "text": prompt_text}},
                }},
                "10": {{
                    "class_type": "CLIPTextEncode",
                    "inputs": {{"clip": ["3", 0], "text": negative_text}},
                }},
                "11": {{
                    "class_type": "EmptyHunyuanLatentVideo",
                    "inputs": {{
                        "width": args.width,
                        "height": args.height,
                        "length": args.length,
                        "batch_size": 1,
                    }},
                }},
                "12": {{
                    "class_type": "KSamplerAdvanced",
                    "inputs": {{
                        "model": ["7", 0],
                        "positive": ["9", 0],
                        "negative": ["10", 0],
                        "latent_image": ["11", 0],
                        "add_noise": "enable",
                        "noise_seed": seed,
                        "steps": args.steps,
                        "cfg": args.cfg,
                        "sampler_name": args.sampler,
                        "scheduler": "simple",
                        "start_at_step": 0,
                        "end_at_step": 2,
                        "return_with_leftover_noise": "enable",
                    }},
                }},
                "13": {{
                    "class_type": "KSamplerAdvanced",
                    "inputs": {{
                        "model": ["8", 0],
                        "positive": ["9", 0],
                        "negative": ["10", 0],
                        "latent_image": ["12", 0],
                        "add_noise": "disable",
                        "noise_seed": seed,
                        "steps": args.steps,
                        "cfg": args.cfg,
                        "sampler_name": args.sampler,
                        "scheduler": "simple",
                        "start_at_step": 2,
                        "end_at_step": 4,
                        "return_with_leftover_noise": "disable",
                    }},
                }},
                "14": {{
                    "class_type": "VAEDecode",
                    "inputs": {{"samples": ["13", 0], "vae": ["4", 0]}},
                }},
                "15": {{
                    "class_type": "CreateVideo",
                    "inputs": {{"images": ["14", 0], "fps": 16.0}},
                }},
                "16": {{
                    "class_type": "SaveVideo",
                    "inputs": {{
                        "video": ["15", 0],
                        "filename_prefix": prefix,
                        "format": "mp4",
                        "codec": "h264",
                    }},
                }},
            }}
            return prompt, prefix, dims(args.width, args.height)

        def make_krea2_prompt(args, *, label: str, length: int, seed: int, prompt_text=None, negative_text=None):
            prefix = f"images/ggufusion_krea2_ab_{{label}}_{{time.strftime('%Y%m%d_%H%M%S')}}"
            prompt_text = args.prompt if prompt_text is None else prompt_text
            negative_text = args.negative if negative_text is None else negative_text
            prompt = {{
                "1": {{
                    "class_type": "UnetLoaderGGUFAdvanced",
                    "inputs": {{
                        "unet_name": args.unet,
                        "dequant_dtype": args.dequant_dtype,
                        "patch_dtype": args.patch_dtype,
                        "patch_on_device": False,
                    }},
                }},
                "2": {{
                    "class_type": "CLIPLoaderGGUF",
                    "inputs": {{
                        "clip_name": args.text_encoder,
                        "type": "krea2",
                    }},
                }},
                "3": {{
                    "class_type": "CLIPTextEncode",
                    "inputs": {{"clip": ["2", 0], "text": prompt_text}},
                }},
                "4": {{
                    "class_type": "CLIPTextEncode",
                    "inputs": {{"clip": ["2", 0], "text": negative_text}},
                }},
                "5": {{
                    "class_type": "EmptyLatentImage",
                    "inputs": {{"width": args.width, "height": args.height, "batch_size": 1}},
                }},
                "6": {{
                    "class_type": "KSampler",
                    "inputs": {{
                        "model": ["1", 0],
                        "positive": ["3", 0],
                        "negative": ["4", 0],
                        "latent_image": ["5", 0],
                        "seed": seed,
                        "steps": args.steps,
                        "cfg": args.cfg,
                        "sampler_name": args.sampler,
                        "scheduler": "simple",
                        "denoise": 1.0,
                    }},
                }},
                "7": {{
                    "class_type": "VAELoader",
                    "inputs": {{"vae_name": args.video_vae}},
                }},
                "8": {{
                    "class_type": "VAEDecode",
                    "inputs": {{"samples": ["6", 0], "vae": ["7", 0]}},
                }},
                "9": {{
                    "class_type": "SaveImage",
                    "inputs": {{"images": ["8", 0], "filename_prefix": prefix}},
                }},
            }}
            return prompt, prefix, dims(args.width, args.height)

        def measured_timing_ms(result, key: str):
            timing = ((result.get("hook_state") or {{}}).get("timing") or {{}})
            last = timing.get(f"{{key}}_last") or {{}}
            value = last.get("elapsed_ms")
            return float(value) if isinstance(value, (int, float)) else None

        def krea2_sm75_secondary_vae_mode():
            return PAYLOAD["family"] == "krea2" and int(PAYLOAD["gpu"]) == 2

        def patch_hook_bridge_for_timing_only_vae():
            if not krea2_sm75_secondary_vae_mode():
                return
            bridge_path = Path(remote_workspace) / "scripts" / "ggufusion_comfy_hook_bridge.py"
            marker = "# GGUFusion timing-only VAE device override"
            text = bridge_path.read_text(encoding="utf-8")
            if marker in text:
                return
            needle = (
                '    if os.environ.get("GGUFUSION_COMFY_TIMING") == "1" or os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":\\n'
                '        _states["aimdo_multi_device_init"] = _JsonState(_install_aimdo_multi_device_init())\\n\\n'
                '    if os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":\\n'
            )
            replacement = (
                '    if os.environ.get("GGUFUSION_COMFY_TIMING") == "1" or os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":\\n'
                '        _states["aimdo_multi_device_init"] = _JsonState(_install_aimdo_multi_device_init())\\n\\n'
                '    # GGUFusion timing-only VAE device override\\n'
                '    if (\\n'
                '        os.environ.get("GGUFUSION_COMFY_TIMING") == "1"\\n'
                '        and os.environ.get("GGUFUSION_COMFY_HOOKS") != "1"\\n'
                '        and os.environ.get("GGUFUSION_VAE_DEVICE")\\n'
                '    ):\\n'
                '        _vae_device_restore, _vae_device_state = _install_vae_device_override()\\n'
                '        if _vae_device_restore is not None:\\n'
                '            _restores.append(_vae_device_restore)\\n'
                '        _states["vae_device_override"] = _JsonState(_vae_device_state)\\n\\n'
                '    if os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":\\n'
            )
            if needle not in text:
                raise RuntimeError("unable to patch hook bridge for timing-only VAE override")
            bridge_path.write_text(text.replace(needle, replacement, 1), encoding="utf-8")

        def install_krea2_sm75_worker_spawn_patch():
            if not krea2_sm75_secondary_vae_mode():
                return None
            original_popen = mod.subprocess.Popen

            def patched_popen(cmd, *args, **kwargs):
                if isinstance(cmd, list) and cmd and cmd[0] == "env":
                    env_items = []
                    idx = 1
                    while idx < len(cmd) and "=" in str(cmd[idx]):
                        env_items.append(str(cmd[idx]))
                        idx += 1

                    def upsert(key: str, value: str):
                        prefix = key + "="
                        for pos, item in enumerate(env_items):
                            if item.startswith(prefix):
                                env_items[pos] = prefix + value
                                return
                        env_items.append(prefix + value)

                    upsert("CUDA_VISIBLE_DEVICES", "2,3")
                    upsert("GGUFUSION_VAE_DEVICE", "cuda:1")
                    cmd = [cmd[0], *env_items, *cmd[idx:]]
                return original_popen(cmd, *args, **kwargs)

            mod.subprocess.Popen = patched_popen
            return original_popen

        def write_report(run_dir: Path, results):
            lines = [
                f"# GGUFusion {{PAYLOAD['family']}} workflow A/B",
                "",
                f"Run dir: `{{run_dir}}`",
                "",
            ]
            if PRESET_CONTRACT.get("active"):
                lines.extend(
                    [
                        "## Preset Contract",
                        "",
                        f"- preset: `{{PRESET_CONTRACT.get('preset')}}`",
                        f"- intent: `{{PRESET_CONTRACT.get('intent')}}`",
                        f"- expected patch path: `{{PRESET_CONTRACT.get('expected_patch_path')}}`",
                        f"- validated remote lane: `{{PRESET_CONTRACT.get('validated_remote_comfy_series') or 'n/a'}}`",
                        f"- payload alignment: `{{PRESET_CONTRACT.get('payload_alignment')}}`",
                    ]
                )
                deviations = PRESET_CONTRACT.get("deviations") or []
                if deviations:
                    lines.append("- deviations:")
                    for item in deviations:
                        lines.append(
                            f"  - `{{item.get('field')}}`: expected `{{item.get('expected')}}`, "
                            f"actual `{{item.get('actual')}}` (`{{item.get('impact')}}`)"
                        )
                else:
                    lines.append("- deviations: none")
                lines.extend(
                    [
                        "",
                        "| lane | force_unet_dtype | reset | lora | text_device | text_gpu | vram_mode | patched_cast_cache |",
                        "| --- | --- | --- | ---: | --- | ---: | --- | --- |",
                    ]
                )
                for result in results:
                    runtime_contract = result.get("runtime_contract") or {{}}
                    lines.append(
                        f"| {{'optimized' if result.get('optimized') else 'original'}} | "
                        f"`{{runtime_contract.get('force_unet_dtype', 'n/a')}}` | "
                        f"`{{runtime_contract.get('between_prompts_memory_reset', 'n/a')}}` | "
                        f"`{{runtime_contract.get('lora_strength', 'n/a')}}` | "
                        f"`{{runtime_contract.get('text_device', 'n/a')}}` | "
                        f"{{runtime_contract.get('text_encoder_physical_gpu', 'n/a')}} | "
                        f"`{{runtime_contract.get('comfy_vram_mode', 'n/a')}}` | "
                        f"`{{runtime_contract.get('patched_cast_cache', 'n/a')}}` |"
                    )
                lines.append("")
            lines.extend(
                [
                    "| label | full workflow | execution | CFGGuider.sample | denoise inner | peak VRAM | output | hook |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for result in results:
                measured = result.get("measured") or {{}}
                mon = result.get("gpu_monitor") or {{}}
                states = ((result.get("hook_state") or {{}}).get("states") or {{}})
                q4 = ((states.get("gguf_q4k_cuda_dequant") or {{}}).get("calls"))
                dtype = ((states.get("unet_dtype_override") or {{}}).get("target"))
                hook_note = f"q4={{q4}}, dtype={{dtype}}" if (q4 is not None or dtype is not None) else "timing-only"
                sample_ms = measured_timing_ms(result, "cfg_guider_sample")
                inner_ms = measured_timing_ms(result, "cfg_guider_inner_sample")
                sample_text = "n/a" if sample_ms is None else f"{{sample_ms / 1000.0:.3f}}s"
                inner_text = "n/a" if inner_ms is None else f"{{inner_ms / 1000.0:.3f}}s"
                lines.append(
                    f"| {{result.get('label')}} | {{measured.get('elapsed_sec', 'n/a')}}s | "
                    f"{{measured.get('execution_sec', 'n/a')}}s | {{sample_text}} | {{inner_text}} | "
                    f"{{mon.get('peak_mem_mib', 'n/a')}} MiB | "
                    f"{{(result.get('output_sanity') or {{}}).get('file_count', 0)}} files | {{hook_note}} |"
                )
            if len(results) == 2:
                original, optimized = results
                def speedup(orig, opt):
                    if not isinstance(orig, (int, float)) or not isinstance(opt, (int, float)) or opt <= 0:
                        return "n/a"
                    return f"{{orig / opt:.3f}}x"
                lines.extend(
                    [
                        "",
                        "## Speedup",
                        "",
                        f"- full workflow: `{{speedup((original.get('measured') or {{}}).get('elapsed_sec'), (optimized.get('measured') or {{}}).get('elapsed_sec'))}}`",
                        f"- execution: `{{speedup((original.get('measured') or {{}}).get('execution_sec'), (optimized.get('measured') or {{}}).get('execution_sec'))}}`",
                        f"- core sampler: `{{speedup(measured_timing_ms(original, 'cfg_guider_sample'), measured_timing_ms(optimized, 'cfg_guider_sample'))}}`",
                        f"- denoise inner: `{{speedup(measured_timing_ms(original, 'cfg_guider_inner_sample'), measured_timing_ms(optimized, 'cfg_guider_inner_sample'))}}`",
                    ]
                )
            (run_dir / "report.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")

        def lane_payload_key(base: str, optimized: bool) -> str:
            return f"{{'optimized' if optimized else 'original'}}_{{base}}"

        def lane_runtime_root_text(optimized: bool) -> str:
            return str(
                PAYLOAD.get(lane_payload_key("remote_runtime_root", optimized))
                or PAYLOAD.get("remote_runtime_root")
                or {DEFAULT_REMOTE_RUNTIME_ROOT!r}
            ).strip()

        def lane_worker_python_text(optimized: bool) -> str:
            return str(
                PAYLOAD.get(lane_payload_key("worker_python", optimized))
                or PAYLOAD.get("worker_python", "")
                or ""
            ).strip()

        def resolve_local_worker_python_path(optimized: bool) -> str:
            explicit = lane_worker_python_text(optimized)
            runtime_root = Path(lane_runtime_root_text(optimized))
            runtime_parent = runtime_root.parent
            runtime_name = runtime_root.name or "ggufusion-comfy-runtime"
            comfy_root = Path(str(PAYLOAD.get("remote_comfy_root") or {DEFAULT_REMOTE_COMFY_ROOT!r}))
            candidates = []
            if explicit:
                candidates.append(Path(explicit))
            candidates.append(runtime_root / ".venv" / "bin" / "python")
            for matched in sorted(
                glob.glob(str(runtime_parent / f"{{runtime_name}}-*" / ".venv" / "bin" / "python")),
                reverse=True,
            ):
                candidates.append(Path(matched))
            candidates.append(comfy_root / ".venv" / "bin" / "python")
            for candidate in mod.remote_worker_python_candidates(explicit):
                candidates.append(Path(candidate))
            seen = set()
            for candidate in candidates:
                text = str(candidate).strip()
                if not text or text in seen:
                    continue
                seen.add(text)
                if candidate.exists() and candidate.is_file():
                    return text
            lane_name = "optimized" if optimized else "original"
            raise RuntimeError(f"no local worker python candidate exists on remote host for {{lane_name}} lane")

        def current_lane_runtime_binding(optimized: bool):
            binding = {{
                "remote_runtime_root": lane_runtime_root_text(optimized),
                "worker_python_override": lane_worker_python_text(optimized) or None,
            }}
            try:
                binding["resolved_worker_python"] = resolve_local_worker_python_path(optimized)
            except Exception as exc:
                binding["resolved_worker_python"] = None
                binding["resolved_worker_python_error"] = f"{{exc.__class__.__name__}}: {{exc}}"
            return binding

        args = mod.build_parser().parse_args([])
        preset_name = str(PAYLOAD.get("optimization_preset", "") or "").strip().lower()
        patch0_contract = preset_name == {PATCH0_PRESET!r}
        args.cuda_arch_overrides = mod.parse_cuda_arch_overrides(args.cuda_arch_overrides)
        args.optimization_preset = preset_name
        args.worker_python = lane_worker_python_text(False)
        args._resolved_remote_worker_python = resolve_local_worker_python_path(False)
        args.dequant_dtype = PAYLOAD["dequant_dtype"]
        args.patch_dtype = PAYLOAD["patch_dtype"]
        args.seed = int(PAYLOAD["seed"])
        args.cfg = float(PAYLOAD["cfg"])
        args.width = int(PAYLOAD["width"])
        args.height = int(PAYLOAD["height"])
        args.steps = int(PAYLOAD["steps"])
        args.length = int(PAYLOAD["length"])
        args.warmup_length = int(PAYLOAD["warmup_length"])
        args.prompt = PAYLOAD["prompt"]
        args.negative = PAYLOAD["negative"]
        args.measured_prompt = PAYLOAD["measured_prompt"]
        args.measured_negative = PAYLOAD["measured_negative"]
        args.worker_timeout = float(PAYLOAD["worker_timeout"])
        args.prompt_timeout = float(PAYLOAD["prompt_timeout"])
        optimized_between_prompts_memory_reset = PAYLOAD["between_prompts_memory_reset"]
        reference_between_prompts_memory_reset = optimized_between_prompts_memory_reset
        if patch0_contract and not bool(PAYLOAD.get("between_prompts_memory_reset_explicit", False)):
            if PAYLOAD["family"] == "wan":
                reference_between_prompts_memory_reset = "unload+free"
            else:
                reference_between_prompts_memory_reset = "auto"
        args.wan_lora_strength = float(PAYLOAD.get("wan_lora_strength", {DEFAULT_WAN_LORA_STRENGTH!r}))
        # Keep the backend's generic lora_strength metadata aligned with the model-family
        # specific Wan LoRA control used by this workflow wrapper.
        args.lora_strength = 0.0
        args.comfy_vram_mode = "auto"
        args.disable_dynamic_vram = False
        args.disable_async_offload = False
        args.text_device = "default"
        args.text_encoder_physical_gpu = 1
        args.clip_encode_cache = not bool(PAYLOAD.get("disable_stable_optimized_bundle"))
        args.unet_loader_cache = not bool(PAYLOAD.get("disable_stable_optimized_bundle"))
        args.resident_gguf_guard = not bool(PAYLOAD.get("disable_stable_optimized_bundle"))
        args.patched_cast_cache = not bool(PAYLOAD.get("disable_stable_optimized_bundle"))
        args.patched_cast_cache_admission_policy = str(
            PAYLOAD.get("patched_cast_cache_admission_policy", "first-fit")
        )
        args.patched_cast_cache_admission_score = str(
            PAYLOAD.get("patched_cast_cache_admission_score", "cast-ms")
        )
        args.patched_cast_cache_max_bytes_per_device = int(
            PAYLOAD.get("patched_cast_cache_max_bytes_per_device", 2 * 1024 * 1024 * 1024)
        )
        args.patched_cast_cache_max_tensor_bytes = PAYLOAD.get("patched_cast_cache_max_tensor_bytes")
        args.patched_cast_cache_top_entries = int(PAYLOAD.get("patched_cast_cache_top_entries", 20))
        args.patched_cast_cache_min_cast_ms_per_mib = PAYLOAD.get("patched_cast_cache_min_cast_ms_per_mib")
        args.patched_cast_cache_target_cast_ms_coverage = PAYLOAD.get("patched_cast_cache_target_cast_ms_coverage")
        args.patched_cast_cache_auto_budget = bool(PAYLOAD.get("patched_cast_cache_auto_budget", False))
        args.patched_cast_cache_auto_budget_reserve_bytes = int(
            PAYLOAD.get("patched_cast_cache_auto_budget_reserve_bytes", 1 * 1024 * 1024 * 1024)
        )
        args.patched_cast_cache_auto_budget_max_extra_bytes_per_device = PAYLOAD.get(
            "patched_cast_cache_auto_budget_max_extra_bytes_per_device"
        )
        args.patched_cast_cache_runtime_reserve_bytes = int(
            PAYLOAD.get("patched_cast_cache_runtime_reserve_bytes", 1 * 1024 * 1024 * 1024)
        )
        args.patched_lora_bypass_linear = bool(PAYLOAD.get("patched_lora_bypass_linear", False))
        args.patched_lora_bypass_direct_base = bool(PAYLOAD.get("patched_lora_bypass_direct_base", False))
        args.patched_lora_bypass_linear_top_entries = int(PAYLOAD.get("patched_lora_bypass_linear_top_entries", 20))
        args.patched_lora_bypass_delta_mode = str(PAYLOAD.get("patched_lora_bypass_delta_mode", "factorized"))
        args.patched_lora_bypass_direct_base_rows_per_block = int(
            PAYLOAD.get("patched_lora_bypass_direct_base_rows_per_block", 16)
        )
        args.patched_lora_bypass_direct_base_dequant_mode = str(
            PAYLOAD.get("patched_lora_bypass_direct_base_dequant_mode", "half")
        )
        args.gguf_dequant_cache = not bool(PAYLOAD.get("disable_stable_optimized_bundle"))
        if PAYLOAD["family"] == "flux":
            args.unet = "flux1-dev-Q4_K_S.gguf"
            args.text_encoder = "clip_l.safetensors"
            args.text_connector = "t5xxl_fp8_e4m3fn.safetensors"
            args.video_vae = "ae.safetensors"
            args.sampler = "euler"
            prompt_builder = make_flux_prompt
        elif PAYLOAD["family"] == "wan":
            args.lora_strength = args.wan_lora_strength
            args.text_encoder = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
            args.video_vae = "wan_2.1_vae.safetensors"
            args.sampler = "euler"
            prompt_builder = make_wan_prompt
        elif PAYLOAD["family"] == "krea2":
            args.unet = "krea2_turbo-q3_k_s.gguf"
            args.text_encoder = "qwen3vl_4b-iq4_xs.gguf"
            args.video_vae = "wan_2.1_vae.safetensors"
            args.sampler = "euler"
            prompt_builder = make_krea2_prompt
        else:
            raise ValueError(f"unsupported family: {{PAYLOAD['family']}}")

        default_patched_cast_cache = bool(args.patched_cast_cache)

        def _clear_patch0_runtime_contract() -> None:
            args.comfy_vram_mode = "auto"
            args.text_device = "default"
            args.text_encoder_physical_gpu = 1
            args.patched_cast_cache = default_patched_cast_cache

        def _apply_patch0_runtime_contract(optimized: bool) -> None:
            _clear_patch0_runtime_contract()
            if not optimized or not patch0_contract:
                return
            sibling_gpu = mod._select_same_arch_sibling_gpu(
                args,
                optimized_gpu_indices={{int(PAYLOAD["gpu"])}},
            )
            if sibling_gpu is not None:
                args.text_device = "ggufusion_cuda1"
                args.text_encoder_physical_gpu = int(sibling_gpu)
            # The patch0 contract is a non-LoRA base-model lane; patched cast cache only
            # adds hook surface and bookkeeping without helping this route.
            # Leave Comfy VRAM mode on its normal auto path so loader-time residency
            # decisions remain runtime-safe instead of being hard-pinned by the preset.
            # Keep VAE on the default device path; moving it to a sibling GPU is outside
            # the denoiser hot path and can trip runtime-specific multi-device decode bugs.
            args.patched_cast_cache = False

        def current_runtime_contract_snapshot(optimized: bool):
            return {{
                "optimization_preset": preset_name or None,
                "optimization_preset_active": bool(optimized and patch0_contract),
                "force_unet_dtype": args.force_unet_dtype if optimized else "",
                "between_prompts_memory_reset": args.between_prompts_memory_reset,
                "wan_lora_strength": args.wan_lora_strength if PAYLOAD["family"] == "wan" else None,
                "lora_strength": args.lora_strength,
                "text_device": args.text_device,
                "text_encoder_physical_gpu": args.text_encoder_physical_gpu,
                "comfy_vram_mode": args.comfy_vram_mode,
                "patched_cast_cache": bool(args.patched_cast_cache),
            }}

        run_id = PAYLOAD["run_id"]
        run_dir = mod.REMOTE_ARTIFACTS / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        monitor_path = run_dir / "gpu_samples.csv"
        runner_python = str(Path(sys.executable).resolve()) if sys.executable else "python3"

        def lane_slug(optimized: bool) -> str:
            return "optimized" if optimized else "original"

        def lane_label(optimized: bool) -> str:
            return f"{{PAYLOAD['family']}}_{{lane_slug(optimized)}}"

        def lane_port(optimized: bool) -> int:
            return int(PAYLOAD["port_base"]) + (1 if optimized else 0)

        def lane_dir(optimized: bool) -> Path:
            path = run_dir / lane_label(optimized)
            path.mkdir(parents=True, exist_ok=True)
            return path

        @contextlib.contextmanager
        def lane_host_lock(optimized: bool):
            if optimized or PAYLOAD["family"] != "wan":
                yield
                return
            lock_root = Path(str(PAYLOAD.get("remote_artifacts_root") or {DEFAULT_REMOTE_ARTIFACTS_ROOT!r})) / ".locks"
            lock_root.mkdir(parents=True, exist_ok=True)
            lock_path = lock_root / "wan_original_hostram.lock"
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

        def unit_component(value: str, *, fallback: str = "run") -> str:
            text = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(value).strip()).strip("-")
            return text[:80] or fallback

        def lane_unit_name(optimized: bool) -> str:
            return unit_component(
                f"ggufusion-workflow-ab-{{PAYLOAD['run_id']}}-{{lane_slug(optimized)}}",
                fallback="ggufusion-workflow-ab",
            )

        def configure_lane_runtime(optimized: bool):
            _apply_patch0_runtime_contract(optimized)
            args.between_prompts_memory_reset = (
                optimized_between_prompts_memory_reset if optimized else reference_between_prompts_memory_reset
            )
            args.force_unet_dtype = PAYLOAD["force_unet_dtype"] if optimized else ""
            return current_runtime_contract_snapshot(optimized)

        def configure_lane_worker_runtime(optimized: bool):
            resolved_worker_python = resolve_local_worker_python_path(optimized)
            args.worker_python = lane_worker_python_text(optimized) or resolved_worker_python
            args._resolved_remote_worker_python = resolved_worker_python
            return {{
                "remote_runtime_root": lane_runtime_root_text(optimized),
                "worker_python_override": lane_worker_python_text(optimized) or None,
                "resolved_worker_python": resolved_worker_python,
            }}

        def launcher_started_ms() -> int:
            return int(time.time() * 1000)

        def build_lane_command(optimized: bool):
            script_path = str(Path(__file__).resolve())
            direct_cmd = [runner_python, script_path, "--lane", lane_slug(optimized)]
            if shutil.which("systemd-run") is None:
                return direct_cmd, "direct"
            systemd_cmd = [
                "systemd-run",
                "--quiet",
                "--wait",
                "--pipe",
                "--collect",
                "--service-type=exec",
                "--unit",
                lane_unit_name(optimized),
                "--property",
                f"WorkingDirectory={{remote_workspace}}",
                runner_python,
                script_path,
                "--lane",
                lane_slug(optimized),
            ]
            return systemd_cmd, "systemd-run"

        def launch_lane(optimized: bool):
            label = lane_label(optimized)
            current_lane_dir = lane_dir(optimized)
            launch_log_path = current_lane_dir / "lane_launch.log"
            cmd, mode = build_lane_command(optimized)
            started_ms = launcher_started_ms()
            completed = subprocess.run(
                cmd,
                cwd=remote_workspace if mode == "direct" else None,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            output = completed.stdout or ""
            launch_log_path.write_text(output, encoding="utf-8")
            return {{
                "mode": mode,
                "unit_name": lane_unit_name(optimized) if mode == "systemd-run" else None,
                "command": cmd,
                "returncode": completed.returncode,
                "started_ms": started_ms,
                "finished_ms": launcher_started_ms(),
                "log_path": str(launch_log_path),
                "output_tail": output[-4000:],
            }}

        def read_json_file(path: Path):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return None

        def synthesize_progress_result(optimized: bool, launcher, progress):
            label = lane_label(optimized)
            warmup = progress.get("warmup") if isinstance(progress, dict) else None
            measured = progress.get("measured") if isinstance(progress, dict) else None
            warmup_error = warmup.get("error") if isinstance(warmup, dict) else None
            measured_error = measured.get("error") if isinstance(measured, dict) else None
            return {{
                "label": label,
                "gpu": int(PAYLOAD["gpu"]),
                "gpu_name": PAYLOAD["family"],
                "optimized": optimized,
                "port": lane_port(optimized),
                "artifact_dir": str(run_dir / label),
                "warmup": warmup,
                "measured": measured,
                "between_prompts_memory_reset": (
                    progress.get("between_prompts_memory_reset") if isinstance(progress, dict) else None
                ),
                "history_management": (
                    progress.get("history_management") if isinstance(progress, dict) else None
                ),
                "group_progress_phase": progress.get("phase") if isinstance(progress, dict) else None,
                "recovered_from": "group_progress.json",
                "partial": True,
                "error": {{
                    "type": "LaneExecutionFailed",
                    "message": f"{{label}} exited before result.json was written",
                    "launcher_returncode": launcher.get("returncode"),
                    "warmup_error": warmup_error,
                    "measured_error": measured_error,
                }},
            }}

        def synthesize_missing_result(optimized: bool, launcher):
            label = lane_label(optimized)
            return {{
                "label": label,
                "gpu": int(PAYLOAD["gpu"]),
                "gpu_name": PAYLOAD["family"],
                "optimized": optimized,
                "port": lane_port(optimized),
                "artifact_dir": str(run_dir / label),
                "recovered_from": "synthetic_failure",
                "error": {{
                    "type": "LaneExecutionFailed",
                    "message": f"{{label}} finished without result.json or group_progress.json",
                    "launcher_returncode": launcher.get("returncode"),
                }},
            }}

        def recover_lane_result(optimized: bool, launcher):
            current_lane_dir = lane_dir(optimized)
            result_path = current_lane_dir / "result.json"
            group_progress_path = current_lane_dir / "group_progress.json"
            result = None
            if result_path.exists():
                loaded = read_json_file(result_path)
                if isinstance(loaded, dict):
                    result = loaded
                    result.setdefault("recovered_from", "result.json")
            if result is None and group_progress_path.exists():
                progress = read_json_file(group_progress_path)
                if isinstance(progress, dict):
                    result = synthesize_progress_result(optimized, launcher, progress)
            if result is None:
                result = synthesize_missing_result(optimized, launcher)
            result["lane_launch"] = launcher
            result.setdefault("lane_runtime", current_lane_runtime_binding(optimized))
            result.setdefault("runtime_contract", configure_lane_runtime(optimized))
            if optimized:
                result.setdefault("preset_contract", PRESET_CONTRACT)
            measured = result.get("measured") if isinstance(result, dict) else None
            if (
                isinstance(measured, dict)
                and isinstance(measured.get("start_ms"), int)
                and isinstance(measured.get("end_ms"), int)
            ):
                result["gpu_monitor"] = mod.summarize_monitor(
                    monitor_path,
                    int(PAYLOAD["gpu"]),
                    measured["start_ms"],
                    measured["end_ms"],
                )
            return result

        def lane_failed(result) -> bool:
            if not isinstance(result, dict):
                return True
            if result.get("error") is not None:
                return True
            launcher = result.get("lane_launch") or {{}}
            return int(launcher.get("returncode") or 0) != 0

        def run_lane_child(optimized: bool) -> int:
            old_make_prompt = mod.make_prompt
            original_popen = None
            mod.make_prompt = prompt_builder
            mod.install_hook_bridge()
            patch_hook_bridge_for_timing_only_vae()
            if krea2_sm75_secondary_vae_mode():
                args.disable_dynamic_vram = True
                original_popen = install_krea2_sm75_worker_spawn_patch()
            try:
                with lane_host_lock(optimized):
                    configure_lane_runtime(optimized)
                    configure_lane_worker_runtime(optimized)
                    mod.run_group(
                        args,
                        run_dir=run_dir,
                        gpu_name=PAYLOAD["family"],
                        gpu=int(PAYLOAD["gpu"]),
                        port=lane_port(optimized),
                        optimized=optimized,
                    )
                return 0
            except Exception as exc:
                print(f"[ggufusion lane] {{lane_label(optimized)}} failed: {{exc}}", file=sys.stderr)
                traceback.print_exc()
                return 1
            finally:
                mod.make_prompt = old_make_prompt
                if original_popen is not None:
                    mod.subprocess.Popen = original_popen

        def run_parent() -> int:
            results = []
            with mod.GpuMonitor(monitor_path, interval=float(PAYLOAD["monitor_interval"])):
                for optimized in (False, True):
                    launcher = launch_lane(optimized)
                    result = recover_lane_result(optimized, launcher)
                    results.append(result)
                    (run_dir / "partial_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            lane_errors = [
                {{
                    "label": result.get("label"),
                    "recovered_from": result.get("recovered_from"),
                    "launcher_returncode": ((result.get("lane_launch") or {{}}).get("returncode")),
                    "error": result.get("error"),
                }}
                for result in results
                if lane_failed(result)
            ]
            summary = {{
                "run_dir": str(run_dir),
                "results": results,
                "monitor_path": str(monitor_path),
                "preset_contract": PRESET_CONTRACT,
                "status": "error" if lane_errors else "ok",
                "error": lane_errors[0] if len(lane_errors) == 1 else (lane_errors or None),
                "lane_errors": lane_errors,
            }}
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            write_report(run_dir, results)
            print(json.dumps(summary, indent=2))
            return 1 if lane_errors else 0

        def main():
            argv = sys.argv[1:]
            if argv:
                if len(argv) != 2 or argv[0] != "--lane" or argv[1] not in {{"original", "optimized"}}:
                    raise SystemExit(f"unsupported args: {{' '.join(argv)}}")
                return run_lane_child(argv[1] == "optimized")
            return run_parent()

        raise SystemExit(main())
        """
    )


def format_contract_alignment_message(contract: dict[str, Any]) -> str | None:
    if not bool(contract.get("active")):
        return None
    alignment = str(contract.get("payload_alignment") or "").strip().lower()
    if alignment == "aligned":
        return None
    preset = contract.get("preset") or "<unknown>"
    expected_patch_path = contract.get("expected_patch_path") or "unknown"
    deviations = contract.get("deviations") or []
    if not deviations:
        return (
            f"optimization preset {preset!r} is active but its resolved payload is not aligned with the "
            f"validated {expected_patch_path} contract"
        )
    details = "; ".join(
        f"{item.get('field')} expected {item.get('expected')!r}, got {item.get('actual')!r}"
        for item in deviations
    )
    return (
        f"optimization preset {preset!r} drifted away from the validated {expected_patch_path} contract: {details}"
    )


def build_remote_program_entry_command(
    remote_program_path: str | Path,
    *,
    remote_workspace: str | Path,
    remote_launch_mode: str = DEFAULT_REMOTE_LAUNCH_MODE,
    systemd_unit_name: str | None = None,
) -> str:
    mode = str(remote_launch_mode or DEFAULT_REMOTE_LAUNCH_MODE).strip().lower()
    if mode not in {"auto", "systemd-run", "direct"}:
        raise ValueError(f"unsupported remote launch mode: {remote_launch_mode}")
    script_path = shell_quote(remote_program_path)
    workdir = shell_quote(remote_workspace)
    direct_cmd = f"cd {workdir} && python3 {script_path}"
    unit_clause = ""
    if systemd_unit_name:
        unit_clause = f"--unit {shell_quote(systemd_unit_name)} "
    systemd_cmd = (
        "systemd-run --quiet --wait --pipe --collect --service-type=exec "
        f"{unit_clause}"
        f"--property WorkingDirectory={workdir} python3 {script_path}"
    )
    if mode == "direct":
        return direct_cmd
    if mode == "systemd-run":
        return systemd_cmd
    return f"if command -v systemd-run >/dev/null 2>&1; then {systemd_cmd}; else {direct_cmd}; fi"


def run_remote_program(
    program: str,
    remote_host: str,
    *,
    remote_workspace: str,
    run_id: str,
    remote_launch_mode: str = DEFAULT_REMOTE_LAUNCH_MODE,
    remote_artifacts_root: str = DEFAULT_REMOTE_ARTIFACTS_ROOT,
) -> int:
    remote_host = configured_remote_host(remote_host)
    remote_workspace_text = str(remote_workspace).strip() or DEFAULT_REMOTE_WORKSPACE
    remote_program_dir = f"{remote_workspace_text}/.tmp"
    run_token = sanitize_unit_component(str(run_id).strip() or "run")
    program_token = hashlib.sha1(run_token.encode("utf-8")).hexdigest()[:12]
    remote_program_path = f"{remote_program_dir}/ggufusion_workflow_ab_{run_token}_{program_token}.py"
    systemd_unit_name = f"ggufusion-workflow-ab-{run_token}"
    run_local_command(
        [
            "ssh",
            remote_host,
            "mkdir",
            "-p",
            remote_program_dir,
        ]
    )
    upload = subprocess.run(
        ["ssh", remote_host, f"cat > {shell_quote(remote_program_path)}"],
        input=program,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if upload.stdout:
        sys.stdout.write(upload.stdout)
    if upload.returncode != 0:
        return upload.returncode
    remote_entry = build_remote_program_entry_command(
        remote_program_path,
        remote_workspace=remote_workspace_text,
        remote_launch_mode=remote_launch_mode,
        systemd_unit_name=systemd_unit_name,
    )
    remote_cmd = (
        f"bash -lc {shell_quote(f'{remote_entry}; rc=$?; rm -f {shell_quote(remote_program_path)}; exit $rc')}"
    )
    completed = subprocess.run(
        ["ssh", remote_host, remote_cmd],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    sys.stdout.write(completed.stdout)
    if completed.returncode != 0:
        run_dir = f"{str(remote_artifacts_root).strip().rstrip('/')}/{str(run_id).strip()}"
        diagnostics_script = (
            "echo '===== GGUFusion Remote Diagnostics ====='; "
            f"if [ -f {shell_quote(run_dir + '/summary.json')} ]; then echo '--- summary.json ---'; cat {shell_quote(run_dir + '/summary.json')}; "
            f"elif [ -f {shell_quote(run_dir + '/partial_results.json')} ]; then echo '--- partial_results.json ---'; cat {shell_quote(run_dir + '/partial_results.json')}; "
            f"else echo '--- run_dir ---'; ls -la {shell_quote(run_dir)} 2>/dev/null || true; fi; "
            f"if command -v journalctl >/dev/null 2>&1; then echo '--- journalctl ---'; journalctl -u {shell_quote(systemd_unit_name)} -n 80 --no-pager 2>/dev/null || true; fi"
        )
        diagnostics = subprocess.run(
            ["ssh", remote_host, f"bash -lc {shell_quote(diagnostics_script)}"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if diagnostics.stdout:
            sys.stdout.write(diagnostics.stdout)
    return completed.returncode


def main() -> int:
    argv = sys.argv[1:]
    args = build_parser().parse_args(argv)
    port_base_explicit = option_explicitly_provided(argv, "--port-base")
    shared_runtime_explicit = option_explicitly_provided(argv, "--remote-runtime-root")
    original_runtime_explicit = option_explicitly_provided(argv, "--original-remote-runtime-root")
    optimized_runtime_explicit = option_explicitly_provided(argv, "--optimized-remote-runtime-root")
    requested_port_base = resolve_requested_port_base(
        args.port_base,
        args.gpu,
        port_base_explicit=port_base_explicit,
    )
    payload = {
        "family": args.family,
        "gpu": args.gpu,
        "run_id": args.run_id,
        "remote_host": args.remote_host,
        "remote_workspace": args.remote_workspace,
        "optimization_preset": args.optimization_preset,
        "port_base": requested_port_base,
        "requested_port_base": int(args.port_base),
        "port_base_explicit": port_base_explicit,
        "monitor_interval": args.monitor_interval,
        "worker_timeout": args.worker_timeout,
        "prompt_timeout": args.prompt_timeout,
        "remote_launch_mode": args.remote_launch_mode,
        "seed": args.seed,
        "cfg": args.cfg,
        "remote_comfy_root": args.remote_comfy_root,
        "remote_runtime_root": args.remote_runtime_root,
        "remote_artifacts_root": args.remote_artifacts_root,
        "worker_python": args.worker_python,
        "original_remote_runtime_root": args.original_remote_runtime_root,
        "optimized_remote_runtime_root": args.optimized_remote_runtime_root,
        "original_worker_python": args.original_worker_python,
        "optimized_worker_python": args.optimized_worker_python,
        "disable_stable_optimized_bundle": args.disable_stable_optimized_bundle,
        "patched_cast_cache_admission_policy": args.patched_cast_cache_admission_policy,
        "patched_cast_cache_admission_score": args.patched_cast_cache_admission_score,
        "patched_cast_cache_max_bytes_per_device": args.patched_cast_cache_max_bytes_per_device,
        "patched_cast_cache_max_tensor_bytes": args.patched_cast_cache_max_tensor_bytes,
        "patched_cast_cache_top_entries": args.patched_cast_cache_top_entries,
        "patched_cast_cache_min_cast_ms_per_mib": args.patched_cast_cache_min_cast_ms_per_mib,
        "patched_cast_cache_target_cast_ms_coverage": args.patched_cast_cache_target_cast_ms_coverage,
        "patched_cast_cache_auto_budget": args.patched_cast_cache_auto_budget,
        "patched_cast_cache_auto_budget_reserve_bytes": args.patched_cast_cache_auto_budget_reserve_bytes,
        "patched_cast_cache_auto_budget_max_extra_bytes_per_device": (
            args.patched_cast_cache_auto_budget_max_extra_bytes_per_device
        ),
        "patched_cast_cache_runtime_reserve_bytes": args.patched_cast_cache_runtime_reserve_bytes,
        "patched_lora_bypass_linear": args.patched_lora_bypass_linear,
        "patched_lora_bypass_direct_base": args.patched_lora_bypass_direct_base,
        "patched_lora_bypass_linear_top_entries": args.patched_lora_bypass_linear_top_entries,
        "patched_lora_bypass_delta_mode": args.patched_lora_bypass_delta_mode,
        "patched_lora_bypass_direct_base_rows_per_block": args.patched_lora_bypass_direct_base_rows_per_block,
        "patched_lora_bypass_direct_base_dequant_mode": args.patched_lora_bypass_direct_base_dequant_mode,
    }
    if args.between_prompts_memory_reset is not None:
        payload["between_prompts_memory_reset"] = args.between_prompts_memory_reset
        payload["between_prompts_memory_reset_explicit"] = True
    if args.force_unet_dtype is not None:
        payload["force_unet_dtype"] = args.force_unet_dtype
    if args.wan_lora_strength is not None:
        payload["wan_lora_strength"] = args.wan_lora_strength
    if args.dequant_dtype is not None:
        payload["dequant_dtype"] = args.dequant_dtype
    if args.patch_dtype is not None:
        payload["patch_dtype"] = args.patch_dtype
    if args.steps is not None:
        payload["steps"] = args.steps
    if args.width is not None:
        payload["width"] = args.width
    if args.height is not None:
        payload["height"] = args.height
    if args.length is not None:
        payload["length"] = args.length
    if args.warmup_length is not None:
        payload["warmup_length"] = args.warmup_length
    if args.prompt is not None:
        payload["prompt"] = args.prompt
    if args.negative is not None:
        payload["negative"] = args.negative
    if args.measured_prompt is not None:
        payload["measured_prompt"] = args.measured_prompt
    if args.measured_negative is not None:
        payload["measured_negative"] = args.measured_negative
    apply_family_defaults(payload)
    apply_optimization_preset(payload, args.optimization_preset)
    apply_runtime_defaults(payload)
    preset_contract = build_optimization_contract(payload)
    resolved = {
        "payload": payload,
        "preset_contract": preset_contract,
    }
    contract_alignment_message = format_contract_alignment_message(preset_contract)
    if args.print_resolved_config or args.dry_run:
        print(json.dumps(resolved, indent=2, ensure_ascii=False))
    if contract_alignment_message is not None:
        prefix = "[ggufusion] preset alignment error:" if args.require_preset_alignment else "[ggufusion] preset alignment warning:"
        print(f"{prefix} {contract_alignment_message}", file=sys.stderr)
        if args.require_preset_alignment:
            return 2
    if args.dry_run:
        return 0
    for message in maybe_apply_patch0_mixrt_runtime_overrides(
        payload,
        remote_host=args.remote_host,
        shared_runtime_explicit=shared_runtime_explicit,
        original_runtime_explicit=original_runtime_explicit,
        optimized_runtime_explicit=optimized_runtime_explicit,
    ):
        print(f"[ggufusion] {message}", file=sys.stderr)
    resolved_port_base = resolve_remote_port_base(
        args.remote_host,
        requested_port_base,
        ports_per_run=DEFAULT_PORTS_PER_RUN,
        search_pairs=DEFAULT_REMOTE_PORT_SEARCH_PAIRS,
    )
    if resolved_port_base != requested_port_base:
        print(
            "[ggufusion] remote port base adjusted: "
            f"requested {requested_port_base}, using {resolved_port_base} "
            f"for gpu {args.gpu} on {configured_remote_host(args.remote_host)}",
            file=sys.stderr,
        )
        payload["port_base"] = resolved_port_base
    sync_remote_workspace(args.remote_host, args.remote_workspace)
    return run_remote_program(
        build_remote_program(payload),
        args.remote_host,
        remote_workspace=args.remote_workspace,
        run_id=args.run_id,
        remote_launch_mode=args.remote_launch_mode,
        remote_artifacts_root=args.remote_artifacts_root,
    )


if __name__ == "__main__":
    raise SystemExit(main())
