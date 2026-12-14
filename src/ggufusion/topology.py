from __future__ import annotations

from dataclasses import dataclass
import os
import re
import shutil
import subprocess


@dataclass(frozen=True)
class DeviceInfo:
    logical: str
    index: int
    name: str
    total_memory_bytes: int | None = None
    free_memory_bytes: int | None = None
    uuid: str | None = None
    bus_id: str | None = None
    pstate: str | None = None
    recovery_action: str | None = None
    status: str = "ok"


@dataclass(frozen=True)
class DeviceLink:
    a: str
    b: str
    kind: str
    p2p: bool | None = None


@dataclass(frozen=True)
class TopologyInfo:
    schema: str
    source: str
    devices: list[DeviceInfo]
    links: list[DeviceLink]
    raw_topology: str | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "source": self.source,
            "device_count": len(self.devices),
            "devices": [
                {
                    "logical": device.logical,
                    "index": device.index,
                    "name": device.name,
                    "total_memory_bytes": device.total_memory_bytes,
                    "free_memory_bytes": device.free_memory_bytes,
                    "uuid": device.uuid,
                    "bus_id": device.bus_id,
                    "pstate": device.pstate,
                    "recovery_action": device.recovery_action,
                    "status": device.status,
                }
                for device in self.devices
            ],
            "links": [
                {
                    "a": link.a,
                    "b": link.b,
                    "kind": link.kind,
                    "p2p": link.p2p,
                }
                for link in self.links
            ],
            "raw_topology": self.raw_topology,
        }


def simulated_topology(device_count: int, memory_bytes: int, *, link_kind: str = "SIM") -> TopologyInfo:
    if device_count <= 0:
        raise ValueError("device_count must be positive")
    devices = [
        DeviceInfo(
            logical=f"cuda:{index}",
            index=index,
            name=f"simulated-cuda-{index}",
            total_memory_bytes=memory_bytes,
            free_memory_bytes=memory_bytes,
            status="ok",
        )
        for index in range(device_count)
    ]
    links = [
        DeviceLink(a=f"cuda:{left}", b=f"cuda:{right}", kind=link_kind, p2p=True)
        for left in range(device_count)
        for right in range(left + 1, device_count)
    ]
    return TopologyInfo(
        schema="ggufusion.device_topology.v1",
        source="simulated",
        devices=devices,
        links=links,
    )


def _parse_int(value: str) -> int | None:
    value = value.strip()
    if not value or value == "[N/A]":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _strip_ansi(value: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", value)


def _device_status(*fields: object, recovery_action: str | None = None) -> str:
    text = " ".join(str(field).lower() for field in fields if field is not None)
    recovery_text = str(recovery_action or "").strip().lower()
    if recovery_text and recovery_text not in {"none", "n/a", "[n/a]"}:
        return "requires_reset"
    if "requires reset" in text:
        return "requires_reset"
    if "system is not in ready state" in text:
        return "not_ready"
    if "[n/a]" in text:
        return "query_unavailable"
    return "ok"


def _parse_nvidia_smi_devices_csv(stdout: str) -> list[DeviceInfo]:
    devices: list[DeviceInfo] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        index = int(parts[0])
        total_mib = _parse_int(parts[2])
        free_mib = _parse_int(parts[3])
        pstate = parts[6] if len(parts) > 6 else None
        recovery_action = parts[7] if len(parts) > 7 else None
        status = _device_status(parts[2], parts[3], pstate, recovery_action=recovery_action)
        devices.append(
            DeviceInfo(
                logical=f"cuda:{index}",
                index=index,
                name=parts[1],
                total_memory_bytes=None if total_mib is None else total_mib * 1024 * 1024,
                free_memory_bytes=None if free_mib is None else free_mib * 1024 * 1024,
                uuid=parts[4],
                bus_id=parts[5],
                pstate=pstate,
                recovery_action=recovery_action,
                status=status,
            )
        )
    return devices


def _query_nvidia_smi_devices() -> list[DeviceInfo]:
    query = ",".join(
        [
            "index",
            "name",
            "memory.total",
            "memory.free",
            "uuid",
            "pci.bus_id",
            "pstate",
            "gpu_recovery_action",
        ]
    )
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return _apply_cuda_visible_devices(_parse_nvidia_smi_devices_csv(result.stdout))


def _copy_device_with_logical(device: DeviceInfo, logical_index: int) -> DeviceInfo:
    return DeviceInfo(
        logical=f"cuda:{logical_index}",
        index=device.index,
        name=device.name,
        total_memory_bytes=device.total_memory_bytes,
        free_memory_bytes=device.free_memory_bytes,
        uuid=device.uuid,
        bus_id=device.bus_id,
        pstate=device.pstate,
        recovery_action=device.recovery_action,
        status=device.status,
    )


def _match_visible_token(token: str, devices: list[DeviceInfo]) -> DeviceInfo | None:
    if token.isdigit():
        physical_index = int(token)
        return next((device for device in devices if device.index == physical_index), None)
    return next(
        (
            device
            for device in devices
            if device.uuid == token or (device.uuid is not None and device.uuid.startswith(token))
        ),
        None,
    )


def _apply_cuda_visible_devices(devices: list[DeviceInfo]) -> list[DeviceInfo]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return [_copy_device_with_logical(device, logical_index) for logical_index, device in enumerate(devices)]
    raw = raw.strip()
    if not raw or raw == "-1":
        return []
    visible: list[DeviceInfo] = []
    seen: set[int] = set()
    for token in [item.strip() for item in raw.split(",") if item.strip()]:
        matched = _match_visible_token(token, devices)
        if matched is None or matched.index in seen:
            continue
        seen.add(matched.index)
        visible.append(_copy_device_with_logical(matched, len(visible)))
    return visible


def _parse_nvidia_topology_links(raw: str, devices: list[DeviceInfo]) -> list[DeviceLink]:
    labels = [f"GPU{device.index}" for device in devices]
    if len(labels) < 2:
        return []
    header_labels: list[str] = []
    for line in raw.splitlines():
        cols = _strip_ansi(line).split()
        if cols and cols[0].startswith("GPU") and (len(cols) == 1 or not cols[1].startswith("GPU")):
            break
        header_labels = [col for col in cols if col.startswith("GPU")]
        if header_labels:
            break
    if not header_labels:
        return []
    header_index = {label: index for index, label in enumerate(header_labels)}
    links: list[DeviceLink] = []
    for line in raw.splitlines():
        cols = _strip_ansi(line).split()
        if not cols or not cols[0].startswith("GPU"):
            continue
        row_label = cols[0]
        if row_label not in labels:
            continue
        row_index = labels.index(row_label)
        link_cols = cols[1 : 1 + len(header_labels)]
        for col_index, target_label in enumerate(labels):
            if col_index <= row_index:
                continue
            target_header_index = header_index.get(target_label)
            if target_header_index is None or target_header_index >= len(link_cols):
                continue
            kind = link_cols[target_header_index]
            if kind in {"X", "SYS", "NODE", "PHB", "PXB", "PIX", "NV1", "NV2", "NV4", "NV8", "NV12", "NV18"}:
                links.append(
                    DeviceLink(
                        a=devices[row_index].logical,
                        b=devices[col_index].logical,
                        kind=kind,
                        p2p=kind.startswith("NV") or kind in {"PIX", "PXB"},
                    )
                )
    return links


def _query_nvidia_topology(devices: list[DeviceInfo]) -> tuple[list[DeviceLink], str | None]:
    if len(devices) < 2:
        return [], None
    result = subprocess.run(
        ["nvidia-smi", "topo", "-m"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raw = "\n".join(
            [
                f"nvidia-smi topo -m failed with returncode {result.returncode}",
                "stdout:",
                result.stdout.rstrip(),
                "stderr:",
                result.stderr.rstrip(),
            ]
        )
        return [], raw
    raw = result.stdout
    return _parse_nvidia_topology_links(raw, devices), raw


def unhealthy_devices(topology: TopologyInfo, *, required_count: int | None = None) -> list[DeviceInfo]:
    devices = topology.devices if required_count is None else topology.devices[:required_count]
    return [device for device in devices if device.status != "ok"]


def capture_topology() -> TopologyInfo:
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi not found; use --simulate for fixture topology")
    devices = _query_nvidia_smi_devices()
    links, raw = _query_nvidia_topology(devices)
    return TopologyInfo(
        schema="ggufusion.device_topology.v1",
        source="nvidia-smi" if os.environ.get("CUDA_VISIBLE_DEVICES") is None else "nvidia-smi+cuda-visible-devices",
        devices=devices,
        links=links,
        raw_topology=raw,
    )


def topology_from_env() -> TopologyInfo | None:
    raw = os.environ.get("GGUFUSION_SIMULATE_CUDA_DEVICES")
    if not raw:
        return None
    match = re.fullmatch(r"(\d+)(?::(\d+))?", raw.strip())
    if not match:
        raise ValueError("GGUFUSION_SIMULATE_CUDA_DEVICES must be DEVICE_COUNT[:MEMORY_BYTES]")
    count = int(match.group(1))
    memory = int(match.group(2) or str(12 * 1024 * 1024 * 1024))
    return simulated_topology(count, memory)
