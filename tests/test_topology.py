from __future__ import annotations

import os
import subprocess
from unittest import mock
import unittest

from ggufusion.topology import (
    DeviceInfo,
    _apply_cuda_visible_devices,
    _query_nvidia_topology,
    _parse_nvidia_topology_links,
    _parse_nvidia_smi_devices_csv,
    unhealthy_devices,
    TopologyInfo,
)


class TopologyTest(unittest.TestCase):
    def test_cuda_visible_devices_remaps_numeric_devices_to_logical_order(self) -> None:
        devices = [
            DeviceInfo(logical=f"cuda:{index}", index=index, name=f"gpu-{index}", free_memory_bytes=index)
            for index in range(3)
        ]

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1,2"}):
            visible = _apply_cuda_visible_devices(devices)

        self.assertEqual([device.logical for device in visible], ["cuda:0", "cuda:1"])
        self.assertEqual([device.index for device in visible], [1, 2])
        self.assertEqual([device.name for device in visible], ["gpu-1", "gpu-2"])

    def test_cuda_visible_devices_remaps_uuid_tokens(self) -> None:
        devices = [
            DeviceInfo(logical="cuda:0", index=0, name="gpu-0", uuid="GPU-a"),
            DeviceInfo(logical="cuda:1", index=1, name="gpu-1", uuid="GPU-b"),
        ]

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-b"}):
            visible = _apply_cuda_visible_devices(devices)

        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0].logical, "cuda:0")
        self.assertEqual(visible[0].index, 1)

    def test_nvidia_topology_parser_uses_selected_physical_columns(self) -> None:
        raw = """
              \x1b[4mGPU0    GPU1    GPU2    CPU Affinity\x1b[0m
        GPU0     X     PHB     SYS    0-15
        GPU1   PHB       X     NV2    0-15
        GPU2   SYS     NV2       X    0-15
        """
        devices = [
            DeviceInfo(logical="cuda:0", index=1, name="gpu-1"),
            DeviceInfo(logical="cuda:1", index=2, name="gpu-2"),
        ]

        links = _parse_nvidia_topology_links(raw, devices)

        self.assertEqual(len(links), 1)
        self.assertEqual(links[0].a, "cuda:0")
        self.assertEqual(links[0].b, "cuda:1")
        self.assertEqual(links[0].kind, "NV2")
        self.assertTrue(links[0].p2p)

    def test_nvidia_smi_parser_marks_reset_required_devices(self) -> None:
        raw = "\n".join(
            [
                "1, NVIDIA GeForce RTX 2080 Ti, 22528, 3283, GPU-ok, 00000000:03:00.0, P8, None",
                "2, NVIDIA GeForce RTX 2080 Ti, 22528, 21994, GPU-reset, 00000000:04:00.0, P2, Reset",
            ]
        )

        devices = _parse_nvidia_smi_devices_csv(raw)

        self.assertEqual([device.status for device in devices], ["ok", "requires_reset"])
        self.assertEqual(devices[1].pstate, "P2")
        self.assertEqual(devices[1].recovery_action, "Reset")

    def test_nvidia_smi_parser_marks_not_ready_devices(self) -> None:
        raw = (
            "2, NVIDIA GeForce RTX 2080 Ti, 22528, 21994, GPU-reset, "
            "00000000:04:00.0, P2, [System is not in ready state]"
        )

        devices = _parse_nvidia_smi_devices_csv(raw)

        self.assertEqual(devices[0].status, "requires_reset")
        self.assertEqual(devices[0].recovery_action, "[System is not in ready state]")

    def test_nvidia_topology_query_tolerates_topo_failure(self) -> None:
        devices = [
            DeviceInfo(logical="cuda:0", index=1, name="gpu-1"),
            DeviceInfo(logical="cuda:1", index=2, name="gpu-2", status="requires_reset"),
        ]
        completed = subprocess.CompletedProcess(
            args=["nvidia-smi", "topo", "-m"],
            returncode=255,
            stdout="",
            stderr="GPU requires reset",
        )

        with mock.patch("subprocess.run", return_value=completed):
            links, raw = _query_nvidia_topology(devices)

        self.assertEqual(links, [])
        self.assertIsNotNone(raw)
        self.assertIn("returncode 255", raw or "")
        self.assertIn("GPU requires reset", raw or "")

    def test_unhealthy_devices_respects_required_count(self) -> None:
        topology = TopologyInfo(
            schema="test",
            source="fixture",
            devices=[
                DeviceInfo(logical="cuda:0", index=0, name="gpu-0", status="ok"),
                DeviceInfo(logical="cuda:1", index=1, name="gpu-1", status="requires_reset"),
            ],
            links=[],
        )

        self.assertEqual(unhealthy_devices(topology, required_count=1), [])
        self.assertEqual([device.logical for device in unhealthy_devices(topology, required_count=2)], ["cuda:1"])


if __name__ == "__main__":
    unittest.main()
