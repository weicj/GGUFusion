from __future__ import annotations

import json
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ggufusion.gguf.catalog import build_tensor_catalog
from ggufusion.gguf.quantization import build_quant_contract
from ggufusion.gguf.reader import GGUFReader
from ggufusion.planner import plan_capacity_balanced
from ggufusion.topology import simulated_topology


def _write_string(handle, value: str) -> None:
    encoded = value.encode("utf-8")
    handle.write(struct.pack("<Q", len(encoded)))
    handle.write(encoded)


def _write_metadata_string(handle, key: str, value: str) -> None:
    _write_string(handle, key)
    handle.write(struct.pack("<I", 8))
    _write_string(handle, value)


def _write_metadata_u32(handle, key: str, value: int) -> None:
    _write_string(handle, key)
    handle.write(struct.pack("<I", 4))
    handle.write(struct.pack("<I", value))


def _write_tensor_header(handle, name: str, ggml_type: int, dims: list[int], offset: int) -> None:
    _write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", offset))


def write_fixture(path: Path) -> None:
    tensor0 = struct.pack("<" + "f" * 1024, *[float(i) for i in range(1024)])
    tensor1 = struct.pack("<" + "f" * 1024, *[float(1024 + i) for i in range(1024)])
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<I", 3))
        handle.write(struct.pack("<Q", 2))
        handle.write(struct.pack("<Q", 3))
        _write_metadata_string(handle, "general.architecture", "fixture")
        _write_metadata_string(handle, "general.name", "ggufusion-test")
        _write_metadata_u32(handle, "fixture.block_count", 1)
        _write_tensor_header(handle, "blk.0.attn_q.weight", 0, [32, 32], 0)
        _write_tensor_header(handle, "blk.0.attn_k.weight", 0, [32, 32], len(tensor0))
        padding = (-handle.tell()) % 32
        handle.write(b"\0" * padding)
        handle.write(tensor0)
        handle.write(tensor1)


def write_multiblock_fixture(path: Path) -> None:
    tensors = []
    for block in range(4):
        values = [float(block * 1024 + index) for index in range(1024)]
        payload = struct.pack("<" + "f" * len(values), *values)
        tensors.append((f"blk.{block}.attn_q.weight", 0, [32, 32], payload))
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<I", 3))
        handle.write(struct.pack("<Q", len(tensors)))
        handle.write(struct.pack("<Q", 3))
        _write_metadata_string(handle, "general.architecture", "fixture")
        _write_metadata_string(handle, "general.name", "ggufusion-multiblock-test")
        _write_metadata_u32(handle, "fixture.block_count", 4)
        offset = 0
        for name, ggml_type, dims, payload in tensors:
            _write_tensor_header(handle, name, ggml_type, dims, offset)
            offset += len(payload)
        padding = (-handle.tell()) % 32
        handle.write(b"\0" * padding)
        for _, _, _, payload in tensors:
            handle.write(payload)


class GGUFBasicsTest(unittest.TestCase):
    def test_reader_catalog_and_quant_contract(self) -> None:
        with TemporaryDirectory() as temp_dir:
            fixture = Path(temp_dir) / "fixture.gguf"
            write_fixture(fixture)

            info = GGUFReader().read(fixture)
            self.assertEqual(info.version, 3)
            self.assertEqual(len(info.metadata), 3)
            self.assertEqual(len(info.tensors), 2)
            self.assertEqual(info.tensors[0].name, "blk.0.attn_q.weight")
            self.assertEqual(info.tensors[0].type_name, "F32")
            self.assertEqual(info.tensors[0].physical_size, 4096)
            self.assertEqual(info.tensors[0].logical_size, 4096)

            catalog = build_tensor_catalog(info)
            self.assertEqual(catalog.grouping, "blk")
            self.assertEqual(catalog.group_count, 1)
            self.assertEqual(catalog.groups[0].group_index, 0)
            self.assertEqual(catalog.groups[0].physical_bytes, 8192)
            self.assertEqual(catalog.tensors[1].role, "attn_k.weight")

            contract = build_quant_contract(info)
            self.assertTrue(contract["quant_contract_ready"])
            self.assertEqual(contract["contract_ok_count"], 2)
            self.assertEqual(contract["required_encoded_bytes_total"], 8192)

    def test_cli_json_surfaces(self) -> None:
        with TemporaryDirectory() as temp_dir:
            fixture = Path(temp_dir) / "fixture.gguf"
            write_fixture(fixture)

            inspect = subprocess.run(
                [sys.executable, "-m", "ggufusion.cli", "inspect", str(fixture), "--tensor-limit", "1"],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            inspect_payload = json.loads(inspect.stdout)
            self.assertEqual(inspect_payload["schema"], "ggufusion.gguf.inspect.v1")
            self.assertEqual(inspect_payload["tensor_count"], 2)

            catalog = subprocess.run(
                [sys.executable, "-m", "ggufusion.cli", "tensor-catalog", str(fixture), "--group", "0"],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            catalog_payload = json.loads(catalog.stdout)
            self.assertEqual(catalog_payload["schema"], "ggufusion.gguf.tensor_catalog.v1")
            self.assertEqual(catalog_payload["selected_tensor_count"], 2)

            quant = subprocess.run(
                [sys.executable, "-m", "ggufusion.cli", "quant-contract", str(fixture)],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            quant_payload = json.loads(quant.stdout)
            self.assertEqual(quant_payload["schema"], "ggufusion.gguf.quant_contract.v1")
            self.assertTrue(quant_payload["quant_contract_ready"])

    def test_topology_and_placement_plan(self) -> None:
        with TemporaryDirectory() as temp_dir:
            fixture = Path(temp_dir) / "fixture.gguf"
            write_multiblock_fixture(fixture)

            info = GGUFReader().read(fixture)
            catalog = build_tensor_catalog(info)
            topology = simulated_topology(2, 64 * 1024 * 1024)
            plan = plan_capacity_balanced(catalog, topology)
            self.assertTrue(plan.feasible)
            self.assertEqual(len(plan.blocks), 4)
            self.assertEqual(plan.boundary_count, 1)
            self.assertEqual(plan.blocks[0].device, "cuda:0")
            self.assertEqual(plan.blocks[-1].device, "cuda:1")

            topology_cmd = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ggufusion.cli",
                    "topology",
                    "--simulate-devices",
                    "2",
                    "--simulate-memory-bytes",
                    str(64 * 1024 * 1024),
                ],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            topology_payload = json.loads(topology_cmd.stdout)
            self.assertEqual(topology_payload["schema"], "ggufusion.device_topology.v1")
            self.assertEqual(topology_payload["device_count"], 2)

            plan_cmd = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ggufusion.cli",
                    "plan",
                    str(fixture),
                    "--simulate-devices",
                    "2",
                    "--simulate-memory-bytes",
                    str(64 * 1024 * 1024),
                ],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            plan_payload = json.loads(plan_cmd.stdout)
            self.assertEqual(plan_payload["placement"]["schema"], "ggufusion.placement_plan.v1")
            self.assertTrue(plan_payload["placement"]["feasible"])
            self.assertEqual(plan_payload["placement"]["boundary_count"], 1)


if __name__ == "__main__":
    unittest.main()
