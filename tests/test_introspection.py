from __future__ import annotations

import json
import subprocess
import sys
import unittest

from ggufusion.activation_trace import trace_forward
from ggufusion.block_plan import (
    blocks_from_module_scan,
    enrich_plan_with_activation_trace,
    plan_blocks_capacity_balanced,
)
from ggufusion.introspect import scan_model_modules
from ggufusion.topology import simulated_topology
from tests.fixtures.fake_models import make_fake_ltx_model, make_fake_ltx_model_with_forward


class IntrospectionTest(unittest.TestCase):
    def test_fake_ltx_module_scan_and_plan(self) -> None:
        scan = scan_model_modules(make_fake_ltx_model())
        self.assertEqual(scan.schema, "ggufusion.loaded_model.module_scan.v1")
        self.assertEqual(len(scan.blocks), 4)
        self.assertEqual(scan.blocks[0].name, "transformer_blocks.0")
        self.assertGreater(scan.parameter_bytes, 0)

        plan = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.boundary_count, 1)
        self.assertEqual(plan.blocks[0].device, "cuda:0")
        self.assertEqual(plan.blocks[-1].device, "cuda:1")

    def test_cli_module_scan_and_plan(self) -> None:
        scan = subprocess.run(
            [
                sys.executable,
                "-m",
                "ggufusion.cli",
                "module-scan",
                "--factory",
                "tests.fixtures.fake_models:make_fake_ltx_model",
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        scan_payload = json.loads(scan.stdout)
        self.assertEqual(scan_payload["schema"], "ggufusion.loaded_model.module_scan.v1")
        self.assertEqual(scan_payload["block_count"], 4)

        plan = subprocess.run(
            [
                sys.executable,
                "-m",
                "ggufusion.cli",
                "module-plan",
                "--factory",
                "tests.fixtures.fake_models:make_fake_ltx_model",
                "--simulate-devices",
                "2",
                "--simulate-memory-bytes",
                str(64 * 1024 * 1024),
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        plan_payload = json.loads(plan.stdout)
        self.assertTrue(plan_payload["placement"]["feasible"])
        self.assertEqual(plan_payload["placement"]["strategy"], "runtime_block_capacity_balanced_v1")
        self.assertEqual(plan_payload["placement"]["boundary_count"], 1)

        traced_plan = subprocess.run(
            [
                sys.executable,
                "-m",
                "ggufusion.cli",
                "module-plan",
                "--factory",
                "tests.fixtures.fake_models:make_fake_ltx_model_with_forward",
                "--simulate-devices",
                "2",
                "--simulate-memory-bytes",
                str(64 * 1024 * 1024),
                "--trace-forward",
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        traced_plan_payload = json.loads(traced_plan.stdout)
        self.assertEqual(traced_plan_payload["placement"]["boundary_bytes_estimate"], 2048)
        self.assertEqual(traced_plan_payload["activation_trace"]["event_count"], 4)

        trace_balanced_plan = subprocess.run(
            [
                sys.executable,
                "-m",
                "ggufusion.cli",
                "module-plan",
                "--factory",
                "tests.fixtures.fake_models:make_fake_ltx_model_with_forward",
                "--simulate-devices",
                "2",
                "--simulate-memory-bytes",
                str(64 * 1024 * 1024),
                "--placement-strategy",
                "trace-balanced",
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        trace_balanced_payload = json.loads(trace_balanced_plan.stdout)
        self.assertEqual(trace_balanced_payload["placement"]["strategy"], "runtime_block_trace_balanced_v1")
        self.assertEqual(trace_balanced_payload["activation_trace"]["event_count"], 4)

    def test_activation_trace(self) -> None:
        model = make_fake_ltx_model_with_forward()
        trace = trace_forward(model, model.forward)
        self.assertEqual(trace.schema, "ggufusion.loaded_model.activation_trace.v1")
        self.assertEqual(trace.event_count, 4)
        self.assertEqual(trace.events[0].block_name, "transformer_blocks.0")
        self.assertEqual(trace.events[0].inputs[0].shape, [1, 16, 64])
        self.assertEqual(trace.events[0].outputs[0].bytes, 2048)
        plan = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan_model_modules(model)),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        enriched = enrich_plan_with_activation_trace(plan, trace)
        self.assertEqual(enriched.boundary_bytes_estimate, 2048)

        traced = subprocess.run(
            [
                sys.executable,
                "-m",
                "ggufusion.cli",
                "trace-forward",
                "--factory",
                "tests.fixtures.fake_models:make_fake_ltx_model_with_forward",
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        trace_payload = json.loads(traced.stdout)
        self.assertEqual(trace_payload["schema"], "ggufusion.loaded_model.activation_trace.v1")
        self.assertEqual(trace_payload["event_count"], 4)
        self.assertEqual(trace_payload["events"][0]["outputs"][0]["shape"], [1, 16, 64])


if __name__ == "__main__":
    unittest.main()
