from __future__ import annotations

import unittest

from ggufusion.activation_trace import ActivationEvent, ActivationTrace, TensorLikeSummary
from ggufusion.block_plan import RuntimeBlockInput, plan_blocks_capacity_balanced
from ggufusion.block_plan import plan_blocks_trace_balanced
from ggufusion.planner import (
    PlacementBlock,
    PlacementDevice,
    PlacementPlan,
    placement_communication_summary,
    swap_two_device_plan,
)
from ggufusion.topology import simulated_topology


def _balanced_four_block_plan() -> PlacementPlan:
    return plan_blocks_capacity_balanced(
        [
            RuntimeBlockInput(index=0, name="block.0", parameter_bytes=10),
            RuntimeBlockInput(index=1, name="block.1", parameter_bytes=10),
            RuntimeBlockInput(index=2, name="block.2", parameter_bytes=10),
            RuntimeBlockInput(index=3, name="block.3", parameter_bytes=10),
        ],
        simulated_topology(2, 1_000_000),
    )


class PlacementPlanTest(unittest.TestCase):
    def test_capacity_balanced_plan_reports_single_route_shape(self) -> None:
        plan = _balanced_four_block_plan()

        self.assertEqual([block.device for block in plan.blocks], ["cuda:0", "cuda:0", "cuda:1", "cuda:1"])
        summary = placement_communication_summary(plan)
        self.assertEqual(summary.planned_boundary_count, 1)
        self.assertEqual(summary.planned_routes, ["cuda:0->cuda:1"])
        self.assertEqual(summary.unique_routes, ["cuda:0->cuda:1"])
        self.assertEqual(summary.route_changes, 0)
        self.assertEqual(summary.bounce_count, 0)
        self.assertEqual(summary.start_device, "cuda:0")
        self.assertEqual(summary.end_device, "cuda:1")
        self.assertEqual(plan.to_json()["communication"]["bounce_count"], 0)

    def test_placement_summary_records_bounce_routes(self) -> None:
        plan = PlacementPlan(
            schema="ggufusion.placement_plan.v1",
            strategy="manual_bounce_test",
            feasible=True,
            reason="ok",
            devices=[
                PlacementDevice(logical="cuda:0", budget_bytes=1_000_000, planned_bytes=20, block_count=2),
                PlacementDevice(logical="cuda:1", budget_bytes=1_000_000, planned_bytes=20, block_count=2),
            ],
            blocks=[
                PlacementBlock(group_index=0, tensor_count=1, planned_bytes=10, device="cuda:0"),
                PlacementBlock(group_index=1, tensor_count=1, planned_bytes=10, device="cuda:1"),
                PlacementBlock(group_index=2, tensor_count=1, planned_bytes=10, device="cuda:0"),
                PlacementBlock(group_index=3, tensor_count=1, planned_bytes=10, device="cuda:1"),
            ],
            boundary_count=3,
            boundary_bytes_estimate=0,
        )

        summary = placement_communication_summary(plan)

        self.assertEqual(summary.planned_routes, ["cuda:0->cuda:1", "cuda:1->cuda:0", "cuda:0->cuda:1"])
        self.assertEqual(summary.unique_routes, ["cuda:0->cuda:1", "cuda:1->cuda:0"])
        self.assertEqual(summary.route_changes, 2)
        self.assertEqual(summary.bounce_count, 2)

    def test_swap_two_device_plan_flips_end_device_without_route_bounce(self) -> None:
        plan = _balanced_four_block_plan()

        swapped = swap_two_device_plan(plan, strategy_suffix="end_on_input_v1")
        summary = placement_communication_summary(swapped)

        self.assertEqual(swapped.strategy, "runtime_block_capacity_balanced_v1+end_on_input_v1")
        self.assertEqual([block.device for block in swapped.blocks], ["cuda:1", "cuda:1", "cuda:0", "cuda:0"])
        self.assertEqual(swapped.boundary_count, 1)
        self.assertTrue(swapped.feasible)
        self.assertEqual(swapped.devices[0].planned_bytes, 20)
        self.assertEqual(swapped.devices[1].planned_bytes, 20)
        self.assertEqual(summary.planned_routes, ["cuda:1->cuda:0"])
        self.assertEqual(summary.bounce_count, 0)
        self.assertEqual(summary.start_device, "cuda:1")
        self.assertEqual(summary.end_device, "cuda:0")

    def test_trace_balanced_plan_uses_runtime_cost_instead_of_parameter_bytes(self) -> None:
        blocks = [
            RuntimeBlockInput(index=0, name="block.0", parameter_bytes=10),
            RuntimeBlockInput(index=1, name="block.1", parameter_bytes=10),
            RuntimeBlockInput(index=2, name="block.2", parameter_bytes=10),
            RuntimeBlockInput(index=3, name="block.3", parameter_bytes=10),
        ]
        trace = ActivationTrace(
            schema="ggufusion.loaded_model.activation_trace.v1",
            block_patterns=[],
            event_count=4,
            events=[
                ActivationEvent(
                    block_index=0,
                    block_name="block.0",
                    class_name="Block",
                    elapsed_ms=5.0,
                    inputs=[],
                    outputs=[TensorLikeSummary(shape=[1, 1024], dtype="float16", device="cuda:0", bytes=2048)],
                ),
                ActivationEvent(
                    block_index=1,
                    block_name="block.1",
                    class_name="Block",
                    elapsed_ms=1.0,
                    inputs=[],
                    outputs=[TensorLikeSummary(shape=[1, 1024], dtype="float16", device="cuda:0", bytes=2048)],
                ),
                ActivationEvent(
                    block_index=2,
                    block_name="block.2",
                    class_name="Block",
                    elapsed_ms=1.0,
                    inputs=[],
                    outputs=[TensorLikeSummary(shape=[1, 1024], dtype="float16", device="cuda:0", bytes=2048)],
                ),
                ActivationEvent(
                    block_index=3,
                    block_name="block.3",
                    class_name="Block",
                    elapsed_ms=1.0,
                    inputs=[],
                    outputs=[TensorLikeSummary(shape=[1, 1024], dtype="float16", device="cuda:0", bytes=2048)],
                ),
            ],
        )

        capacity_plan = plan_blocks_capacity_balanced(blocks, simulated_topology(2, 1_000_000))
        trace_plan = plan_blocks_trace_balanced(blocks, simulated_topology(2, 1_000_000), trace)

        self.assertEqual([block.device for block in capacity_plan.blocks], ["cuda:0", "cuda:0", "cuda:1", "cuda:1"])
        self.assertEqual([block.device for block in trace_plan.blocks], ["cuda:0", "cuda:1", "cuda:1", "cuda:1"])
        self.assertEqual(trace_plan.strategy, "runtime_block_trace_balanced_v1")
        self.assertTrue(trace_plan.feasible)
        self.assertEqual(trace_plan.boundary_count, 1)
        self.assertEqual(trace_plan.boundary_bytes_estimate, 2048)

    def test_trace_balanced_plan_requires_trace_coverage(self) -> None:
        blocks = [
            RuntimeBlockInput(index=0, name="block.0", parameter_bytes=10),
            RuntimeBlockInput(index=1, name="block.1", parameter_bytes=10),
        ]
        trace = ActivationTrace(
            schema="ggufusion.loaded_model.activation_trace.v1",
            block_patterns=[],
            event_count=1,
            events=[
                ActivationEvent(
                    block_index=0,
                    block_name="block.0",
                    class_name="Block",
                    elapsed_ms=1.0,
                    inputs=[],
                    outputs=[],
                )
            ],
        )

        plan = plan_blocks_trace_balanced(blocks, simulated_topology(2, 1_000_000), trace)

        self.assertFalse(plan.feasible)
        self.assertIn("activation trace is missing runtime blocks", plan.reason)

    def test_trace_balanced_plan_supports_three_contiguous_stages(self) -> None:
        blocks = [
            RuntimeBlockInput(index=0, name="block.0", parameter_bytes=10),
            RuntimeBlockInput(index=1, name="block.1", parameter_bytes=10),
            RuntimeBlockInput(index=2, name="block.2", parameter_bytes=10),
            RuntimeBlockInput(index=3, name="block.3", parameter_bytes=10),
            RuntimeBlockInput(index=4, name="block.4", parameter_bytes=10),
        ]
        trace = ActivationTrace(
            schema="ggufusion.loaded_model.activation_trace.v1",
            block_patterns=[],
            event_count=5,
            events=[
                ActivationEvent(
                    block_index=index,
                    block_name=f"block.{index}",
                    class_name="Block",
                    elapsed_ms=elapsed_ms,
                    inputs=[],
                    outputs=[TensorLikeSummary(shape=[1, 512], dtype="float16", device="cuda:0", bytes=1024)],
                )
                for index, elapsed_ms in enumerate([3.0, 3.0, 3.0, 1.0, 1.0])
            ],
        )

        plan = plan_blocks_trace_balanced(blocks, simulated_topology(3, 1_000_000), trace)

        self.assertTrue(plan.feasible)
        self.assertEqual(plan.strategy, "runtime_block_trace_balanced_v1")
        self.assertEqual([device.logical for device in plan.devices], ["cuda:0", "cuda:1", "cuda:2"])
        self.assertEqual([block.device for block in plan.blocks], ["cuda:0", "cuda:1", "cuda:2", "cuda:2", "cuda:2"])
        self.assertEqual(plan.boundary_count, 2)
        self.assertEqual(plan.boundary_bytes_estimate, 2048)


if __name__ == "__main__":
    unittest.main()
