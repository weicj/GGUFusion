from __future__ import annotations

import unittest
import json
import subprocess
import sys
import time

from ggufusion.block_plan import blocks_from_module_scan, plan_blocks_capacity_balanced
from ggufusion.introspect import scan_model_modules
from ggufusion.planner import PlacementBlock, PlacementDevice, PlacementPlan
from ggufusion.runtime import build_pipeline_stages, run_block_split, run_forward_split, run_pipeline_split
from ggufusion.topology import simulated_topology
from tests.fixtures.fake_models import (
    CountingFakeTensor,
    FakeTensor,
    make_fake_kwargs_ltx_model_with_forward,
    make_fake_ltx_model_with_forward,
    make_fake_filtered_call_strict_kwargs_ltx_model_with_forward,
    make_fake_reused_kwargs_ltx_model_with_forward,
    make_fake_selective_kwargs_ltx_model_with_forward,
)


def _runtime_blocks(model):
    blocks = model._modules["transformer_blocks"]
    return [
        (int(index), f"transformer_blocks.{index}", blocks._modules[index])
        for index in sorted(blocks._modules, key=int)
    ]


class RuntimeTest(unittest.TestCase):
    def test_block_split_run_records_cross_device_transfer(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        output, run = run_block_split(
            _runtime_blocks(model),
            placement,
            FakeTensor([1, 16, 64], device="cuda:0"),
        )
        self.assertEqual(run.schema, "ggufusion.block_split_run.v1")
        self.assertEqual(run.block_count, 4)
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(run.transfers[0].from_device, "cuda:0")
        self.assertEqual(run.transfers[0].to_device, "cuda:1")
        self.assertEqual(run.transfer_bytes, 2048)
        self.assertEqual(run.output_device, "cuda:1")
        self.assertEqual(output.device, "cuda:1")
        self.assertEqual(run.communication.planned_boundary_count, 1)
        self.assertEqual(run.communication.actual_transfer_count, 1)
        self.assertEqual(run.communication.actual_transfer_bytes, 2048)
        self.assertEqual(run.communication.unique_routes, ["cuda:0->cuda:1"])
        self.assertEqual(run.communication.bounce_count, 0)
        self.assertEqual(run.to_json()["communication"]["zero_byte_mismatch_count"], 0)

    def test_block_split_communication_summary_records_bounce_routes(self) -> None:
        model = make_fake_ltx_model_with_forward()
        placement = PlacementPlan(
            schema="ggufusion.placement_plan.v1",
            strategy="manual_bounce_test",
            feasible=True,
            reason="ok",
            devices=[
                PlacementDevice(logical="cuda:0", budget_bytes=1_000_000, planned_bytes=0, block_count=2),
                PlacementDevice(logical="cuda:1", budget_bytes=1_000_000, planned_bytes=0, block_count=2),
            ],
            blocks=[
                PlacementBlock(group_index=0, tensor_count=1, planned_bytes=0, device="cuda:0"),
                PlacementBlock(group_index=1, tensor_count=1, planned_bytes=0, device="cuda:1"),
                PlacementBlock(group_index=2, tensor_count=1, planned_bytes=0, device="cuda:0"),
                PlacementBlock(group_index=3, tensor_count=1, planned_bytes=0, device="cuda:1"),
            ],
            boundary_count=3,
            boundary_bytes_estimate=0,
        )

        _output, run = run_block_split(
            _runtime_blocks(model),
            placement,
            FakeTensor([1, 16, 64], device="cuda:0"),
        )

        self.assertEqual(run.transfer_count, 3)
        self.assertEqual(run.communication.planned_boundary_count, 3)
        self.assertEqual(run.communication.route_changes, 2)
        self.assertEqual(run.communication.bounce_count, 2)
        self.assertEqual(run.communication.unique_routes, ["cuda:0->cuda:1", "cuda:1->cuda:0"])

    def test_forward_split_runs_original_forward_with_block_hooks(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        output, run = run_forward_split(model, scan, placement, model.forward)

        self.assertEqual(run.schema, "ggufusion.forward_split_run.v1")
        self.assertEqual(run.block_count, 4)
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(run.transfers[0].from_device, "cuda:0")
        self.assertEqual(run.transfers[0].to_device, "cuda:1")
        self.assertEqual(run.transfer_bytes, 2048)
        self.assertEqual([event.device for event in run.blocks], ["cuda:0", "cuda:0", "cuda:1", "cuda:1"])
        self.assertEqual(run.output_device, "cuda:1")
        self.assertEqual(run.communication.planned_boundary_count, 1)
        self.assertEqual(run.communication.bounce_count, 0)
        self.assertEqual(output.device, "cuda:1")
        self.assertEqual(list(model._modules["transformer_blocks"]._modules["0"].parameters())[0].device, "cuda:0")
        self.assertEqual(list(model._modules["transformer_blocks"]._modules["3"].parameters())[0].device, "cuda:1")

    def test_forward_split_ensure_skips_redundant_module_moves(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        move_calls: list[tuple[str, str]] = []
        blocks = model._modules["transformer_blocks"]._modules
        original_to = {}
        for name, block in blocks.items():
            original_to[name] = block.to

            def counted_to(device: str, *, block_name=name, original=block.to):
                move_calls.append((block_name, device))
                return original(device)

            block.to = counted_to

        run_forward_split(
            model,
            scan,
            placement,
            model.forward,
            ensure_module_device_on_call=True,
        )

        self.assertEqual(
            move_calls,
            [
                ("0", "cuda:0"),
                ("1", "cuda:0"),
                ("2", "cuda:1"),
                ("3", "cuda:1"),
            ],
        )

    def test_cli_run_forward_split(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "ggufusion.cli",
                "run-forward-split",
                "--factory",
                "tests.fixtures.fake_models:make_fake_ltx_model_with_forward",
                "--simulate-devices",
                "2",
                "--simulate-memory-bytes",
                str(64 * 1024 * 1024),
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(payload["run"]["schema"], "ggufusion.forward_split_run.v1")
        self.assertEqual(payload["run"]["block_count"], 4)
        self.assertEqual(payload["run"]["transfer_count"], 1)
        self.assertEqual(payload["run"]["output_device"], "cuda:1")

    def test_forward_split_moves_kwargs_inputs(self) -> None:
        model = make_fake_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        output, run = run_forward_split(model, scan, placement, model.forward)

        self.assertEqual(run.schema, "ggufusion.forward_split_run.v1")
        self.assertEqual(run.block_count, 4)
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(run.transfers[0].from_device, "cuda:0")
        self.assertEqual(run.transfers[0].to_device, "cuda:1")
        self.assertEqual(run.transfer_bytes, 3072)
        self.assertEqual(output.device, "cuda:1")

    def test_forward_split_caches_reused_value_moves(self) -> None:
        model = make_fake_reused_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        output, run = run_forward_split(model, scan, placement, model.forward)

        self.assertEqual(run.block_count, 4)
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(run.transfer_bytes, 3072)
        self.assertEqual(model.reused_conditioning.to_calls, ["cuda:1"])
        self.assertEqual(output.device, "cuda:1")

    def test_forward_split_caches_reused_value_moves_with_custom_mover(self) -> None:
        model = make_fake_reused_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        custom_moves = []

        def custom_move(value, device):
            custom_moves.append((value.__class__.__name__, device))
            to = getattr(value, "to", None)
            return to(device) if callable(to) else value

        output, run = run_forward_split(model, scan, placement, model.forward, move_value=custom_move)

        self.assertEqual(run.block_count, 4)
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(run.transfer_bytes, 3072)
        self.assertEqual(model.reused_conditioning.to_calls, ["cuda:1"])
        self.assertEqual(
            custom_moves,
            [
                ("FakeTensor", "cuda:1"),
                ("CountingFakeTensor", "cuda:1"),
            ],
        )
        self.assertEqual(output.device, "cuda:1")

    def test_forward_split_custom_mover_not_called_for_same_device_inputs(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        custom_moves = []

        def custom_move(value, device):
            custom_moves.append((value.__class__.__name__, device))
            to = getattr(value, "to", None)
            return to(device) if callable(to) else value

        output, run = run_forward_split(
            model,
            scan,
            placement,
            model.forward,
            move_value=custom_move,
            cache_value_moves=False,
        )

        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(custom_moves, [("FakeTensor", "cuda:1")])
        self.assertEqual(output.device, "cuda:1")

    def test_forward_split_selective_kwargs_transfer_avoids_moving_passthrough_kwargs(self) -> None:
        model = make_fake_selective_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        output, run = run_forward_split(model, scan, placement, model.forward)

        self.assertEqual(run.block_count, 4)
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(run.transfer_bytes, 3072)
        self.assertEqual(model.conditioning.to_calls, ["cuda:1"])
        self.assertEqual(model.shared_extra.to_calls, [])
        self.assertEqual(output.device, "cuda:1")

    def test_forward_split_cache_move_scope_controls_reused_input_transfer(self) -> None:
        model = make_fake_reused_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        shared_hidden = CountingFakeTensor([1, 16, 64])
        model.shared_hidden = shared_hidden
        original_forward = model.forward

        def forward_with_reused_hidden():
            output = None
            conditioning = model.reused_conditioning
            for block in model._modules["transformer_blocks"]._modules.values():
                output = block(shared_hidden, conditioning=conditioning)
            return output

        model.forward = forward_with_reused_hidden
        try:
            _, run_kwargs_cache = run_forward_split(
                model,
                scan,
                placement,
                model.forward,
                cache_value_moves=True,
                cache_move_scope="kwargs",
            )
            self.assertEqual(shared_hidden.to_calls, ["cuda:1", "cuda:1"])
            self.assertEqual(model.reused_conditioning.to_calls, ["cuda:1"])
            self.assertEqual(run_kwargs_cache.transfer_bytes, 5120)
            self.assertEqual(run_kwargs_cache.output_device, "cuda:1")

            shared_hidden.to_calls = []
            model.reused_conditioning.to_calls = []
            _, run_all_cache = run_forward_split(
                model,
                scan,
                placement,
                model.forward,
                cache_value_moves=True,
                cache_move_scope="all",
            )
            self.assertEqual(shared_hidden.to_calls, ["cuda:1"])
            self.assertEqual(model.reused_conditioning.to_calls, ["cuda:1"])
            self.assertEqual(run_all_cache.transfer_bytes, 3072)
            self.assertEqual(run_all_cache.output_device, "cuda:1")
        finally:
            model.forward = original_forward

    def test_forward_split_filters_unsupported_kwargs_by_forward_signature(self) -> None:
        model = make_fake_filtered_call_strict_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        output, run = run_forward_split(model, scan, placement, model.forward)

        self.assertEqual(run.block_count, 4)
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(run.transfer_bytes, 3072)
        self.assertEqual(model.conditioning.to_calls, ["cuda:1"])
        self.assertEqual(model.shared_extra.to_calls, [])
        self.assertEqual(output.device, "cuda:1")

    def test_forward_split_cache_max_entries_limits_cached_value_moves(self) -> None:
        model = make_fake_reused_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        shared_hidden = CountingFakeTensor([1, 16, 64])
        shared_conditioning = model.reused_conditioning
        original_forward = model.forward

        def forward_with_three_repeats():
            output = None
            for block in model._modules["transformer_blocks"]._modules.values():
                output = block(shared_hidden, conditioning=shared_conditioning)
            if output is None:
                raise AssertionError("no block output")
            output = model._modules["transformer_blocks"]._modules["3"](shared_hidden, conditioning=shared_conditioning)
            return output

        model.forward = forward_with_three_repeats
        try:
            _, run_unlimited = run_forward_split(
                model,
                scan,
                placement,
                model.forward,
                cache_value_moves=True,
                cache_move_scope="all",
            )
            self.assertEqual(shared_hidden.to_calls, ["cuda:1"])
            self.assertEqual(shared_conditioning.to_calls, ["cuda:1"])
            self.assertEqual(run_unlimited.transfer_bytes, 3072)

            shared_hidden.to_calls = []
            shared_conditioning.to_calls = []
            _, run_limited = run_forward_split(
                model,
                scan,
                placement,
                model.forward,
                cache_value_moves=True,
                cache_move_scope="all",
                cache_max_entries=1,
            )
            self.assertEqual(shared_hidden.to_calls, ["cuda:1", "cuda:1", "cuda:1"])
            self.assertEqual(shared_conditioning.to_calls, ["cuda:1", "cuda:1", "cuda:1"])
            self.assertEqual(run_limited.transfer_bytes, 9216)
        finally:
            model.forward = original_forward

    def test_forward_split_rejects_non_positive_cache_max_entries(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )

        with self.assertRaisesRegex(ValueError, "cache_max_entries"):
            run_forward_split(
                model,
                scan,
                placement,
                model.forward,
                cache_max_entries=0,
            )

    def test_forward_split_cache_admission_reuse_only_requires_second_hit_before_cache(self) -> None:
        model = make_fake_reused_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        _, run_always = run_forward_split(
            model,
            scan,
            placement,
            model.forward,
            cache_value_moves=True,
            cache_move_scope="all",
            cache_max_entries=32,
            cache_admission_policy="always",
        )
        model.reused_conditioning.to_calls = []
        _, run_reuse_only = run_forward_split(
            model,
            scan,
            placement,
            model.forward,
            cache_value_moves=True,
            cache_move_scope="all",
            cache_max_entries=32,
            cache_admission_policy="reuse-only",
        )
        self.assertEqual(run_always.transfer_bytes, 3072)
        self.assertEqual(run_always.transfer_count, 1)
        self.assertEqual(run_reuse_only.transfer_bytes, 4096)
        self.assertEqual(run_reuse_only.transfer_count, 2)
        self.assertEqual(model.reused_conditioning.to_calls, ["cuda:1", "cuda:1"])

    def test_forward_split_rejects_invalid_cache_admission_policy(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        with self.assertRaisesRegex(ValueError, "cache_admission_policy"):
            run_forward_split(
                model,
                scan,
                placement,
                model.forward,
                cache_admission_policy="invalid",
            )

    def test_forward_split_transfer_non_blocking_uses_tensor_to_non_blocking_flag(self) -> None:
        model = make_fake_reused_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        _, run_blocking = run_forward_split(
            model,
            scan,
            placement,
            model.forward,
            cache_value_moves=True,
            cache_move_scope="all",
            transfer_non_blocking=False,
        )
        self.assertEqual(run_blocking.transfer_bytes, 3072)
        self.assertEqual(model.reused_conditioning.to_non_blocking_calls, [False])

        model.reused_conditioning.to_calls = []
        model.reused_conditioning.to_non_blocking_calls = []
        _, run_non_blocking = run_forward_split(
            model,
            scan,
            placement,
            model.forward,
            cache_value_moves=True,
            cache_move_scope="all",
            transfer_non_blocking=True,
        )
        self.assertEqual(run_non_blocking.transfer_bytes, 3072)
        self.assertEqual(model.reused_conditioning.to_non_blocking_calls, [True])

    def test_forward_split_transfer_non_blocking_custom_mover_without_keyword_stays_compatible(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        moves: list[tuple[str, str]] = []

        def custom_move(value, device):
            moves.append((value.__class__.__name__, device))
            to = getattr(value, "to", None)
            return to(device) if callable(to) else value

        _, run = run_forward_split(
            model,
            scan,
            placement,
            model.forward,
            move_value=custom_move,
            cache_value_moves=False,
            transfer_non_blocking=True,
        )
        self.assertEqual(run.transfer_count, 1)
        self.assertEqual(moves, [("FakeTensor", "cuda:1")])

    def test_pipeline_split_groups_stages_and_overlaps_microbatches(self) -> None:
        model = make_fake_ltx_model_with_forward()
        for block in model._modules["transformer_blocks"]._modules.values():
            original_forward = block.forward

            def slow_forward(value, original_forward=original_forward):
                time.sleep(0.025)
                return original_forward(value)

            block.forward = slow_forward

        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        blocks = _runtime_blocks(model)

        stages = build_pipeline_stages(blocks, placement)
        self.assertEqual([stage.device for stage in stages], ["cuda:0", "cuda:1"])
        self.assertEqual([stage.block_indices for stage in stages], [[0, 1], [2, 3]])

        outputs, run = run_pipeline_split(
            blocks,
            placement,
            [
                FakeTensor([1, 16, 64], device="cuda:0"),
                FakeTensor([1, 16, 64], device="cuda:0"),
            ],
        )

        self.assertEqual(run.schema, "ggufusion.pipeline_split_run.v1")
        self.assertEqual(run.microbatch_count, 2)
        self.assertEqual(run.stage_count, 2)
        self.assertEqual(run.transfer_count, 2)
        self.assertEqual(run.transfer_bytes, 4096)
        self.assertEqual(run.output_devices, ["cuda:1", "cuda:1"])
        self.assertEqual([output.device for output in outputs], ["cuda:1", "cuda:1"])
        self.assertEqual(run.communication.planned_boundary_count, 1)
        self.assertEqual(run.communication.actual_transfer_count, 2)
        self.assertEqual(run.communication.unique_routes, ["cuda:0->cuda:1"])
        self.assertEqual(run.to_json()["communication"]["bounce_count"], 0)
        self.assertEqual(len(run.block_events), 8)
        self.assertEqual(len(run.to_json()["block_events"]), 8)
        self.assertEqual(
            {(event.microbatch_index, event.block_index) for event in run.block_events},
            {
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 0),
                (1, 1),
                (1, 2),
                (1, 3),
            },
        )
        self.assertTrue(all(event.elapsed_ms >= 0.0 for event in run.block_events))

        events = {(event.microbatch_index, event.stage_index): event for event in run.events}
        self.assertEqual(set(events), {(0, 0), (0, 1), (1, 0), (1, 1)})
        self.assertLess(events[(1, 0)].started_ms, events[(0, 1)].finished_ms)
        self.assertLess(events[(0, 1)].started_ms, events[(1, 0)].finished_ms)
        self.assertLess(run.elapsed_ms, sum(event.elapsed_ms for event in run.events) * 0.9)

    def test_pipeline_split_accepts_custom_block_runner_for_payloads(self) -> None:
        model = make_fake_kwargs_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )

        def runner(block, payload):
            output = block(payload["hidden"], conditioning=payload["conditioning"])
            return {
                "hidden": output,
                "conditioning": FakeTensor(
                    payload["conditioning"].shape,
                    dtype=payload["conditioning"].dtype,
                    device=output.device,
                ),
            }

        outputs, run = run_pipeline_split(
            _runtime_blocks(model),
            placement,
            [
                {
                    "hidden": FakeTensor([1, 16, 64], device="cuda:0"),
                    "conditioning": FakeTensor([1, 8, 64], device="cuda:0"),
                },
                {
                    "hidden": FakeTensor([1, 16, 64], device="cuda:0"),
                    "conditioning": FakeTensor([1, 8, 64], device="cuda:0"),
                },
            ],
            block_runner=runner,
        )

        self.assertEqual(run.microbatch_count, 2)
        self.assertEqual(run.stage_count, 2)
        self.assertEqual(run.transfer_count, 2)
        self.assertEqual(run.transfer_bytes, 6144)
        self.assertEqual(run.output_devices, ["cuda:1", "cuda:1"])
        self.assertEqual([output["hidden"].device for output in outputs], ["cuda:1", "cuda:1"])
        self.assertEqual([output["conditioning"].device for output in outputs], ["cuda:1", "cuda:1"])

    def test_pipeline_split_caches_reused_input_moves_across_microbatches(self) -> None:
        model = make_fake_ltx_model_with_forward()
        original_forwards = {}
        for name, block in model._modules["transformer_blocks"]._modules.items():
            original_forwards[name] = block.forward

            def identity_forward(value):
                return value

            block.forward = identity_forward
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        shared_input = CountingFakeTensor([1, 16, 64], device="cuda:0")
        try:
            _, run_cached = run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [shared_input, shared_input],
                cache_value_moves=True,
            )
            self.assertEqual(shared_input.to_calls, ["cuda:1"])
            self.assertEqual(run_cached.transfer_count, 1)
            self.assertEqual(run_cached.transfer_bytes, 2048)

            shared_input.to_calls = []
            _, run_no_cache = run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [shared_input, shared_input],
                cache_value_moves=False,
            )
            self.assertEqual(shared_input.to_calls, ["cuda:1", "cuda:1"])
            self.assertEqual(run_no_cache.transfer_count, 2)
            self.assertEqual(run_no_cache.transfer_bytes, 4096)
        finally:
            for name, block in model._modules["transformer_blocks"]._modules.items():
                block.forward = original_forwards[name]

    def test_pipeline_split_cache_max_entries_limits_cached_moves(self) -> None:
        model = make_fake_ltx_model_with_forward()
        original_forwards = {}
        for name, block in model._modules["transformer_blocks"]._modules.items():
            original_forwards[name] = block.forward

            def identity_forward(value):
                return value

            block.forward = identity_forward
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        shared_inputs = [CountingFakeTensor([1, 16, 64], device="cuda:0") for _ in range(2)]
        try:
            _, run_unlimited = run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [shared_inputs[0], shared_inputs[1], shared_inputs[0], shared_inputs[1]],
                cache_value_moves=True,
            )
            self.assertEqual(shared_inputs[0].to_calls, ["cuda:1"])
            self.assertEqual(shared_inputs[1].to_calls, ["cuda:1"])
            self.assertEqual(run_unlimited.transfer_bytes, 4096)

            for tensor in shared_inputs:
                tensor.to_calls = []
            _, run_limited = run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [shared_inputs[0], shared_inputs[1], shared_inputs[0], shared_inputs[1]],
                cache_value_moves=True,
                cache_max_entries=1,
            )
            self.assertEqual(shared_inputs[0].to_calls, ["cuda:1", "cuda:1"])
            self.assertEqual(shared_inputs[1].to_calls, ["cuda:1", "cuda:1"])
            self.assertEqual(run_limited.transfer_bytes, 8192)
        finally:
            for name, block in model._modules["transformer_blocks"]._modules.items():
                block.forward = original_forwards[name]

    def test_pipeline_split_rejects_non_positive_cache_max_entries(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        with self.assertRaisesRegex(ValueError, "cache_max_entries"):
            run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [FakeTensor([1, 16, 64], device="cuda:0")],
                cache_max_entries=0,
            )

    def test_pipeline_split_rejects_non_positive_max_inflight_microbatches(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        with self.assertRaisesRegex(ValueError, "max_inflight_microbatches"):
            run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [FakeTensor([1, 16, 64], device="cuda:0")],
                max_inflight_microbatches=0,
            )

    def test_pipeline_split_rejects_invalid_cache_admission_policy(self) -> None:
        model = make_fake_ltx_model_with_forward()
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        with self.assertRaisesRegex(ValueError, "cache_admission_policy"):
            run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [FakeTensor([1, 16, 64], device="cuda:0")],
                cache_admission_policy="bad",
            )

    def test_pipeline_split_transfer_non_blocking_uses_tensor_to_non_blocking_flag(self) -> None:
        model = make_fake_ltx_model_with_forward()
        original_forwards = {}
        for name, block in model._modules["transformer_blocks"]._modules.items():
            original_forwards[name] = block.forward

            def identity_forward(value):
                return value

            block.forward = identity_forward
        scan = scan_model_modules(model)
        placement = plan_blocks_capacity_balanced(
            blocks_from_module_scan(scan),
            simulated_topology(2, 64 * 1024 * 1024),
        )
        shared_input = CountingFakeTensor([1, 16, 64], device="cuda:0")
        try:
            _, run_blocking = run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [shared_input, shared_input],
                cache_value_moves=False,
                transfer_non_blocking=False,
            )
            self.assertEqual(run_blocking.transfer_count, 2)
            self.assertEqual(shared_input.to_non_blocking_calls, [False, False])

            shared_input.to_calls = []
            shared_input.to_non_blocking_calls = []
            _, run_non_blocking = run_pipeline_split(
                _runtime_blocks(model),
                placement,
                [shared_input, shared_input],
                cache_value_moves=False,
                transfer_non_blocking=True,
            )
            self.assertEqual(run_non_blocking.transfer_count, 2)
            self.assertEqual(shared_input.to_non_blocking_calls, [True, True])
        finally:
            for name, block in model._modules["transformer_blocks"]._modules.items():
                block.forward = original_forwards[name]


if __name__ == "__main__":
    unittest.main()
