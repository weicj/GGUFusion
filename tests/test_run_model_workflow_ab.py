from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from unittest import mock
import unittest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_model_workflow_ab.py"
SPEC = importlib.util.spec_from_file_location("run_model_workflow_ab", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
workflow_ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workflow_ab)


class WorkflowABPresetTests(unittest.TestCase):
    def test_critical_remote_script_files_include_hook_bridge(self) -> None:
        self.assertIn("ggufusion_comfy_hook_bridge.py", workflow_ab.CRITICAL_REMOTE_SCRIPT_FILES)
        self.assertIn("ltx_sulphur_comfy_sampler_probe.py", workflow_ab.CRITICAL_REMOTE_SCRIPT_FILES)

    def test_resolve_requested_port_base_offsets_default_by_gpu(self) -> None:
        self.assertEqual(
            workflow_ab.resolve_requested_port_base(19318, 2, port_base_explicit=False),
            19322,
        )

    def test_resolve_requested_port_base_preserves_explicit_value(self) -> None:
        self.assertEqual(
            workflow_ab.resolve_requested_port_base(20010, 2, port_base_explicit=True),
            20010,
        )

    def test_select_available_port_base_skips_busy_pair(self) -> None:
        seen: list[tuple[int, ...]] = []

        def fake_available(ports: tuple[int, ...]) -> bool:
            seen.append(ports)
            return ports == (19322, 19323)

        selected = workflow_ab.select_available_port_base(
            19318,
            ports_per_run=2,
            search_pairs=4,
            ports_available=fake_available,
        )

        self.assertEqual(selected, 19322)
        self.assertEqual(seen, [(19318, 19319), (19320, 19321), (19322, 19323)])

    def test_sync_remote_workspace_ignores_concurrent_pycache_delete_races(self) -> None:
        commands: list[list[str]] = []

        def fake_run_local_command(cmd: list[str]) -> None:
            commands.append(cmd)

        with mock.patch.object(workflow_ab, "run_local_command", side_effect=fake_run_local_command):
            workflow_ab.sync_remote_workspace("bench@worker.example", "/tmp/example/workspace")

        delete_cmd = commands[-1]
        self.assertEqual(delete_cmd[0], "ssh")
        self.assertIn("|| true", delete_cmd[-1])
        self.assertIn("-delete 2>/dev/null", delete_cmd[-1])

    def test_patch0_mixrt_auto_selects_original_runtime_from_non_align_lane(self) -> None:
        payload = {
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "remote_runtime_root": "/tmp/example/ggufusion-comfy-runtime-cu130-align-test",
        }

        with mock.patch.object(
            workflow_ab,
            "remote_glob_existing_dirs",
            return_value=["/tmp/example/ggufusion-comfy-runtime-cu130-base"],
        ) as glob_mock:
            messages = workflow_ab.maybe_apply_patch0_mixrt_runtime_overrides(
                payload,
                remote_host="bench@worker.example",
                shared_runtime_explicit=True,
                original_runtime_explicit=False,
                optimized_runtime_explicit=False,
            )

        self.assertEqual(
            payload["original_remote_runtime_root"],
            "/tmp/example/ggufusion-comfy-runtime-cu130-base",
        )
        self.assertNotIn("optimized_remote_runtime_root", payload)
        self.assertEqual(messages, ["patch0 original lane runtime auto-selected: /tmp/example/ggufusion-comfy-runtime-cu130-base"])
        glob_mock.assert_called_once_with(
            "bench@worker.example",
            workflow_ab.patch0_original_runtime_patterns(
                "/tmp/example/ggufusion-comfy-runtime-cu130-align-test"
            ),
            exclude_substrings=("align",),
        )

    def test_patch0_mixrt_keeps_explicit_original_runtime_root(self) -> None:
        payload = {
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "remote_runtime_root": "/tmp/example/ggufusion-comfy-runtime",
            "original_remote_runtime_root": "/custom/original-runtime",
        }

        with mock.patch.object(
            workflow_ab,
            "remote_glob_existing_dirs",
            return_value=["/tmp/example/ggufusion-comfy-runtime-cu130-align-test"],
        ) as glob_mock:
            messages = workflow_ab.maybe_apply_patch0_mixrt_runtime_overrides(
                payload,
                remote_host="bench@worker.example",
                shared_runtime_explicit=False,
                original_runtime_explicit=True,
                optimized_runtime_explicit=False,
            )

        self.assertEqual(payload["original_remote_runtime_root"], "/custom/original-runtime")
        self.assertEqual(
            payload["optimized_remote_runtime_root"],
            "/tmp/example/ggufusion-comfy-runtime-cu130-align-test",
        )
        self.assertEqual(messages, ["patch0 optimized lane runtime auto-selected: /tmp/example/ggufusion-comfy-runtime-cu130-align-test"])
        glob_mock.assert_called_once_with(
            "bench@worker.example",
            workflow_ab.patch0_optimized_runtime_patterns("/tmp/example/ggufusion-comfy-runtime"),
        )

    def test_patch0_mixrt_auto_selects_optimized_runtime_when_shared_runtime_not_explicit(self) -> None:
        payload = {
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "remote_runtime_root": "/tmp/example/ggufusion-comfy-runtime",
        }

        with mock.patch.object(
            workflow_ab,
            "remote_glob_existing_dirs",
            side_effect=[
                ["/tmp/example/ggufusion-comfy-runtime-cu130-base"],
                ["/tmp/example/ggufusion-comfy-runtime-cu130-align-test"],
            ],
        ) as glob_mock:
            messages = workflow_ab.maybe_apply_patch0_mixrt_runtime_overrides(
                payload,
                remote_host="bench@worker.example",
                shared_runtime_explicit=False,
                original_runtime_explicit=False,
                optimized_runtime_explicit=False,
            )

        self.assertEqual(
            payload["original_remote_runtime_root"],
            "/tmp/example/ggufusion-comfy-runtime-cu130-base",
        )
        self.assertEqual(
            payload["optimized_remote_runtime_root"],
            "/tmp/example/ggufusion-comfy-runtime-cu130-align-test",
        )
        self.assertEqual(
            messages,
            [
                "patch0 original lane runtime auto-selected: /tmp/example/ggufusion-comfy-runtime-cu130-base",
                "patch0 optimized lane runtime auto-selected: /tmp/example/ggufusion-comfy-runtime-cu130-align-test",
            ],
        )
        self.assertEqual(glob_mock.call_count, 2)

    def test_patch0_preset_sets_wan_to_patch_count_zero_lane(self) -> None:
        payload = {
            "family": "wan",
            "gpu": 0,
            "run_id": "wan_patch0",
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "disable_stable_optimized_bundle": False,
        }

        workflow_ab.apply_family_defaults(payload)
        workflow_ab.apply_optimization_preset(payload, workflow_ab.PATCH0_PRESET)
        workflow_ab.apply_runtime_defaults(payload)

        self.assertEqual(payload["between_prompts_memory_reset"], "off")
        self.assertEqual(payload["force_unet_dtype"], "float16")
        self.assertEqual(payload["wan_lora_strength"], 0.0)

    def test_patch0_preset_keeps_explicit_overrides(self) -> None:
        payload = {
            "family": "wan",
            "between_prompts_memory_reset": "free",
            "force_unet_dtype": "bfloat16",
            "wan_lora_strength": 0.35,
        }

        workflow_ab.apply_family_defaults(payload)
        workflow_ab.apply_optimization_preset(payload, workflow_ab.PATCH0_PRESET)
        workflow_ab.apply_runtime_defaults(payload)

        self.assertEqual(payload["between_prompts_memory_reset"], "free")
        self.assertEqual(payload["force_unet_dtype"], "bfloat16")
        self.assertEqual(payload["wan_lora_strength"], 0.35)

    def test_patch0_preset_does_not_inject_wan_lora_into_flux(self) -> None:
        payload = {"family": "flux"}

        workflow_ab.apply_family_defaults(payload)
        workflow_ab.apply_optimization_preset(payload, workflow_ab.PATCH0_PRESET)
        workflow_ab.apply_runtime_defaults(payload)

        self.assertEqual(payload["between_prompts_memory_reset"], "off")
        self.assertEqual(payload["force_unet_dtype"], "float16")
        self.assertNotIn("wan_lora_strength", payload)

    def test_build_optimization_contract_marks_patch0_payload_as_aligned(self) -> None:
        payload = {
            "family": "wan",
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "force_unet_dtype": "float16",
            "between_prompts_memory_reset": "off",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "wan_lora_strength": 0.0,
        }

        contract = workflow_ab.build_optimization_contract(payload)

        self.assertTrue(contract["active"])
        self.assertEqual(contract["payload_alignment"], "aligned")
        self.assertEqual(contract["expected_patch_path"], "patch0")
        self.assertEqual(
            contract["validated_remote_comfy_series"],
            workflow_ab.PATCH0_VALIDATED_COMFY_SERIES,
        )
        self.assertEqual(contract["optimized_lane_runtime_contract"]["comfy_vram_mode"], "auto")
        self.assertFalse(contract["deviations"])
        self.assertIn("optimized lane keeps between-prompts reset disabled", " ".join(contract["notes"]))
        self.assertIn("Wan reference lane falls back to unload+free", " ".join(contract["notes"]))

    def test_build_optimization_contract_surfaces_patch0_overrides(self) -> None:
        payload = {
            "family": "wan",
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "force_unet_dtype": "bfloat16",
            "between_prompts_memory_reset": "free",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "wan_lora_strength": 1.0,
        }

        contract = workflow_ab.build_optimization_contract(payload)

        self.assertTrue(contract["active"])
        self.assertEqual(contract["payload_alignment"], "overridden")
        self.assertEqual(contract["expected_patch_path"], "patched")
        self.assertEqual(
            {item["field"] for item in contract["deviations"]},
            {"force_unet_dtype", "between_prompts_memory_reset", "wan_lora_strength"},
        )

    def test_build_remote_program_uses_configurable_wan_lora_strength(self) -> None:
        payload = {
            "family": "wan",
            "gpu": 0,
            "run_id": "wan_remote",
            "optimization_preset": "ggufusion-core-fp16-patch0",
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "between_prompts_memory_reset": "off",
            "force_unet_dtype": "float16",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "steps": 4,
            "width": 320,
            "height": 320,
            "length": 17,
            "warmup_length": 17,
            "prompt": "prompt",
            "negative": "negative",
            "measured_prompt": "prompt2",
            "measured_negative": "negative2",
            "wan_lora_strength": 0.0,
            "disable_stable_optimized_bundle": False,
        }

        program = workflow_ab.build_remote_program(payload)

        self.assertIn('"strength_model": args.wan_lora_strength', program)
        self.assertIn('args.wan_lora_strength = float(PAYLOAD.get("wan_lora_strength", 1.0))', program)
        self.assertIn('args.lora_strength = args.wan_lora_strength', program)

    def test_build_remote_program_applies_patch0_runtime_contract_to_optimized_lane_only(self) -> None:
        payload = {
            "family": "wan",
            "gpu": 0,
            "run_id": "wan_patch0_contract",
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "between_prompts_memory_reset": "off",
            "force_unet_dtype": "float16",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "steps": 4,
            "width": 320,
            "height": 320,
            "length": 17,
            "warmup_length": 17,
            "prompt": "prompt",
            "negative": "negative",
            "measured_prompt": "prompt2",
            "measured_negative": "negative2",
            "wan_lora_strength": 0.0,
            "disable_stable_optimized_bundle": False,
        }

        program = workflow_ab.build_remote_program(payload)

        self.assertIn('args.optimization_preset = preset_name', program)
        self.assertIn(f"patch0_contract = preset_name == {workflow_ab.PATCH0_PRESET!r}", program)
        self.assertIn('def _apply_patch0_runtime_contract(optimized: bool) -> None:', program)
        self.assertIn('args.text_device = "ggufusion_cuda1"', program)
        self.assertIn('args.patched_cast_cache = False', program)
        self.assertIn("PRESET_CONTRACT = json.loads(", program)
        self.assertIn('def current_runtime_contract_snapshot(optimized: bool):', program)
        self.assertIn("def configure_lane_runtime(optimized: bool):", program)
        self.assertIn('result.setdefault("runtime_contract", configure_lane_runtime(optimized))', program)
        self.assertIn('result.setdefault("preset_contract", PRESET_CONTRACT)', program)
        self.assertIn('_apply_patch0_runtime_contract(optimized)', program)
        self.assertIn("def lane_host_lock(optimized: bool):", program)
        self.assertIn('lock_root / "wan_original_hostram.lock"', program)
        self.assertIn("with lane_host_lock(optimized):", program)
        self.assertIn('mod.apply_remote_path_overrides(override_args)', program)
        self.assertIn('reference_between_prompts_memory_reset = "unload+free"', program)
        self.assertIn(
            'optimized_between_prompts_memory_reset if optimized else reference_between_prompts_memory_reset',
            program,
        )
        self.assertNotIn('args.comfy_vram_mode = "gpu-only"', program)
        self.assertNotIn('_ggufusion_vae_device', program)

    def test_build_remote_program_can_override_remote_comfy_paths(self) -> None:
        payload = {
            "family": "flux",
            "gpu": 0,
            "run_id": "flux_remote_paths",
            "remote_host": "bench@worker.example",
            "remote_workspace": "/tmp/example/workspace",
            "optimization_preset": "none",
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "between_prompts_memory_reset": "auto",
            "force_unet_dtype": "float16",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "steps": 4,
            "width": 512,
            "height": 512,
            "length": 1,
            "warmup_length": 1,
            "prompt": "prompt",
            "negative": "negative",
            "measured_prompt": "prompt2",
            "measured_negative": "negative2",
            "remote_comfy_root": "/tmp/example/ComfyUI-0.27",
            "remote_runtime_root": "/tmp/example/ggufusion-comfy-runtime-0.27",
            "remote_artifacts_root": "/tmp/example/ggufusion-artifacts-0.27",
            "worker_python": "/tmp/example/ggufusion-comfy-runtime-0.27/.venv/bin/python",
            "original_remote_runtime_root": "/tmp/example/ggufusion-comfy-runtime-baseline",
            "optimized_remote_runtime_root": "/tmp/example/ggufusion-comfy-runtime-0.27",
            "original_worker_python": "/tmp/example/ggufusion-comfy-runtime-baseline/.venv/bin/python",
            "optimized_worker_python": "/tmp/example/ggufusion-comfy-runtime-0.27/.venv/bin/python",
            "disable_stable_optimized_bundle": False,
        }

        program = workflow_ab.build_remote_program(payload)

        self.assertIn("def _apply_remote_path_overrides():", program)
        self.assertLess(program.index("PAYLOAD = json.loads("), program.index('remote_workspace = str(PAYLOAD.get("remote_workspace")'))
        self.assertIn('remote_workspace = str(PAYLOAD.get("remote_workspace")', program)
        self.assertIn('sys.path.insert(0, str(Path(remote_workspace) / "scripts"))', program)
        self.assertIn("override_args = argparse.Namespace(", program)
        self.assertIn('remote_workspace=remote_workspace,', program)
        self.assertIn('mod.apply_remote_path_overrides(override_args)', program)
        self.assertIn('args.worker_python = lane_worker_python_text(False)', program)
        self.assertIn("def lane_runtime_root_text(optimized: bool) -> str:", program)
        self.assertIn("def lane_worker_python_text(optimized: bool) -> str:", program)
        self.assertIn("def resolve_local_worker_python_path(optimized: bool) -> str:", program)
        self.assertIn("def current_lane_runtime_binding(optimized: bool):", program)
        self.assertIn("def configure_lane_worker_runtime(optimized: bool):", program)
        self.assertIn('args._resolved_remote_worker_python = resolve_local_worker_python_path(False)', program)
        self.assertIn('args.worker_python = lane_worker_python_text(False)', program)
        self.assertIn('result.setdefault("lane_runtime", current_lane_runtime_binding(optimized))', program)
        self.assertIn('configure_lane_worker_runtime(optimized)', program)
        self.assertNotIn("mod.resolve_remote_worker_python(args.worker_python)", program)
        self.assertIn('PAYLOAD.get(lane_payload_key("worker_python", optimized))', program)
        self.assertIn('PAYLOAD.get(lane_payload_key("remote_runtime_root", optimized))', program)

    def test_build_remote_program_isolates_each_lane_via_child_launch(self) -> None:
        payload = {
            "family": "wan",
            "gpu": 0,
            "run_id": "wan_lane_isolation",
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "between_prompts_memory_reset": "off",
            "force_unet_dtype": "float16",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "steps": 4,
            "width": 320,
            "height": 320,
            "length": 17,
            "warmup_length": 17,
            "prompt": "prompt",
            "negative": "negative",
            "measured_prompt": "prompt2",
            "measured_negative": "negative2",
            "wan_lora_strength": 0.0,
            "disable_stable_optimized_bundle": False,
        }

        program = workflow_ab.build_remote_program(payload)

        self.assertIn("def run_lane_child(optimized: bool) -> int:", program)
        self.assertIn("def run_parent() -> int:", program)
        self.assertIn('"--lane", lane_slug(optimized)', program)
        self.assertIn('"systemd-run"', program)
        self.assertIn('"--unit"', program)
        self.assertIn('f"WorkingDirectory={remote_workspace}"', program)
        self.assertIn('mod.run_group(', program)
        self.assertIn('launcher = launch_lane(optimized)', program)
        self.assertIn('result = recover_lane_result(optimized, launcher)', program)

    def test_build_remote_program_recovers_group_progress_before_synth_failure(self) -> None:
        payload = {
            "family": "wan",
            "gpu": 0,
            "run_id": "wan_lane_recovery",
            "optimization_preset": workflow_ab.PATCH0_PRESET,
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "between_prompts_memory_reset": "off",
            "force_unet_dtype": "float16",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "steps": 4,
            "width": 320,
            "height": 320,
            "length": 17,
            "warmup_length": 17,
            "prompt": "prompt",
            "negative": "negative",
            "measured_prompt": "prompt2",
            "measured_negative": "negative2",
            "wan_lora_strength": 0.0,
            "disable_stable_optimized_bundle": False,
        }

        program = workflow_ab.build_remote_program(payload)

        self.assertIn('group_progress_path = current_lane_dir / "group_progress.json"', program)
        self.assertIn('result.setdefault("recovered_from", "result.json")', program)
        self.assertIn('"recovered_from": "group_progress.json"', program)
        self.assertIn('"recovered_from": "synthetic_failure"', program)
        self.assertIn('lane_errors = [', program)
        self.assertIn('(run_dir / "partial_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")', program)

    def test_build_parser_exposes_remote_version_selection(self) -> None:
        args = workflow_ab.build_parser().parse_args(
            [
                "--family",
                "flux",
                "--gpu",
                "0",
                "--run-id",
                "parser_paths",
                "--remote-host",
                "bench@worker.example",
                "--remote-workspace",
                "/tmp/example/workspace",
                "--remote-comfy-root",
                "/tmp/example/ComfyUI-0.27",
                "--remote-runtime-root",
                "/tmp/example/ggufusion-comfy-runtime-0.27",
                "--original-remote-runtime-root",
                "/tmp/example/ggufusion-comfy-runtime-baseline",
                "--optimized-remote-runtime-root",
                "/tmp/example/ggufusion-comfy-runtime-0.27",
                "--remote-artifacts-root",
                "/tmp/example/ggufusion-artifacts-0.27",
                "--worker-python",
                "/tmp/example/ggufusion-comfy-runtime-0.27/.venv/bin/python",
                "--original-worker-python",
                "/tmp/example/ggufusion-comfy-runtime-baseline/.venv/bin/python",
                "--optimized-worker-python",
                "/tmp/example/ggufusion-comfy-runtime-0.27/.venv/bin/python",
                "--remote-launch-mode",
                "systemd-run",
            ]
        )

        self.assertEqual(args.remote_host, "bench@worker.example")
        self.assertEqual(args.remote_workspace, "/tmp/example/workspace")
        self.assertEqual(args.remote_comfy_root, "/tmp/example/ComfyUI-0.27")
        self.assertEqual(args.remote_runtime_root, "/tmp/example/ggufusion-comfy-runtime-0.27")
        self.assertEqual(args.original_remote_runtime_root, "/tmp/example/ggufusion-comfy-runtime-baseline")
        self.assertEqual(args.optimized_remote_runtime_root, "/tmp/example/ggufusion-comfy-runtime-0.27")
        self.assertEqual(args.remote_artifacts_root, "/tmp/example/ggufusion-artifacts-0.27")
        self.assertEqual(
            args.worker_python,
            "/tmp/example/ggufusion-comfy-runtime-0.27/.venv/bin/python",
        )
        self.assertEqual(
            args.original_worker_python,
            "/tmp/example/ggufusion-comfy-runtime-baseline/.venv/bin/python",
        )
        self.assertEqual(
            args.optimized_worker_python,
            "/tmp/example/ggufusion-comfy-runtime-0.27/.venv/bin/python",
        )
        self.assertEqual(args.remote_launch_mode, "systemd-run")

    def test_build_parser_exposes_local_contract_introspection_flags(self) -> None:
        args = workflow_ab.build_parser().parse_args(
            [
                "--family",
                "flux",
                "--gpu",
                "0",
                "--run-id",
                "parser_dry_run",
                "--print-resolved-config",
                "--dry-run",
                "--require-preset-alignment",
            ]
        )

        self.assertTrue(args.print_resolved_config)
        self.assertTrue(args.dry_run)
        self.assertTrue(args.require_preset_alignment)

    def test_build_remote_program_entry_command_prefers_systemd_run_in_auto_mode(self) -> None:
        cmd = workflow_ab.build_remote_program_entry_command(
            "/tmp/example/workspace/.tmp/run.py",
            remote_workspace="/tmp/example/workspace",
            remote_launch_mode="auto",
            systemd_unit_name="ggufusion-workflow-ab-test",
        )

        self.assertIn("command -v systemd-run", cmd)
        self.assertIn("--unit ggufusion-workflow-ab-test", cmd)
        self.assertIn("--property WorkingDirectory=/tmp/example/workspace", cmd)
        self.assertIn("python3 /tmp/example/workspace/.tmp/run.py", cmd)

    def test_build_remote_program_entry_command_supports_direct_mode(self) -> None:
        cmd = workflow_ab.build_remote_program_entry_command(
            "/tmp/example/workspace/.tmp/run.py",
            remote_workspace="/tmp/example/workspace",
            remote_launch_mode="direct",
        )

        self.assertEqual(
            cmd,
            "cd /tmp/example/workspace && python3 /tmp/example/workspace/.tmp/run.py",
        )

    def test_sanitize_unit_component_normalizes_run_id(self) -> None:
        self.assertEqual(
            workflow_ab.sanitize_unit_component(" patch0/sm86 run "),
            "patch0-sm86-run",
        )

    def test_main_dry_run_does_not_sync_or_run_remote(self) -> None:
        argv = [
            "run_model_workflow_ab.py",
            "--family",
            "wan",
            "--gpu",
            "0",
            "--run-id",
            "dry_run_only",
            "--optimization-preset",
            workflow_ab.PATCH0_PRESET,
            "--dry-run",
        ]

        with mock.patch.object(workflow_ab.sys, "argv", argv), mock.patch.object(
            workflow_ab, "sync_remote_workspace"
        ) as sync_mock, mock.patch.object(workflow_ab, "run_remote_program") as run_mock, mock.patch(
            "sys.stdout", new_callable=io.StringIO
        ) as stdout:
            rc = workflow_ab.main()

        self.assertEqual(rc, 0)
        sync_mock.assert_not_called()
        run_mock.assert_not_called()
        self.assertIn('"preset_contract"', stdout.getvalue())

    def test_main_scopes_default_port_base_by_gpu_before_remote_run(self) -> None:
        argv = [
            "run_model_workflow_ab.py",
            "--family",
            "wan",
            "--gpu",
            "2",
            "--run-id",
            "gpu_scoped_ports",
            "--remote-host",
            "bench@worker.example",
        ]
        captured_payload: dict[str, object] = {}

        def fake_build_remote_program(payload: dict[str, object]) -> str:
            captured_payload.update(payload)
            return "print('ok')"

        with mock.patch.object(workflow_ab.sys, "argv", argv), mock.patch.object(
            workflow_ab, "build_remote_program", side_effect=fake_build_remote_program
        ), mock.patch.object(
            workflow_ab, "resolve_remote_port_base", return_value=19322
        ) as resolve_mock, mock.patch.object(
            workflow_ab, "sync_remote_workspace"
        ) as sync_mock, mock.patch.object(
            workflow_ab, "run_remote_program", return_value=0
        ) as run_mock:
            rc = workflow_ab.main()

        self.assertEqual(rc, 0)
        self.assertEqual(captured_payload["requested_port_base"], workflow_ab.DEFAULT_PORT_BASE)
        self.assertEqual(captured_payload["port_base"], 19322)
        self.assertEqual(captured_payload["port_base_explicit"], False)
        resolve_mock.assert_called_once_with(
            "bench@worker.example",
            19322,
            ports_per_run=workflow_ab.DEFAULT_PORTS_PER_RUN,
            search_pairs=workflow_ab.DEFAULT_REMOTE_PORT_SEARCH_PAIRS,
        )
        sync_mock.assert_called_once()
        run_mock.assert_called_once()

    def test_main_preserves_explicit_port_base(self) -> None:
        argv = [
            "run_model_workflow_ab.py",
            "--family",
            "wan",
            "--gpu",
            "2",
            "--run-id",
            "explicit_ports",
            "--remote-host",
            "bench@worker.example",
            "--port-base",
            "20010",
        ]
        captured_payload: dict[str, object] = {}

        def fake_build_remote_program(payload: dict[str, object]) -> str:
            captured_payload.update(payload)
            return "print('ok')"

        with mock.patch.object(workflow_ab.sys, "argv", argv), mock.patch.object(
            workflow_ab, "build_remote_program", side_effect=fake_build_remote_program
        ), mock.patch.object(
            workflow_ab, "resolve_remote_port_base", return_value=20010
        ) as resolve_mock, mock.patch.object(
            workflow_ab, "sync_remote_workspace"
        ), mock.patch.object(
            workflow_ab, "run_remote_program", return_value=0
        ):
            rc = workflow_ab.main()

        self.assertEqual(rc, 0)
        self.assertEqual(captured_payload["requested_port_base"], 20010)
        self.assertEqual(captured_payload["port_base"], 20010)
        self.assertEqual(captured_payload["port_base_explicit"], True)
        resolve_mock.assert_called_once_with(
            "bench@worker.example",
            20010,
            ports_per_run=workflow_ab.DEFAULT_PORTS_PER_RUN,
            search_pairs=workflow_ab.DEFAULT_REMOTE_PORT_SEARCH_PAIRS,
        )

    def test_format_contract_alignment_message_reports_patch0_drift(self) -> None:
        contract = workflow_ab.build_optimization_contract(
            {
                "family": "wan",
                "optimization_preset": workflow_ab.PATCH0_PRESET,
                "force_unet_dtype": "bfloat16",
                "between_prompts_memory_reset": "free",
                "dequant_dtype": "default",
                "patch_dtype": "default",
                "wan_lora_strength": 1.0,
            }
        )

        message = workflow_ab.format_contract_alignment_message(contract)

        self.assertIsNotNone(message)
        assert message is not None
        self.assertIn("drifted away", message)
        self.assertIn("force_unet_dtype", message)
        self.assertIn("wan_lora_strength", message)

    def test_main_require_preset_alignment_fails_before_remote_sync(self) -> None:
        argv = [
            "run_model_workflow_ab.py",
            "--family",
            "wan",
            "--gpu",
            "0",
            "--run-id",
            "patch0_alignment_guard",
            "--optimization-preset",
            workflow_ab.PATCH0_PRESET,
            "--force-unet-dtype",
            "bfloat16",
            "--require-preset-alignment",
        ]

        with mock.patch.object(workflow_ab.sys, "argv", argv), mock.patch.object(
            workflow_ab, "sync_remote_workspace"
        ) as sync_mock, mock.patch.object(workflow_ab, "run_remote_program") as run_mock, mock.patch(
            "sys.stderr", new_callable=io.StringIO
        ) as stderr:
            rc = workflow_ab.main()

        self.assertEqual(rc, 2)
        sync_mock.assert_not_called()
        run_mock.assert_not_called()
        self.assertIn("preset alignment error", stderr.getvalue())

    def test_configured_remote_host_requires_explicit_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "remote host is not configured"):
            workflow_ab.configured_remote_host("")

    def test_build_parser_exposes_patched_cast_cache_profile_knobs(self) -> None:
        args = workflow_ab.build_parser().parse_args(
            [
                "--family",
                "wan",
                "--gpu",
                "0",
                "--run-id",
                "wan_profile",
                "--patched-cast-cache-admission-policy",
                "profile",
                "--patched-cast-cache-admission-score",
                "cast-ms-per-byte",
                "--patched-cast-cache-max-bytes-per-device",
                "4294967296",
                "--patched-cast-cache-max-tensor-bytes",
                "67108864",
                "--patched-cast-cache-top-entries",
                "32",
                "--patched-cast-cache-min-cast-ms-per-mib",
                "8.5",
                "--patched-cast-cache-target-cast-ms-coverage",
                "0.85",
                "--patched-cast-cache-auto-budget",
                "--patched-cast-cache-auto-budget-reserve-bytes",
                "2147483648",
                "--patched-cast-cache-auto-budget-max-extra-bytes-per-device",
                "1073741824",
                "--patched-cast-cache-runtime-reserve-bytes",
                "536870912",
            ]
        )

        self.assertEqual(args.patched_cast_cache_admission_policy, "profile")
        self.assertEqual(args.patched_cast_cache_admission_score, "cast-ms-per-byte")
        self.assertEqual(args.patched_cast_cache_max_bytes_per_device, 4294967296)
        self.assertEqual(args.patched_cast_cache_max_tensor_bytes, 67108864)
        self.assertEqual(args.patched_cast_cache_top_entries, 32)
        self.assertEqual(args.patched_cast_cache_min_cast_ms_per_mib, 8.5)
        self.assertEqual(args.patched_cast_cache_target_cast_ms_coverage, 0.85)
        self.assertTrue(args.patched_cast_cache_auto_budget)
        self.assertEqual(args.patched_cast_cache_auto_budget_reserve_bytes, 2147483648)
        self.assertEqual(args.patched_cast_cache_auto_budget_max_extra_bytes_per_device, 1073741824)
        self.assertEqual(args.patched_cast_cache_runtime_reserve_bytes, 536870912)

    def test_build_parser_exposes_patched_lora_bypass_knobs(self) -> None:
        args = workflow_ab.build_parser().parse_args(
            [
                "--family",
                "wan",
                "--gpu",
                "0",
                "--run-id",
                "wan_dense_bypass",
                "--patched-lora-bypass-linear",
                "--patched-lora-bypass-direct-base",
                "--patched-lora-bypass-linear-top-entries",
                "12",
                "--patched-lora-bypass-delta-mode",
                "dense",
                "--patched-lora-bypass-direct-base-rows-per-block",
                "8",
                "--patched-lora-bypass-direct-base-dequant-mode",
                "float",
            ]
        )

        self.assertTrue(args.patched_lora_bypass_linear)
        self.assertTrue(args.patched_lora_bypass_direct_base)
        self.assertEqual(args.patched_lora_bypass_linear_top_entries, 12)
        self.assertEqual(args.patched_lora_bypass_delta_mode, "dense")
        self.assertEqual(args.patched_lora_bypass_direct_base_rows_per_block, 8)
        self.assertEqual(args.patched_lora_bypass_direct_base_dequant_mode, "float")

    def test_build_remote_program_propagates_patched_cast_cache_profile_knobs(self) -> None:
        payload = {
            "family": "wan",
            "gpu": 0,
            "run_id": "wan_profile_remote",
            "optimization_preset": "none",
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "between_prompts_memory_reset": "auto",
            "force_unet_dtype": "float16",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "steps": 4,
            "width": 320,
            "height": 320,
            "length": 17,
            "warmup_length": 17,
            "prompt": "prompt",
            "negative": "negative",
            "measured_prompt": "prompt2",
            "measured_negative": "negative2",
            "wan_lora_strength": 1.0,
            "disable_stable_optimized_bundle": False,
            "patched_cast_cache_admission_policy": "profile",
            "patched_cast_cache_admission_score": "cast-ms-per-byte",
            "patched_cast_cache_max_bytes_per_device": 4294967296,
            "patched_cast_cache_max_tensor_bytes": 67108864,
            "patched_cast_cache_top_entries": 32,
            "patched_cast_cache_min_cast_ms_per_mib": 8.5,
            "patched_cast_cache_target_cast_ms_coverage": 0.85,
            "patched_cast_cache_auto_budget": True,
            "patched_cast_cache_auto_budget_reserve_bytes": 2147483648,
            "patched_cast_cache_auto_budget_max_extra_bytes_per_device": 1073741824,
            "patched_cast_cache_runtime_reserve_bytes": 536870912,
        }

        program = workflow_ab.build_remote_program(payload)

        self.assertIn('args.patched_cast_cache_admission_policy = str(', program)
        self.assertIn('args.patched_cast_cache_admission_score = str(', program)
        self.assertIn('args.patched_cast_cache_max_bytes_per_device = int(', program)
        self.assertIn('args.patched_cast_cache_max_tensor_bytes = PAYLOAD.get("patched_cast_cache_max_tensor_bytes")', program)
        self.assertIn('args.patched_cast_cache_top_entries = int(', program)
        self.assertIn('args.patched_cast_cache_min_cast_ms_per_mib = PAYLOAD.get("patched_cast_cache_min_cast_ms_per_mib")', program)
        self.assertIn(
            'args.patched_cast_cache_target_cast_ms_coverage = PAYLOAD.get("patched_cast_cache_target_cast_ms_coverage")',
            program,
        )
        self.assertIn('args.patched_cast_cache_auto_budget = bool(PAYLOAD.get("patched_cast_cache_auto_budget", False))', program)
        self.assertIn('args.patched_cast_cache_auto_budget_reserve_bytes = int(', program)
        self.assertIn(
            'args.patched_cast_cache_auto_budget_max_extra_bytes_per_device = PAYLOAD.get(',
            program,
        )
        self.assertIn('args.patched_cast_cache_runtime_reserve_bytes = int(', program)

    def test_build_remote_program_propagates_patched_lora_bypass_knobs(self) -> None:
        payload = {
            "family": "wan",
            "gpu": 0,
            "run_id": "wan_dense_bypass_remote",
            "optimization_preset": "none",
            "port_base": 19318,
            "monitor_interval": 0.5,
            "worker_timeout": 600.0,
            "prompt_timeout": 3600.0,
            "seed": 3401,
            "cfg": 1.0,
            "between_prompts_memory_reset": "auto",
            "force_unet_dtype": "float16",
            "dequant_dtype": "default",
            "patch_dtype": "default",
            "steps": 4,
            "width": 320,
            "height": 320,
            "length": 17,
            "warmup_length": 17,
            "prompt": "prompt",
            "negative": "negative",
            "measured_prompt": "prompt2",
            "measured_negative": "negative2",
            "wan_lora_strength": 1.0,
            "disable_stable_optimized_bundle": False,
            "patched_lora_bypass_linear": True,
            "patched_lora_bypass_direct_base": True,
            "patched_lora_bypass_linear_top_entries": 12,
            "patched_lora_bypass_delta_mode": "dense",
            "patched_lora_bypass_direct_base_rows_per_block": 8,
            "patched_lora_bypass_direct_base_dequant_mode": "float",
        }

        program = workflow_ab.build_remote_program(payload)

        self.assertIn('args.patched_lora_bypass_linear = bool(PAYLOAD.get("patched_lora_bypass_linear", False))', program)
        self.assertIn('args.patched_lora_bypass_direct_base = bool(PAYLOAD.get("patched_lora_bypass_direct_base", False))', program)
        self.assertIn('args.patched_lora_bypass_linear_top_entries = int(PAYLOAD.get("patched_lora_bypass_linear_top_entries", 20))', program)
        self.assertIn('args.patched_lora_bypass_delta_mode = str(PAYLOAD.get("patched_lora_bypass_delta_mode", "factorized"))', program)
        self.assertIn('args.patched_lora_bypass_direct_base_rows_per_block = int(', program)
        self.assertIn('args.patched_lora_bypass_direct_base_dequant_mode = str(', program)


if __name__ == "__main__":
    unittest.main()
