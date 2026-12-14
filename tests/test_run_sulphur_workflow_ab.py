from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import urllib.error
from unittest import mock
import unittest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_sulphur_workflow_ab.py"
SPEC = importlib.util.spec_from_file_location("run_sulphur_workflow_ab", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
sulphur_ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sulphur_ab)


class SulphurWorkflowABRemotePathTests(unittest.TestCase):
    def test_gpu0_service_is_untouched_without_configuration(self) -> None:
        with mock.patch.dict("os.environ", {"GGUFUSION_GPU0_CONFLICT_SERVICE": ""}), mock.patch.object(
            sulphur_ab, "inspect_systemd_unit"
        ) as inspect_unit:
            self.assertEqual(
                sulphur_ab.stop_gpu0_conflict_service(),
                {"stopped": False, "reason": "unit_not_configured"},
            )
        inspect_unit.assert_not_called()

    def test_sync_to_remote_includes_hook_bridge(self) -> None:
        with mock.patch.object(sulphur_ab, "sync_remote_workspace_sources") as sync_mock:
            sulphur_ab.sync_to_remote()

        sync_mock.assert_called_once_with(
            "run_sulphur_workflow_ab.py",
            "ltx_sulphur_comfy_sampler_probe.py",
            "ggufusion_comfy_hook_bridge.py",
        )

    def test_worker_python_globs_follow_configured_runtime_root(self) -> None:
        self.assertIn(
            f"{sulphur_ab.DEFAULT_REMOTE_RUNTIME_ROOT}/.venv/bin/python",
            sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
        )
        self.assertIn(
            f"{Path(sulphur_ab.DEFAULT_REMOTE_RUNTIME_ROOT).parent}/{Path(sulphur_ab.DEFAULT_REMOTE_RUNTIME_ROOT).name}-*/.venv/bin/python",
            sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
        )
        self.assertIn(
            f"{sulphur_ab.DEFAULT_REMOTE_COMFY_ROOT}/.venv/bin/python",
            sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
        )

    def test_build_parser_exposes_remote_path_overrides(self) -> None:
        args = sulphur_ab.build_parser().parse_args(
            [
                "--remote-host",
                "bench@worker.example",
                "--remote-workspace",
                "/tmp/example/workspace",
                "--remote-comfy-root",
                "/tmp/example/ComfyUI-0.27.0",
                "--remote-runtime-root",
                "/tmp/example/ggufusion-comfy-runtime-cu130-base",
                "--remote-artifacts-root",
                "/tmp/example/ggufusion-artifacts-0.27.0",
                "--worker-python",
                "/tmp/example/ggufusion-comfy-runtime-cu130-base/.venv/bin/python",
            ]
        )

        self.assertEqual(args.remote_host, "bench@worker.example")
        self.assertEqual(args.remote_workspace, "/tmp/example/workspace")
        self.assertEqual(args.remote_comfy_root, "/tmp/example/ComfyUI-0.27.0")
        self.assertEqual(args.remote_runtime_root, "/tmp/example/ggufusion-comfy-runtime-cu130-base")
        self.assertEqual(args.remote_artifacts_root, "/tmp/example/ggufusion-artifacts-0.27.0")
        self.assertEqual(
            args.worker_python,
            "/tmp/example/ggufusion-comfy-runtime-cu130-base/.venv/bin/python",
        )

    def test_apply_remote_path_overrides_rebinds_runtime_paths(self) -> None:
        args = sulphur_ab.build_parser().parse_args(
            [
                "--remote-host",
                "bench@worker.example",
                "--remote-workspace",
                "/tmp/example/workspace",
                "--remote-comfy-root",
                "/tmp/example/ComfyUI-0.27.0",
                "--remote-runtime-root",
                "/tmp/example/ggufusion-comfy-runtime-cu130-base",
                "--remote-artifacts-root",
                "/tmp/example/ggufusion-artifacts-0.27.0",
            ]
        )

        original = {
            "REMOTE_HOST": sulphur_ab.REMOTE_HOST,
            "REMOTE_WORKSPACE": sulphur_ab.REMOTE_WORKSPACE,
            "REMOTE_SCRIPT": sulphur_ab.REMOTE_SCRIPT,
            "REMOTE_COMFY_ROOT": sulphur_ab.REMOTE_COMFY_ROOT,
            "REMOTE_ARTIFACTS": sulphur_ab.REMOTE_ARTIFACTS,
            "OUTPUT_DIR": sulphur_ab.OUTPUT_DIR,
            "LEGACY_REMOTE_WORKER_PYTHON": sulphur_ab.LEGACY_REMOTE_WORKER_PYTHON,
            "REMOTE_STABLE_WORKER_RUNTIME_ROOT": sulphur_ab.REMOTE_STABLE_WORKER_RUNTIME_ROOT,
            "REMOTE_STABLE_WORKER_PYTHON": sulphur_ab.REMOTE_STABLE_WORKER_PYTHON,
            "REMOTE_WORKER_RUNTIME_MANIFEST": sulphur_ab.REMOTE_WORKER_RUNTIME_MANIFEST,
            "REMOTE_WORKER_RUNTIME_REQUIREMENTS": sulphur_ab.REMOTE_WORKER_RUNTIME_REQUIREMENTS,
            "REMOTE_WORKER_PYTHON_GLOBS": sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
        }
        try:
            sulphur_ab.apply_remote_path_overrides(args)

            self.assertEqual(sulphur_ab.REMOTE_HOST, "bench@worker.example")
            self.assertEqual(str(sulphur_ab.REMOTE_WORKSPACE), "/tmp/example/workspace")
            self.assertEqual(str(sulphur_ab.REMOTE_SCRIPT), "/tmp/example/workspace/scripts/run_sulphur_workflow_ab.py")
            self.assertEqual(str(sulphur_ab.REMOTE_COMFY_ROOT), "/tmp/example/ComfyUI-0.27.0")
            self.assertEqual(str(sulphur_ab.REMOTE_ARTIFACTS), "/tmp/example/ggufusion-artifacts-0.27.0")
            self.assertEqual(str(sulphur_ab.OUTPUT_DIR), "/tmp/example/ComfyUI-0.27.0/output")
            self.assertEqual(
                str(sulphur_ab.LEGACY_REMOTE_WORKER_PYTHON),
                "/tmp/example/ComfyUI-0.27.0/.venv/bin/python",
            )
            self.assertEqual(
                str(sulphur_ab.REMOTE_STABLE_WORKER_RUNTIME_ROOT),
                "/tmp/example/ggufusion-comfy-runtime-cu130-base",
            )
            self.assertEqual(
                str(sulphur_ab.REMOTE_STABLE_WORKER_PYTHON),
                "/tmp/example/ggufusion-comfy-runtime-cu130-base/.venv/bin/python",
            )
            self.assertEqual(
                str(sulphur_ab.REMOTE_WORKER_RUNTIME_MANIFEST),
                "/tmp/example/ggufusion-comfy-runtime-cu130-base/ggufusion_comfy_runtime_manifest.json",
            )
            self.assertEqual(
                str(sulphur_ab.REMOTE_WORKER_RUNTIME_REQUIREMENTS),
                "/tmp/example/ComfyUI-0.27.0/requirements.txt",
            )
            self.assertIn(
                "/tmp/example/ggufusion-comfy-runtime-cu130-base/.venv/bin/python",
                sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
            )
            self.assertIn(
                "/tmp/example/ggufusion-comfy-runtime-cu130-base-*/.venv/bin/python",
                sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
            )
            self.assertIn(
                "/tmp/example/ComfyUI-0.27.0/.venv/bin/python",
                sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
            )
        finally:
            for key, value in original.items():
                setattr(sulphur_ab, key, value)

    def test_apply_remote_path_overrides_rebuilds_worker_globs_from_latest_paths(self) -> None:
        original = {
            "REMOTE_HOST": sulphur_ab.REMOTE_HOST,
            "REMOTE_WORKSPACE": sulphur_ab.REMOTE_WORKSPACE,
            "REMOTE_SCRIPT": sulphur_ab.REMOTE_SCRIPT,
            "REMOTE_COMFY_ROOT": sulphur_ab.REMOTE_COMFY_ROOT,
            "REMOTE_ARTIFACTS": sulphur_ab.REMOTE_ARTIFACTS,
            "OUTPUT_DIR": sulphur_ab.OUTPUT_DIR,
            "LEGACY_REMOTE_WORKER_PYTHON": sulphur_ab.LEGACY_REMOTE_WORKER_PYTHON,
            "REMOTE_STABLE_WORKER_RUNTIME_ROOT": sulphur_ab.REMOTE_STABLE_WORKER_RUNTIME_ROOT,
            "REMOTE_STABLE_WORKER_PYTHON": sulphur_ab.REMOTE_STABLE_WORKER_PYTHON,
            "REMOTE_WORKER_RUNTIME_MANIFEST": sulphur_ab.REMOTE_WORKER_RUNTIME_MANIFEST,
            "REMOTE_WORKER_RUNTIME_REQUIREMENTS": sulphur_ab.REMOTE_WORKER_RUNTIME_REQUIREMENTS,
            "REMOTE_WORKER_PYTHON_GLOBS": sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS,
        }
        try:
            first = sulphur_ab.build_parser().parse_args(
                [
                    "--remote-runtime-root",
                    "/runtime/a",
                    "--remote-comfy-root",
                    "/comfy/a",
                ]
            )
            second = sulphur_ab.build_parser().parse_args(
                [
                    "--remote-runtime-root",
                    "/runtime/b",
                    "--remote-comfy-root",
                    "/comfy/b",
                ]
            )
            sulphur_ab.apply_remote_path_overrides(first)
            sulphur_ab.apply_remote_path_overrides(second)

            self.assertIn("/runtime/b/.venv/bin/python", sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS)
            self.assertIn("/runtime/b-*/.venv/bin/python", sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS)
            self.assertIn("/comfy/b/.venv/bin/python", sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS)
            self.assertNotIn("/runtime/a/.venv/bin/python", sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS)
            self.assertNotIn("/comfy/a/.venv/bin/python", sulphur_ab.REMOTE_WORKER_PYTHON_GLOBS)
        finally:
            for key, value in original.items():
                setattr(sulphur_ab, key, value)


class SulphurWorkflowABPresetTests(unittest.TestCase):
    def test_patch0_preset_defaults_disable_lora_and_prompt_reset(self) -> None:
        argv = ["--optimization-preset", "ggufusion-core-fp16-patch0"]
        args = sulphur_ab.build_parser().parse_args(argv)

        sulphur_ab.apply_preset_defaults(args, argv)

        self.assertEqual(args.force_unet_dtype, "float16")
        self.assertEqual(args.lora_strength, 0.0)
        self.assertEqual(args.between_prompts_memory_reset, "off")
        self.assertEqual(args.remote_low_ram_vram_policy, "off")
        self.assertEqual(args.remote_low_ram_text_device_policy, "off")
        self.assertEqual(args.remote_low_ram_vae_device_policy, "off")
        self.assertEqual(args.remote_low_ram_unet_dtype_policy, "off")
        self.assertFalse(args.ltx_execution_graph_dynamic)

    def test_patch0_preset_preserves_explicit_prompt_reset_policy(self) -> None:
        argv = [
            "--optimization-preset",
            "ggufusion-core-fp16-patch0",
            "--between-prompts-memory-reset",
            "unload+free",
        ]
        args = sulphur_ab.build_parser().parse_args(argv)

        sulphur_ab.apply_preset_defaults(args, argv)

        self.assertEqual(args.between_prompts_memory_reset, "unload+free")
        self.assertEqual(args.lora_strength, 0.0)

    def test_patch0_preset_preserves_explicit_low_ram_policy_overrides(self) -> None:
        argv = [
            "--optimization-preset",
            "ggufusion-core-fp16-patch0",
            "--remote-low-ram-vram-policy",
            "gpu-only",
            "--remote-low-ram-text-device-policy",
            "auto",
        ]
        args = sulphur_ab.build_parser().parse_args(argv)

        sulphur_ab.apply_preset_defaults(args, argv)

        self.assertEqual(args.remote_low_ram_vram_policy, "gpu-only")
        self.assertEqual(args.remote_low_ram_text_device_policy, "auto")

    def test_apply_patch0_runtime_contract_routes_text_to_same_arch_sibling(self) -> None:
        argv = [
            "--optimization-preset",
            "ggufusion-core-fp16-patch0",
            "--cuda-arch-overrides",
            "0:8.6,1:8.6",
        ]
        args = sulphur_ab.build_parser().parse_args(argv)

        sulphur_ab.apply_preset_defaults(args, argv)
        args.patched_cast_cache = True

        restore = sulphur_ab.apply_patch0_runtime_contract(
            args,
            gpu=0,
            optimized=True,
            provided_options=set(),
        )
        try:
            self.assertEqual(args.comfy_vram_mode, "auto")
            self.assertEqual(args.text_device, "ggufusion_cuda1")
            self.assertEqual(args.text_encoder_physical_gpu, 1)
            self.assertFalse(args.patched_cast_cache)
            snapshot = sulphur_ab.current_runtime_contract_snapshot(args, gpu=0, optimized=True)
            self.assertTrue(snapshot["optimization_preset_active"])
        finally:
            sulphur_ab._restore_runtime_contract_state(args, restore)

        self.assertEqual(args.text_device, "default")
        self.assertEqual(args.text_encoder_physical_gpu, 1)

    def test_apply_patch0_runtime_contract_preserves_explicit_text_device(self) -> None:
        args = sulphur_ab.build_parser().parse_args(
            [
                "--optimization-preset",
                "ggufusion-core-fp16-patch0",
                "--text-device",
                "cpu",
            ]
        )
        argv = [
            "--optimization-preset",
            "ggufusion-core-fp16-patch0",
            "--text-device",
            "cpu",
        ]

        sulphur_ab.apply_preset_defaults(args, argv)
        sulphur_ab.apply_patch0_runtime_contract(
            args,
            gpu=2,
            optimized=True,
            provided_options={"--text-device"},
        )

        self.assertEqual(args.text_device, "cpu")

    def test_parser_exposes_patched_lora_bypass_delta_mode(self) -> None:
        args = sulphur_ab.build_parser().parse_args(
            [
                "--patched-lora-bypass-linear",
                "--patched-lora-bypass-delta-mode",
                "dense",
            ]
        )

        self.assertTrue(args.patched_lora_bypass_linear)
        self.assertEqual(args.patched_lora_bypass_delta_mode, "dense")

    def test_resident_clip_release_policy_promotes_patched_lora_bypass_on_low_vram_same_device_text(self) -> None:
        args = sulphur_ab.build_parser().parse_args(
            [
                "--resident-gguf-guard",
                "--patched-lora-bypass-linear",
                "--patched-lora-bypass-direct-base",
            ]
        )

        with mock.patch.object(sulphur_ab, "worker_gpu_total_mib", return_value=16384):
            policy = sulphur_ab.resolve_resident_clip_release_policy(args, gpu=0, optimized=True)

        self.assertEqual(policy["effective_mode"], "partial")
        self.assertEqual(policy["effective_target_free_mib"], 2560.0)
        self.assertTrue(policy["auto_promoted_for_low_vram_patched_lora_bypass"])
        self.assertEqual(policy["reason"], "low_vram_same_device_text_patched_lora_bypass")

    def test_resident_clip_release_policy_keeps_oom_only_for_sibling_text_device(self) -> None:
        args = sulphur_ab.build_parser().parse_args(["--resident-gguf-guard", "--patched-lora-bypass-linear"])
        args.text_device = "ggufusion_cuda1"

        with mock.patch.object(sulphur_ab, "worker_gpu_total_mib", return_value=16384):
            policy = sulphur_ab.resolve_resident_clip_release_policy(args, gpu=0, optimized=True)

        self.assertEqual(policy["effective_mode"], "oom-only")
        self.assertEqual(policy["reason"], "sibling_text_device")

    def test_summarize_gguf_patch_path_inferrs_patch0_from_contract_and_zero_lora_strength(self) -> None:
        result = {
            "params": {
                "optimization_preset": sulphur_ab.PRESET_CORE_FP16_PATCH0,
                "lora_strength": 0.0,
            }
        }

        summary = sulphur_ab.summarize_gguf_patch_path(result)

        self.assertEqual(summary["classification"], "patch0")
        self.assertEqual(summary["contract_status"], "met")
        self.assertTrue(summary["inferred_from_contract"])
        self.assertIn("params.lora_strength", summary["sources"])

    def test_summarize_gguf_patch_path_does_not_infer_patch0_when_lora_strength_nonzero(self) -> None:
        result = {
            "params": {
                "optimization_preset": sulphur_ab.PRESET_CORE_FP16_PATCH0,
                "lora_strength": 0.5,
            }
        }

        summary = sulphur_ab.summarize_gguf_patch_path(result)

        self.assertEqual(summary["classification"], "unknown")
        self.assertEqual(summary["contract_status"], "unknown")
        self.assertFalse(summary["inferred_from_contract"])

    def test_format_gguf_patch_path_summary_marks_contract_inference(self) -> None:
        summary = sulphur_ab.summarize_gguf_patch_path(
            {
                "params": {
                    "optimization_preset": sulphur_ab.PRESET_CORE_FP16_PATCH0,
                    "lora_strength": 0.0,
                }
            }
        )

        text = sulphur_ab.format_gguf_patch_path_summary(summary)

        self.assertIn("patch0", text)
        self.assertIn("inferred=contract", text)
        self.assertIn("contract=met", text)


class SulphurWorkflowABHistoryTests(unittest.TestCase):
    def test_queue_prompt_omits_history_payload_on_success(self) -> None:
        history = {
            "prompt-1": {
                "status": {
                    "status_str": "success",
                    "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 1600}]],
                }
            }
        }
        with mock.patch.object(sulphur_ab, "request_json", side_effect=[{"prompt_id": "prompt-1"}, history]):
            result = sulphur_ab.queue_prompt(
                "http://127.0.0.1:8188",
                {"1": {"class_type": "Dummy"}},
                "client-1",
                1.0,
            )

        self.assertEqual(result["prompt_id"], "prompt-1")
        self.assertEqual(result["execution_sec"], 0.6)
        self.assertNotIn("history", result)

    def test_delete_worker_history_prefers_legacy_history_endpoint(self) -> None:
        with mock.patch.object(sulphur_ab, "request_json", return_value=None) as request_mock:
            result = sulphur_ab.delete_worker_history("http://127.0.0.1:8188", prompt_id="prompt-1")

        request_mock.assert_called_once_with(
            "http://127.0.0.1:8188",
            "POST",
            "/history",
            payload={"delete": ["prompt-1"]},
            timeout=30.0,
        )
        self.assertEqual(result["endpoint"], "/history")
        self.assertEqual(result["delete_prompt_ids"], ["prompt-1"])

    def test_delete_worker_history_falls_back_to_api_history_on_404(self) -> None:
        legacy_missing = urllib.error.HTTPError(
            url="http://127.0.0.1:8188/history",
            code=404,
            msg="not found",
            hdrs=None,
            fp=None,
        )
        with mock.patch.object(sulphur_ab, "request_json", side_effect=[legacy_missing, None]) as request_mock:
            result = sulphur_ab.delete_worker_history("http://127.0.0.1:8188", prompt_id="prompt-1")

        self.assertEqual(request_mock.call_count, 2)
        self.assertEqual(result["endpoint"], "/api/history")
        self.assertEqual(result["attempted_endpoints"], ["/history", "/api/history"])

    def test_run_group_cleans_prompt_history_between_warmup_and_measured(self) -> None:
        args = sulphur_ab.build_parser().parse_args([])
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        prompt_result_warmup = {
            "prompt_id": "warmup-prompt",
            "elapsed_sec": 1.0,
            "execution_sec": 0.8,
            "start_ms": 10,
            "end_ms": 20,
        }
        prompt_result_measured = {
            "prompt_id": "measured-prompt",
            "elapsed_sec": 1.2,
            "execution_sec": 0.9,
            "start_ms": 30,
            "end_ms": 40,
        }
        cleanup_events = [
            {"endpoint": "/history", "delete_prompt_ids": ["warmup-prompt"]},
            {"endpoint": "/history", "delete_prompt_ids": ["measured-prompt"]},
        ]
        progress = None
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            with (
                mock.patch.object(sulphur_ab, "apply_patch0_runtime_contract", return_value={}),
                mock.patch.object(sulphur_ab, "_restore_runtime_contract_state"),
                mock.patch.object(
                    sulphur_ab,
                    "resolve_between_prompts_memory_reset_policy",
                    return_value={"applied": False, "effective_policy": "off"},
                ),
                mock.patch.object(sulphur_ab, "resolve_worker_force_unet_dtype", return_value={}),
                mock.patch.object(sulphur_ab, "resolve_resident_clip_release_policy", return_value={}),
                mock.patch.object(sulphur_ab, "current_runtime_contract_snapshot", return_value={}),
                mock.patch.object(sulphur_ab, "start_worker", return_value=fake_proc),
                mock.patch.object(sulphur_ab, "wait_server"),
                mock.patch.object(
                    sulphur_ab,
                    "make_prompt",
                    side_effect=[
                        ({"warmup": True}, "warmup_prefix", {"effective_width": 320, "effective_height": 320, "requested_width": 320, "requested_height": 320, "alignment": 1, "adjusted": False}),
                        ({"measured": True}, "measured_prefix", {"effective_width": 320, "effective_height": 320, "requested_width": 320, "requested_height": 320, "alignment": 1, "adjusted": False}),
                    ],
                ),
                mock.patch.object(
                    sulphur_ab,
                    "queue_prompt_with_partial",
                    side_effect=[prompt_result_warmup, prompt_result_measured],
                ),
                mock.patch.object(sulphur_ab, "delete_worker_history", side_effect=cleanup_events) as cleanup_mock,
                mock.patch.object(sulphur_ab, "wait_worker_idle"),
                mock.patch.object(sulphur_ab, "stop_worker"),
                mock.patch.object(sulphur_ab, "collect_output_sanity", return_value={}),
                mock.patch.object(sulphur_ab, "summarize_gguf_patch_path", return_value={"classification": "patch0"}),
            ):
                result = sulphur_ab.run_group(
                    args,
                    run_dir=run_dir,
                    gpu_name="wan",
                    gpu=0,
                    port=19318,
                    optimized=False,
                    provided_options=set(),
                )
            progress = json.loads((run_dir / "wan_original" / "group_progress.json").read_text(encoding="utf-8"))

        self.assertEqual(cleanup_mock.call_count, 2)
        self.assertEqual(result["history_management"]["warmup_cleanup"]["delete_prompt_ids"], ["warmup-prompt"])
        self.assertEqual(result["history_management"]["measured_cleanup"]["delete_prompt_ids"], ["measured-prompt"])
        self.assertEqual(result["warmup"]["prompt_id"], "warmup-prompt")
        self.assertEqual(result["measured"]["prompt_id"], "measured-prompt")
        assert progress is not None
        self.assertEqual(progress["phase"], "after_measured")
        self.assertEqual(progress["history_management"]["warmup_cleanup"]["delete_prompt_ids"], ["warmup-prompt"])
        self.assertEqual(progress["history_management"]["measured_cleanup"]["delete_prompt_ids"], ["measured-prompt"])


if __name__ == "__main__":
    unittest.main()
