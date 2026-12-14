from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_sampler_benchmark.py"
SPEC = importlib.util.spec_from_file_location("evaluate_sampler_benchmark", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluate_sampler_benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate_sampler_benchmark)


def _payload(*, mode: str, elapsed_ms: float, ok: bool = True, workload_delta: dict[str, object] | None = None) -> dict:
    params = {
        "unet": "sulphur_dev-Q4_K_M.gguf",
        "lora": "ltx-lora.safetensors",
        "lora_strength": 1.0,
        "audio_vae": "audio-vae.safetensors",
        "width": 64,
        "height": 64,
        "frames": 1,
        "fps": 12.0,
        "steps": 1,
        "cfg": 1.0,
        "sampler": "euler",
        "max_shift": 2.05,
        "base_shift": 0.95,
        "terminal": 0.1,
        "seed": 20260525,
        "conditioning_mode": "synthetic",
        "text_tokens": 4,
        "text_encoder": None,
        "text_connector": None,
        "text_device": None,
        "cpu_comfy": True,
        "grad_context": "no_grad",
        "warmup_runs": 1,
        "measure_runs": 3,
    }
    params.update(workload_delta or {})
    payload = {
        "ok": ok,
        "mode": mode,
        "elapsed_ms": elapsed_ms,
        "timing": {
            "elapsed_ms_source": "measurement_mean",
            "mean_elapsed_ms": elapsed_ms,
            "warmup_runs": params["warmup_runs"],
            "measure_runs": params["measure_runs"],
        },
        "params": params,
        "preflight_topology": {
            "links": [
                {"a": "cuda:0", "b": "cuda:1", "kind": "NV2", "p2p": True},
            ]
        },
        "cuda_memory": {
            "after": {
                "devices": [
                    {"logical": "cuda:0", "max_allocated_bytes": 16},
                    {"logical": "cuda:1", "max_allocated_bytes": 8} if mode != "single" else {},
                ]
            }
        },
        "output_signature": [
            {
                "path": "$[0]",
                "class_name": "Tensor",
                "shape": [1, 2],
                "dtype": "torch.float32",
                "device": "cuda:0",
                "element_count": 2,
                "finite_count": 2,
                "nonfinite_count": 0,
                "sample_count": 2,
                "sample_values": [0.25, 0.5],
                "min_value": 0.25,
                "max_value": 0.5,
                "mean_value": 0.375,
                "sha256": "same",
            }
        ],
    }
    if mode == "split":
        payload["split"] = {
            "topology": {
                "links": [
                    {"a": "cuda:0", "b": "cuda:1", "kind": "NV2", "p2p": True},
                ]
            },
            "run": {
                "block_count": 48,
                "transfer_count": 1,
                "transfer_bytes": 1024,
                "communication": {
                    "planned_boundary_count": 1,
                    "actual_transfer_count": 1,
                    "actual_transfer_bytes": 1024,
                    "unique_routes": ["cuda:0->cuda:1"],
                    "route_changes": 0,
                    "bounce_count": 0,
                    "zero_byte_mismatch_count": 0,
                },
                "blocks": [
                    {"block_index": 0, "device": "cuda:0"},
                    {"block_index": 1, "device": "cuda:1"},
                ],
            },
        }
        payload["gguf_dequant_cache"] = {
            "enabled": True,
            "bytes_by_device": {"cuda:0": 10, "cuda:1": 6},
            "hits": 12,
            "misses": 4,
            "selected_key_hits": 12,
            "selected_key_misses": 4,
            "rejected_key_misses": 0,
            "stores": 8,
            "item_count": 8,
            "admission_policy": "profile",
            "admission_score": "dequant-ms-per-byte",
            "admission_plan": {
                "selected_count": 8,
                "dequant_ms_by_device": {"cuda:0": 7.0, "cuda:1": 2.0},
                "eligible_dequant_ms_by_device": {"cuda:0": 8.0, "cuda:1": 4.0},
                "selected_dequant_ms": 9.0,
                "eligible_dequant_ms": 12.0,
            },
        }
    if mode == "pipeline":
        payload["split"] = {
            "topology": {
                "links": [
                    {"a": "cuda:0", "b": "cuda:1", "kind": "NV2", "p2p": True},
                ]
            },
            "run": {
                "stage_count": 2,
                "transfer_count": 2,
                "transfer_bytes": 2048,
                "communication": {
                    "planned_boundary_count": 1,
                    "actual_transfer_count": 2,
                    "actual_transfer_bytes": 2048,
                    "unique_routes": ["cuda:0->cuda:1"],
                    "route_changes": 0,
                    "bounce_count": 0,
                    "zero_byte_mismatch_count": 0,
                },
                "events": [
                    {"microbatch_index": 0, "stage_index": 0, "device": "cuda:0"},
                    {"microbatch_index": 0, "stage_index": 1, "device": "cuda:1"},
                    {"microbatch_index": 1, "stage_index": 0, "device": "cuda:0"},
                    {"microbatch_index": 1, "stage_index": 1, "device": "cuda:1"},
                ],
            },
            "pipeline": {
                "overlap_detected": True,
                "call_count": 1,
            },
        }
    return payload


def _add_cfg_replica_evidence(payload: dict) -> dict:
    payload["params"]["cfg_replica_execution_mode"] = "threaded"
    payload["params"]["cfg_replica_devices"] = ["cuda:0", "cuda:1"]
    payload["diagnostics"] = {
        "events": [
            {
                "label": "cfg_batch_diagnostics.installed",
                "extra": {"branch_model_count": 2},
            },
            {
                "label": "cfg_batch.branch_run",
                "extra": {
                    "parallel": True,
                    "events": [
                        {"cond_index": 0, "device": "cuda:0", "ok": True},
                        {"cond_index": 1, "device": "cuda:1", "ok": True},
                    ],
                },
            },
            {
                "label": "cfg_batch.branch_model_call",
                "extra": {
                    "planned_device": "cuda:0",
                    "branch_model": {"model": {"object_id": "model-a"}},
                    "model_options_context": {"source": "branch_patcher_plus_runtime_missing_keys"},
                    "load_context": {"model_loaded_weight_memory": 1024},
                },
            },
            {
                "label": "cfg_batch.branch_model_call",
                "extra": {
                    "planned_device": "cuda:1",
                    "branch_model": {"model": {"object_id": "model-b"}},
                    "model_options_context": {"source": "branch_patcher_plus_runtime_missing_keys"},
                    "load_context": {"model_loaded_weight_memory": 1024},
                },
            },
        ]
    }
    return payload


def _add_tensor_parallel_evidence(payload: dict, *, calls: int = 10, devices: list[str] | None = None) -> dict:
    payload["gguf_q4k_direct_linear"] = {
        "enabled": True,
        "installed": True,
        "calls": calls,
        "tensor_parallel": {
            "enabled": True,
            "calls": calls,
            "elapsed_ms": 12.5,
            "mean_elapsed_ms": 1.25,
            "devices": ["cuda:0", "cuda:1"] if devices is None else devices,
            "input_transfer_bytes": 4096,
            "output_transfer_bytes": 1024,
        },
    }
    return payload


def _add_ffn_tensor_parallel_evidence(payload: dict, *, calls: int = 10, devices: list[str] | None = None) -> dict:
    payload["gguf_q4k_ffn_tensor_parallel"] = {
        "enabled": True,
        "installed": True,
        "calls": calls,
        "elapsed_ms": 12.5,
        "devices": ["cuda:0", "cuda:1"] if devices is None else devices,
        "input_transfer_bytes": 4096,
        "reduce_bytes": 1024,
    }
    return payload


def _add_attention_sequence_parallel_evidence(
    payload: dict,
    *,
    calls: int = 10,
    devices: list[str] | None = None,
) -> dict:
    payload["ltx_attention_sequence_parallel"] = {
        "enabled": True,
        "installed": True,
        "calls": calls,
        "elapsed_ms": 18.0,
        "devices": ["cuda:0", "cuda:1"] if devices is None else devices,
        "input_transfer_bytes": 2048,
        "kv_transfer_bytes": 8192,
        "output_transfer_bytes": 2048,
    }
    return payload


def _add_attention_head_parallel_evidence(
    payload: dict,
    *,
    calls: int = 10,
    devices: list[str] | None = None,
) -> dict:
    payload["ltx_attention_head_parallel"] = {
        "enabled": True,
        "installed": True,
        "calls": calls,
        "elapsed_ms": 12.0,
        "devices": ["cuda:0", "cuda:1"] if devices is None else devices,
        "input_transfer_bytes": 2048,
        "kv_transfer_bytes": 4096,
        "output_transfer_bytes": 1024,
    }
    return payload


class SamplerBenchmarkEvaluationTest(unittest.TestCase):
    def test_supports_claim_when_real_split_is_fast_enough(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _payload(mode="split", elapsed_ms=80.0),
            min_speedup_ratio=1.05,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertAlmostEqual(result["speedup_ratio"], 1.25)
        self.assertIsNone(result["optimization_claim_supported"])
        self.assertFalse(result["resource_gate"]["enabled"])
        self.assertEqual(result["split"]["communication"]["unique_routes"], ["cuda:0->cuda:1"])
        self.assertEqual(result["resource_summary"]["split_communication"]["bounce_count"], 0)

    def test_resource_gate_supports_optimization_claim_when_within_limits(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _payload(mode="split", elapsed_ms=70.0),
            min_speedup_ratio=1.05,
            max_split_max_peak_bytes=16,
            max_split_total_peak_bytes=24,
            max_split_transfer_bytes=1024,
            max_split_transfer_count=1,
            max_split_cache_total_bytes=16,
            min_split_cache_hit_rate=0.7,
            min_split_cache_selected_dequant_ms_coverage=0.75,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertTrue(result["resource_gate"]["supported"])
        self.assertTrue(result["optimization_claim_supported"])
        self.assertEqual(result["resource_summary"]["split_peak_allocated_total_bytes"], 24)
        self.assertEqual(result["resource_summary"]["split_cache"]["total_bytes"], 16)
        self.assertEqual(result["resource_summary"]["split_cache"]["hit_rate"], 0.75)
        self.assertEqual(result["resource_summary"]["split_cache"]["selected_key_hit_rate"], 0.75)
        self.assertEqual(result["resource_summary"]["split_cache"]["gate_hit_rate"], 0.75)
        self.assertEqual(result["resource_summary"]["split_cache"]["gate_hit_rate_source"], "selected-key")
        self.assertEqual(result["resource_summary"]["split_cache"]["admission_selected_dequant_ms"], 9.0)
        self.assertEqual(result["resource_summary"]["split_cache"]["admission_eligible_dequant_ms"], 12.0)
        self.assertEqual(
            result["resource_summary"]["split_cache"]["admission_selected_dequant_ms_coverage"],
            0.75,
        )
        self.assertEqual(
            result["resource_summary"]["split_cache"]["admission_selected_dequant_ms_coverage_by_device"],
            {"cuda:0": 0.875, "cuda:1": 0.5},
        )
        self.assertAlmostEqual(
            result["resource_summary"]["split_cache"]["selected_dequant_ms_per_cache_gib"],
            9.0 / (16 / evaluate_sampler_benchmark.GIB),
        )
        self.assertAlmostEqual(
            result["resource_summary"]["split_cache"]["cache_bytes_per_selected_dequant_ms"],
            16 / 9.0,
        )
        self.assertEqual(result["split"]["gguf_dequant_cache_summary"]["admission_selected_count"], 8)

    def test_resource_gate_rejects_optimization_claim_when_limits_are_exceeded(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _payload(mode="split", elapsed_ms=70.0),
            min_speedup_ratio=1.05,
            max_split_total_peak_bytes=23,
            max_split_transfer_bytes=1023,
            max_split_cache_total_bytes=15,
            min_split_cache_hit_rate=0.8,
            min_split_cache_selected_dequant_ms_coverage=0.8,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertFalse(result["resource_gate"]["supported"])
        self.assertFalse(result["optimization_claim_supported"])
        self.assertIn("split_total_peak_allocated_bytes_exceeds_limit", result["resource_gate"]["issues"])
        self.assertIn("split_transfer_bytes_exceeds_limit", result["resource_gate"]["issues"])
        self.assertIn("split_cache_total_bytes_exceeds_limit", result["resource_gate"]["issues"])
        self.assertIn("split_cache_hit_rate_below_limit", result["resource_gate"]["issues"])
        self.assertIn("split_cache_selected_dequant_ms_coverage_below_limit", result["resource_gate"]["issues"])

    def test_profile_cache_gate_uses_selected_key_hit_rate_when_available(self) -> None:
        split = _payload(mode="split", elapsed_ms=70.0)
        split["gguf_dequant_cache"].update(
            {
                "hits": 4,
                "misses": 16,
                "selected_key_hits": 4,
                "selected_key_misses": 1,
                "rejected_key_misses": 15,
            }
        )

        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            split,
            min_speedup_ratio=1.05,
            min_split_cache_hit_rate=0.7,
        )

        self.assertTrue(result["resource_gate"]["supported"])
        cache = result["resource_summary"]["split_cache"]
        self.assertEqual(cache["hit_rate"], 0.2)
        self.assertEqual(cache["selected_key_hit_rate"], 0.8)
        self.assertEqual(cache["gate_hit_rate"], 0.8)
        self.assertEqual(cache["gate_hit_rate_source"], "selected-key")

    def test_supports_claim_when_pipeline_candidate_is_fast_enough(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _payload(mode="pipeline", elapsed_ms=80.0),
            min_speedup_ratio=1.05,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertAlmostEqual(result["speedup_ratio"], 1.25)
        self.assertEqual(result["split"]["block_devices"], ["cuda:0", "cuda:1"])
        self.assertEqual(result["issues"], [])

    def test_supports_claim_when_tensor_parallel_candidate_is_fast_enough(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _add_tensor_parallel_evidence(_payload(mode="single", elapsed_ms=80.0)),
            min_speedup_ratio=1.05,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertAlmostEqual(result["speedup_ratio"], 1.25)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["split"]["mode"], "single")
        self.assertEqual(result["split"]["tensor_parallel"]["calls"], 10)
        self.assertEqual(result["split"]["tensor_parallel"]["devices"], ["cuda:0", "cuda:1"])
        self.assertEqual(result["split"]["tensor_parallel"]["input_transfer_bytes"], 4096)

    def test_supports_claim_when_ffn_tensor_parallel_candidate_is_fast_enough(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _add_ffn_tensor_parallel_evidence(_payload(mode="single", elapsed_ms=80.0)),
            min_speedup_ratio=1.05,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["split"]["tensor_parallel"]["sources"], ["q4k_ffn"])
        self.assertEqual(result["split"]["tensor_parallel"]["calls"], 10)
        self.assertEqual(result["split"]["tensor_parallel"]["devices"], ["cuda:0", "cuda:1"])
        self.assertEqual(result["split"]["tensor_parallel"]["input_transfer_bytes"], 4096)
        self.assertEqual(result["split"]["tensor_parallel"]["reduce_bytes"], 1024)

    def test_supports_claim_when_attention_sequence_parallel_candidate_is_fast_enough(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _add_attention_sequence_parallel_evidence(_payload(mode="single", elapsed_ms=80.0)),
            min_speedup_ratio=1.05,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["split"]["tensor_parallel"]["sources"], ["ltx_attention"])
        self.assertEqual(result["split"]["tensor_parallel"]["calls"], 10)
        self.assertEqual(result["split"]["tensor_parallel"]["devices"], ["cuda:0", "cuda:1"])
        self.assertEqual(result["split"]["tensor_parallel"]["input_transfer_bytes"], 10240)
        self.assertEqual(result["split"]["tensor_parallel"]["output_transfer_bytes"], 2048)

    def test_supports_claim_when_attention_head_parallel_candidate_is_fast_enough(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _add_attention_head_parallel_evidence(_payload(mode="single", elapsed_ms=80.0)),
            min_speedup_ratio=1.05,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["split"]["tensor_parallel"]["sources"], ["ltx_attention_head"])
        self.assertEqual(result["split"]["tensor_parallel"]["calls"], 10)
        self.assertEqual(result["split"]["tensor_parallel"]["devices"], ["cuda:0", "cuda:1"])
        self.assertEqual(result["split"]["tensor_parallel"]["input_transfer_bytes"], 6144)
        self.assertEqual(result["split"]["tensor_parallel"]["output_transfer_bytes"], 1024)

    def test_tensor_parallel_candidate_requires_recorded_work_on_two_devices(self) -> None:
        no_calls = _add_tensor_parallel_evidence(_payload(mode="single", elapsed_ms=80.0), calls=0)
        no_second_device = _add_tensor_parallel_evidence(
            _payload(mode="single", elapsed_ms=80.0),
            devices=["cuda:0"],
        )

        no_calls_result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            no_calls,
            min_speedup_ratio=1.05,
        )
        no_second_device_result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            no_second_device,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(no_calls_result["acceleration_claim_supported"])
        self.assertIn("tensor_parallel_calls_not_recorded", no_calls_result["issues"])
        self.assertFalse(no_second_device_result["acceleration_claim_supported"])
        self.assertIn("tensor_parallel_did_not_record_two_devices", no_second_device_result["issues"])

    def test_rejects_noise_level_or_slow_split(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _payload(mode="split", elapsed_ms=99.0),
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("split_is_not_fast_enough_vs_single_resident", result["issues"])

    def test_rejects_workload_mismatch(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            _payload(mode="split", elapsed_ms=70.0, workload_delta={"steps": 2}),
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("workload_params_do_not_match", result["issues"])
        self.assertEqual(result["workload_mismatches"]["steps"], {"single": 1, "split": 2})

    def test_rejects_timing_protocol_mismatch(self) -> None:
        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0, workload_delta={"measure_runs": 3}),
            _payload(mode="split", elapsed_ms=70.0, workload_delta={"measure_runs": 1}),
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("timing_protocol_does_not_match", result["issues"])
        self.assertEqual(
            result["timing_mismatches"]["measure_runs"],
            {"single": 3, "split": 1},
        )

    def test_rejects_split_without_dual_gpu_block_execution(self) -> None:
        split = _payload(mode="split", elapsed_ms=70.0)
        split["split"]["run"]["blocks"] = [{"block_index": 0, "device": "cuda:0"}]

        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("split_artifact_does_not_show_real_dual_gpu_execution", result["issues"])

    def test_rejects_missing_output_signature(self) -> None:
        single = _payload(mode="single", elapsed_ms=100.0)
        split = _payload(mode="split", elapsed_ms=70.0)
        split.pop("output_signature")

        result = evaluate_sampler_benchmark.evaluate_payloads(
            single,
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("split_missing_output_signature", result["issues"])

    def test_rejects_output_signature_mismatch(self) -> None:
        split = _payload(mode="split", elapsed_ms=70.0)
        split["output_signature"][0]["sample_values"] = [0.25, 0.75]
        split["output_signature"][0]["max_value"] = 0.75
        split["output_signature"][0]["mean_value"] = 0.5

        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("output_signature_mismatch", result["issues"])

    def test_rejects_legacy_output_signature_without_finite_stats(self) -> None:
        split = _payload(mode="split", elapsed_ms=70.0)
        for payload in (_payload(mode="single", elapsed_ms=100.0), split):
            for signature in payload["output_signature"]:
                signature.pop("element_count", None)
                signature.pop("finite_count", None)
                signature.pop("nonfinite_count", None)
        single = _payload(mode="single", elapsed_ms=100.0)
        for signature in single["output_signature"]:
            signature.pop("element_count", None)
            signature.pop("finite_count", None)
            signature.pop("nonfinite_count", None)

        result = evaluate_sampler_benchmark.evaluate_payloads(
            single,
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("single_signature_0_invalid", result["issues"])
        self.assertIn("split_signature_0_invalid", result["issues"])
        self.assertIn(
            "missing_finite_count",
            result["single"]["output_signature_validity"]["per_signature"][0]["issues"],
        )

    def test_rejects_nonfinite_output_signature_even_when_self_matching(self) -> None:
        single = _payload(mode="single", elapsed_ms=100.0)
        split = _payload(mode="split", elapsed_ms=70.0)
        for payload in (single, split):
            payload["output_signature"][0].update(
                {
                    "element_count": 2,
                    "finite_count": 0,
                    "nonfinite_count": 2,
                    "sample_count": 0,
                    "sample_values": [],
                    "min_value": None,
                    "max_value": None,
                    "mean_value": None,
                    "sha256": None,
                }
            )

        result = evaluate_sampler_benchmark.evaluate_payloads(
            single,
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("single_signature_0_invalid", result["issues"])
        self.assertIn("split_signature_0_invalid", result["issues"])
        self.assertIn("has_nonfinite_values", result["split"]["output_signature_validity"]["per_signature"][0]["issues"])

    def test_cfg_replica_candidate_requires_branch_evidence(self) -> None:
        split = _payload(mode="split", elapsed_ms=70.0)
        split["params"]["cfg_replica_execution_mode"] = "threaded"
        split["params"]["cfg_replica_devices"] = ["cuda:0", "cuda:1"]

        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("cfg_replica_branch_models_not_recorded", result["issues"])
        self.assertIn("cfg_replica_branch_run_not_recorded", result["issues"])
        self.assertIn("cfg_replica_branch_run_not_parallel", result["issues"])
        self.assertIn("cfg_replica_branch_model_calls_not_recorded", result["issues"])

    def test_cfg_replica_candidate_accepts_branch_evidence(self) -> None:
        split = _add_cfg_replica_evidence(_payload(mode="single", elapsed_ms=70.0))

        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            split,
            min_speedup_ratio=1.05,
        )

        self.assertTrue(result["acceleration_claim_supported"])
        self.assertEqual(result["split"]["cfg_replica"]["successful_branch_devices"], ["cuda:0", "cuda:1"])
        self.assertEqual(result["split"]["cfg_replica"]["branch_model_devices"], ["cuda:0", "cuda:1"])
        self.assertEqual(result["split"]["cfg_replica"]["branch_model_object_ids"], ["model-a", "model-b"])
        self.assertEqual(result["split"]["cfg_replica"]["loaded_branch_model_object_ids"], ["model-a", "model-b"])

    def test_cfg_replica_candidate_rejects_branch_run_without_distinct_model_calls(self) -> None:
        split = _add_cfg_replica_evidence(_payload(mode="split", elapsed_ms=70.0))
        split["diagnostics"]["events"] = [
            event for event in split["diagnostics"]["events"] if event["label"] != "cfg_batch.branch_model_call"
        ]

        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("cfg_replica_branch_model_calls_not_recorded", result["issues"])
        self.assertIn("cfg_replica_branch_model_calls_did_not_record_two_devices", result["issues"])
        self.assertIn("cfg_replica_branch_model_calls_did_not_record_distinct_models", result["issues"])
        self.assertIn("cfg_replica_branch_model_calls_did_not_record_loaded_models", result["issues"])

    def test_cfg_replica_candidate_rejects_unloaded_branch_models(self) -> None:
        split = _add_cfg_replica_evidence(_payload(mode="single", elapsed_ms=70.0))
        for event in split["diagnostics"]["events"]:
            if event["label"] == "cfg_batch.branch_model_call":
                event["extra"]["load_context"]["model_loaded_weight_memory"] = 0

        result = evaluate_sampler_benchmark.evaluate_payloads(
            _payload(mode="single", elapsed_ms=100.0),
            split,
            min_speedup_ratio=1.05,
        )

        self.assertFalse(result["acceleration_claim_supported"])
        self.assertIn("cfg_replica_branch_model_calls_did_not_record_loaded_models", result["issues"])


if __name__ == "__main__":
    unittest.main()
