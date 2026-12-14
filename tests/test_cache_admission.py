from __future__ import annotations

import unittest

from ggufusion.cache_admission import CacheCandidate, select_cache_candidates


class CacheAdmissionTest(unittest.TestCase):
    def test_selects_highest_dequant_time_with_per_device_budget(self) -> None:
        plan = select_cache_candidates(
            [
                CacheCandidate(("slow-small",), "cuda:0", size_bytes=4, dequant_ms=10.0),
                CacheCandidate(("fast-large",), "cuda:0", size_bytes=8, dequant_ms=1.0),
                CacheCandidate(("second-device",), "cuda:1", size_bytes=6, dequant_ms=3.0),
            ],
            max_bytes_per_device=8,
            score="dequant-ms",
        )

        self.assertEqual(plan.selected_keys, frozenset({("slow-small",), ("second-device",)}))
        self.assertEqual(plan.bytes_by_device, {"cuda:0": 4, "cuda:1": 6})
        self.assertEqual(plan.dequant_ms_by_device, {"cuda:0": 10.0, "cuda:1": 3.0})
        self.assertEqual(plan.eligible_dequant_ms_by_device, {"cuda:0": 11.0, "cuda:1": 3.0})
        self.assertEqual(plan.skipped, {"cache_budget_exceeded": 1})

    def test_score_can_prioritize_dequant_time_density(self) -> None:
        plan = select_cache_candidates(
            [
                CacheCandidate(("big",), "cuda:0", size_bytes=8, dequant_ms=12.0),
                CacheCandidate(("dense",), "cuda:0", size_bytes=4, dequant_ms=8.0),
            ],
            max_bytes_per_device=8,
            score="dequant-ms-per-byte",
        )

        self.assertEqual(plan.selected_keys, frozenset({("dense",)}))
        self.assertEqual(plan.bytes_by_device, {"cuda:0": 4})

    def test_filters_candidates_before_budgeting(self) -> None:
        plan = select_cache_candidates(
            [
                CacheCandidate(("tiny",), "cuda:0", size_bytes=2, dequant_ms=10.0, layer_name="transformer_blocks.0"),
                CacheCandidate(("huge",), "cuda:0", size_bytes=32, dequant_ms=10.0, layer_name="transformer_blocks.1"),
                CacheCandidate(("wrong-layer",), "cuda:0", size_bytes=8, dequant_ms=10.0, layer_name="final_norm"),
                CacheCandidate(("keep",), "cuda:0", size_bytes=8, dequant_ms=5.0, layer_name="transformer_blocks.2"),
            ],
            max_bytes_per_device=16,
            min_bytes=4,
            max_tensor_bytes=16,
            layer_name_contains="transformer_blocks",
        )

        self.assertEqual(plan.selected_keys, frozenset({("keep",)}))
        self.assertEqual(
            plan.skipped,
            {
                "below_min_bytes": 1,
                "above_max_tensor_bytes": 1,
                "layer_name_filter": 1,
            },
        )

    def test_efficiency_floor_filters_low_dequant_time_density(self) -> None:
        plan = select_cache_candidates(
            [
                CacheCandidate(("dense",), "cuda:0", size_bytes=2 * 1024 * 1024, dequant_ms=2.0),
                CacheCandidate(("thin",), "cuda:0", size_bytes=16 * 1024 * 1024, dequant_ms=1.0),
            ],
            max_bytes_per_device=32 * 1024 * 1024,
            score="dequant-ms-per-byte",
            min_dequant_ms_per_mib=0.5,
        )

        self.assertEqual(plan.selected_keys, frozenset({("dense",)}))
        self.assertEqual(plan.bytes_by_device, {"cuda:0": 2 * 1024 * 1024})
        self.assertEqual(plan.skipped, {"below_min_dequant_ms_per_mib": 1})

    def test_target_dequant_coverage_stops_before_budget_is_full(self) -> None:
        plan = select_cache_candidates(
            [
                CacheCandidate(("first",), "cuda:0", size_bytes=4, dequant_ms=9.0),
                CacheCandidate(("second",), "cuda:0", size_bytes=4, dequant_ms=1.0),
                CacheCandidate(("other-device",), "cuda:1", size_bytes=4, dequant_ms=3.0),
            ],
            max_bytes_per_device=16,
            score="dequant-ms",
            target_dequant_ms_coverage=0.9,
        )

        self.assertEqual(plan.selected_keys, frozenset({("first",), ("other-device",)}))
        self.assertEqual(plan.bytes_by_device, {"cuda:0": 4, "cuda:1": 4})
        self.assertEqual(plan.dequant_ms_by_device, {"cuda:0": 9.0, "cuda:1": 3.0})
        self.assertEqual(plan.eligible_dequant_ms_by_device, {"cuda:0": 10.0, "cuda:1": 3.0})
        self.assertEqual(plan.skipped, {"target_dequant_ms_coverage_reached": 1})
        self.assertEqual(plan.to_json()["selected_dequant_ms"], 12.0)
        self.assertEqual(plan.to_json()["eligible_dequant_ms"], 13.0)


if __name__ == "__main__":
    unittest.main()
