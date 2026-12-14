from __future__ import annotations

import unittest

from ggufusion.signature import collect_tensor_signatures, compare_signature_lists
from tests.fixtures.fake_models import FakeTensor


class SignatureTest(unittest.TestCase):
    def test_collect_tensor_signatures_for_fake_tensor(self) -> None:
        signatures = collect_tensor_signatures({"sample": FakeTensor([1, 2, 3], dtype="float16", device="cuda:0")})

        self.assertEqual(len(signatures), 1)
        self.assertEqual(signatures[0]["path"], "$.sample")
        self.assertEqual(signatures[0]["shape"], [1, 2, 3])
        self.assertEqual(signatures[0]["dtype"], "float16")
        self.assertEqual(signatures[0]["device"], "cuda:0")
        self.assertEqual(signatures[0]["sample_values"], [])

    def test_collect_tensor_signatures_descends_comfy_nested_tensor(self) -> None:
        class ListTensor:
            shape = [2]
            dtype = "float32"
            device = "cpu"

            def __init__(self, values):
                self._values = values

            def detach(self):
                return self

            def flatten(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self._values

        class ComfyNestedTensor:
            is_nested = True

            def __init__(self):
                self.tensors = [ListTensor([1.0, 2.0]), ListTensor([3.0, 4.0])]

        signatures = collect_tensor_signatures({"sample": ComfyNestedTensor()})

        self.assertEqual([item["path"] for item in signatures], ["$.sample.tensors[0]", "$.sample.tensors[1]"])
        self.assertEqual([item["sample_values"] for item in signatures], [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual([item["element_count"] for item in signatures], [2, 2])
        self.assertEqual([item["finite_count"] for item in signatures], [2, 2])
        self.assertEqual([item["nonfinite_count"] for item in signatures], [0, 0])

    def test_collect_tensor_signatures_records_nonfinite_values(self) -> None:
        class ListTensor:
            shape = [3]
            dtype = "float32"
            device = "cpu"

            def detach(self):
                return self

            def flatten(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return [float("nan"), float("inf"), -float("inf")]

        signatures = collect_tensor_signatures({"sample": ListTensor()})

        self.assertEqual(signatures[0]["element_count"], 3)
        self.assertEqual(signatures[0]["finite_count"], 0)
        self.assertEqual(signatures[0]["nonfinite_count"], 3)
        self.assertEqual(signatures[0]["sample_count"], 0)

    def test_compare_signature_lists_accepts_matching_shapes_and_means(self) -> None:
        reference = [
            {
                "path": "$.sample",
                "class_name": "Tensor",
                "shape": [1],
                "dtype": "float32",
                "element_count": 2,
                "finite_count": 2,
                "nonfinite_count": 0,
                "sample_count": 2,
                "sample_values": [1.0, 1.0],
                "min_value": 1.0,
                "max_value": 1.0,
                "mean_value": 1.0,
                "sha256": "same",
            },
        ]
        candidate = [
            {
                "path": "$.sample",
                "class_name": "Tensor",
                "shape": [1],
                "dtype": "float32",
                "element_count": 2,
                "finite_count": 2,
                "nonfinite_count": 0,
                "sample_count": 2,
                "sample_values": [1.00001, 1.0],
                "min_value": 1.0,
                "max_value": 1.00001,
                "mean_value": 1.000005,
                "sha256": "different",
            },
        ]

        result = compare_signature_lists(reference, candidate, mean_abs_tolerance=1e-3)

        self.assertTrue(result["ok"])

    def test_compare_signature_lists_rejects_shape_or_mean_mismatch(self) -> None:
        reference = [
            {
                "path": "$.sample",
                "class_name": "Tensor",
                "shape": [1],
                "dtype": "float32",
                "element_count": 1,
                "finite_count": 1,
                "nonfinite_count": 0,
                "sample_count": 1,
                "sample_values": [1.0],
                "mean_value": 1.0,
            },
        ]
        candidate = [
            {
                "path": "$.sample",
                "class_name": "Tensor",
                "shape": [2],
                "dtype": "float32",
                "element_count": 1,
                "finite_count": 1,
                "nonfinite_count": 0,
                "sample_count": 1,
                "sample_values": [2.0],
                "mean_value": 2.0,
            },
        ]

        result = compare_signature_lists(reference, candidate, mean_abs_tolerance=1e-3)

        self.assertFalse(result["ok"])
        self.assertIn("signature_0_mismatch", result["issues"])

    def test_compare_signature_lists_rejects_sample_mismatch_even_when_mean_matches(self) -> None:
        reference = [
            {
                "path": "$.sample",
                "class_name": "Tensor",
                "shape": [2],
                "dtype": "float32",
                "element_count": 2,
                "finite_count": 2,
                "nonfinite_count": 0,
                "sample_count": 2,
                "sample_values": [0.0, 2.0],
                "min_value": 0.0,
                "max_value": 2.0,
                "mean_value": 1.0,
            },
        ]
        candidate = [
            {
                "path": "$.sample",
                "class_name": "Tensor",
                "shape": [2],
                "dtype": "float32",
                "element_count": 2,
                "finite_count": 2,
                "nonfinite_count": 0,
                "sample_count": 2,
                "sample_values": [1.0, 1.0],
                "min_value": 1.0,
                "max_value": 1.0,
                "mean_value": 1.0,
            },
        ]

        result = compare_signature_lists(reference, candidate, mean_abs_tolerance=1e-3)

        self.assertFalse(result["ok"])
        self.assertIn("sample_values_diff_exceeds_tolerance", result["per_signature"][0]["issues"])

    def test_compare_signature_lists_rejects_empty_or_nonfinite_samples(self) -> None:
        signature = {
            "path": "$.sample",
            "class_name": "Tensor",
            "shape": [3],
            "dtype": "float32",
            "element_count": 3,
            "finite_count": 0,
            "nonfinite_count": 3,
            "sample_count": 0,
            "sample_values": [],
            "min_value": None,
            "max_value": None,
            "mean_value": None,
        }

        result = compare_signature_lists([signature], [signature], mean_abs_tolerance=1e-3)

        self.assertFalse(result["ok"])
        self.assertIn("reference_has_no_finite_samples", result["per_signature"][0]["issues"])
        self.assertIn("candidate_has_no_finite_samples", result["per_signature"][0]["issues"])
        self.assertIn("reference_has_nonfinite_values", result["per_signature"][0]["issues"])
        self.assertIn("candidate_has_nonfinite_values", result["per_signature"][0]["issues"])


if __name__ == "__main__":
    unittest.main()
