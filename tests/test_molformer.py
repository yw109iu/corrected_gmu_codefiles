"""The random-map regression tests do not download weights or require torch."""
from types import SimpleNamespace
import unittest

import numpy as np

from molecular_encoder_fixes.molformer import MolFormerEncoder, apply_molformer_fix


class _Weight:
    def __init__(self, array):
        self.array = array

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return self.array


class _FeatureMap:
    def __init__(self):
        self.query_size, self.num_components = 2, 2
        self.weight = _Weight(np.eye(2, dtype=np.float32))
        self.deterministic = False
        self.training = True

    def orthogonal_random_weights(self):
        self.weight.array *= 2

    def forward(self, values):
        if not self.deterministic or self.training:
            self.orthogonal_random_weights()
        return values @ self.weight.array


class _Model:
    def __init__(self):
        self.config = SimpleNamespace(model_type="molformer", deterministic_eval=False)
        self.training = True
        self.maps = [_FeatureMap() for _ in range(12)]

    def named_modules(self):
        return [(f"encoder.layer.{i}.attention.self.feature_map", module)
                for i, module in enumerate(self.maps)]

    def eval(self):
        self.training = False
        for module in self.maps:
            module.training = False
        return self

    def requires_grad_(self, value):
        self.grad_enabled = value
        return self


class MolFormerFixTests(unittest.TestCase):
    def test_eval_alone_redraws_but_actual_module_fix_stops_call_history_effect(self):
        model = _Model().eval()
        query = np.array([[2, 3]], dtype=np.float32)
        first = model.maps[0].forward(query)
        second = model.maps[0].forward(query)
        self.assertFalse(np.array_equal(first, second))
        guard = apply_molformer_fix(model)
        fixed_first = model.maps[0].forward(query)
        model.maps[0].forward(np.array([[17, 99]], dtype=np.float32))
        fixed_second = model.maps[0].forward(query)
        np.testing.assert_array_equal(fixed_first, fixed_second)
        guard.verify()

    def test_reapplying_is_idempotent_and_keeps_matrix_identity(self):
        model = _Model()
        first = apply_molformer_fix(model)
        second = apply_molformer_fix(model)
        self.assertEqual(first.metadata(), second.metadata())
        self.assertFalse(model.grad_enabled)

    def test_guard_detects_weight_mutation_and_training_mode(self):
        model = _Model()
        guard = apply_molformer_fix(model)
        model.maps[3].weight.array[0, 0] += 0.125
        with self.assertRaisesRegex(RuntimeError, "matrices changed"):
            guard.verify()
        model = _Model()
        guard = apply_molformer_fix(model)
        model.maps[2].training = True
        with self.assertRaisesRegex(RuntimeError, "deterministic evaluation"):
            guard.verify()

    def test_zero_or_nonfinite_state_is_rejected_instead_of_frozen(self):
        for bad in (np.zeros((2, 2), dtype=np.float32),
                    np.full((2, 2), np.nan, dtype=np.float32)):
            model = _Model()
            model.maps[0].weight.array = bad
            with self.assertRaisesRegex(RuntimeError, "finite and nonzero"):
                apply_molformer_fix(model)

    def test_incompatible_implementation_is_rejected(self):
        model = _Model()
        model.maps.pop()
        with self.assertRaisesRegex(RuntimeError, "audited 12"):
            apply_molformer_fix(model)

    def test_input_length_failure_keeps_neighbor_rows_and_original_order(self):
        encoder = MolFormerEncoder.__new__(MolFormerEncoder)
        encoder.guard = SimpleNamespace(verify=lambda: None)
        encoder.metadata = {"model": "test fixture"}

        def encode_batch(values):
            if "too_long" in values:
                raise ValueError("sequence exceeds the configured token limit")
            return np.array([[len(value)] * 768 for value in values], dtype=np.float32)

        encoder._encode_batch = encode_batch
        result = encoder.encode(["CCO", "too_long", "CC", "", None], batch_size=3)
        np.testing.assert_array_equal(result.valid_mask, [True, False, True, False, False])
        np.testing.assert_array_equal(result.embeddings[:, 0], [3, 0, 2, 0, 0])
        self.assertIsNone(result.errors[0])
        self.assertTrue(result.errors[1])

    def test_runtime_oom_is_not_mislabeled_as_invalid_molecules(self):
        encoder = MolFormerEncoder.__new__(MolFormerEncoder)
        encoder.guard = SimpleNamespace(verify=lambda: None)
        encoder.metadata = {}

        def encode_batch(values):
            raise RuntimeError("CUDA out of memory")

        encoder._encode_batch = encode_batch
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            encoder.encode(["CCO", "CCN"])


if __name__ == "__main__":
    unittest.main()
