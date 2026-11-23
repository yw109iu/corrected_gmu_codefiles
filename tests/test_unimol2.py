"""Weight-free regression probes for the actual UniMol2 patch entry points."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed; run in the UniMol2 environment")
class UniMol2PatchTests(unittest.TestCase):
    def model(self):
        class OPM(torch.nn.Module):
            def forward(self, m, mask, norm):
                v = m * mask
                # A nonzero output bias makes the upstream length error
                # observable even when product/normalization factors cancel.
                return (torch.einsum("buc,bvc->buv", v, v).unsqueeze(-1) + 0.2) * norm

        class Triangle(torch.nn.Module):
            def forward(self, z, mask):
                scaled = z * (mask / math.sqrt(mask.shape[-1])).unsqueeze(-1)
                return torch.einsum("bukc,bvkc->buvc", scaled, scaled)

        layer = torch.nn.Module()
        layer.opm, layer.pair_tri_mul = OPM(), Triangle()
        model = torch.nn.Module()
        model.encoder = torch.nn.Module()
        model.encoder.layers = torch.nn.ModuleList([layer])
        return model

    def inputs(self, width):
        lengths = (4, 6)
        valid = torch.zeros((2, width, 1))
        m = torch.zeros((2, width, 2))
        z = torch.zeros((2, width, width, 2))
        for batch, length in enumerate(lengths):
            valid[batch, :length] = 1
            m[batch, :length] = torch.arange(length * 2).reshape(length, 2) / 10 + 0.1
            z[batch, :length, :length] = torch.arange(length * length * 2).reshape(length, length, 2) / 50 + 0.1
        mask = valid / math.sqrt(width)
        norm = 1.0 / (1e-3 + torch.einsum("...bc,...dc->...bdc", mask, mask))
        pair = valid @ valid.transpose(1, 2)
        return m, mask, norm, z, pair

    def evaluate(self, model, width):
        m, mask, norm, z, pair = self.inputs(width)
        layer = model.encoder.layers[0]
        return layer.opm(m, mask, norm), layer.pair_tri_mul(z, pair)

    def test_u4_removes_padding_width_dependence_in_both_branches(self):
        from molecular_encoder_fixes.unimol2 import apply_unimol2_fix

        model = self.model()
        old_a, old_b = self.evaluate(model, 6), self.evaluate(model, 10)
        self.assertFalse(torch.allclose(old_a[0][0, :4, :4], old_b[0][0, :4, :4]))
        self.assertFalse(torch.allclose(old_a[1][0, :4, :4], old_b[1][0, :4, :4]))
        apply_unimol2_fix(model)
        fixed_a, fixed_b = self.evaluate(model, 6), self.evaluate(model, 10)
        for batch, length in enumerate((4, 6)):
            for first, second in zip(fixed_a, fixed_b):
                torch.testing.assert_close(first[batch, :length, :length], second[batch, :length, :length], rtol=2e-6, atol=2e-6)

    def test_patch_is_idempotent(self):
        from molecular_encoder_fixes.unimol2 import apply_unimol2_fix

        model = self.model()
        apply_unimol2_fix(model)
        handles = model._mef_unimol2_hook_handles
        apply_unimol2_fix(model)
        self.assertIs(handles, model._mef_unimol2_hook_handles)
        self.assertEqual(len(model.encoder.layers[0].pair_tri_mul._forward_pre_hooks), 1)

    def test_incompatible_model_does_not_receive_partial_hooks(self):
        from molecular_encoder_fixes.unimol2 import apply_unimol2_fix

        model = self.model()
        other = torch.nn.Module()
        other.opm = torch.nn.Identity()
        model.encoder.layers.append(other)
        with self.assertRaises(TypeError):
            apply_unimol2_fix(model)
        self.assertEqual(len(model.encoder.layers[0].opm._forward_pre_hooks), 0)

    def test_collator_masks_only_padding_keys_and_keeps_cls(self):
        from molecular_encoder_fixes.unimol2 import collate_unimol2

        original = torch.arange(2 * 5 * 5, dtype=torch.float32).reshape(2, 5, 5)
        atom_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
        model = SimpleNamespace(batch_collate_fn=lambda rows: ({"atom_mask": atom_mask, "attn_bias": original.clone()}, None))
        batch = collate_unimol2(model, [{}, {}])
        self.assertTrue(torch.isneginf(batch["attn_bias"][0, :, 3:]).all())
        torch.testing.assert_close(batch["attn_bias"][0, :, :3], original[0, :, :3])
        torch.testing.assert_close(batch["attn_bias"][1], original[1])

    def test_checkpoint_loading_rejects_missing_backbone_and_restores_method(self):
        from molecular_encoder_fixes.unimol2 import _checked_weight_loading

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(2, 2)
                self.classification_head = torch.nn.Linear(2, 1)
        model = Toy()
        self.assertNotIn("load_state_dict", Toy.__dict__)
        with self.assertRaisesRegex(RuntimeError, "missing backbone"):
            with _checked_weight_loading(Toy):
                model.load_state_dict({}, strict=False)
        self.assertNotIn("load_state_dict", Toy.__dict__)

    def test_checkpoint_loading_allows_only_unused_heads(self):
        from molecular_encoder_fixes.unimol2 import _checked_weight_loading

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(2, 2)
                self.classification_head = torch.nn.Linear(2, 1)
        model = Toy()
        payload = {"backbone.weight": torch.full((2, 2), 3.0),
                   "backbone.bias": torch.full((2,), 4.0),
                   "lm_head.weight": torch.zeros((2, 2))}
        with _checked_weight_loading(Toy) as checks:
            model.load_state_dict(payload, strict=False)
        torch.testing.assert_close(model.backbone.weight, payload["backbone.weight"])
        self.assertEqual(checks[0]["unexpected_unused_head_keys"], ["lm_head.weight"])
        self.assertTrue(all(key.startswith("classification_head.") for key in checks[0]["missing_unused_head_keys"]))
        with self.assertRaisesRegex(RuntimeError, "unexpected non-head"):
            with _checked_weight_loading(Toy):
                model.load_state_dict({**payload, "unknown_backbone.weight": torch.zeros((1,))}, strict=False)


class UniMol2RowContractTests(unittest.TestCase):
    def encoder(self):
        # Exercise the public batching/error contract without downloading a
        # checkpoint or pretending this is a real-model numerical check.
        from molecular_encoder_fixes.unimol2 import UniMol2Encoder, MoleculeEncodingError

        encoder = UniMol2Encoder.__new__(UniMol2Encoder)
        encoder.dimension = 2
        encoder.metadata = {"model": "synthetic_contract_fixture"}
        def prepare(value):
            if value == "invalid":
                raise MoleculeEncodingError("fixture preparation failure")
            return value
        encoder._prepare_feature = prepare
        def forward(features):
            if "forward_failure" in features:
                raise MoleculeEncodingError("fixture forward failure")
            if "oom" in features:
                raise RuntimeError("CUDA out of memory")
            return np.asarray([[len(value), 1] for value in features], dtype=np.float32)
        encoder._forward = forward
        return encoder

    def test_failed_rows_retain_original_positions(self):
        result = self.encoder().encode(["CC", "invalid", "forward_failure", "O"], batch_size=4)
        np.testing.assert_array_equal(result.valid_mask, [True, False, False, True])
        np.testing.assert_array_equal(result.embeddings[[0, 3]], [[2, 1], [1, 1]])
        self.assertTrue(np.isnan(result.embeddings[1:3]).all())
        self.assertTrue(result.errors[1] and result.errors[2])

    def test_oom_is_not_converted_to_a_failed_molecule(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.encoder().encode(["CC", "oom"])

    def test_unknown_forward_backend_error_propagates(self):
        encoder = self.encoder()
        def broken(features):
            raise RuntimeError("fixture broken backend or device mismatch")
        encoder._forward = broken
        with self.assertRaisesRegex(RuntimeError, "broken backend"):
            encoder.encode(["CC", "O"])

    def test_unknown_forward_value_error_propagates(self):
        encoder = self.encoder()
        def broken(features):
            raise ValueError("fixture unsupported backend configuration")
        encoder._forward = broken
        with self.assertRaisesRegex(ValueError, "unsupported backend"):
            encoder.encode(["CC"])

    def test_preprocessing_system_error_propagates(self):
        encoder = self.encoder()
        def broken(value):
            raise ImportError("fixture missing preprocessing dependency")
        encoder._prepare_feature = broken
        with self.assertRaisesRegex(ImportError, "missing preprocessing"):
            encoder.encode(["CC"])

    def test_empty_input_and_invalid_batch_size(self):
        self.assertEqual(self.encoder().encode([]).embeddings.shape, (0, 2))
        with self.assertRaises(ValueError):
            self.encoder().encode(["CC"], batch_size=0)


if __name__ == "__main__":
    unittest.main()
