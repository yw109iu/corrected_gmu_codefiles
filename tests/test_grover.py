"""Executable lightweight contracts; real PyTorch math is optional."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from molecular_encoder_fixes import grover


class Tensor:
    """Small NumPy-backed protocol for testing row handling without PyTorch."""
    def __init__(self, value):
        self.value = np.asarray(value)

    @property
    def ndim(self):
        return self.value.ndim

    @property
    def shape(self):
        return self.value.shape

    def index_select(self, dim, index):
        return Tensor(np.take(self.value, index.value, axis=dim))

    def reshape(self, *shape):
        return Tensor(self.value.reshape(*shape))

    def eq(self, number):
        return Tensor(self.value == number)

    def unsqueeze(self, axis):
        return Tensor(np.expand_dims(self.value, axis))

    def masked_fill(self, mask, number):
        return Tensor(np.where(mask.value, number, self.value))

    def sum(self, dim):
        return Tensor(self.value.sum(axis=dim))

    def detach(self):
        return self

    def float(self):
        return Tensor(self.value.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def select_neighbor_and_aggregate(feature, index):
    """Known upstream original; this fixture deliberately retains the bug."""
    neighbor = index_select_nd(feature, index)
    return neighbor.sum(dim=1)


def test_padding_contribution_is_zero_with_nonzero_padding_row():
    features = Tensor([[13, -7], [2, 3], [5, 11]])
    narrow = Tensor([[1, 2], [0, 0]])
    wide = Tensor([[1, 2, 0, 0, 0], [0, 0, 0, 0, 0]])
    expected = [[7, 14], [0, 0]]
    np.testing.assert_array_equal(grover.masked_neighbor_aggregate(features, narrow).value, expected)
    np.testing.assert_array_equal(grover.masked_neighbor_aggregate(features, wide).value, expected)
    np.testing.assert_array_equal(features.value[0], [13, -7])


def test_aggregation_validates_rank():
    with pytest.raises(ValueError, match="rank-2"):
        grover.masked_neighbor_aggregate(Tensor([1, 2]), Tensor([[0]]))


def _fake_modules(monkeypatch, original=select_neighbor_and_aggregate):
    nn_utils = ModuleType("grover.util.nn_utils")
    nn_utils.select_neighbor_and_aggregate = original
    layers = ModuleType("grover.model.layers")
    layers.select_neighbor_and_aggregate = original
    layers.MPNEncoder = object
    layers.GTransEncoder = object
    models = ModuleType("grover.model.models")
    models.GroverFpGeneration = object
    extra = ModuleType("grover.extra")
    extra.renamed_alias = original
    modules = {module.__name__: module for module in (nn_utils, layers, models, extra)}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(grover.importlib, "import_module", lambda name: modules[name])
    # The real tensor probe has its own optional test. This test exercises the
    # source guard and Python static-alias replacement without a torch install.
    monkeypatch.setattr(grover, "_verify_fixed", lambda function: None)
    return nn_utils, layers, extra


def test_runtime_patch_covers_static_aliases_and_is_idempotent(monkeypatch):
    nn_utils, layers, extra = _fake_modules(monkeypatch)
    first = grover.apply_grover_fix()
    assert first["already_fixed"] is False
    assert nn_utils.select_neighbor_and_aggregate is grover.masked_neighbor_aggregate
    assert layers.select_neighbor_and_aggregate is grover.masked_neighbor_aggregate
    assert extra.renamed_alias is grover.masked_neighbor_aggregate
    assert "grover.extra.renamed_alias" in first["rebound_aliases"]
    assert grover.apply_grover_fix()["already_fixed"] is True


def test_patch_rejects_unknown_aggregation_before_mutation(monkeypatch):
    def unknown(feature, index):
        return feature
    nn_utils, layers, _ = _fake_modules(monkeypatch, unknown)
    with pytest.raises(RuntimeError, match="Unknown GROVER"):
        grover.apply_grover_fix()
    assert nn_utils.select_neighbor_and_aggregate is unknown
    assert layers.select_neighbor_and_aggregate is unknown


def test_patch_rejects_divergent_layer_alias(monkeypatch):
    nn_utils, layers, _ = _fake_modules(monkeypatch)
    layers.select_neighbor_and_aggregate = lambda feature, index: feature
    with pytest.raises(RuntimeError, match="divergent"):
        grover.apply_grover_fix()
    assert nn_utils.select_neighbor_and_aggregate is select_neighbor_and_aggregate


def test_checkout_collision_is_reported(monkeypatch, tmp_path):
    root = tmp_path / "checkout"
    (root / "grover" / "util").mkdir(parents=True)
    (root / "grover" / "util" / "nn_utils.py").write_text("", encoding="utf-8")
    module = ModuleType("grover")
    module.__file__ = str(tmp_path / "other" / "grover" / "__init__.py")
    monkeypatch.setitem(sys.modules, "grover", module)
    with pytest.raises(RuntimeError, match="different GROVER checkout"):
        grover._select_repo(root)


def _encoder_stub():
    encoder = grover.GroverEncoder.__new__(grover.GroverEncoder)
    encoder.output_dim = 2
    encoder._metadata = {"encoder": "grover", "test_double": True}
    encoder._torch = SimpleNamespace(inference_mode=nullcontext)
    encoder._device_context = nullcontext
    encoder._prepare_one = lambda text: (text, None) if text != "bad" else (_ for _ in ()).throw(ValueError("invalid SMILES"))
    encoder._batch_graph = lambda graphs, args: SimpleNamespace(get_components=lambda: graphs)
    encoder.args = SimpleNamespace()
    encoder.model = lambda batch, descriptors: Tensor([[float(len(text)), 1.0] for text in batch])
    return encoder


def test_encode_preserves_failure_rows_duplicates_and_order():
    result = _encoder_stub().encode(["CC", "bad", "CCO", "CC"], batch_size=2)
    assert result.embeddings.shape == (4, 2)
    assert result.valid_mask.tolist() == [True, False, True, True]
    assert np.isnan(result.embeddings[1]).all()
    assert result.errors[1] == "ValueError: invalid SMILES"
    assert result.errors[0] is None
    np.testing.assert_array_equal(result.embeddings[[0, 2, 3]], [[2, 1], [3, 1], [2, 1]])


def test_empty_input_has_known_output_dimension():
    result = _encoder_stub().encode([])
    assert result.embeddings.shape == (0, 2)
    assert result.errors == []


def test_nonfinite_model_row_has_failure_mask():
    encoder = _encoder_stub()
    encoder.model = lambda batch, descriptors: Tensor([[1, 2], [np.nan, 3]])
    result = encoder.encode(["CC", "CCO"])
    assert result.valid_mask.tolist() == [True, False]
    assert result.errors[1].startswith("NonFiniteEmbedding")
    assert np.isnan(result.embeddings[1]).all()


@pytest.mark.parametrize("where", ["prepare", "forward"])
def test_oom_is_never_classified_as_invalid_molecule(where):
    encoder = _encoder_stub()
    def oom(*args):
        raise RuntimeError("CUDA out of memory")
    if where == "prepare":
        encoder._prepare_one = oom
    else:
        encoder.model = oom
    with pytest.raises(RuntimeError, match="out of memory"):
        encoder.encode(["CC"])


def test_batch_size_and_single_string_validation():
    encoder = _encoder_stub()
    with pytest.raises(ValueError, match="positive integer"):
        encoder.encode(["CC"], batch_size=0)
    with pytest.raises(TypeError, match="sequence"):
        encoder.encode("CC")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="Optional PyTorch synthetic tensor test")
def test_actual_torch_padding_math_and_gradient():
    import torch
    features = torch.tensor([[13.0, -7.0], [2.0, 3.0], [5.0, 11.0]], requires_grad=True)
    narrow = torch.tensor([[1, 2]], dtype=torch.long)
    wide = torch.tensor([[1, 0, 2, 0, 0]], dtype=torch.long)
    expected = torch.tensor([[7.0, 14.0]])
    assert torch.equal(grover.masked_neighbor_aggregate(features, narrow), expected)
    actual = grover.masked_neighbor_aggregate(features, wide)
    assert torch.equal(actual, expected)
    actual.sum().backward()
    assert torch.equal(features.grad[0], torch.zeros(2))
