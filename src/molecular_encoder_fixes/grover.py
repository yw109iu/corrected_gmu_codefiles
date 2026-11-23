"""Frozen GROVER inference and an explicit, process-local neighbor-padding fix.

Importing this module needs only NumPy. GROVER, PyTorch, RDKit and
descriptastorus are imported when their corresponding operation is requested.
"""
from __future__ import annotations

import ast
from contextlib import nullcontext
import copy
import hashlib
import importlib
import inspect
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
from typing import Any, Sequence

import numpy as np


FIX_CONTRACT = "index_zero_masked_v1"
_IMPORT_LOCK = threading.RLock()
_ORIGINAL_AGGREGATION = """
def select_neighbor_and_aggregate(feature, index):
    neighbor = index_select_nd(feature, index)
    return neighbor.sum(dim=1)
"""


def masked_neighbor_aggregate(feature: Any, index: Any) -> Any:
    """Sum real neighbors; index 0 contributes zero even if feature[0] is nonzero.

    ``feature`` is (n_source, hidden), ``index`` is (n_target, slots).
    The mask follows the integer graph indices, not the feature values.
    No weights or inputs are modified in place.
    """
    if feature.ndim != 2 or index.ndim != 2:
        raise ValueError("GROVER aggregation expects two rank-2 tensors")
    neighbors = feature.index_select(0, index.reshape(-1))
    neighbors = neighbors.reshape(*index.shape, feature.shape[1])
    padding_mask = index.eq(0).unsqueeze(-1)
    return neighbors.masked_fill(padding_mask, 0).sum(dim=1)


masked_neighbor_aggregate._molecular_encoder_fix = FIX_CONTRACT


def _function_ast(function: Any) -> str:
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError) as exc:
        raise RuntimeError("Cannot inspect GROVER aggregation source; refusing an unverified patch") from exc
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(definitions) != 1:
        raise RuntimeError("Unsupported GROVER aggregation definition")
    node = definitions[0]
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body = node.body[1:]
    return ast.dump(node, include_attributes=False)


def _known_original(function: Any) -> bool:
    tree = ast.parse(_ORIGINAL_AGGREGATION)
    return _function_ast(function) == ast.dump(tree.body[0], include_attributes=False)


def _verify_fixed(function: Any) -> None:
    """Exercise a deliberately nonzero padding row, including an all-padding row."""
    import torch

    features = torch.tensor([[13.0, -7.0], [2.0, 3.0], [5.0, 11.0]])
    indices = torch.tensor([[1, 0, 2], [0, 0, 0], [2, 1, 0]], dtype=torch.long)
    expected = torch.tensor([[7.0, 14.0], [0.0, 0.0], [7.0, 14.0]])
    actual = function(features, indices)
    if actual.shape != expected.shape or not torch.equal(actual, expected):
        raise RuntimeError("GROVER padding contract failed its nonzero-zero-index probe")


def _select_repo(repo_path: str | Path | None) -> Path | None:
    if repo_path is None:
        return None
    root = Path(repo_path).expanduser().resolve()
    if not (root / "grover" / "util" / "nn_utils.py").is_file():
        raise FileNotFoundError(f"Not a GROVER source checkout: {root}")
    # A second checkout cannot safely replace a package that Python already cached.
    for name, module in tuple(sys.modules.items()):
        if name == "grover" or name.startswith("grover."):
            filename = getattr(module, "__file__", None)
            if filename is not None and not Path(filename).resolve().is_relative_to(root / "grover"):
                raise RuntimeError("A different GROVER checkout is already imported; use a fresh Python process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    return root


def apply_grover_fix(repo_path: str | Path | None = None) -> dict[str, Any]:
    """Explicitly install the padding fix in this interpreter; do not edit a checkout.

    Call before constructing a model or running inference. The encoder does this
    itself. All loaded ``grover.*`` globals aliasing the old function are rebound,
    including ``grover.model.layers`` (MPN and final atom/bond aggregation).
    Future imports receive the fixed canonical function. Repeated calls are safe.
    Unknown upstream aggregation implementations are rejected.
    """
    with _IMPORT_LOCK:
        root = _select_repo(repo_path)
        nn_utils = importlib.import_module("grover.util.nn_utils")
        layers = importlib.import_module("grover.model.layers")
        models = importlib.import_module("grover.model.models")
        original = getattr(nn_utils, "select_neighbor_and_aggregate", None)
        if not callable(original):
            raise RuntimeError("GROVER select_neighbor_and_aggregate is missing")
        already_fixed = getattr(original, "_molecular_encoder_fix", None) == FIX_CONTRACT
        existing_contract = getattr(nn_utils, "GROVER_PADDING_AGGREGATION_CONTRACT", None)
        if not already_fixed:
            if existing_contract == FIX_CONTRACT:
                # A historical on-disk fix may use a slightly different spelling.
                # Require an inspectable function with the expected signature,
                # explicit index-mask operation and its executable contract.
                source = textwrap.dedent(inspect.getsource(original))
                signature = inspect.signature(original)
                if list(signature.parameters) != ["feature", "index"] or "masked_fill" not in source or ".eq(0)" not in source:
                    raise RuntimeError("Unrecognized GROVER implementation advertising the padding contract")
                _verify_fixed(original)
            elif not _known_original(original):
                raise RuntimeError("Unknown GROVER aggregation implementation; inspect and rebase the fix explicitly")
        layer_alias = getattr(layers, "select_neighbor_and_aggregate", None)
        if layer_alias is not original and layer_alias is not masked_neighbor_aggregate:
            raise RuntimeError("GROVER layers has a divergent aggregation alias; refusing a partial patch")
        if not hasattr(layers, "MPNEncoder") or not hasattr(layers, "GTransEncoder") or not hasattr(models, "GroverFpGeneration"):
            raise RuntimeError("Unsupported GROVER model layout")
        _verify_fixed(masked_neighbor_aggregate)
        rebound = []
        for name, module in tuple(sys.modules.items()):
            if name == "grover" or name.startswith("grover."):
                if module is None:
                    continue
                for key, value in tuple(vars(module).items()):
                    if value is original:
                        setattr(module, key, masked_neighbor_aggregate)
                        rebound.append(f"{name}.{key}")
        nn_utils.select_neighbor_and_aggregate = masked_neighbor_aggregate
        nn_utils.GROVER_PADDING_AGGREGATION_CONTRACT = FIX_CONTRACT
        if layers.select_neighbor_and_aggregate is not masked_neighbor_aggregate:
            raise RuntimeError("GROVER layer aggregation alias was not patched")
        _verify_fixed(nn_utils.select_neighbor_and_aggregate)
        return {"contract": FIX_CONTRACT, "scope": "current_python_process", "already_fixed": already_fixed,
                "rebound_aliases": sorted(rebound), "repo_path": str(root) if root is not None else None}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _is_resource_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return isinstance(exc, MemoryError) or any(token in message for token in
        ("out of memory", "cannot allocate memory", "can't allocate memory", "defaultcpuallocator"))


class GroverEncoder:
    """Load a trusted GROVER checkpoint once and preserve input row identity.

    ``both`` concatenates four hidden-size vectors. The historical hidden size
    is 800: 3200 pure neural features, or 3400 with 200 normalized descriptors.
    Output dimension is derived from the supplied checkpoint, never assumed.
    """

    def __init__(self, repo_path: str | Path, checkpoint: str | Path, device: str | None = None,
                 fingerprint_source: str = "both", include_rdkit: bool = True, *,
                 expected_checkpoint_sha256: str | None = None):
        if fingerprint_source not in {"atom", "bond", "both"}:
            raise ValueError("fingerprint_source must be atom, bond or both")
        self.repo_path = Path(repo_path).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)
        import torch
        from rdkit import Chem

        self._torch = torch
        self._chem = Chem
        selected = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if selected.type not in {"cpu", "cuda"}:
            raise ValueError("This GROVER adapter supports CPU or CUDA")
        if selected.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            selected = torch.device("cuda", selected.index if selected.index is not None else torch.cuda.current_device())
        self.device = selected
        self.fingerprint_source = fingerprint_source
        self.include_rdkit = bool(include_rdkit)
        self.checkpoint_sha256 = _sha256(self.checkpoint)
        if expected_checkpoint_sha256 is not None and self.checkpoint_sha256 != expected_checkpoint_sha256.lower():
            raise ValueError("GROVER checkpoint SHA-256 does not match the requested checkpoint")
        self.fix_report = apply_grover_fix(self.repo_path)
        # GROVER checkpoints contain argparse.Namespace. Full deserialization is
        # intentional and restricted to a checkpoint the caller trusts.
        load_options = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_options["weights_only"] = False
        state = torch.load(str(self.checkpoint), **load_options)
        if not isinstance(state, dict) or "args" not in state or "state_dict" not in state:
            raise ValueError("Expected a GROVER checkpoint containing args and state_dict")
        self.args = copy.deepcopy(state["args"])
        if isinstance(self.args, dict):
            from argparse import Namespace
            self.args = Namespace(**self.args)
        argument_defaults = {}
        if not hasattr(self.args, "dropout"):
            # Official public base checkpoint omits this non-weight setting.
            # Dropout is inactive in eval(), irrespective of its probability.
            self.args.dropout = 0.0
            argument_defaults["dropout"] = 0.0
        self.args.cuda = selected.type == "cuda"
        self.args.gpu = selected.index or 0
        self.args.fingerprint_source = fingerprint_source
        self.args.parser_name = "fingerprint"
        self.args.embedding_output_type = "both"
        self.args.bond_drop_rate = 0
        self.args.no_cache = True
        self.args.features_generator = None
        hidden_size = self.args.hidden_size
        if isinstance(hidden_size, bool) or int(hidden_size) != hidden_size or int(hidden_size) < 1:
            raise ValueError("Checkpoint hidden_size must be a positive integer")
        self.args.hidden_size = int(hidden_size)
        self.neural_dim = self.args.hidden_size * (4 if fingerprint_source == "both" else 2)
        self.output_dim = self.neural_dim + (200 if self.include_rdkit else 0)
        models = importlib.import_module("grover.model.models")
        graphs = importlib.import_module("grover.data.molgraph")
        self._mol_graph = graphs.MolGraph
        self._batch_graph = graphs.BatchMolGraph
        with self._device_context():
            self.model = models.GroverFpGeneration(self.args)
            target = self.model.state_dict()
            raw = state["state_dict"]
            initialized_constants = []
            parameters = dict(self.model.named_parameters())
            for name in target:
                # The official pretrained-only checkpoint omits this fixed,
                # non-learned zero vector used for empty readout scopes.
                if name == "readout.cached_zero_vector" and name not in raw:
                    parameter = parameters.get(name)
                    if parameter is not None and not parameter.requires_grad and torch.count_nonzero(target[name]).item() == 0:
                        initialized_constants.append(name)
            missing = [name for name in target if name not in raw and name not in initialized_constants]
            mismatched = [name for name in target if name in raw and target[name].shape != raw[name].shape]
            if missing or mismatched:
                raise ValueError(f"Incomplete GROVER checkpoint: missing={missing[:5]}, shape_mismatches={mismatched[:5]}")
            # Ignore training heads absent from the fingerprint model; every
            # tensor the fingerprint model actually uses must load exactly.
            selected_state = {name: raw[name] if name in raw else torch.zeros_like(target[name]) for name in target}
            self.model.load_state_dict(selected_state, strict=True)
            for name, value in self.model.state_dict().items():
                if not torch.equal(value.detach().cpu(), selected_state[name].detach().cpu()):
                    raise ValueError(f"GROVER tensor did not load exactly: {name}")
            self.model = self.model.float().to(selected).eval()
            self.model.requires_grad_(False)
        self._descriptor = None
        if self.include_rdkit:
            from descriptastorus.descriptors.rdNormalizedDescriptors import RDKit2DNormalized
            self._descriptor = RDKit2DNormalized()
        self._metadata = {"encoder": "grover", "checkpoint_sha256": self.checkpoint_sha256,
                          "repo_commit": _repo_commit(self.repo_path), "device": str(selected),
                          "fingerprint_source": fingerprint_source, "hidden_size": self.args.hidden_size,
                          "neural_dim": self.neural_dim, "descriptor_dim": 200 if include_rdkit else 0,
                          "output_dim": self.output_dim, "descriptor": "rdkit_2d_normalized" if include_rdkit else None,
                          "descriptor_nan_policy": "replace_nan_with_zero" if include_rdkit else None,
                          "padding_fix": FIX_CONTRACT, "all_model_tensors_verified": True,
                          "model_tensor_count": len(target), "checkpoint_model_tensor_count": len(target) - len(initialized_constants),
                          "initialized_fixed_zero_constants": initialized_constants, "checkpoint_argument_defaults": argument_defaults,
                          "ignored_checkpoint_tensors": len(set(raw) - set(target))}

    def _device_context(self):
        # Upstream uses unqualified .cuda(); constrain the selected device for
        # those calls without permanently changing the process default device.
        return self._torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def _prepare_one(self, smiles: Any):
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("SMILES must be a nonempty string")
        molecule = self._chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumHeavyAtoms() == 0:
            raise ValueError("SMILES is invalid or contains no heavy atoms")
        descriptor = None
        if self.include_rdkit:
            values = self._descriptor.process(smiles)
            if values is None or not bool(values[0]):
                raise ValueError("RDKit2DNormalized descriptor generation failed")
            descriptor = np.asarray(values[1:], dtype=np.float32)
            descriptor = np.where(np.isnan(descriptor), 0, descriptor)
            if descriptor.shape != (200,) or not np.isfinite(descriptor).all():
                raise ValueError("RDKit2DNormalized must yield 200 finite descriptors")
        return self._mol_graph(smiles, self.args), descriptor

    def encode(self, smiles: Sequence[str], *, batch_size: int = 32):
        """Return N rows; failed preprocessing/nonfinite outputs remain NaN.

        Dependency/configuration/model-forward failures and OOM propagate.
        They are not misclassified as invalid molecules.
        """
        from .common import EncodingResult

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(smiles, (str, bytes)):
            raise TypeError("encode expects a sequence of SMILES, not a single string")
        smiles = list(smiles)
        embeddings = np.full((len(smiles), self.output_dim), np.nan, dtype=np.float32)
        valid_mask = np.zeros(len(smiles), dtype=bool)
        errors: list[str | None] = [None] * len(smiles)
        with self._device_context(), self._torch.inference_mode():
            for start in range(0, len(smiles), batch_size):
                graphs, descriptors, indices = [], [], []
                for row in range(start, min(start + batch_size, len(smiles))):
                    try:
                        graph, descriptor = self._prepare_one(smiles[row])
                    except (ValueError, RuntimeError, OverflowError) as exc:
                        if _is_resource_error(exc):
                            raise
                        errors[row] = f"{type(exc).__name__}: {exc}"
                        continue
                    graphs.append(graph)
                    descriptors.append(descriptor)
                    indices.append(row)
                if not indices:
                    continue
                batch = self._batch_graph(graphs, self.args).get_components()
                # Forward failures (including OOM) are always visible to caller.
                values = self.model(batch, descriptors)
                array = values.detach().float().cpu().numpy()
                if array.shape != (len(indices), self.output_dim):
                    raise RuntimeError(f"Unexpected GROVER output shape: {array.shape}")
                for offset, row in enumerate(indices):
                    if not np.isfinite(array[offset]).all():
                        errors[row] = "NonFiniteEmbedding: GROVER returned a nonfinite vector"
                    else:
                        embeddings[row] = array[offset]
                        valid_mask[row] = True
        return EncodingResult(embeddings=embeddings, valid_mask=valid_mask, errors=errors,
                              metadata={**self._metadata, "batch_size": batch_size, "input_count": len(smiles)})
