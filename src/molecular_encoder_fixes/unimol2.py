"""Standalone UniMol2 frozen inference with the audited U4 padding correction.

The three numerical changes are extracted from Colo27 V2's
``a848_unimol_extract.py``.  This module does not depend on the AL pipeline.
Heavy model dependencies are imported only when a model is loaded or patched.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
from threading import RLock
from typing import Any, Sequence

import numpy as np

from .common import EncodingResult

UPSTREAM_VERSION = "0.1.3.post1"
PATCH_VERSION = "unimol2-u4-v1"
_LOAD_LOCK = RLock()


class MoleculeEncodingError(ValueError):
    """An explicitly identified molecule-level failure eligible for masking."""


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("UniMol2 requires PyTorch and unimol-tools==0.1.3.post1; see environments/unimol2-requirements.txt") from exc
    return torch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _checked_weight_loading(model_class: type):
    """Observe the original load_state_dict call without rereading weights.

    UniMol2 returns ``cls_repr`` before calling ``classification_head``. Missing
    classification-head keys are therefore explicitly allowed for this frozen
    representation entry point. The checkpoint's pretraining/classification
    heads are likewise allowed as unused unexpected keys. Every backbone key
    must load; PyTorch's actual load enforces tensor shape compatibility.
    """
    own_method = model_class.__dict__.get("load_state_dict")
    had_own_method = "load_state_dict" in model_class.__dict__
    original = model_class.load_state_dict
    observations = []

    def checked(instance, state_dict, *args, **kwargs):
        result = original(instance, state_dict, *args, **kwargs)
        missing = list(result.missing_keys)
        unexpected = list(result.unexpected_keys)
        missing_backbone = [key for key in missing if not key.startswith("classification_head.")]
        allowed_unused = ("classification_head.", "classification_heads.", "lm_head.")
        unknown = [key for key in unexpected if not key.startswith(allowed_unused)]
        if missing_backbone:
            raise RuntimeError("UniMol2 checkpoint is missing backbone parameters: " + ", ".join(missing_backbone[:12]))
        if unknown:
            raise RuntimeError("UniMol2 checkpoint has unexpected non-head parameters: " + ", ".join(unknown[:12]))
        observations.append({"missing_unused_head_keys": missing,
                             "unexpected_unused_head_keys": unexpected,
                             "missing_backbone_keys": [],
                             "shape_validation": "enforced_by_original_torch_load_state_dict"})
        return result

    model_class.load_state_dict = checked
    try:
        yield observations
    finally:
        if had_own_method:
            model_class.load_state_dict = own_method
        else:
            delattr(model_class, "load_state_dict")


def _opm_pre_hook(module: Any, args: tuple):
    """Replace batch-width OPM scales by each molecule's valid length."""
    torch = _torch()
    if len(args) != 3:
        raise RuntimeError("Unsupported UniMol2 OPM signature; expected (m, mask, norm)")
    m, old_mask, _ = args
    if old_mask.ndim != 3 or old_mask.shape[-1] != 1:
        raise RuntimeError("Unsupported UniMol2 OPM mask layout; expected [B,L,1]")
    valid = (old_mask != 0).to(old_mask.dtype)
    n = valid.sum(dim=-2, keepdim=True)
    if not bool((n > 0).all()):
        raise ValueError("Empty molecule in OPM")
    mask = valid * n.rsqrt()
    norm = 1.0 / (1e-3 + torch.einsum("...bc,...dc->...bdc", mask, mask))
    return m, mask, norm


def _triangle_pre_hook(module: Any, args: tuple):
    """Compensate the upstream triangle module's internal sqrt(L) scale."""
    if len(args) != 2:
        raise RuntimeError("Unsupported UniMol2 triangle signature; expected (z, mask)")
    z, mask = args
    if mask.ndim != 3 or mask.shape[-2] != mask.shape[-1]:
        raise RuntimeError("Unsupported UniMol2 pair mask layout; expected [B,L,L]")
    n = mask[:, 0, :].sum(-1)
    if not bool((n > 0).all()):
        raise ValueError("Missing CLS in pair mask")
    return z, mask * (mask.shape[-1] / n).sqrt()[:, None, None]


def apply_unimol2_fix(model: Any):
    """Install the OPM/triangle parts of U4 once and return ``model``.

    Attention key masking is applied by :func:`collate_unimol2`; callers must
    use both functions.  Preflight all layers before registering any hook.
    Repeated calls on a model patched by this function are idempotent.  A model
    carrying the historical ``_a848_variant`` marker is rejected to avoid
    silently installing a second set of triangle scaling hooks.
    """
    _torch()
    if getattr(model, "_mef_unimol2_patch", None) == PATCH_VERSION:
        return model
    if hasattr(model, "_mef_unimol2_patch"):
        raise RuntimeError("This model already has a different molecular-encoder-fixes UniMol2 patch")
    if getattr(model, "_a848_variant", None) is not None:
        raise RuntimeError("This model already carries a historical UniMol2 patch; load a fresh upstream model before applying U4")
    layers = getattr(getattr(model, "encoder", None), "layers", None)
    if layers is None or len(layers) == 0:
        raise TypeError("Expected a UniMol2 model with nonempty model.encoder.layers")
    for number, layer in enumerate(layers):
        for name in ("opm", "pair_tri_mul"):
            if not callable(getattr(getattr(layer, name, None), "register_forward_pre_hook", None)):
                raise TypeError(f"Unsupported UniMol2 layer {number}: missing {name}")
    handles = []
    try:
        for layer in layers:
            handles.append(layer.opm.register_forward_pre_hook(_opm_pre_hook))
            handles.append(layer.pair_tri_mul.register_forward_pre_hook(_triangle_pre_hook))
    except Exception:
        for handle in handles:
            handle.remove()
        raise
    model._mef_unimol2_hook_handles = tuple(handles)
    model._mef_unimol2_patch = PATCH_VERSION
    return model


def collate_unimol2(model: Any, items: Sequence[Any]) -> dict:
    """Use the upstream collator and exclude padding keys before softmax.

    ``items`` are already-prepared ``UniMolV2Feature`` records.  Position zero
    is CLS and remains valid.  No atom reordering or feature rewriting occurs.
    """
    torch = _torch()
    if not items:
        raise ValueError("Cannot collate an empty feature batch")
    batch = model.batch_collate_fn([(feature, 0) for feature in items])[0]
    atom_mask = batch["atom_mask"].bool()
    valid = torch.cat((torch.ones((len(items), 1), dtype=torch.bool, device=atom_mask.device), atom_mask), 1)
    bias = batch["attn_bias"]
    if bias.ndim != 3 or tuple(bias.shape) != (len(items), valid.shape[1], valid.shape[1]):
        raise RuntimeError("Unsupported UniMol2 attention bias layout; expected [B,L,L] including CLS")
    batch["attn_bias"] = bias.masked_fill(~valid[:, None, :].to(bias.device), float("-inf"))
    return batch


@contextmanager
def _weight_directory(module: Any, directory: Path | None):
    """Limit the upstream global cache override to synchronous model loading."""
    if directory is None:
        yield
        return
    previous = module.WEIGHT_DIR
    module.WEIGHT_DIR = str(directory)
    try:
        yield
    finally:
        module.WEIGHT_DIR = previous


@contextmanager
def _tf32_disabled(torch: Any):
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


def _stage_large_checkpoint(checkpoint: Path, cache: Path) -> dict:
    cp = checkpoint.expanduser().resolve(strict=True)
    stat = cp.stat()
    if not cp.is_file() or stat.st_size < 1_000_000_000:
        raise ValueError("Expected a full local UniMol2 1.1B checkpoint of at least 1 GB")
    target = cache / "modelzoo" / "1.1B" / "checkpoint.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() != cp:
            raise ValueError(f"Staged checkpoint points elsewhere: {target}")
    elif target.exists():
        raise ValueError(f"Staging path already contains another file: {target}")
    else:
        try:
            target.symlink_to(cp)
        except FileExistsError:
            # Two independent inference workers may stage the same immutable
            # checkpoint concurrently. Accept only the identical symlink.
            if not target.is_symlink() or target.resolve() != cp:
                raise ValueError(f"Checkpoint staging changed concurrently: {target}")
        except OSError as exc:
            raise OSError("The audited 1.1B loader requires symlink-capable checkpoint staging; choose a writable cache directory with symlink permission") from exc
    return {"path": str(cp), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": None, "identity_method": "path_size_mtime_not_cryptographic_hash"}


class UniMol2Encoder:
    """Frozen UniMol2 84M or 1.1B CLS vectors, retaining input-row alignment.

    ``checkpoint`` is required for 1.1B. 84M follows the package-managed
    official download/cache path. ``cache_dir`` optionally redirects that
    package cache during loading. Input preparation follows Colo27 V2 exactly:
    feature seed 42, max_atoms 128, mode fast, remove_hs=False, one generator.
    """

    def __init__(self, size: str = "84m", device: str | None = None,
                 checkpoint: str | Path | None = None, cache_dir: str | Path | None = None,
                 feature_seed: int = 42, max_atoms: int = 128):
        aliases = {"84m": "84m", "84M": "84m", "1.1b": "1.1B", "1.1B": "1.1B", "1p1b": "1.1B"}
        if size not in aliases:
            raise ValueError("size must be '84m' or '1.1b'")
        self.size = aliases[size]
        self.dimension = 768 if self.size == "84m" else 1536
        if not isinstance(max_atoms, int) or isinstance(max_atoms, bool) or max_atoms < 1:
            raise ValueError("max_atoms must be positive")
        if not isinstance(feature_seed, int) or isinstance(feature_seed, bool):
            raise ValueError("feature_seed must be an integer")
        if self.size == "1.1B" and checkpoint is None:
            raise ValueError("UniMol2 1.1B requires an explicit local checkpoint")
        if self.size == "84m" and checkpoint is not None:
            raise ValueError("84M uses the official package-managed checkpoint; explicit checkpoint staging is supported for 1.1B only")
        try:
            installed = version("unimol-tools")
        except PackageNotFoundError as exc:
            raise ImportError("Install unimol-tools==0.1.3.post1 in the UniMol2 environment") from exc
        if installed != UPSTREAM_VERSION:
            raise RuntimeError(f"Expected unimol-tools=={UPSTREAM_VERSION}; found {installed}")
        torch = _torch()
        # This exact toolkit release changes HF_ENDPOINT during import. Keep
        # that upstream side effect from leaking into the caller's process.
        endpoint_before_import = os.environ.get("HF_ENDPOINT")
        try:
            from unimol_tools import UniMolRepr
            from unimol_tools.data.conformer import UniMolV2Feature
            from unimol_tools.models import unimolv2
        finally:
            if endpoint_before_import is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = endpoint_before_import

        self.device = str(torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")))
        cache = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
        checkpoint_identity = {"source": "official_package_managed_84m", "sha256": None}
        if self.size == "1.1B":
            cache = cache or Path("~/.cache/molecular-encoder-fixes/unimol2-1p1b").expanduser().resolve()
            checkpoint_identity = _stage_large_checkpoint(Path(checkpoint), cache)
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
        # The legacy loader controls its cache through a module global. Restore
        # it even if a checkpoint download or model construction fails.
        with _LOAD_LOCK, _weight_directory(unimolv2, cache), _checked_weight_loading(unimolv2.UniMolV2Model) as loading_checks:
            representation = UniMolRepr(data_type="molecule", remove_hs=False,
                                       model_name="unimolv2", model_size=self.size,
                                       batch_size=32, use_cuda=False)
        if not loading_checks:
            raise RuntimeError("UniMol2 constructor did not perform an observed checkpoint state_dict load")
        model = representation.model
        if (getattr(model, "model_size", None) != self.size
                or getattr(getattr(model, "args", None), "encoder_embed_dim", None) != self.dimension):
            raise RuntimeError(f"Expected pretrained UniMol2 {self.size} with {self.dimension}D CLS")
        if self.size == "1.1B" and len(model.encoder.layers) != 64:
            raise RuntimeError("Expected the 64-layer UniMol2 1.1B architecture")
        if self.size == "84m":
            # Inspect the file selected by the actual toolkit loader, rather
            # than guessing its cache location. The upstream downloader follows
            # its default revision; record the observed bytes after loading.
            selected_checkpoint = Path(model.pretrain_path).expanduser().resolve(strict=True)
            selected_stat = selected_checkpoint.stat()
            checkpoint_identity = {"source": "official_package_managed_84m",
                                   "path": str(selected_checkpoint),
                                   "size_bytes": selected_stat.st_size,
                                   "sha256": _sha256_file(selected_checkpoint),
                                   "revision": None,
                                   "identity_method": "sha256_of_actual_loader_selected_file"}
        self.model = model.to(self.device).eval().requires_grad_(False)
        apply_unimol2_fix(self.model)
        self.generator = UniMolV2Feature(seed=feature_seed, max_atoms=max_atoms,
                                       mode="fast", remove_hs=False, multi_process=False)
        self.metadata = {"model": "unimol2", "model_size": self.size, "dimension": self.dimension,
                         "patch_version": PATCH_VERSION, "unimol_tools_version": installed,
                         "device": self.device, "readout": "cls_repr", "feature_seed": feature_seed,
                         "max_atoms": max_atoms, "remove_hs": False, "feature_mode": "fast",
                         "crop_policy": "upstream_global_numpy_shuffle_if_over_max_atoms",
                         "checkpoint": checkpoint_identity, "cache_dir": str(cache) if cache else None,
                         "checkpoint_loading": loading_checks[-1],
                         "precision": "float32_tf32_disabled", "preprocessing_workers": 1}

    def _forward(self, features: list[Any]) -> np.ndarray:
        torch = _torch()
        batch = collate_unimol2(self.model, features)
        with torch.no_grad(), _tf32_disabled(torch):
            result = self.model(**{key: val.to(self.device) for key, val in batch.items()},
                                return_repr=True)["cls_repr"]
        array = result.detach().float().cpu().numpy()
        if array.shape != (len(features), self.dimension):
            raise RuntimeError(f"Unexpected UniMol2 CLS shape: {array.shape}")
        if not np.isfinite(array).all():
            raise MoleculeEncodingError("UniMol2 returned non-finite CLS values")
        return array

    def _prepare_feature(self, value: str):
        if not isinstance(value, str) or not value:
            raise MoleculeEncodingError("Empty or non-string SMILES")
        # The original generator sends MolFromSmiles(None) failures through a
        # generic RDKit binding exception. Identify this chemical failure
        # explicitly, so unrelated ImportError/AttributeError/backend bugs are
        # never silently converted to invalid molecular rows.
        from rdkit import Chem
        molecule = Chem.MolFromSmiles(value)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise MoleculeEncodingError("RDKit could not parse a nonempty molecule")
        feature = self.generator.single_process(value)
        if feature is None:
            raise RuntimeError("UniMolV2Feature returned no feature record")
        return feature

    def encode(self, smiles: Sequence[str], *, batch_size: int = 32) -> EncodingResult:
        """Extract vectors; failed rows are NaN with ``valid_mask=False``.

        Capacity and unknown backend errors are raised. Only explicitly
        identified molecule-level errors are retried on smaller groups. This
        uses real forward calls; no cached-vector shuffling is used for validation.
        """
        if isinstance(smiles, (str, bytes)):
            raise TypeError("Pass a sequence of SMILES strings, not one string")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        rows = list(smiles)
        output = np.full((len(rows), self.dimension), np.nan, dtype=np.float32)
        valid = np.zeros(len(rows), dtype=np.bool_)
        errors: list[str | None] = [None] * len(rows)

        def commit(features: list[Any], positions: list[int]):
            try:
                values = self._forward(features)
            except MoleculeEncodingError as exc:
                if len(features) == 1:
                    errors[positions[0]] = f"{type(exc).__name__}: {exc}"
                    return
                middle = len(features) // 2
                commit(features[:middle], positions[:middle])
                commit(features[middle:], positions[middle:])
            else:
                output[positions] = values
                valid[positions] = True

        for start in range(0, len(rows), batch_size):
            features, positions = [], []
            for index in range(start, min(start + batch_size, len(rows))):
                try:
                    feature = self._prepare_feature(rows[index])
                except MoleculeEncodingError as exc:
                    errors[index] = f"{type(exc).__name__}: {exc}"
                else:
                    features.append(feature)
                    positions.append(index)
            if features:
                commit(features, positions)
        metadata = {**self.metadata, "batch_size": batch_size, "rows": len(rows),
                    "successful_rows": int(valid.sum()), "failed_rows": int((~valid).sum())}
        return EncodingResult(embeddings=output, valid_mask=valid, errors=errors, metadata=metadata)
