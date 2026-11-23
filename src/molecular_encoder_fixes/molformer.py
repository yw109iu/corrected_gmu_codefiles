"""Audited Hugging Face MolFormer inference, independent of the AL pipeline.

The executable fix is :func:`apply_molformer_fix`. It freezes the actual random
feature-map modules, and returns a guard that detects later redraws. This module
contains no implementation of the original model architecture; the pinned IBM
Hugging Face implementation and its checkpoint are downloaded when requested.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .common import EncodingResult

HF_MODEL = "ibm-research/MoLFormer-XL-both-10pct"
HF_REVISION = "7b12d946c181a37f6012b9dc3b002275de070314"
HF_WEIGHT_SHA256 = "0795977fe7192c4acdaf052f0e8464af57bc4bb59211271c5e61aaba2637b9c6"
PATCH_VERSION = "molformer-hf-deterministic-v1"
EMBEDDING_DIM = 768


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_maps(model: Any) -> list[tuple[str, Any]]:
    maps = [(name, module) for name, module in model.named_modules()
            if callable(getattr(module, "orthogonal_random_weights", None))]
    if len(maps) != 12:
        raise RuntimeError(f"Expected the audited 12 HF MolFormer feature maps; found {len(maps)}")
    return maps


def _matrix_fingerprint(module: Any) -> str:
    weight = getattr(module, "weight", None)
    if weight is None:
        raise RuntimeError("MolFormer feature-map matrix has not been initialized")
    array = np.asarray(weight.detach().cpu().contiguous().numpy())
    expected = (int(module.query_size), int(module.num_components))
    if array.shape != expected:
        raise RuntimeError(f"Unexpected MolFormer feature-map shape {array.shape}; expected {expected}")
    if not np.isfinite(array).all() or not np.any(array != 0):
        raise RuntimeError("MolFormer feature-map matrix must be finite and nonzero before freezing")
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


class MolFormerRandomFeatureGuard:
    """Verify that inference still uses the exact matrices frozen by the fix."""

    def __init__(self, model: Any):
        self.model = model
        self.fingerprints = {name: _matrix_fingerprint(module)
                             for name, module in _feature_maps(model)}

    def verify(self) -> None:
        if bool(getattr(self.model, "training", True)):
            raise RuntimeError("MolFormer was switched to training mode after its inference fix")
        maps = _feature_maps(self.model)
        current = {}
        for name, module in maps:
            if bool(getattr(module, "training", True)) or not bool(getattr(module, "deterministic", False)):
                raise RuntimeError(f"MolFormer feature map {name} is no longer in deterministic evaluation")
            current[name] = _matrix_fingerprint(module)
        if current != self.fingerprints:
            raise RuntimeError("MolFormer random feature matrices changed after freezing")

    def metadata(self) -> dict[str, Any]:
        return {"patch_version": PATCH_VERSION, "random_feature_sha256": dict(self.fingerprints)}


def apply_molformer_fix(model: Any) -> MolFormerRandomFeatureGuard:
    """Freeze an already loaded official HF MolFormer and return its guard.

    This operation does not redraw or repair an absent, zero, or nonfinite
    matrix. The audited HF implementation initializes matrices in its
    constructor and stores them as checkpoint buffers. Rejecting an invalid
    state prevents accidentally freezing an uninitialized legacy matrix.
    Call ``guard.verify()`` before and after inference, and retain its metadata
    when embeddings are saved. Reapplying the fix does not change valid weights.
    """
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "molformer":
        raise ValueError("This fix supports the pinned Hugging Face MolFormer implementation only")
    maps = _feature_maps(model)
    for _, module in maps:
        _matrix_fingerprint(module)
    model.eval()
    model.requires_grad_(False)
    config.deterministic_eval = True
    for _, module in maps:
        module.deterministic = True
    guard = MolFormerRandomFeatureGuard(model)
    guard.verify()
    return guard


class MolFormerEncoder:
    """Frozen 768D embeddings from the audited IBM HF checkpoint.

    ``valid_mask`` reports successful encoding, not a separate chemical-validity
    assessment. Input strings are passed unchanged; no canonicalization, RDKit
    preprocessing, or token truncation is introduced. Per-row input/length
    errors are masked. Runtime failures, CUDA OOMs and matrix drift are raised.
    """

    def __init__(self, device: str | None = None, cache_dir: str | Path | None = None,
                 *, max_tokens: int = 512, local_files_only: bool = False,
                 initialization_seed: int = 42):
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Install PyTorch and environments/molformer-requirements.txt in this model's environment") from exc
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_tokens = max_tokens
        cache = str(cache_dir) if cache_dir is not None else None
        weight_path = hf_hub_download(HF_MODEL, "model.safetensors", revision=HF_REVISION,
                                     cache_dir=cache, local_files_only=local_files_only)
        if _sha256_file(weight_path) != HF_WEIGHT_SHA256:
            raise RuntimeError("MolFormer checkpoint bytes differ from the audited checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(
            HF_MODEL, revision=HF_REVISION, trust_remote_code=True, cache_dir=cache,
            local_files_only=local_files_only)
        # HF initializes random buffers on CPU before loading the saved state.
        # Isolate that construction without changing the caller's CPU/CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(initialization_seed))
            self.model, loading = AutoModel.from_pretrained(
                HF_MODEL, revision=HF_REVISION, trust_remote_code=True,
                deterministic_eval=True, cache_dir=cache,
                local_files_only=local_files_only, use_safetensors=True,
                output_loading_info=True)
        missing = loading.get("missing_keys", [])
        if missing:
            raise RuntimeError(f"The checkpoint did not restore all encoder parameters/buffers: {sorted(missing)}")
        if loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError("MolFormer checkpoint loading reported a parameter mismatch or error")
        self.model = self.model.float().to(self.device)
        self.guard = apply_molformer_fix(self.model)
        if int(getattr(self.model.config, "hidden_size", -1)) != EMBEDDING_DIM:
            raise RuntimeError("Expected the audited 768D MolFormer model")
        # Keep the same warm-up input as Colo27 V2. Determinism is active before
        # warm-up, so the first real batch uses the same saved matrices.
        self._encode_batch(["CCO", "CCN"])
        self.metadata = {
            "model": "molformer_hf", "model_id": HF_MODEL, "revision": HF_REVISION,
            "checkpoint_sha256": HF_WEIGHT_SHA256, "embedding_dim": EMBEDDING_DIM,
            "device": str(self.device), "dtype": "float32", "max_tokens": max_tokens,
            "pooling": "official pooler_output; masked mean fallback",
            "preprocessing": "unchanged input SMILES; tokenizer; no truncation",
            "valid_mask_meaning": "encoding succeeded; not an independent chemistry validation",
            "initialization_seed": int(initialization_seed), **self.guard.metadata(),
        }

    def _encode_batch(self, smiles: list[str]) -> np.ndarray:
        import torch
        self.guard.verify()
        encoded = self.tokenizer(smiles, padding=True, truncation=False, return_tensors="pt")
        if encoded["input_ids"].shape[1] > self.max_tokens:
            raise ValueError(f"MolFormer input exceeds max_tokens={self.max_tokens}; truncation is prohibited")
        inputs = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = self.model(**inputs)
            pooled = getattr(output, "pooler_output", None)
            if pooled is None:
                token = output.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(token.dtype)
                pooled = (token * mask).sum(1) / mask.sum(1).clamp_min(1)
        self.guard.verify()
        array = pooled.detach().float().cpu().numpy()
        if array.shape != (len(smiles), EMBEDDING_DIM):
            raise RuntimeError(f"Unexpected MolFormer output shape: {array.shape}")
        if not np.isfinite(array).all():
            raise FloatingPointError("MolFormer produced nonfinite embeddings")
        return array

    def encode(self, smiles: Sequence[str], *, batch_size: int = 32) -> EncodingResult:
        if isinstance(smiles, (str, bytes)):
            raise TypeError("smiles must be a sequence of individual strings")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        values = list(smiles)
        embeddings = np.zeros((len(values), EMBEDDING_DIM), dtype=np.float32)
        valid = np.zeros(len(values), dtype=bool)
        errors: list[str | None] = [None] * len(values)
        positions = []
        for i, value in enumerate(values):
            if not isinstance(value, str) or not value.strip():
                errors[i] = "Input must be a nonempty SMILES string"
            else:
                positions.append(i)
        for start in range(0, len(positions), batch_size):
            selected = positions[start:start + batch_size]
            try:
                embeddings[selected] = self._encode_batch([values[i] for i in selected])
                valid[selected] = True
            except (ValueError, TypeError):
                # Isolate a token/length error without discarding other rows in
                # that padded batch. System/runtime errors deliberately escape.
                for i in selected:
                    try:
                        embeddings[i] = self._encode_batch([values[i]])[0]
                        valid[i] = True
                    except (ValueError, TypeError) as exc:
                        errors[i] = f"{type(exc).__name__}: {exc}"
        self.guard.verify()
        return EncodingResult(embeddings, valid, errors, dict(self.metadata))
