# MolFormer HF: deterministic frozen inference

The first release provides the **Hugging Face path** used by Colo27 V2. The
legacy Lightning/fast-transformers path has historical audit evidence, but its
full loader, compatibility shims and assets are not migrated into this package.

| Item | Value |
|---|---|
| Public model | `ibm-research/MoLFormer-XL-both-10pct` |
| Fixed revision | `7b12d946c181a37f6012b9dc3b002275de070314` |
| Checkpoint | `model.safetensors` |
| Checkpoint SHA-256 | `0795977fe7192c4acdaf052f0e8464af57bc4bb59211271c5e61aaba2637b9c6` |
| Raw embedding dimension | 768 |
| Fix entry | `src/molecular_encoder_fixes/molformer.py:apply_molformer_fix` |
| Independent encoder | `MolFormerEncoder` |
| Primary extraction source | Colo27 V2 `src/al_onthefly/embedding/extractors/vanilla/vanilla_direct.py`, MolFormer branches of `load_model` and `encode` |
| Cross-check | Historical `audit_en50k/adapters/molformer.py`, HF route |

## Problem and executable correction

At the fixed official revision, each feature-map module stores an initialized
`weight` buffer. Its `forward` redraws that buffer when
`not self.deterministic or self.training`. Calling `eval()` alone therefore
does not freeze a module whose deterministic flag is false. The configuration
flag is copied into the actual module when constructed; changing only the
configuration afterward is insufficient.

`apply_molformer_fix(model)` validates the twelve actual matrices, calls
`eval()` and `requires_grad_(False)`, sets each actual module's `deterministic`
flag, and returns a `MolFormerRandomFeatureGuard`. It rejects absent, zero or
nonfinite matrices. It **does not generate a different random map** to repair an
invalid state. The HF constructor initializes these buffers and the audited
checkpoint stores them. The loader checks checkpoint SHA-256 and refuses
missing random-feature buffers instead of silently relying on newly generated
values. Guards compare exact matrix identities before and after each batch.

The wrapper preserves unchanged SMILES strings, tokenizer special-token
behavior, padding and attention masks, and official `pooler_output`. A masked
token mean is used only if that return value is unavailable, matching Colo27
V2. Inputs over `max_tokens` are rejected rather than truncated. No RDKit
canonicalization or chemical-validity filter is added.

## Installation and direct use

Create the MolFormer environment with Python 3.10 or 3.11. Install a PyTorch
build suitable for the machine, then install
`environments/molformer-requirements.txt` and this package. The original audit
probe explicitly pinned Transformers 4.44.2. Other ranges in the requirements
file describe the initial compatibility envelope; they are not a new,
hardware-specific validated lockfile.

```python
from molecular_encoder_fixes.molformer import MolFormerEncoder

encoder = MolFormerEncoder(device="cuda", cache_dir="/models/huggingface")
result = encoder.encode(["CCO", "CCN", "c1ccccc1"], batch_size=32)
print(result.embeddings.shape)  # (3, 768)
print(result.valid_mask)
print(result.metadata["random_feature_sha256"])
```

The first construction downloads the fixed official model and tokenizer;
`local_files_only=True` requires a prepopulated cache. The fixed revision uses
the upstream remote implementation (`trust_remote_code=True`). Checkpoints
remain outside Git and can be shared across separate environments.

To repair an already loaded official HF model:

```python
from molecular_encoder_fixes.molformer import apply_molformer_fix

guard = apply_molformer_fix(model)
guard.verify()
# Run model inference with the appropriate attention mask.
guard.verify()
```

This function does not establish which checkpoint an arbitrary caller loaded.
Use `MolFormerEncoder` when checkpoint verification and standardized readout
are required.

## Output, failures and reproducibility

`EncodingResult` retains one row per input. A blank/non-string input or a token
length error receives a false mask, zero placeholder row and an error message.
The mask means encoding succeeded; the tokenizer may accept a chemically
invalid string, so this is not a separate molecule-validation guarantee.
Runtime errors, CUDA out-of-memory conditions, nonfinite results and matrix
drift are raised. Use the mask when consuming outputs.

The metadata records the fixed model/revision/checkpoint, patch version,
readout, device, dtype, input-length rule, and all twelve random-map hashes.
CPU constructor RNG activity is isolated from the caller. Model parameters and
random-feature buffers are restored from the checkpoint, so a fresh encoder
must report the same matrix hashes. This does not guarantee bitwise identical
embeddings across GPU architectures, software versions or different numerical
precision. No global PyTorch gradient or RNG state is changed by the adapter.

## Validation status

The historical EN50K 500-molecule audit reported 18/18 numerical conditions
passing for HF deterministic evaluation under its recorded tolerances. This is
inherited evidence, not a new run of this extracted package.

`tests/test_molformer.py` runs a small regression without PyTorch or model
weights. It reproduces why `eval()` alone allows call-history changes, verifies
that the executable fix stops redraw, and checks idempotence, state-drift
detection, rejection of invalid matrices, failure-row alignment and propagation
of runtime OOM errors. These unit tests do not execute the official 768D encoder.

A **new real-checkpoint CPU smoke test** was completed on 2026-11-22 and is
recorded in [`reports/molformer_cpu_smoke.json`](../reports/molformer_cpu_smoke.json).
It used five explicit small SMILES, PyTorch 2.5.1+cpu, Transformers 4.44.2,
NumPy 2.3.5, Python 3.12.14, and four CPU threads. Batch sizes 1 and 3, reversed
input order after row alignment, and reloading the same checkpoint all gave
zero maximum absolute difference and zero relative L2 difference. All twelve
matrix hashes matched across reloads, and construction preserved CPU RNG state.

The same five inputs were also compared to the original Colo27 V2
`vanilla_direct.py` functions after only adapting their CUDA device calls to
CPU and removing the CUDA availability/synchronization calls. Model loading,
tokenization and pooling arithmetic were retained. That comparison also gave
zero differences. The report records the original source SHA-256 and the exact
device adaptations. This is a small CPU extraction-equivalence check; it does
not replace the historical 500-molecule audit or validate CUDA execution.

## Primary upstream references

- [IBM MolFormer repository](https://github.com/IBM/molformer)
- [Fixed HF implementation](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/blob/7b12d946c181a37f6012b9dc3b002275de070314/modeling_molformer.py)
- [Fixed HF model files](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/tree/7b12d946c181a37f6012b9dc3b002275de070314)

The adapter does not redistribute the original model implementation or weights.
The upstream model files and code retain their own notices and licensing.
