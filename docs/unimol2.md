# UniMol2: standalone U4 frozen inference

This module extracts the complete `mask_both` correction from Colo27 V2. It
supports the already-used 84M / 768D and 1.1B / 1536D molecular CLS paths with
`unimol-tools==0.1.3.post1`. The pretrained encoder parameters are not retrained.

## Find the corrected code

| Entry | Purpose |
| --- | --- |
| [`apply_unimol2_fix`](../src/molecular_encoder_fixes/unimol2.py) | Install OPM and triangle pre-hooks on an upstream model. |
| [`collate_unimol2`](../src/molecular_encoder_fixes/unimol2.py) | Apply the attention key mask after the upstream collator. |
| [`UniMol2Encoder`](../src/molecular_encoder_fixes/unimol2.py) | Load, prepare molecules, apply all three changes and extract CLS vectors. |
| [`test_unimol2.py`](../tests/test_unimol2.py) | Padding-width regression probes and row/error contract tests. |

The standalone module has no dependency on an AL loop, IPCA, dataset shards,
the original audit package, or a particular filesystem layout.

## The three changes

| Location | Historical behavior | U4 behavior |
| --- | --- | --- |
| Attention softmax | Padding key columns could retain additive bias zero and enter normalization. | Set padding key columns to negative infinity; CLS stays valid. |
| Outer product | The mask scale and normalization depend on batch width `L`. | Recompute them with the individual valid length `t_i`, including CLS. |
| Triangle multiplication | The upstream module scales each branch with `1/sqrt(L)`. | Compensate the incoming pair mask so each branch uses `1/sqrt(t_i)`. |

The formulas preserve the audited implementation, including the OPM `1e-3`
normalization constant. `apply_unimol2_fix` is idempotent for models patched by
this library. It rejects an already-marked historical patch to prevent double
triangle scaling. Both the installation function and corrected collator are
required when integrating directly with an upstream model.

## Environment and weights

Use a separate Python 3.10 environment, matching the historical audit's UniMol
profile, and install a PyTorch build appropriate to the target machine, then
install `environments/unimol2-requirements.txt` and this repository. Other Python
versions need their own installation validation. The retained CPU-side version
recipe comes from the audit environment helper; it has not been freshly
installed in this release's execution environment. RDKit is required by the
upstream conformer generator. Record
the exact resolved PyTorch, RDKit and CUDA versions with each run; this release
does not claim to have rerun all historical machine configurations.

84M uses the package-managed official checkpoint and download behavior. An
optional `cache_dir` redirects the upstream cache only while loading. After
loading, the wrapper reads the actual toolkit-selected `model.pretrain_path`
and records that file's size and SHA-256. The automatic package downloader does
not pin a Hugging Face revision; the returned metadata therefore leaves
`revision` unknown rather than inventing one. To reproduce a specific run,
prepopulate its cache with the expected immutable file and compare the returned
SHA-256 to the run's saved identity before using its results.

1.1B requires an explicit full local checkpoint. The loader uses the audited
`modelzoo/1.1B/checkpoint.pt` symlink layout under a writable `cache_dir`, or under
`~/.cache/molecular-encoder-fixes/unimol2-1p1b` by default. It refuses an existing
different file or symlink. Symlink permission is required, including on Windows.
The upstream module's global `WEIGHT_DIR` value is restored after loading. The
recorded path, size and mtime follow the original source; they are not a
cryptographic identity guarantee. No checkpoints are bundled in Git.

During construction, the wrapper observes the original `load_state_dict`
result and requires all backbone parameters to be present. Tensor shape
compatibility is enforced by the original PyTorch load. Only the missing
`classification_head.*` parameters are permitted, because the actual upstream
forward returns `cls_repr` before using that head. Extra checkpoint keys may
only belong to unused `classification_head.*`, `classification_heads.*` or
`lm_head.*` prefixes. Missing backbone or unknown non-head keys stop loading.
The original class method is restored even when loading fails; the guard does
not read the large checkpoint a second time or change loaded tensor values.

## Minimal independent usage

```python
from molecular_encoder_fixes.unimol2 import UniMol2Encoder

encoder = UniMol2Encoder(size="84m", device="cuda")
result = encoder.encode(["CCO", "c1ccccc1"], batch_size=32)
print(result.embeddings.shape)  # (2, 768)
print(result.valid_mask)

# A separate process/environment is recommended for the large model.
large = UniMol2Encoder(
    size="1.1b", device="cuda",
    checkpoint="/models/unimol2/1.1B/checkpoint.pt",
    cache_dir="/scratch/unimol2-stage",
)
```

Preprocessing follows the original extraction defaults: `feature_seed=42`,
`max_atoms=128`, `mode="fast"`, `remove_hs=False`, `multi_process=False`.
Preparation runs sequentially in this minimal reusable encoder. The original
parallel pool and shard scheduling are outside this library's numerical fixes.
`max_atoms` is the upstream feature generator's limit. In this exact toolkit,
`mol2unimolv2` removes hydrogens and, when the remaining atom count exceeds the
limit, chooses the retained atom mask with global `np.random.shuffle`.
**`feature_seed` does not fix this crop selection.** The wrapper retains this
production behavior and records
`crop_policy="upstream_global_numpy_shuffle_if_over_max_atoms"`; it does not
silently reseed NumPy or replace the cropping algorithm. Padding/order
stability claims require no cropping, or reuse of the identical already-
prepared feature records. Raising `max_atoms` or controlling/caching cropped
features is an explicit change to the encoding specification.

Results preserve input row order. Explicit invalid-SMILES/empty-molecule
failures and isolated non-finite model results produce a NaN vector,
`valid_mask=False` and error text. These use `MoleculeEncodingError`; non-finite
batch results are split to isolate failed rows. The wrapper checks RDKit
parsing before running the unchanged upstream feature generator.
Always use the mask; never feed invalid vectors into training or statistics.
OOM and other recognized memory-capacity failures are raised and are not
misclassified as chemical failures. Unknown forward RuntimeError/ValueError,
unexpected output shapes, missing preprocessing dependencies and programming
errors also propagate instead of becoming an all-invalid result.
Loading/version/architecture errors fail immediately. TF32 is disabled during forward calls and previous backend
flags are restored afterwards.

## Provenance and validation boundary

The numerical patch and preparation settings come from:

- Colo27 V2 `src/al_onthefly/embedding/extractors/vanilla/a848_unimol_extract.py`,
  especially `install_mask_both`, `collate_mask_both` and `load_model`.
- The sibling `a848_unimol_1p1b_extract.py`, especially `model_and_features`.

The audit adapter used `remove_hs=True`, whereas these production extractors
used `remove_hs=False`. This wrapper preserves the production setting. The U4
formulas can be cross-checked with the audit; vectors from these two different
preprocessing settings must not be claimed identical without a separate test.

Source SHA-256 values and Drive identities are recorded in the repository's
provenance manifest. The independent wrapper adds lazy imports, row results,
guarded patch installation and temporary cache override restoration. These are
packaging changes; the three audited correction formulas are unchanged.

The historical project conclusion is **basically passed / usable for subsequent
experiments**. Very small UniMol2 residuals remain in the historical audit, and
some samples exceed the strict absolute-error threshold. This does not mean
bitwise equality on arbitrary hardware.

The weight-free regression tests demonstrate the padding mechanisms and the
actual patch entry points. All twelve UniMol2 tests were executed successfully
with CPU PyTorch 2.5.1. They remain explicitly skippable when PyTorch is absent.
Training or fine-tuning behavior has not been validated by the frozen-inference
audit.

## Actual 84M CPU comparison in this independent package

[`reports/unimol2_84m_cpu_smoke.json`](../reports/unimol2_84m_cpu_smoke.json)
records an actual five-molecule pretrained-model run. The standalone wrapper
was compared with the original Colo27 V2 `load_model`, `install_mask_both`,
`collate_mask_both` and `encode` definitions extracted without pipeline imports.
Both paths loaded the same weight file and reused the same prepared features.
Preparation hashes were also checked for the public string API.

| Check | Maximum absolute difference | Maximum relative L2 |
| --- | ---: | ---: |
| Standalone vs original source, identical execution batches | 0 | 0 |
| Public `encode` vs original source, batch 3 | 0 | 0 |
| Batch 1 vs reference batch 3 | 7.62939453125e-6 | 7.344748400005387e-8 |
| Batch 5 vs reference batch 3 | 1.220703125e-4 | 2.2404640132861998e-7 |
| Reversed input, batch 3, realigned by row | 6.103515625e-5 | 1.2908894338143233e-7 |

All listed conditions met the original absolute `2e-4` and relative `1e-5`
thresholds. All five public API rows were successful. The four relevant toolkit
source hashes matched the historical audit. This is a CPU small-sample result;
GPU behavior, 1.1B, and the complete historical sample remain outside this run.

The exact official weight tested was:

- Repository: `dptech/Uni-Mol2`.
- Revision: `bf37d253c0f5ac61f468137eb00059978a104ff0`.
- File: `modelzoo/84M/checkpoint.pt`, 336,632,021 bytes.
- SHA-256: `5b9241630f1cf0b173fb06d1e76096e5daf5f91c3e51b066ba69524dafe60e35`.

The smoke environment used Python 3.12, NumPy 1.26.4, pandas 2.2.3,
Numba 0.61.2, RDKit 2025.09.2 and PyTorch 2.5.1+cpu. pandas 2.2.3 does not satisfy
the toolkit's declared `pandas<2` constraint. The successful inference therefore
establishes only this measured compatibility case; it does not certify a
dependency-complete Python 3.12 installation or replace the retained historical
Python 3.10 environment recipe.
