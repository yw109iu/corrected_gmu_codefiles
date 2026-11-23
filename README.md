# Molecular Encoder Fixes

Standalone inference fixes for MolFormer HF, UniMol2 and GROVER, extracted from the Colo27 V2 molecular embedding workflow. This repository makes the corrected computation, its provenance and a minimal extraction interface available to collaborators and future projects.

The encoders use pretrained checkpoints without retraining their learned parameters. The supported use is **frozen inference and RAW molecular embedding extraction**. Training and fine-tuning with these modifications require separate validation.

[中文说明](README.zh.md) · [Design](docs/design.md) · [Integration](docs/integration.md) · [Validation](docs/validation.md)

## Find the corrected code

| Model | Corrected implementation | Fix and model requirements | Runnable notebook | Validation |
| --- | --- | --- | --- | --- |
| MolFormer HF | [molformer.py](src/molecular_encoder_fixes/molformer.py) | [MolFormer notes](docs/molformer.md) | [MolFormer quickstart](notebooks/Quickstart_MolFormer.ipynb) | [Validation guide](docs/validation.md) |
| UniMol2 84M / 1.1B | [unimol2.py](src/molecular_encoder_fixes/unimol2.py) | [UniMol2 notes](docs/unimol2.md) | [UniMol2 quickstart](notebooks/Quickstart_UniMol2.ipynb) | [Validation guide](docs/validation.md) |
| GROVER | [grover.py](src/molecular_encoder_fixes/grover.py) | [GROVER notes](docs/grover.md) | [GROVER quickstart](notebooks/Quickstart_GROVER.ipynb) | [Validation guide](docs/validation.md) |

| Model | Computation corrected here | Representation |
| --- | --- | --- |
| MolFormer HF | Stop feature-map matrices being redrawn during frozen inference; check the actual module state and matrix identity | 768D, using the pinned HF model and its established pooling path |
| UniMol2 | Mask padding keys; use each molecule's effective length for Outer Product and Triangle Multiplication scaling | CLS: 768D for 84M; 1536D for 1.1B |
| GROVER | Zero the contribution of neighbor entries whose index is `0` before aggregation | With `hidden_size=800`: `both` 3200D; 3400D adds 200 RDKit descriptors |

The MolFormer legacy implementation has historical audit evidence, but its complete backend is **not included in this first standalone release**. The supported factory name is `molformer_hf`.

GROVER dimensions are derived from the supplied checkpoint. The 3200D/3400D figures apply when `hidden_size=800`; another checkpoint can have a different learned dimension. A public checkpoint is not automatically identical to the historical project checkpoint.

UniMol2 retains the production preprocessing semantics. For inputs over `max_atoms`, the upstream crop uses the global NumPy RNG; `feature_seed` controls conformer generation and does not fix that crop. Stability claims therefore cover inputs that are not cropped, or comparisons that reuse the same prepared features. A deterministic cropping policy would be a separately versioned change.

## Installation and first run

Use a separate Python environment for each model. Start with the corresponding notebook or read its model notes and dependency file:

| Model | Dependency file | Additional assets |
| --- | --- | --- |
| MolFormer HF | [molformer-requirements.txt](environments/molformer-requirements.txt) | Pinned Hugging Face model and tokenizer; a writable cache or a populated offline cache |
| UniMol2 | [unimol2-requirements.txt](environments/unimol2-requirements.txt) | `unimol-tools==0.1.3.post1` and the selected official checkpoint; use the historical Python 3.10 environment for reproduction |
| GROVER | [grover-requirements.txt](environments/grover-requirements.txt) | An explicit upstream GROVER source checkout and checkpoint; see the GROVER notes |

Choose the PyTorch build for the machine on which inference will run. The dependency files document the model environment requirements; they do not certify a new machine's CUDA, driver or package combination. Preserve the recorded environment when reproducing an existing experiment.

From the repository root, install this package into the selected model environment:

```bash
python -m pip install -e .
```

This installs the common NumPy result interface and command-line entry point. Install the selected model's dependencies as described in its notes before constructing the encoder.

```python
from molecular_encoder_fixes import create_encoder

encoder = create_encoder("molformer_hf", cache_dir="/path/to/model_cache")
result = encoder.encode(["CCO", "c1ccccc1", "CC(=O)O"], batch_size=32)

print(result.embeddings.shape)
print(result.valid_mask)
print(result.errors)
```

The example uses an explicit cache path; replace it with a writable directory on the inference machine. The quickstart notebooks expose the corresponding paths and parameters in their control cells.

Each notebook can launch an existing model environment through `MODEL_PYTHON`, or create one with `SETUP_ENVIRONMENT=True`. Environment creation uses the notebook kernel's Python; it does not install another Python version. Select Python 3.10 before preparing the historical UniMol2 recipe. The default PyTorch wheel source is CPU-only for smoke checks; choose a compatible CUDA build explicitly for GPU work. Extraction and stability checks then run inside the selected interpreter while logs remain visible in the notebook.

## Output contract

`EncodingResult` has one row per input molecule, in the same order:

| Field | Meaning |
| --- | --- |
| `embeddings` | Float32 array of shape `[N, D]`; invalid rows are placeholders |
| `valid_mask` | Boolean array of shape `[N]`; `True` denotes successful, finite model output |
| `errors` | Length-`N` list; `None` for success, error text for failed rows |
| `metadata` | Model, checkpoint, repair and extraction identity recorded by the encoder |

`valid_mask` describes extraction success. It is not a certificate of chemical validity. Keep failed rows aligned with the original inputs and exclude their placeholder values before fitting a transform or training a downstream model.

```python
usable_embeddings = result.embeddings[result.valid_mask]
failed_positions = [i for i, ok in enumerate(result.valid_mask) if not ok]
```

Model or environment setup errors stop initialization. Out-of-memory errors must be handled as resource failures, rather than being silently labeled as invalid molecules.

## Command-line interface

```bash
mef info
mef extract --model molformer_hf --input examples/smiles.csv --output outputs/molformer.npz --batch-size 32
mef compare outputs/reference.npz outputs/candidate.npz --atol 0.0002 --relative-l2-tol 0.0001
```

`info` reports the available entry points and environment information. `extract` writes the embeddings, input row identities, success mask and errors together with extraction metadata. `compare` checks RAW embeddings and matching row identities; its example tolerances are the historical MolFormer audit thresholds. Select and record the appropriate tolerances for another model or experiment.

See [integration examples](docs/integration.md) for UniMol2, GROVER and direct use of the repairs with an already loaded upstream model.

## Validation status

The historical model audits are treated as **basically passed for the project's intended use**. UniMol2 retains small floating-point differences documented in its audit; this is not a claim of bitwise equality.

The extraction into this independent package is a new code change. Its checks are recorded in [validation_report.json](reports/validation_report.json), with checkpoint-based CPU evidence kept separately:

| New real-checkpoint check | Result and scope | Report |
| --- | --- | --- |
| MolFormer HF | Five real molecules, 768D; batch-size, reverse-order and reload checks passed with zero absolute/L2 differences. The CPU-adapted Colo27 V2 reference also matched exactly. | [MolFormer CPU smoke](reports/molformer_cpu_smoke.json) |
| UniMol2 84M | Five real molecules with fixed prepared features; matched Colo27 V2 executions at batch sizes 1/3/5 and reverse order exactly. Standalone batch/order differences stayed below the historical thresholds. | [UniMol2 84M CPU smoke](reports/unimol2_84m_cpu_smoke.json) |
| GROVER public base checkpoint | Eight input rows, including two invalid rows; six successful 3400D outputs. Batch/order maximum absolute difference `3.8147e-6`; adding five padding columns changed repaired outputs by `0`, while restoring old aggregation reproduced the defect. | [GROVER CPU smoke](reports/grover_cpu_smoke.json) |

The UniMol2 CPU smoke used a limited Python 3.12 compatibility environment whose pandas version does not satisfy the old package's declared `pandas<2` constraint. It is evidence for the recorded small-sample inference, not a dependency-complete environment certification. The historical Python 3.10 recipe remains unchanged.

The GROVER smoke used the official public base checkpoint, SHA-256 beginning `47e09588`, rather than the historical Colo27 file beginning `78bab62e`. It verifies that public checkpoint's corrected inference and padding reproducer; it does not establish migration equivalence for the historical checkpoint or descriptor environment.

CUDA/GPU inference, UniMol2 1.1B and a new 500-molecule audit have not been established by these CPU checks. Follow [Independent_Validation.ipynb](notebooks/Independent_Validation.ipynb) and the [validation guide](docs/validation.md) to extend the evidence on the target runtime.

## Provenance and scope

The code baseline is the Google Drive copy of **`al-onthefly-molecule-v2-colo27`**, cross-checked against the frozen-embedding audit implementations. [Provenance records](provenance/) identify the source files used during extraction. Each model note identifies its upstream source, supported implementation and checkpoint requirements.

The package boundary ends at RAW embeddings and their success masks. Dataset-specific AL budgets, labels, calibration, IPCA, acquisition strategies and cluster scheduling remain with the consuming project. Pretrained weights and datasets are managed separately from Git. The existing Colo27/AL project is left unchanged by this extraction.

