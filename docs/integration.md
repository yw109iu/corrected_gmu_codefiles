# Integration into another project

## Start in a model environment

Install this package from its root with `python -m pip install -e .`, using the same Python interpreter that has the selected model dependencies. The base install supplies NumPy and the common interface. Read the corresponding [MolFormer](molformer.md), [UniMol2](unimol2.md) or [GROVER](grover.md) notes before preparing weights.

For dependency conflicts, run one model per interpreter and exchange results through the CLI output files. A project can combine the aligned results after extraction without importing every backend in one process.

The notebooks expose `MODEL_PYTHON` for an existing model interpreter and `SETUP_ENVIRONMENT` for optional creation. `prepare_environment` creates a venv with the notebook kernel's Python, installs the chosen PyTorch build, the model requirements and this package, then runs `pip check`. It does not install another Python version. For the historical UniMol2 dependency recipe, select a Python 3.10 notebook kernel first. The newly recorded Python 3.12 UniMol2 CPU smoke has an explicitly documented pandas dependency exception and is not the setup recipe.

`workflow.run_extraction` and `workflow.run_stability_validation` execute through the chosen interpreter. A notebook kernel can therefore control a separately installed model environment without importing that model's dependencies itself. The default wheel source in the notebook is CPU-only; configure an appropriate CUDA wheel source before GPU use.

## Factory interface

```python
from molecular_encoder_fixes import create_encoder

smiles = ["CCO", "c1ccccc1", "CC(=O)O"]
encoder = create_encoder("molformer_hf", cache_dir="/models/hf_cache")
result = encoder.encode(smiles, batch_size=32)
```

The accepted names are:

| Factory name | Backend |
| --- | --- |
| `molformer_hf` | Pinned Hugging Face MolFormer implementation |
| `unimol2_84m` | UniMol2 84M |
| `unimol2_1p1b` | UniMol2 1.1B |
| `grover` | Explicit GROVER checkout and checkpoint |

UniMol2 examples use the same repaired encoder logic for both sizes:

```python
encoder = create_encoder("unimol2_84m", feature_seed=42, max_atoms=128)
result = encoder.encode(smiles, batch_size=32)

large_encoder = create_encoder(
    "unimol2_1p1b",
    checkpoint="/models/unimol2/1.1B/checkpoint.pt",
    cache_dir="/models/unimol2_staging",
    feature_seed=42,
    max_atoms=128,
)
large_result = large_encoder.encode(smiles, batch_size=8)
```

Supply the actual 1.1B checkpoint and staging location on the machine that performs inference. The staging mechanism and package-owned cache requirements are documented in [unimol2.md](unimol2.md).

For UniMol2 molecules exceeding `max_atoms`, the upstream atom selection uses global NumPy randomness; `feature_seed` only controls conformer generation. This production behavior is preserved. When checking padding/order stability for such molecules, reuse the same prepared features through the direct repaired-model API. A complete extraction repeatability run that prepares new crops also tests preprocessing randomness and cannot attribute every difference to padding.

GROVER requires an upstream source checkout and checkpoint:

```python
encoder = create_encoder(
    "grover",
    repo_path="/sources/grover",
    checkpoint="/models/grover/model.pt",
    fingerprint_source="both",
    include_rdkit=True,
)
result = encoder.encode(smiles, batch_size=32)
```

With a `hidden_size=800` checkpoint, the GROVER output with descriptors has 3400 components. Set `include_rdkit=False` to request its 3200D learned `both` representation. Other checkpoint dimensions are derived from `hidden_size`. Record the checkpoint and descriptor choice as part of the feature identity. Do not substitute a public base checkpoint for the historical project checkpoint while retaining the old feature identity.

## Preserve input identity and masks

```python
import numpy as np

ids = np.asarray(["mol_a", "mol_b", "mol_c"])
assert len(ids) == len(result.valid_mask)

X = result.embeddings[result.valid_mask]
successful_ids = ids[result.valid_mask]
failed = [(str(ids[i]), result.errors[i])
          for i in range(len(ids)) if not result.valid_mask[i]]
```

Keep the full row mapping when saving outputs. If labels or other views are present, apply the intended mask policy by original row identity. Dropping failed rows independently in different models can otherwise pair a vector with the wrong molecule or label.

Masking and preprocessing are separate decisions. For example, a project may require all selected views to succeed, or it may support per-view missing features. That scientific policy belongs to the consuming project and should be stated explicitly.

## Use the repairs with an upstream model

The model modules expose their repair entry points in addition to the convenience encoders:

| Entry point | Caller responsibility |
| --- | --- |
| `apply_molformer_fix(model)` | Use the supported HF architecture; retain its returned guard and call `guard.verify()` during extraction |
| `apply_unimol2_fix(model)` | Load the supported UniMol2 implementation and keep the repaired pair-update hooks installed |
| `collate_unimol2(model, items)` | Construct attention key masks for the prepared feature records before the model forward |
| `apply_grover_fix(repo_path=None)` | Load the intended GROVER source, apply the process-local aggregation correction, and check its returned report |

Read each function's docstring and model note for its exact signature and supported upstream structure. For UniMol2, installing the pair hooks alone does not replace the repaired collation step. For MolFormer, modifying a configuration object alone does not guarantee that the internal feature maps have changed. For GROVER, already imported aliases of the aggregation function must receive the same corrected implementation.

Direct repairs leave model construction, checkpoint validation, input preparation, readout and result packaging with the caller. The convenience encoders compose those responsibilities for the supported frozen extraction paths.

## CLI and recorded results

```bash
mef extract --model unimol2_84m --input examples/smiles.csv --output outputs/unimol2.npz --batch-size 32
mef extract --model grover --input examples/smiles.csv --output outputs/grover.npz --grover-repo /sources/grover --checkpoint /models/grover/model.pt
```

`examples/smiles.csv` contains public, small molecule strings for a smoke run. Use separate output paths for different models and configurations. Keep the result metadata with its embeddings, row identity, success mask and errors.

The standalone notebooks provide the same operations through parameter cells. They can be opened on the inference machine or in an already prepared Jupyter session; all model computation remains in the Python package.

## Replace an existing project implementation

1. Freeze the original extractor, preprocessing configuration, checkpoint and reference inputs.
2. Run the standalone encoder on those same prepared inputs or the same deterministic preprocessing path.
3. Compare RAW embeddings, row identities, failure masks and both error thresholds using the [validation procedure](validation.md).
4. Save the comparison report and environment identities.
5. Update the consuming project to a fixed package version and repeat a small integration run.

Successful RAW migration comparisons establish the extraction boundary. A change in downstream preprocessing, reduction or AL parameters needs its own evaluation.

