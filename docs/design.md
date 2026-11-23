# Design and extraction boundary

## Purpose

Provide one discoverable source for the corrections already used in the Colo27 V2 workflow, with model-specific implementations that another research project can import without the original AL repository.

The user-selected extraction baseline is `al-onthefly-molecule-v2-colo27`. The frozen-embedding audit code provides a cross-check of the repair semantics. Source-file identities belong in [provenance](../provenance/); checkpoint and upstream implementation identities belong in each model's recorded metadata.

## Ownership of components

| Component | Responsibility |
| --- | --- |
| `src/molecular_encoder_fixes/molformer.py` | HF model loading, deterministic feature-map handling, established readout and fixed-matrix checks |
| `src/molecular_encoder_fixes/unimol2.py` | UniMol2 input preparation, U4 key/Outer Product/Triangle fixes, model-specific loading and CLS readout |
| `src/molecular_encoder_fixes/grover.py` | GROVER source loading, padding-safe neighbor aggregation, fingerprint generation and optional descriptor concatenation |
| `common.py` | A row-preserving result contract with successful-row finite-value checks |
| `validation.py` | RAW-output comparisons with explicit masks and per-molecule error criteria |
| `cli.py` | File input/output and composition of the public interfaces |
| `workflow.py` | Notebook-controlled environment preparation and model-interpreter subprocesses for extraction and stability checks |
| `notebooks/` | Parameters, model preparation and calls into the Python implementation |
| `environments/` | Separate model dependency specifications and preparation notes |
| Consuming project | Stable input IDs, scientific dataset policy, calibration, reduction, AL, scheduling and experiment analysis |

The central package imports NumPy and common interfaces without loading every model dependency. Loading a selected encoder imports that model's backend. Each model can run in a separate interpreter when dependencies differ.

## What is shared and what remains model-specific

All encoders return `EncodingResult(embeddings, valid_mask, errors, metadata)` and preserve input row order. Failure records and model identity use a common external shape.

The models retain their own tokenization, graph construction, conformer preparation, pooling and checkpoint loading. The fixes operate at different points in the computation:

| Model | Relevant state or tensor | Correction |
| --- | --- | --- |
| MolFormer HF | Random feature-map matrices used by attention | Keep the matrices fixed during inference and verify their identity |
| UniMol2 | Attention key columns and the position-length factors in pair updates | Exclude padding keys and use each molecule's effective length, including CLS |
| GROVER | Gathered neighbor vectors associated with zero padding indices | Set padding contributions to zero before summation |

There is no single generic padding switch that implements all three corrections. A shared output interface does not make different model variants, checkpoints or preprocessing policies interchangeable.

## Representation identity

An embedding is identified by more than a model family name. Record at least:

- Package and repair version.
- Upstream implementation version or revision.
- Checkpoint identity and model size.
- Input preprocessing configuration and relevant random seeds.
- Readout and concatenation options.
- Runtime precision, software and device when comparing numerical results.

For MolFormer, the HF revision is fixed at `7b12d946c181a37f6012b9dc3b002275de070314`; fixed random-feature state is part of the effective inference identity. For UniMol2, `unimol-tools==0.1.3.post1` defines the supported hook structure in this release. For GROVER, the source checkout and checkpoint must be supplied explicitly.

For a `hidden_size=800` GROVER checkpoint, a 3400D vector consists of 3200D learned `both` features plus 200D RDKit descriptors. `include_rdkit=False` changes that representation to 3200D. The learned dimension for `both` is `4 * hidden_size`, and another checkpoint can therefore produce a different dimension. These outputs should use distinct feature identities in a downstream cache. A public base-model checkpoint and the historical project checkpoint are separate identities unless their actual file hashes match.

The UniMol2 wrapper retains the production extractor's `remove_hs=False` input policy. Some historical audit paths used `remove_hs=True`. A source-level repair comparison can use either controlled input policy, but an embedding migration comparison must keep the preprocessing policy identical on both sides.

The upstream UniMol2 atom crop for molecules exceeding `max_atoms` uses the global NumPy RNG. `feature_seed` governs RDKit conformer generation and does not alone identify the retained atoms. This package preserves that production behavior. For those inputs, record or reuse the actual prepared features when isolating padding effects. Introducing deterministic cropping requires a new preprocessing identity and separate validation.

## Result and failure semantics

Every input produces an output position. A failed molecule keeps its position with `valid_mask=False` and a text error. Its embedding is a placeholder. A successful row must be finite and have no error.

Input parse failures and per-molecule inference failures must be distinguishable from failed model initialization, incompatible source versions and resource exhaustion. The latter are conditions for the caller to resolve. They cannot be hidden by returning a result that labels an entire dataset invalid.

The success mask does not replace a project's chemical validity policy. A language model may tokenize a string even when a cheminformatics validation step would reject it.

## Evolution and current-project integration

This extraction leaves the current Colo27 workflow unchanged. After standalone migration comparisons pass, a consuming project can depend on a fixed version of this package and remove its duplicate repair implementation in a separately reviewed change.

Future fixes should be made here with an explicit model/version scope, a reproducer and validation evidence. A downstream project should record the package version it actually used rather than silently following the latest source state.

Fresh small-sample CPU checkpoint comparisons have been executed for MolFormer HF, UniMol2 84M and an official public GROVER base checkpoint; see the [validation guide](validation.md). They support the recorded inference paths and fixture conditions. The public GROVER file is distinct from the historical project file, so its smoke is not historical checkpoint migration evidence. Target GPU execution and UniMol2 1.1B remain separate validation tasks. The UniMol2 CPU compatibility smoke does not certify the historical dependency recipe on Python 3.12.

First-release scope is frozen inference. Gradient behavior, optimization, training-time stochasticity and compatibility with prior training recipes need separate tests before a training or fine-tuning claim is made.

