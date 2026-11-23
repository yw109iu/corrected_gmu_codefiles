# Validation and evidence boundaries

## Three different questions

| Question | Evidence required | Status in this extraction |
| --- | --- | --- |
| Did the historical repairs reduce the identified instability? | Original implementation, controlled audit inputs and original numerical reports | Historical project conclusion: basically passed for intended use; UniMol2 small residual differences retained |
| Does this independent package satisfy its interfaces and reproduce the intended repair operations? | Current executable tests, source checks and packaging checks | Actual results are recorded in [validation_report.json](../reports/validation_report.json) |
| Does the standalone package reproduce the original corrected checkpoint outputs on a prepared model machine? | Same checkpoint/input/preprocessing, fresh reference and standalone forwards, row/mask checks and numerical comparison | Fresh small-sample CPU reference comparisons passed for MolFormer HF and UniMol2 84M; GPU and 1.1B remain untested |

Fresh checkpoint-based CPU inference was executed in prepared model environments during this extraction. A skipped model test is not a passed checkpoint comparison, and a CPU smoke does not establish GPU equivalence. Historical audit results remain separate from the new evidence below.

## Newly executed CPU checkpoint evidence

| Path | Fixture and reference | New numerical result | Report |
| --- | --- | --- | --- |
| MolFormer HF | Five real molecule strings; fixed revision/checkpoint, CPU device | Batch sizes 1/3, reverse input order and checkpoint reload: maximum absolute and relative L2 differences `0`. CPU-adapted Colo27 V2 `load_model`/`encode` also matched with differences `0`; 12 map identities matched on reload | [molformer_cpu_smoke.json](../reports/molformer_cpu_smoke.json) |
| UniMol2 84M | Five real molecules, fixed prepared atom/coordinate features, official 84M checkpoint, CPU device | Standalone versus original Colo27 V2 logic matched exactly for batch 1/3/5 and reverse order. Across standalone batch/order conditions: maximum absolute difference `1.220703125e-4`, maximum relative L2 `2.2404640132861998e-7`; both below historical thresholds | [unimol2_84m_cpu_smoke.json](../reports/unimol2_84m_cpu_smoke.json) |
| GROVER official public base | Eight rows with six valid molecules, single-atom and duplicate inputs, plus two invalid rows; fixed public checkpoint and explicit upstream source commit | Batch 1/3/8 and input permutation: maximum absolute difference `3.814697265625e-6`. Five extra neighbor-padding columns: repaired full-model difference `0`, while the restored old aggregation differed by `1.5565581321716309` and reproduced the bug. Pure 3200D output and the first 3200 components of the 3400D output matched exactly; the last 200 matched independently generated descriptors | [grover_cpu_smoke.json](../reports/grover_cpu_smoke.json) |

The MolFormer reference adaptation changed only CPU device placement and removed CUDA availability/synchronization calls; model, tokenizer and pooling computation were retained. The report records these adaptations explicitly.

The UniMol2 smoke used Python 3.12.14, PyTorch 2.5.1+cpu, `unimol-tools==0.1.3.post1` and pandas 2.2.3. That pandas version does not meet the old package's declared `pandas<2` constraint. The result is a bounded compatibility smoke for these inputs, not a complete dependency installation or a replacement for the historical Python 3.10 recipe. Prepared-feature hashes and the official checkpoint hash are recorded in the report.

The GROVER check used the official public base checkpoint with SHA-256 `47e095880d71baf29ea6f6253473cd56d5406213fa82959c6e14ea469e06b1de`, at upstream commit `40b6d97098e4508687912f3c05eca369fc2c6213`. The historical Colo27 checkpoint hash starts `78bab62e`; these are different files. The smoke establishes the public checkpoint's corrected inference and an exercised whole-model padding reproducer, not historical checkpoint migration equivalence. RDKit/descriptastorus versions also differ from the historical environment. Its report records its own `allclose` and summary error conventions; do not relabel them as the original 500-molecule per-condition audit.

These reports do not establish CUDA behavior, UniMol2 1.1B behavior or a new 500-molecule whole-model audit.

## Repair-specific checks

| Model | Reproducer | Required invariant |
| --- | --- | --- |
| MolFormer HF | Repeated forwards, intervening calls, different extraction order and batch sizes | The actual random feature-map matrices stay unchanged; matched input outputs remain within selected numerical tolerances |
| UniMol2 | Same prepared molecule features in batches with different padding widths | Padding keys are excluded; Outer Product and Triangle Multiplication use the molecule's effective length including CLS |
| GROVER | Add zero neighbor indices or change the maximum neighbor width through different batch partners | Extra padding entries contribute zero to aggregation, even when hidden row 0 is nonzero |

Synthetic operator checks test the local failure mechanism. Whole-model tests are still necessary because input preparation, import aliases, checkpoint loading and readout can independently change the result.

## RAW comparison metrics

For each jointly successful molecule with reference vector `z` and candidate `z_prime`, compute:

$$
d_{\mathrm{abs}} = \max_j |z'_j-z_j|,
\qquad
d_{\mathrm{rel}} = \frac{\lVert z'-z\rVert_2}{\max(\lVert z\rVert_2,10^{-15})}.
$$

The numerical condition fails if **either** metric is strictly greater than its corresponding threshold. This uses two independent thresholds, not NumPy's combined per-component `atol + rtol * abs(reference)` rule.

Cosine similarity is supplementary: multiplying a vector by two preserves its direction but changes its magnitude. Never accept a migration comparison based only on cosine similarity.

Historical thresholds explicitly documented in the project are:

| Model | Maximum absolute difference | Maximum relative L2 difference |
| --- | ---: | ---: |
| MolFormer | `2e-4` | `1e-4` |
| UniMol2 | `2e-4` | `1e-5` |

Choose and record the applicable GROVER tolerance from the experiment's approved baseline and runtime precision. The comparison helper's default relative L2 threshold is `1e-5`; do not interpret that default as a universal model or device guarantee.

UniMol2 U4 reduced the structural padding dependency to very small relative differences in the historical tests. Some samples still exceeded the strict absolute threshold. The project accepts those residuals as basically passed for use; the raw threshold failures remain visible in numerical reports.

## Migration comparison procedure

Use the same molecules and ordering, checkpoint, model size, precision, readout, preprocessing and descriptor options. For UniMol2, cache or otherwise preserve the same prepared atom order, coordinates, crop and seed when isolating a forward-computation change. Rebuilding a different conformer is an input change.

The standalone UniMol2 wrapper retains the Colo27 production setting `remove_hs=False`; some historical audit input paths used `remove_hs=True`. Use matching production settings for the before/after migration comparison. A different hydrogen policy can change the input and should not be interpreted as a failed repair.

For a molecule exceeding `max_atoms`, the actual upstream toolkit uses `np.random.shuffle` through the global NumPy RNG when cropping atoms. The configured `feature_seed` controls RDKit conformer generation, not that crop. This package deliberately preserves Colo27's numerical preprocessing semantics. Stability claims are therefore restricted to inputs that do not trigger cropping, or comparisons that reuse identical prepared atom/coordinate features. A future deterministic crop would need a distinct preprocessing version and its own migration evaluation.

1. Save reference RAW embeddings from the original corrected Colo27 V2 implementation, including row identities and failure masks.
2. Run this standalone package into a separate output path.
3. Require equal input row identities and equal success masks. Report all mask differences.
4. Compare every jointly successful RAW vector with the chosen absolute and relative L2 criteria.
5. Save the metrics, failed row positions, source/weight identities and runtime information together.

The CLI compares its own result-file contract:

```bash
mef compare outputs/reference.npz outputs/candidate.npz --atol 0.0002 --relative-l2-tol 0.00001
```

Both files must include identical `ids`, `smiles` and `row_index` arrays. External reference formats must be explicitly converted while preserving the original identities. Empty jointly valid sets do not count as a successful comparison.

Compare RAW embeddings before standardization or IPCA. A low-dimensional projection can hide a change along discarded directions.

## Real extraction order tests

Reordering an already computed embedding array only tests array indexing. To test extraction order, reorder the molecular inputs, perform another model forward, and restore the results to the original positions:

```python
import numpy as np
from molecular_encoder_fixes import EncodingResult
from molecular_encoder_fixes.validation import compare_results

reference = encoder.encode(smiles, batch_size=32)
permutation = np.random.default_rng(42).permutation(len(smiles))
changed = encoder.encode([smiles[i] for i in permutation], batch_size=7)
inverse = np.argsort(permutation)
aligned = EncodingResult(
    changed.embeddings[inverse],
    changed.valid_mask[inverse],
    [changed.errors[i] for i in inverse],
    changed.metadata,
)
report = compare_results(reference, aligned, atol=2e-4, relative_l2_tol=1e-5)
```

Record that this example changes both order and batch size. Add separate controls when determining which factor causes a failure: same grouping with row swaps, changed partners with fixed width, explicit extra padding, and intervening model calls. Positional inverse mapping remains unambiguous even when molecule IDs or SMILES are duplicated.

## Recording a validation result

Retain at least the package/source version, checkpoint identity, input identity, prepared-feature identity where relevant, model options, dtype, device, software versions, actual test counts, skipped checks and comparison thresholds. A result should state which of the three questions at the start of this document it answers.

The first release does not establish training or fine-tuning equivalence. Those tasks require gradient, optimizer and training-state checks beyond frozen embedding stability.

