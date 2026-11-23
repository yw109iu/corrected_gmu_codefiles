# Changelog

## 0.1.0 — 2026-11-22

- Extract the MolFormer HF random-feature determinism fix, UniMol2 U4 padding
  correction, and GROVER zero-index neighbor masking into independent modules.
- Provide direct patch APIs, row-aligned embedding results, CLI extraction,
  per-model environment recipes, and four Notebook front ends.
- Retain original weight identities, preprocessing/readout policies and source
  provenance; no encoder retraining is performed.
- Add checkpoint-loading integrity checks, visible systemic errors and failure
  masks, reproducibility metadata, and raw-vector comparison helpers.
- Complete 47 regression tests and small real-checkpoint CPU checks for
  MolFormer HF, UniMol2 84M, and the official GROVER_base checkpoint.
- Check extraction equivalence against Colo27 V2 on five molecules for
  MolFormer HF and UniMol2 84M. GROVER uses a separately identified public
  checkpoint, so historical checkpoint equivalence remains unverified.
- CUDA, UniMol2 1.1B inference, full historical 500-molecule audits and new AL
  recall experiments are outside this release's executed verification.

See [the aggregate report](reports/validation_report.json) and model-specific
reports for exact environments, metrics and the UniMol2 preprocessing boundary.

