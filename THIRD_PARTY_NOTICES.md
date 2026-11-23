# Sources and retained notices

The top-level [LICENSE](LICENSE) is retained from the Colo27 V2 source baseline.
It applies to this project's original extraction/adapter code. Upstream model
implementations and checkpoints retain their own terms and attribution.

| Upstream | Repository / model | Retained source-code notice |
| --- | --- | --- |
| IBM MolFormer | [official repository](https://github.com/IBM/molformer); HF model `ibm-research/MoLFormer-XL-both-10pct` | [Apache 2.0](LICENSES/MolFormer-Apache-2.0.txt) |
| DP Technology Uni-Mol | [official repository](https://github.com/deepmodeling/Uni-Mol); `unimol-tools==0.1.3.post1` | [MIT](LICENSES/Uni-Mol-MIT.txt) |
| Tencent AI Lab GROVER | [official repository](https://github.com/tencent-ailab/grover), inspected commit `40b6d97098e4508687912f3c05eca369fc2c6213` | [MIT and included notices](LICENSES/GROVER-MIT.txt) |

This repository provides inference fixes and small adapters. It does not
redistribute pretrained checkpoint bytes, training datasets or complete upstream
source trees. The corrected neighbor aggregation and its optional diff retain
the original operation's upstream attribution here. Model documentation links
to original source/weight distribution pages.

Source-file identities and license retrieval hashes are in [provenance](provenance/).
No new license is asserted over third-party weights.

