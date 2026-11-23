import numpy as np

from molecular_encoder_fixes import EncodingResult
from molecular_encoder_fixes.workflow import stability_suite


class ObservableEncoder:
    def __init__(self, leak_batch_width=False):
        self.calls = []
        self.leak_batch_width = leak_batch_width

    def encode(self, smiles, *, batch_size):
        self.calls.append((list(smiles), batch_size))
        values = [[len(smiles_value), sum(map(ord, smiles_value))] for smiles_value in smiles]
        array = np.asarray(values, dtype=np.float32)
        if self.leak_batch_width:
            array *= batch_size
        return EncodingResult(array, np.ones(len(smiles), dtype=bool), [None] * len(smiles))


def test_suite_performs_new_forwards_and_restores_order():
    encoder = ObservableEncoder()
    report = stability_suite(encoder, ["CCO", "c1ccccc1", "CCN"])
    assert report["passed"]
    assert len(encoder.calls) == 4
    assert encoder.calls[-1][0] == ["CCN", "c1ccccc1", "CCO"]
    assert report["migration_equivalence_to_colo27_v2"] == "not_tested_by_this_suite"


def test_suite_detects_batch_dependent_encoder():
    report = stability_suite(ObservableEncoder(leak_batch_width=True), ["CCO", "CCCC"])
    assert not report["passed"]
    assert report["checks"][1]["max_relative_l2"] > 0

