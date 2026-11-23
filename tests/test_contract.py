import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from molecular_encoder_fixes import EncodingResult
from molecular_encoder_fixes.cli import read_input, save_result
from molecular_encoder_fixes.validation import compare_files, compare_results
from molecular_encoder_fixes import cli


def result(values, mask=None):
    a = np.asarray(values, dtype=np.float32)
    mask = np.ones(len(a), dtype=bool) if mask is None else np.asarray(mask)
    return EncodingResult(a, mask, [None if x else "input failed" for x in mask])


def test_base_import_does_not_load_models():
    # This must work inside the lightweight controller/Notebook environment.
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c",
                    "import sys; import molecular_encoder_fixes; "
                    "assert 'torch' not in sys.modules; "
                    "assert 'unimol_tools' not in sys.modules; "
                    "assert 'grover.model.models' not in sys.modules"],
                   check=True, env=environment)



def test_failed_rows_cannot_silently_shift_the_dataset(tmp_path):
    value = result([[1, 2], [0, 0], [3, 4]], [True, False, True])
    path = tmp_path / "output.npz"
    metadata = save_result(path, value, smiles=["CCO", "bad", "CCN"], ids=["a", "b", "c"])
    with np.load(path, allow_pickle=False) as data:
        assert data["ids"].tolist() == ["a", "b", "c"]
        assert data["valid_mask"].tolist() == [True, False, True]
        assert data["errors"][1] == "input failed"
        np.testing.assert_array_equal(data["embeddings"][2], [3, 4])
    assert metadata["failed_rows"] == 1
    assert json.loads(path.with_suffix(".metadata.json").read_text())["rows"] == 3


def test_nonfinite_success_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        result([[1, float("nan")]])


def test_mask_and_error_must_agree():
    with pytest.raises(ValueError, match="Failed rows"):
        EncodingResult([[0]], [False], [None])


def test_cosine_one_is_not_sufficient_for_equivalence():
    report = compare_results(result([[3, 4]]), result([[6, 8]]))
    assert report["min_cosine_similarity"] == pytest.approx(1)
    assert report["max_relative_l2"] == pytest.approx(1)
    assert not report["passed"]


def test_all_invalid_results_do_not_count_as_validation_pass():
    report = compare_results(result([[0, 0]], [False]), result([[0, 0]], [False]))
    assert not report["passed"]
    assert report["compared_rows"] == 0


def test_matching_successes_cannot_hide_mask_mismatch():
    report = compare_results(result([[1], [0]], [True, False]), result([[1], [9]]))
    assert report["max_absolute_difference"] == 0
    assert not report["passed"]
    assert report["mask_mismatch_rows"] == [1]


def test_permuted_file_rows_are_rejected(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    save_result(a, result([[1], [2]]), smiles=["CCO", "CCN"], ids=["x", "y"])
    save_result(b, result([[2], [1]]), smiles=["CCN", "CCO"], ids=["y", "x"])
    with pytest.raises(ValueError, match="row identity"):
        compare_files(a, b)


def test_input_csv_does_not_drop_an_empty_smiles(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("id,smiles\nx,CCO\ny,\nz,CCN\n")
    smiles, ids = read_input(path)
    assert smiles == ["CCO", "", "CCN"]
    assert ids == ["x", "y", "z"]


def test_existing_result_is_not_overwritten(tmp_path):
    path = tmp_path / "output.npz"
    save_result(path, result([[1]]), smiles=["CCO"], ids=["x"])
    with pytest.raises(FileExistsError):
        save_result(path, result([[2]]), smiles=["CCO"], ids=["x"])


def test_cli_all_failed_is_nonzero_and_keeps_diagnostics(tmp_path, monkeypatch):
    class FailedEncoder:
        def encode(self, smiles, *, batch_size):
            return result(np.zeros((len(smiles), 2)), [False] * len(smiles))
    monkeypatch.setattr(cli, "create_encoder", lambda *args, **kwargs: FailedEncoder())
    source = tmp_path / "input.csv"
    source.write_text("id,smiles\na,bad\nb,also-bad\n")
    target = tmp_path / "result.npz"
    with pytest.raises(SystemExit) as exc:
        cli.main(["extract", "--model", "molformer_hf", "--input", str(source), "--output", str(target)])
    assert exc.value.code == 1
    assert target.exists()
    assert json.loads(target.with_suffix(".metadata.json").read_text())["successful_rows"] == 0


