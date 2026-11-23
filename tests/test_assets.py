import pytest

from molecular_encoder_fixes.assets import download_grover_base, prepare_grover_source


def test_wrong_existing_checkpoint_is_preserved(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"another project's checkpoint")
    with pytest.raises(ValueError, match="differs"):
        download_grover_base(path)
    assert path.read_bytes() == b"another project's checkpoint"


def test_existing_non_git_source_folder_is_preserved(tmp_path):
    folder = tmp_path / "grover"
    folder.mkdir()
    file = folder / "notes.txt"
    file.write_text("user changes")
    with pytest.raises(FileExistsError, match="not a Git checkout"):
        prepare_grover_source(folder)
    assert file.read_text() == "user changes"

