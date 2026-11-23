"""Rebuild the thin, executable Notebook front ends (no model logic here)."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


LOCATE = '''from pathlib import Path
import sys

# Colab: mount Drive in this Notebook. Local/servers: use a local checkout.
MOUNT_DRIVE = Path("/content").is_dir()
if MOUNT_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

REPO_ROOT_HINT = None  # e.g. Path("/content/drive/MyDrive/molecular-encoder-fixes")
candidates = [Path(REPO_ROOT_HINT)] if REPO_ROOT_HINT else [
    Path.cwd(), *Path.cwd().parents,
    Path("/content/drive/MyDrive/molecular-encoder-fixes"),
]
REPO_ROOT = next((p.resolve() for p in candidates if (p / "src/molecular_encoder_fixes").is_dir()), None)
if REPO_ROOT is None:
    raise FileNotFoundError("Set REPO_ROOT_HINT to the complete source folder")
sys.path.insert(0, str(REPO_ROOT / "src"))
print("Source:", REPO_ROOT)
'''

INSTALL = '''from molecular_encoder_fixes.workflow import prepare_environment

# True creates a separate model environment using this kernel's Python.
# Historical model recipes use Python 3.10; select that kernel when reproducing them.
SETUP_ENVIRONMENT = False
MODEL_PYTHON = sys.executable  # Or the absolute Python path of an existing model environment.
ENVIRONMENT_ROOT = Path.home() / ".cache/molecular-encoder-fixes/envs" / MODEL
TORCH_SPEC = "torch==2.5.1"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cpu"  # CPU smoke default; set a compatible CUDA wheel source for GPU.

if SETUP_ENVIRONMENT:
    MODEL_PYTHON = prepare_environment(REPO_ROOT, ENVIRONMENT_ROOT, MODEL,
        torch_spec=TORCH_SPEC, torch_index_url=TORCH_INDEX_URL)
print("Model interpreter:", MODEL_PYTHON)
'''


def write(name, cells):
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
    for index, cell in enumerate(cells):
        cell["id"] = f"mef-{index:03d}"
    (ROOT / "notebooks" / name).write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def quickstart(name, title, model, extra):
    config = f'''MODEL = {model!r}
INPUT = REPO_ROOT / "examples/smiles.csv"
OUTPUT = REPO_ROOT / "outputs" / (MODEL + ".npz")
BATCH_SIZE = 3
DEVICE = "cpu"  # Set "cuda" in a CUDA-enabled model environment.
CACHE_DIR = Path.home() / ".cache/molecular-encoder-fixes/models" / MODEL
CHECKPOINT = None
GROVER_REPO = None
MODEL_ONLY = False
{extra}
'''
    cells = [markdown(f"# {title}\n\nRun the cells in order. Model logic lives in the Python package. "
                       "The sample CSV has five public example molecules. Use a new output filename for each extraction.\n\n"
                       "1. Locate the source.\n2. Set model/input/weight parameters.\n3. Prepare or select its independent environment.\n"
                       "4. Extract and inspect aligned outputs. The default is a small CPU smoke run.\n"), code(LOCATE),
             code(config), code(INSTALL)]
    if model == "grover":
        cells.extend([markdown("## Optional: prepare public GROVER assets\n\nSet the switch below to download the tested public base checkpoint and clone the pinned official source. "
                               "This checkpoint differs from the historical Colo27 file. Existing source/checkpoint paths can be used instead.\n"),
                      code('''from molecular_encoder_fixes.assets import prepare_grover_source, download_grover_base

PREPARE_PUBLIC_GROVER_ASSETS = False
if PREPARE_PUBLIC_GROVER_ASSETS:
    GROVER_REPO = prepare_grover_source(CACHE_DIR / "upstream")
    CHECKPOINT = download_grover_base(CACHE_DIR / "grover_base.pt")
print("GROVER source:", GROVER_REPO)
print("Checkpoint:", CHECKPOINT)
''')])
    cells.extend([
             markdown("## Extract RAW embeddings\n\nWeights and upstream source remain separate assets. "
                      "No AL labels, IPCA fitting or shard manifest is required. Successful rows must be selected using `valid_mask`.\n"),
             code('''from molecular_encoder_fixes.workflow import run_extraction

paths = run_extraction(MODEL_PYTHON, REPO_ROOT, MODEL, INPUT, OUTPUT,
    batch_size=BATCH_SIZE, device=DEVICE,
    cache_dir=CACHE_DIR if MODEL != "grover" else None,
    checkpoint=CHECKPOINT, grover_repo=GROVER_REPO, model_only=MODEL_ONLY)
paths
'''), code('''import json
import numpy as np

with np.load(OUTPUT, allow_pickle=False) as arrays:
    print("Shape:", arrays["embeddings"].shape)
    print("Input IDs:", arrays["ids"].tolist())
    print("Success mask:", arrays["valid_mask"].tolist())
    print("Errors:", arrays["errors"].tolist())
json.loads(OUTPUT.with_suffix(".metadata.json").read_text())
''')])
    write(name, cells)


def main():
    quickstart("Quickstart_MolFormer.ipynb", "MolFormer HF: deterministic frozen embeddings", "molformer_hf", "")
    quickstart("Quickstart_UniMol2.ipynb", "UniMol2: U4 padding correction", "unimol2_84m",
               '# For 1.1B: MODEL = "unimol2_1p1b" and set CHECKPOINT to its official local checkpoint.\n'
               '# Use a separate writable CACHE_DIR for 1.1B symlink staging.\n'
               '# Keep feature_seed=42, max_atoms=128, remove_hs=False for Colo27 V2 comparisons.')
    quickstart("Quickstart_GROVER.ipynb", "GROVER: corrected neighbor aggregation", "grover",
               '# Required: set the official GROVER checkout and a trusted checkpoint.\n'
               '# GROVER_REPO = Path("/path/to/grover")\n'
               '# CHECKPOINT = Path("/path/to/model.pt")\n'
               '# See docs/grover.md for source preparation and original weight links.\n'
               '# MODEL_ONLY=True omits the 200 normalized RDKit descriptors.')
    cells = [markdown("# Independent stability and migration checks\n\nThis Notebook runs new model forwards for different batch sizes and reversed order. "
                      "It then offers a separate comparison against an independently prepared Colo27 V2 RAW reference. "
                      "A repeatability PASS alone does not establish migration equivalence.\n"), code(LOCATE),
             code('''MODEL = "molformer_hf"
INPUT = REPO_ROOT / "examples/smiles.csv"
REPORT = REPO_ROOT / "outputs" / (MODEL + "_stability.json")
ENCODER_KWARGS = {"device": "cpu", "cache_dir": str(Path.home() / ".cache/molecular-encoder-fixes/models" / MODEL)}
# For GROVER use repo_path/checkpoint/include_rdkit, without cache_dir.
# For 1.1B include checkpoint and its own cache_dir; size is selected by MODEL.
ATOL = 2e-4
RELATIVE_L2_TOL = 1e-4 if MODEL == "molformer_hf" else 1e-5
'''), code(INSTALL),
             code('''from molecular_encoder_fixes.workflow import run_stability_validation

stability = run_stability_validation(MODEL_PYTHON, REPO_ROOT, MODEL, INPUT, REPORT,
    encoder_kwargs=ENCODER_KWARGS, batch_sizes=(1, 3), atol=ATOL,
    relative_l2_tol=RELATIVE_L2_TOL)
stability
'''), markdown("## Compare the independent extraction to a Colo27 V2 reference\n\n"
                              "Prepare both NPZ files with `embeddings`, `valid_mask`, `errors`, `ids`, `smiles`, `row_index` (use `save_result` for a legacy array). "
                              "Use the same checkpoint, preparation, pooling, dtype, molecule IDs and row order. "
                              "For UniMol2, compare the same prepared conformers; the historical audit's `remove_hs=True` differs from the production `False` policy. "
                              "Keep tolerances explicit; small residuals remain in the report even when accepted as basic pass.\n"),
             code('''from molecular_encoder_fixes.validation import compare_files

REFERENCE_NPZ = None  # Path to the independently produced Colo27 V2 reference.
CANDIDATE_NPZ = None  # Path to the standalone extraction for those same molecules.
if REFERENCE_NPZ is not None and CANDIDATE_NPZ is not None:
    comparison = compare_files(REFERENCE_NPZ, CANDIDATE_NPZ,
        atol=ATOL, relative_l2_tol=RELATIVE_L2_TOL)
    print(comparison)
else:
    print("Migration comparison pending: set both independent result files.")
''')]
    write("Independent_Validation.ipynb", cells)


if __name__ == "__main__":
    main()

