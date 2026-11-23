"""Thin notebook orchestration; numerical extraction remains in model modules."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

import numpy as np

from .common import EncodingResult
from .validation import compare_results


def prepare_environment(repo_root, environment_root, model, *,
                        torch_spec="torch==2.5.1", torch_index_url="https://download.pytorch.org/whl/cpu"):
    """Create an isolated venv using the current Notebook kernel's Python.

    The default CPU wheel is for smoke checks. Select a compatible CUDA wheel
    explicitly for GPU extraction. Choose the intended Python kernel before
    creating the environment; this function does not install another Python.
    Existing environments are retained and pip checks their dependencies.
    """
    names = {"molformer_hf": "molformer", "unimol2_84m": "unimol2",
             "unimol2_1p1b": "unimol2", "grover": "grover"}
    if model not in names:
        raise ValueError(f"Unknown model: {model}")
    if not torch_spec or not isinstance(torch_spec, str):
        raise ValueError("Specify the intended PyTorch wheel requirement")
    if model.startswith("unimol2") and sys.version_info[:2] not in {(3, 10), (3, 11)}:
        raise RuntimeError("The historical UniMol2 install recipe needs Python 3.10/3.11 (pandas 1.5.3). Select that Notebook kernel or an existing model interpreter. The separately recorded Python 3.12 CPU smoke is not a fully resolved installation profile.")
    repo = Path(repo_root).resolve()
    environment = Path(environment_root).expanduser().resolve()
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(environment)
    command = [str(python), "-m", "pip", "install", torch_spec]
    if torch_index_url:
        command += ["--index-url", torch_index_url]
    subprocess.run(command, check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r",
                    str(repo / "environments" / f"{names[model]}-requirements.txt")], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-e", str(repo)], check=True)
    subprocess.run([str(python), "-m", "pip", "check"], check=True)
    return str(python)


def run_extraction(python, repo_root, model, input_path, output_path, *, batch_size=32,
                   device=None, checkpoint=None, cache_dir=None, grover_repo=None,
                   model_only=False, feature_seed=42, max_atoms=128):
    """Run a model in its own interpreter; stream logs into the Notebook."""
    command = [str(python), "-m", "molecular_encoder_fixes", "extract", "--model", model,
               "--input", str(input_path), "--output", str(output_path),
               "--batch-size", str(batch_size)]
    for option, value in (("--device", device), ("--checkpoint", checkpoint),
                          ("--cache-dir", cache_dir), ("--grover-repo", grover_repo)):
        if value is not None:
            command.extend((option, str(value)))
    if model_only:
        command.append("--model-only")
    if model.startswith("unimol2"):
        command += ["--feature-seed", str(feature_seed), "--max-atoms", str(max_atoms)]
    env = os.environ.copy()
    source = str(Path(repo_root).resolve() / "src")
    env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(command, check=True, env=env)
    output = Path(output_path)
    return {"arrays": str(output), "metadata": str(output.with_suffix(".metadata.json"))}


def stability_suite(encoder, smiles, *, batch_sizes=(1, 3), atol=2e-4,
                    relative_l2_tol=1e-5, report_path=None):
    """Actually rerun encoding, then compare after restoring original row order.

    This is a repeatability test of the complete standalone extraction path.
    It is separate from a migration comparison against Colo27 V2 output. For
    3D encoders, keep the same preparation policy and inspect conformer inputs
    before attributing any difference specifically to padding.
    """
    smiles = list(smiles)
    if len(smiles) < 2:
        raise ValueError("Use at least two molecules of different sizes")
    sizes = list(batch_sizes)
    if not sizes or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    reference = encoder.encode(smiles, batch_size=sizes[0])
    checks = []
    for batch_size in sizes:
        candidate = encoder.encode(smiles, batch_size=batch_size)
        checks.append({"condition": "same_order", "batch_size": batch_size,
                       **compare_results(reference, candidate, atol=atol, relative_l2_tol=relative_l2_tol)})
    reverse = np.arange(len(smiles) - 1, -1, -1)
    candidate = encoder.encode([smiles[i] for i in reverse], batch_size=sizes[-1])
    restore = np.argsort(reverse)
    aligned = EncodingResult(candidate.embeddings[restore], candidate.valid_mask[restore],
                             [candidate.errors[i] for i in restore], candidate.metadata)
    checks.append({"condition": "reverse_order_real_forward", "batch_size": sizes[-1],
                   **compare_results(reference, aligned, atol=atol, relative_l2_tol=relative_l2_tol)})
    report = {"kind": "standalone_repeatability", "rows": len(smiles),
              "passed": all(check["passed"] for check in checks), "checks": checks,
              "reference_metadata": reference.metadata,
              "migration_equivalence_to_colo27_v2": "not_tested_by_this_suite"}
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def run_stability_validation(python, repo_root, model, input_path, report_path, *,
                            encoder_kwargs=None, batch_sizes=(1, 3), atol=2e-4,
                            relative_l2_tol=1e-5):
    """Run the real-forward stability suite inside a selected model environment."""
    report = Path(report_path).expanduser().resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    request = {"model": model, "input_path": str(Path(input_path).resolve()),
               "report_path": str(report), "encoder_kwargs": encoder_kwargs or {},
               "batch_sizes": list(batch_sizes), "atol": atol,
               "relative_l2_tol": relative_l2_tol}
    env = os.environ.copy()
    source = str(Path(repo_root).resolve() / "src")
    env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.TemporaryDirectory(prefix="mef-validation-") as tmp:
        job = Path(tmp) / "request.json"
        job.write_text(json.dumps(request), encoding="utf-8")
        subprocess.run([str(python), "-m", "molecular_encoder_fixes.validation_runner", str(job)],
                       check=True, env=env)
    return json.loads(report.read_text(encoding="utf-8"))


