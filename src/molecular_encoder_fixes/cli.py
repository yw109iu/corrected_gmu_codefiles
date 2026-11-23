"""Optional command line front end to the same API used by the notebooks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from . import __version__, create_encoder
from .validation import compare_files

MODELS = ("molformer_hf", "unimol2_84m", "unimol2_1p1b", "grover")


def read_input(path, smiles_column="smiles", id_column="id"):
    """Read CSV or one-SMILES-per-line text; keep every input row."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or smiles_column not in reader.fieldnames:
                raise ValueError(f"CSV is missing SMILES column {smiles_column!r}")
            records = list(reader)
        smiles = [(record.get(smiles_column) or "").strip() for record in records]
        ids = [str(record.get(id_column) if record.get(id_column) is not None else i)
               for i, record in enumerate(records)]
    else:
        # Text input deliberately has no comment/header or whitespace guessing.
        smiles = path.read_text(encoding="utf-8-sig").splitlines()
        smiles = [s.strip() for s in smiles]
        ids = [str(i) for i in range(len(smiles))]
    if not smiles:
        raise ValueError("Input contains no molecule rows")
    return smiles, ids


def save_result(path, result, *, smiles, ids, input_sha256=None, overwrite=False):
    """Store arrays without pickle, together with explicit input identities."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Output must end with .npz")
    metadata_path = path.with_suffix(".metadata.json")
    if len(smiles) != len(ids) or len(ids) != result.embeddings.shape[0]:
        raise ValueError("Input and output row counts differ")
    if not overwrite and (path.exists() or metadata_path.exists()):
        raise FileExistsError("Output exists; use a new output name or --overwrite")
    metadata = {
        "package": "molecular-encoder-fixes", "package_version": __version__,
        "rows": len(ids), "dimensions": result.embeddings.shape[1],
        "successful_rows": int(result.valid_mask.sum()),
        "failed_rows": int((~result.valid_mask).sum()),
        "input_sha256": input_sha256,
        "model": result.metadata,
        "valid_mask_meaning": "finite model output succeeded; not chemical validation",
    }
    text = json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".npz", dir=path.parent)
    os.close(fd)
    meta_fd, temp_meta = tempfile.mkstemp(prefix=path.stem + ".", suffix=".json", dir=path.parent)
    os.close(meta_fd)
    try:
        np.savez_compressed(temp_name, embeddings=result.embeddings,
                            valid_mask=result.valid_mask,
                            errors=np.asarray([e or "" for e in result.errors], dtype=str),
                            ids=np.asarray(ids, dtype=str), smiles=np.asarray(smiles, dtype=str),
                            row_index=np.arange(len(ids), dtype=np.int64))
        Path(temp_meta).write_text(text, encoding="utf-8")
        os.replace(temp_name, path)
        os.replace(temp_meta, metadata_path)
    finally:
        Path(temp_name).unlink(missing_ok=True)
        Path(temp_meta).unlink(missing_ok=True)
    return metadata


def extract_file(model, input_path, output_path, *, batch_size=32, smiles_column="smiles",
                 id_column="id", overwrite=False, **encoder_kwargs):
    """Notebook-friendly complete input -> corrected encoder -> RAW result."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output = Path(output_path)
    if output.suffix.lower() != ".npz":
        raise ValueError("Output must end with .npz")
    if not overwrite and (output.exists() or output.with_suffix(".metadata.json").exists()):
        raise FileExistsError("Output exists; choose a new output path")
    smiles, ids = read_input(input_path, smiles_column, id_column)
    encoder = create_encoder(model, **encoder_kwargs)
    result = encoder.encode(smiles, batch_size=batch_size)
    metadata = save_result(output, result, smiles=smiles, ids=ids,
                           input_sha256=hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
                           overwrite=overwrite)
    return result, metadata


def environment_info():
    packages = {}
    for name in ("numpy", "torch", "transformers", "huggingface-hub", "unimol-tools", "rdkit", "descriptastorus"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"package_version": __version__, "python": sys.version.split()[0],
            "models": list(MODELS), "packages": packages,
            "note": "Package presence is not a model-loading or CUDA validation result"}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone corrected molecular encoders")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show dependency versions without loading models")
    extract = sub.add_parser("extract", help="Extract RAW embeddings and aligned failure masks")
    extract.add_argument("--model", choices=MODELS, required=True)
    extract.add_argument("--input", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--smiles-column", default="smiles")
    extract.add_argument("--id-column", default="id")
    extract.add_argument("--batch-size", type=int, default=32)
    extract.add_argument("--device", default=None)
    extract.add_argument("--cache-dir", default=None)
    extract.add_argument("--checkpoint", default=None)
    extract.add_argument("--grover-repo", default=None)
    extract.add_argument("--model-only", action="store_true", help="GROVER: omit the 200 RDKit descriptors")
    extract.add_argument("--feature-seed", type=int, default=42)
    extract.add_argument("--max-atoms", type=int, default=128)
    extract.add_argument("--overwrite", action="store_true")
    compare = sub.add_parser("compare", help="Compare RAW result files with identity/mask checking")
    compare.add_argument("reference")
    compare.add_argument("candidate")
    compare.add_argument("--atol", type=float, default=2e-4)
    compare.add_argument("--relative-l2-tol", type=float, default=1e-5)
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            print(json.dumps(environment_info(), indent=2))
            return 0
        if args.command == "compare":
            result = compare_files(args.reference, args.candidate, atol=args.atol,
                                   relative_l2_tol=args.relative_l2_tol)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["passed"] else 1
        options = {"device": args.device}
        if args.model == "molformer_hf":
            options["cache_dir"] = args.cache_dir
            if args.checkpoint or args.grover_repo or args.model_only:
                raise ValueError("checkpoint/grover-repo/model-only options do not apply to MolFormer HF")
        elif args.model.startswith("unimol2"):
            options.update(cache_dir=args.cache_dir, checkpoint=args.checkpoint,
                           feature_seed=args.feature_seed, max_atoms=args.max_atoms)
            if args.grover_repo or args.model_only:
                raise ValueError("grover-repo/model-only options do not apply to UniMol2")
        else:
            if not args.grover_repo or not args.checkpoint:
                raise ValueError("GROVER requires --grover-repo and --checkpoint")
            if args.cache_dir:
                raise ValueError("GROVER does not use --cache-dir")
            options.update(repo_path=args.grover_repo, checkpoint=args.checkpoint,
                           fingerprint_source="both", include_rdkit=not args.model_only)
        _, metadata = extract_file(args.model, args.input, args.output,
                                   batch_size=args.batch_size, smiles_column=args.smiles_column,
                                   id_column=args.id_column, overwrite=args.overwrite, **options)
        print(json.dumps(metadata, indent=2, allow_nan=False))
        if metadata["successful_rows"] == 0:
            parser.exit(1, "mef: all input rows failed; aligned diagnostic outputs were saved\n")
        return 0
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(2, f"mef: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

