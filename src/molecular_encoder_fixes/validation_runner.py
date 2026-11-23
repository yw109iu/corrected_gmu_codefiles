"""Process boundary for Notebook-controlled model validation."""
import json
from pathlib import Path
import sys

from . import create_encoder
from .cli import read_input
from .workflow import stability_suite


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise ValueError("Provide one validation request JSON file")
    request = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    smiles, _ = read_input(request["input_path"])
    encoder = create_encoder(request["model"], **request.get("encoder_kwargs", {}))
    report = stability_suite(encoder, smiles, batch_sizes=request.get("batch_sizes", [1, 3]),
                             atol=request.get("atol", 2e-4),
                             relative_l2_tol=request.get("relative_l2_tol", 1e-5),
                             report_path=request["report_path"])
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

