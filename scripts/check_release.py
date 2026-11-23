"""Check syntax, Notebook front ends, links, and accidental model assets."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys


def check(root):
    root = Path(root).resolve()
    issues = []
    python_count = notebook_cells = 0
    for path in root.rglob("*"):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        relative = str(path.relative_to(root))
        if "__pycache__" in path.parts or ".egg-info" in str(path):
            continue
        if path.suffix in {".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz"}:
            issues.append(f"Unexpected model/data artifact: {relative}")
        if path.stat().st_size > 10 * 1024 * 1024:
            issues.append(f"Unexpected file over 10 MiB: {relative}")
        if path.suffix == ".py":
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
                python_count += 1
                if path.is_relative_to(root / "src"):
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in {"al_onthefly", "audit_en50k"}:
                            issues.append(f"Old project dependency: {relative}:{node.lineno}")
                        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] in {"al_onthefly", "audit_en50k"} for alias in node.names):
                            issues.append(f"Old project dependency: {relative}:{node.lineno}")
            except SyntaxError as exc:
                issues.append(f"Syntax error in {relative}: {exc}")
        if path.suffix == ".ipynb":
            notebook = json.loads(path.read_text(encoding="utf-8"))
            if notebook.get("nbformat") != 4:
                issues.append(f"Invalid Notebook format: {relative}")
            for number, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]), filename=f"{relative}:cell{number}")
                    notebook_cells += 1
        if path.suffix == ".md":
            for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8-sig")):
                link = link.split("#", 1)[0]
                if not link or re.match(r"^[a-zA-Z]+:", link):
                    continue
                if not (path.parent / link).exists():
                    issues.append(f"Broken local link: {relative} -> {link}")
    return {"passed": not issues, "python_files_parsed": python_count,
            "notebook_code_cells_parsed": notebook_cells, "issues": issues}


if __name__ == "__main__":
    report = check(Path(__file__).resolve().parents[1])
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

