"""Optional public GROVER asset preparation, callable from a Notebook."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request

GROVER_REPOSITORY = "https://github.com/tencent-ailab/grover.git"
GROVER_COMMIT = "40b6d97098e4508687912f3c05eca369fc2c6213"
PUBLIC_GROVER_BASE_SHA256 = "47e095880d71baf29ea6f6253473cd56d5406213fa82959c6e14ea469e06b1de"
PUBLIC_GROVER_BASE_URL = "https://drive.usercontent.google.com/download?id=1hiGwOzoRfbJQPWj0V_mtOffsqIIAMgjl&export=download&confirm=t"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_grover_source(destination):
    """Clone the inspected official revision; never reset an existing checkout."""
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        if not (destination / ".git").exists():
            raise FileExistsError("Existing GROVER source destination is not a Git checkout")
        commit = subprocess.run(["git", "-C", str(destination), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        if commit != GROVER_COMMIT:
            raise RuntimeError("Existing GROVER checkout has another revision; select a fresh destination")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="grover-source-", dir=destination.parent) as stage:
        clone = Path(stage) / "source"
        subprocess.run(["git", "clone", "--no-checkout", GROVER_REPOSITORY, str(clone)], check=True)
        subprocess.run(["git", "-C", str(clone), "checkout", "--detach", GROVER_COMMIT], check=True)
        clone.rename(destination)
    return destination


def download_grover_base(destination):
    """Download the tested public base checkpoint and verify its exact bytes.

    This public base file is different from the historical Colo27 project
    checkpoint. Use the latter explicitly for historical migration comparisons.
    A provider download/quota/confirmation page is rejected by content/hash
    checking, leaving an existing destination untouched.
    """
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        if _sha256(destination) != PUBLIC_GROVER_BASE_SHA256:
            raise ValueError("Existing checkpoint differs from the tested public GROVER_base file")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="grover-base-", suffix=".part", dir=destination.parent)
    os.close(fd)
    try:
        request = urllib.request.Request(PUBLIC_GROVER_BASE_URL, headers={"User-Agent": "molecular-encoder-fixes/0.1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, open(temporary, "wb") as target:
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" in content_type:
                raise RuntimeError("Google Drive returned a download page; obtain GROVER_base from the official README link in docs/grover.md")
            for chunk in iter(lambda: response.read(8 << 20), b""):
                target.write(chunk)
        if _sha256(temporary) != PUBLIC_GROVER_BASE_SHA256:
            raise ValueError("Downloaded checkpoint does not match the tested public GROVER_base SHA-256")
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination

