"""Fetch the pinned Llama export once. Inference uses only local files."""
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

BASE = ("https://huggingface.co/experimentalmachines/Llama-3.2-1B-Instruct-ExecuTorch/"
        "resolve/08c5ee382572104634ed2e7c4d51e057c7184dd8/")
DIR = Path(__file__).resolve().parent / "models"
FILES = {
    "llama.pte": ("xnnpack/Llama-3.2-1B-Instruct-8da4w-gptq-2k.pte",
                  "0d02ff73799bda072ea48717909108cbdd3f416b73c5b0b7ba9fc3644510eea2"),
    "tokenizer.json": ("tokenizer.json", "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(local, remote, checksum=None):
    target = DIR / local
    if target.exists() and (checksum is None or digest(target) == checksum):
        return
    with tempfile.NamedTemporaryFile(dir=DIR, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with urllib.request.urlopen(BASE + remote, timeout=90) as response, staging.open("wb") as f:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                f.write(chunk)
        if checksum and digest(staging) != checksum:
            raise ValueError(f"Checksum mismatch for {local}")
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    for name in ("LICENSE.txt", "USE_POLICY.md", "NOTICE"):
        fetch(name, name)
    fetch("export-report-2k.json", "xnnpack/export-report-2k.json")
    for name, (remote, checksum) in FILES.items():
        fetch(name, remote, checksum)
    print("Model and tokenizer verified.")
