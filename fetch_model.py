"""Fetch the pinned Llama export. Inference uses only verified local files."""
import fcntl
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
from shutil import copyfileobj
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = ("https://huggingface.co/experimentalmachines/Llama-3.2-1B-Instruct-ExecuTorch/"
        "resolve/08c5ee382572104634ed2e7c4d51e057c7184dd8/")
DIR = Path(__file__).resolve().parent / "models"
FILES = {
    "llama.pte": ("xnnpack/Llama-3.2-1B-Instruct-8da4w-gptq-2k.pte", 959972864,
                  "0d02ff73799bda072ea48717909108cbdd3f416b73c5b0b7ba9fc3644510eea2"),
    "tokenizer.json": ("tokenizer.json", 9085657,
                       "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def transfer(url, staging, size):
    if size is None:
        with urlopen(url, timeout=60) as response, staging.open("wb") as dest:
            data = response.read()
            dest.write(data)
        return
    offset = staging.stat().st_size if staging.exists() else 0
    if offset > size:
        staging.unlink()
        offset = 0
    while offset < size:
        end = min(offset + (32 << 20), size) - 1
        # Separate cached responses for each range of the pinned export.
        request = Request(f"{url}?start={offset}&end={end}",
                          headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as response:
            if response.status == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                    raise OSError("Unexpected byte range from model host.")
                mode, expected = "ab", end + 1
            elif response.status == 200:
                mode, expected = "wb", size
            else:
                raise OSError(f"Unexpected download status {response.status}.")
            with staging.open(mode) as dest:
                copyfileobj(response, dest, 1 << 20)
        offset = staging.stat().st_size
        if offset != expected:
            raise OSError(f"Short or oversized transfer: expected {expected} bytes, have {offset}.")


def fetch(local, remote, size=None, checksum=None):
    target = DIR / local
    if target.exists() and (checksum is None or digest(target) == checksum):
        return
    staging = DIR / (local + ".part")
    for attempt in range(4):
        try:
            transfer(BASE + remote, staging, size)
            if checksum and digest(staging) != checksum:
                staging.unlink()
                raise OSError(f"Checksum mismatch for {local}.")
            os.replace(staging, target)
            return
        except (OSError, HTTPException) as error:
            if isinstance(error, HTTPError) and error.code < 500 and error.code not in (408, 429):
                raise
            if attempt == 3:
                raise
            print(f"Retrying {local}: {error}", flush=True)
            sleep(2 ** attempt)


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    with (DIR / ".fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in ("LICENSE.txt", "USE_POLICY.md", "NOTICE"):
            fetch(name, name)
        fetch("export-report-2k.json", "xnnpack/export-report-2k.json")
        for name, (remote, size, checksum) in FILES.items():
            fetch(name, remote, size, checksum)
    print("Model and tokenizer verified.")
