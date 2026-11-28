"""Install the debug APK and provision verified model files to one selected Android device."""
import argparse
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = "org.armps5.station"
FILES = {
    "llama.pte": "0d02ff73799bda072ea48717909108cbdd3f416b73c5b0b7ba9fc3644510eea2",
    "tokenizer.json": "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4",
}


def install(serial, apk, models):
    adb = ["adb", "-s", serial]
    subprocess.run(adb + ["install", "-r", str(apk)], check=True)
    def private(*args, **kw):
        return subprocess.run(adb + ["shell", "-T", shlex.join(["run-as", PKG, *args])],
                              check=True, **kw)
    private("mkdir", "-p", "files/models")
    for name, checksum in FILES.items():
        final = "files/models/" + name
        staged = final + ".part"
        with (models / name).open("rb") as src:
            private("sh", "-c", "cat > " + staged, stdin=src)
        actual = private("sha256sum", staged, capture_output=True).stdout.decode().split()[0]
        if actual != checksum:
            raise ValueError(f"Guest checksum mismatch for {name}: {actual}")
        private("mv", staged, final)
        print(f"{serial}  {actual}  {name}", flush=True)

if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("serial", help="Exact target from adb devices")
    args.add_argument("--apk", type=Path, default=ROOT / "app/build/outputs/apk/debug/app-debug.apk")
    args.add_argument("--models", type=Path, default=ROOT.parent / "models")
    options = args.parse_args()
    install(options.serial, options.apk, options.models)
