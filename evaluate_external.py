"""Prepare cited public figures or repeat the frozen external-photo check."""

import argparse
import hashlib
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROVIDERS = {
    "ft": ("https://making.com/wp-content/uploads/2021/06/FT-System_Empty-Bottle-inspection_presentation.pdf", 6),
    "mt": ("https://vertassets.blob.core.windows.net/download/3822fddd/3822fddd-30d0-480a-a052-2d5c4980a77c/mt_vision_inspection.pdf", 37),
}


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    extracts = folder / "photo-extract"
    extracts.mkdir(exist_ok=True)
    for name, (address, page) in PROVIDERS.items():
        pdf = folder / f"{name}.pdf"
        urllib.request.urlretrieve(address, pdf)
        subprocess.run(["pdfimages", "-f", str(page), "-l", str(page), "-j", str(pdf),
                        str(extracts / name)], check=True)
    for label in ("cuts", "flash", "short_mould", "powder_on_lip"):
        name = label + "_bis_sc.webp"
        urllib.request.urlretrieve("https://www.optomech.in/assets/images/" + name, folder / name)
    archive = folder / "PMC12028236.zip"
    urllib.request.urlretrieve(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12028236/supplementaryFiles", archive
    )
    with zipfile.ZipFile(archive) as figures:
        for number in (18, 21):
            name = f"jimaging-11-00105-g{number:03}.jpg"
            (folder / name).write_bytes(figures.read(name))


def score(folder):
    from PIL import Image
    from vision import Detector

    manifest = json.loads((ROOT / "results" / "external-v3.json").read_text())
    detector = Detector.load(ROOT / "reference.npz")
    observations = []
    for case in manifest["cases"]:
        with Image.open(folder / case["asset"]) as source:
            image = source.convert("RGB")
        if case["panel_crop_xyxy"]:
            image = image.crop(case["panel_crop_xyxy"])
        result = detector.inspect(image)
        row = dict(asset=case["asset"], crop=case["panel_crop_xyxy"], truth=case["ground_truth"],
                   same_rgb_pixels=hashlib.sha256(image.tobytes()).hexdigest() == case["rgb_sha256"],
                   decision=result["decision"], predicted=result["defect"])
        if "fixed_square_sensitivity" in case:
            square = image.crop(case["fixed_square_sensitivity"]["crop"])
            row["square_crop_decision"] = detector.inspect(square)["decision"]
        observations.append(row)
    return observations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prepare", action="store_true",
                        help="Download the figures and extract their images using Poppler pdfimages.")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.folder)
    else:
        print(json.dumps(score(args.folder), indent=2))
