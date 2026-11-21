"""Controlled viewing-condition tests on the same comparison set as evaluate.py."""

import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter
from surface import supervised_fit
from vision import Detector


def shifted(im, fraction):
    frame = Image.new("RGB", im.size, "white")
    frame.paste(im, (round(fraction * im.width), 0))
    return frame


def stress(root):
    changes = {
        "clean": lambda im: im,
        "rotate_ccw_90": lambda im: im.transpose(Image.Transpose.ROTATE_90),
        "rotate_ccw_180": lambda im: im.transpose(Image.Transpose.ROTATE_180),
        "rotate_ccw_270": lambda im: im.transpose(Image.Transpose.ROTATE_270),
        "dim_75pct": lambda im: ImageEnhance.Brightness(im).enhance(0.75),
        "dim_45pct": lambda im: ImageEnhance.Brightness(im).enhance(0.45),
        "bright_125pct": lambda im: ImageEnhance.Brightness(im).enhance(1.25),
        "blur_3px": lambda im: im.filter(ImageFilter.GaussianBlur(3)),
        "blur_10px": lambda im: im.filter(ImageFilter.GaussianBlur(10)),
        "shift_3pct": lambda im: shifted(im, 0.03),
        "shift_22pct": lambda im: shifted(im, 0.22),
    }
    model = Detector.load(Path(__file__).with_name("reference.npz"))
    results = {k: Counter() for k in changes}
    for path in sorted((root / "test").glob("*/*.png")):
        label = path.parent.name
        if int(path.stem) < 2 or supervised_fit(label, path):
            continue
        with Image.open(path) as source:
            img = source.convert("RGB")
        for name, change in changes.items():
            decision = model.inspect(change(img))["decision"]
            outcome = (
                ("defect" if label != "good" else "intact") + "_" + decision.lower()
            )
            results[name][outcome] += 1
    return {k: dict(v) for k, v in results.items()}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bottle", type=Path)
    print(json.dumps(stress(p.parse_args().bottle), indent=2))
