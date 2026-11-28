"""Android bridge for the shared vision pipeline and grounded advice."""
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps


class Forest:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.trees = [
                tuple(data[f"{field}_{i}"] for field in ("feature", "left", "right", "threshold", "prob"))
                for i in range(int(data["count"]))
            ]

    def predict_proba(self, features):
        row = np.arange(len(features))
        probabilities = np.zeros((len(row), 3), dtype=np.float64)
        for feature, left, right, threshold, prob in self.trees:
            node = np.zeros(len(row), dtype=np.int32)
            active = row
            while len(active):
                active = active[left[node[active]] >= 0]
                current = node[active]
                lower = features[active, feature[current]] <= threshold[current]
                node[active] = np.where(lower, left[current], right[current])
            probabilities += prob[node]
        return probabilities / len(self.trees)


def initialize(directory):
    global detector
    root = Path(directory)
    sys.path.insert(0, str(root))
    from vision import Detector
    detector = Detector.load(root / "reference.npz", Forest(root / "surface-trees.npz"))


def inspect(data):
    from time import monotonic
    start = monotonic()
    with Image.open(io.BytesIO(bytes(data))) as source:
        if source.width * source.height > 32_000_000:
            raise ValueError("Choose an image under 32 megapixels.")
        image = ImageOps.exif_transpose(source).convert("RGB")
        finding = detector.inspect(image)
        finding.update(width=image.width, height=image.height, vision_ms=round((monotonic()-start)*1000, 1))
        preview = io.BytesIO()
        image.thumbnail((720, 720))
        image.save(preview, format="JPEG", quality=86)
    return json.dumps(finding), preview.getvalue()


def prompt(finding):
    from advice_text import prepare_advice
    return prepare_advice(json.loads(finding))[0]


def advisory(finding, reply, millis):
    from advice_text import finish_advice, prepare_advice
    _, actions, cue = prepare_advice(json.loads(finding))
    return json.dumps(finish_advice(reply, actions, cue, {"response_ms": millis}))
