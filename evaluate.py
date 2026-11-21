"""Measure the locked vision model on unused MVTec AD bottle test photographs."""

import argparse
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from surface import supervised_fit
from vision import Detector


def evaluate(root):
    detector = Detector.load(Path(__file__).with_name("reference.npz"))
    old_report = Path(__file__).with_name("results") / "vision-benchmark.json"
    historical = json.loads(old_report.read_text()) if old_report.exists() else None
    old_errors = (
        {e["image"]: e["predicted"] for e in historical["errors"]} if historical else {}
    )
    comparison = {
        group: {v: Counter() for v in ("baseline", "current")}
        for group in ("all", "previously_flagged_errors", "remaining")
    }
    counts = Counter()
    timings, errors, localization = [], [], []
    severity = Counter()
    contamination = Counter()
    rejected = []
    for path in sorted((root / "test").glob("*/*.png")):
        if int(path.stem) < 2 or supervised_fit(
            path.parent.name, path
        ):  # First two per class were used for design and demonstration.
            continue
        label = path.parent.name
        truth = (
            "rim damage"
            if label.startswith("broken")
            else "none"
            if label == "good"
            else label
        )
        start = perf_counter()
        with Image.open(path) as im:
            finding = detector.inspect(im)
        timings.append((perf_counter() - start) * 1000)
        case = f"{label}/{path.name}"
        group = "previously_flagged_errors" if case in old_errors else "remaining"
        if historical:
            for version, pred in (
                ("baseline", old_errors.get(case, truth)),
                ("current", finding["defect"]),
            ):
                for scope in ("all", group):
                    c = comparison[scope][version]
                    c["n"] += 1
                    if truth == "contamination":
                        c["contamination_total"] += 1
                        c["contamination_held"] += int(
                            pred != "none" and pred != "image quality"
                        )
                        c["contamination_named"] += int(pred == truth)
                    c["false_holds"] += int(
                        truth == "none" and pred not in ("none", "image quality")
                    )
                    c["defects_passed"] += int(truth != "none" and pred == "none")
        if finding["decision"] == "RETAKE":
            if label == "contamination":
                contamination["retake"] += 1
            rejected.append(f"{label}/{path.name}")
            continue
        predicted = finding["defect"]
        if label.startswith("broken"):
            severity[(label, finding["severity"])] += 1
        if label == "contamination":
            contamination[predicted] += 1
        positive, flagged = truth != "none", predicted != "none"
        counts[
            {
                (True, True): "tp",
                (True, False): "fn",
                (False, True): "fp",
                (False, False): "tn",
            }[positive, flagged]
        ] += 1
        if truth != predicted:
            errors.append(
                {
                    "image": f"{label}/{path.name}",
                    "actual": truth,
                    "predicted": predicted,
                }
            )
        if positive and flagged:
            with Image.open(
                root / "ground_truth" / label / (path.stem + "_mask.png")
            ) as mask:
                x0, y0, x1, y1 = finding["box"]
                localization.append(bool(np.asarray(mask.crop((x0, y0, x1, y1))).any()))
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    if not timings:
        raise ValueError("No held-out test images found.")
    return dict(
        platform=f"{platform.system()} {platform.machine()}",
        images=len(timings),
        comparison=comparison if historical else None,
        **{key: counts[key] for key in ("tp", "tn", "fp", "fn")},
        precision=round(tp / max(1, tp + fp), 4),
        recall_among_assessed=round(tp / max(1, tp + fn), 4),
        fraction_all_defective_held=round(
            tp / max(1, tp + fn + sum(not p.startswith("good/") for p in rejected)), 4
        ),
        f1_among_assessed=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
        correct_type_or_good=len(timings) - len(errors) - len(rejected),
        retakes=rejected,
        severity_by_label={f"{a}/{b}": n for (a, b), n in severity.items()},
        contamination=dict(contamination),
        box_overlaps_mask=sum(localization),
        boxes_evaluated=len(localization),
        vision_ms_p50=round(float(np.median(timings)), 2),
        vision_ms_p95=round(float(np.percentile(timings, 95)), 2),
        vision_images_per_second=round(1000 / float(np.mean(timings)), 2),
        errors=errors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bottle_directory", type=Path)
    print(json.dumps(evaluate(parser.parse_args().bottle_directory), indent=2))
