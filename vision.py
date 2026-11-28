"""Inspect a registered bottle using normal appearance, local colour and rim texture."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as nd
from surface import (
    ANGLES,
    PX,
    PY,
    RADII,
    RIM_X,
    RIM_Y,
    polar,
    rim_texture,
    scene,
    smooth_sector,
)
from surface import RADIUS as POLAR_RADIUS

SIZE = 160
Y, X = np.mgrid[:SIZE, :SIZE]
RADIUS = np.hypot(X - 79.5, Y - 79.5) / 80
ROI = RADIUS < 0.86
QUARTER_TURNS = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)


def turn_box(box, size, turns):
    """Rotate an edge-coordinate rectangle counterclockwise with its image."""
    left, top, right, bottom = box
    width, height = size
    for _ in range(turns % 4):
        left, top, right, bottom = top, width - right, bottom, width - left
        width, height = height, width
    return [left, top, right, bottom]


def lighting_pattern(pixels):
    symmetric = sum(np.rot90(pixels, k) for k in range(4)) / 4
    return np.clip(pixels - symmetric, -12, 12)


def register(image):
    gray = ImageOps.grayscale(image)
    thumb = np.asarray(gray.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    body = thumb < 165
    yy, xx = np.where(body)
    if xx.size < 0.35 * SIZE**2 or xx.size > 0.8 * SIZE**2:
        raise ValueError(
            "Bottle alignment failed. Use one top-down bottle on a light background."
        )
    left, right = int(xx.min()), int(xx.max()) + 1
    top, bottom = int(yy.min()), int(yy.max()) + 1
    width, height = gray.size
    crop = (
        left * width / SIZE,
        top * height / SIZE,
        right * width / SIZE,
        bottom * height / SIZE,
    )
    fitted = gray.resize((SIZE, SIZE), Image.Resampling.BILINEAR, box=crop)
    return nd.gaussian_filter(np.asarray(fitted, dtype=np.float32), 0.9), crop


class Detector:
    def __init__(self, center, spread, threshold, forest=None, texture=None):
        self.texture = texture
        self.forest = forest
        self.center = center
        self.lighting = lighting_pattern(center)
        self.spread = spread
        self.threshold = float(threshold)

    @classmethod
    def load(cls, path, forest=None):
        if forest is None:
            import joblib
            forest = joblib.load(Path(path).with_name("surface.joblib"))
        with (
            np.load(path, allow_pickle=False) as f,
            np.load(Path(path).with_name("texture.npz")) as tex,
        ):
            return cls(
                f["center"],
                f["spread"],
                f["threshold"],
                forest,
                (tex["center"], float(tex["limit"])),
            )

    def response(self, pixels):
        residual = np.abs(pixels - self.center) / self.spread
        return nd.uniform_filter(residual, size=5) * ROI

    def inspect(self, image):
        _, geometry, reason = scene(image)

        def retake(message):
            return dict(
                decision="RETAKE",
                defect="image quality",
                severity="unassessed",
                region=None,
                box=None,
                score=None,
                threshold=None,
                quality_reason=message,
            )

        if reason:
            return retake(reason)
        crop, white = geometry
        # Normalize exposure before evaluating the existing normal-appearance model.
        gray = image.convert("L").point(
            [min(255, round(i * 250 / white)) for i in range(256)]
        )
        try:
            pixels, gray_crop = register(gray)
        except ValueError:
            return retake("Center one bottle on a light background and retake.")
        # Match the broad lighting pattern to the normal training reference.
        # Clipping limits the influence of small defects on pose estimation.
        pattern = lighting_pattern(pixels)
        turns = max(range(4), key=lambda k: (np.rot90(pattern, k) * self.lighting)[ROI].sum())
        original_crop = crop
        if turns:
            crop = turn_box(crop, image.size, turns)
            gray_crop = turn_box(gray_crop, image.size, turns)
            image = image.transpose(QUARTER_TURNS[turns])
            pixels = np.rot90(pixels, turns)
            geometry = crop, white
        features, focus = polar(image, geometry)
        if focus < 6.0:
            return retake("Image is too blurred. Refocus on the sealing rim and retake.")
        if float(np.median(features[:, 94:100, 1])) > 87.0:
            return retake("The outer glass is too bright. Reduce exposure and retake.")
        response = self.response(pixels)
        gp = np.unravel_index(response.argmax(), response.shape)
        gray_ratio = float(response[gp]) / self.threshold
        votes = self.forest.predict_proba(features.reshape(-1, features.shape[-1]))
        votes = nd.uniform_filter(
            votes.reshape(ANGLES, RADII, 3),
            (5, 5, 1),
            mode=("wrap", "nearest", "nearest"),
        )
        rim, foreign = votes[:, :, 1], votes[:, :, 2]
        rim_peak, foreign_peak = float(rim.max()), float(foreign.max())
        profile = smooth_sector(rim_texture(image, geometry), self.texture[0])
        texture_ratio = float(profile.max()) / self.texture[1]
        score = max(texture_ratio, gray_ratio, rim_peak / 0.93, foreign_peak / 0.70)
        result = dict(
            decision="PASS",
            defect="none",
            severity="none",
            region=None,
            box=None,
            clock=None,
            rim_degrees=0,
            score=round(score, 3),
            threshold=1.0,
        )
        if score < 1.0:
            return result
        contamination = foreign_peak >= 0.70 and foreign_peak / 0.70 >= rim_peak / 0.93
        evidence = foreign if contamination else rim
        peak = np.unravel_index(evidence.argmax(), evidence.shape)
        # Seam opposite peak permits a single connected region across 12 o'clock.
        shift = ANGLES // 2 - peak[0]
        active = evidence >= max(0.52, 0.63 * evidence[peak])
        labels, _ = nd.label(np.roll(active, shift, axis=0))
        chosen = np.roll(labels == labels[ANGLES // 2, peak[1]], -shift, axis=0)
        degrees = round(
            float(np.mean((active & (POLAR_RADIUS > 0.44)).sum(axis=1) >= 3)) * 360
        )
        x0, y0, x1, y1 = crop
        if texture_ratio >= 1.0 and rim_peak < 0.90 and foreign_peak < 0.70:
            # A foreign sliver can erase the native grain while matching its gray level.
            apex = int(np.argmax(profile))
            offset = len(profile) // 2 - apex
            sectors = np.roll(profile >= 0.85 * profile[apex], offset)
            lab, _ = nd.label(sectors)
            arc = np.roll(lab == lab[len(profile) // 2], -offset)
            xx = x0 + RIM_X[arc] / 480 * (x1 - x0)
            yy = y0 + RIM_Y[arc] / 480 * (y1 - y0)
            box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
            contamination, radial = True, 0.60
        elif float(evidence[peak]) >= 0.65:
            xx = x0 + PX[chosen] / 320 * (x1 - x0)
            yy = y0 + PY[chosen] / 320 * (y1 - y0)
            radial = float(np.median(POLAR_RADIUS[chosen]))
            box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
        else:
            # Strong appearance anomaly outside confident forest regions.
            labels, _ = nd.label(response >= max(2.0, 0.45 * response[gp]))
            ys, xs = np.where(labels == labels[gp])
            gx, gy, ux, uy = gray_crop
            box = [
                round(gx + xs.min() / SIZE * (ux - gx)),
                round(gy + ys.min() / SIZE * (uy - gy)),
                round(gx + (xs.max() + 1) / SIZE * (ux - gx)),
                round(gy + (ys.max() + 1) / SIZE * (uy - gy)),
            ]
            radial = float(np.median(RADIUS[ys, xs]))
            contamination = radial < 0.48
        box = turn_box(box, image.size, -turns)
        x0, y0, x1, y1 = original_crop
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        dx, dy = (box[0] + box[2]) / 2 - cx, (box[1] + box[3]) / 2 - cy
        hour = int(np.floor(np.arctan2(dx, -dy) * 6 / np.pi + 0.5)) % 12 or 12
        location = (
            "center" if np.hypot(dx, dy) < 0.06 * (x1 - x0) else f"{hour} o'clock"
        )
        return dict(
            result,
            decision="HOLD",
            defect="contamination" if contamination else "rim damage",
            severity="high" if contamination or degrees >= 90 else "medium",
            region="bore" if radial < 0.48 else "sealing rim",
            box=box,
            clock=location,
            rim_degrees=None if contamination else degrees,
        )


def train(folder, output):
    paths = sorted(Path(folder).glob("*.png"))
    if len(paths) < 20:
        raise ValueError("Expected normal training photographs under train/good.")
    fit, calibration = [], []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            (calibration if i % 5 == 0 else fit).append(register(image)[0])
    center = np.median(fit, axis=0)
    spread = 1.4826 * np.median(np.abs(np.asarray(fit) - center), axis=0) + 3.0
    detector = Detector(center, spread, 0)
    scores = [detector.response(frame).max() for frame in calibration]
    threshold = float(np.quantile(scores, 0.98))
    np.savez_compressed(output, center=center, spread=spread, threshold=threshold)
    return dict(fit=len(fit), calibration=len(calibration), threshold=threshold)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("good_images", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    print(train(args.good_images, args.reference))
