"""Explainable selfie skin-zone analysis.

Cosmetic guidance only. Every number here is a transparent image metric
(colour / texture / shine proxy / dark-spot candidates), NOT a medical
diagnosis and NOT a trained dermatology model. Lighting, makeup and camera
processing move these numbers, so progress comparisons need similar light.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

from .acne import detect_acne_spots
from .concerns import concern_readings

DISCLAIMER = ("Cosmetic guidance only - transparent image metrics "
              "(colour/texture/shine proxy/spot candidates) plus "
              "acne-like spot detections from a demo model trained on "
              "ACNE04. Not a medical diagnosis.")

# MediaPipe FaceMesh landmark indices used as zone anchors.
ANCHORS = {
    "forehead": 151,      # mid forehead
    "t_zone": 6,          # nose bridge -> tip axis
    "cheek_left": 50,     # image-left cheek
    "cheek_right": 280,   # image-right cheek
    "chin": 152,          # chin tip (zone centre shifted up)
}
EXCLUDE = {  # eyes, brows, lips: (landmark, rx_frac, ry_frac of face w/h)
    "eye_left": (159, 0.16, 0.07), "eye_right": (386, 0.16, 0.07),
    "brow_left": (105, 0.19, 0.08), "brow_right": (334, 0.19, 0.08),
    "lips": (13, 0.20, 0.08),
}
ZONE_SIZE = {  # ellipse radii as fractions of face width / height
    "forehead": (0.30, 0.13), "t_zone": (0.12, 0.22),
    "cheek_left": (0.18, 0.16), "cheek_right": (0.18, 0.16),
    "chin": (0.22, 0.11),
}
ZONE_LABEL = {"forehead": "Forehead", "t_zone": "T-Zone / Nose",
              "cheek_left": "Cheek (image left)",
              "cheek_right": "Cheek (image right)", "chin": "Chin / Jaw"}


@dataclass
class FaceData:
    landmarks: np.ndarray          # (478, 2) pixel coords
    bbox: tuple[int, int, int, int]
    engine: str


def _model_path() -> str:
    env = os.environ.get("FACE_LANDMARKER_MODEL")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", "..", "assets", "face_landmarker.task")


def detect_face(bgr: np.ndarray) -> FaceData:
    """MediaPipe FaceLandmarker (478-pt mesh). Raises ValueError if no face."""
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=_model_path()),
        num_faces=1)
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not result.face_landmarks:
        raise ValueError("no face detected - use a clear, front-facing selfie")
    h, w = bgr.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]],
                   dtype=np.float64)
    x0, y0 = pts.min(axis=0).astype(int)
    x1, y1 = pts.max(axis=0).astype(int)
    return FaceData(pts, (int(x0), int(y0), int(x1), int(y1)),
                    "mediapipe_face_landmarker_478")


def _ellipse_mask(shape, centre, rx, ry):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(mask, (int(centre[0]), int(centre[1])),
                (max(int(rx), 2), max(int(ry), 2)), 0, 0, 360, 255, -1)
    return mask


def zone_masks(face: FaceData, shape) -> dict[str, np.ndarray]:
    x0, y0, x1, y1 = face.bbox
    fw, fh = x1 - x0, y1 - y0
    masks = {}
    for zone, idx in ANCHORS.items():
        centre = face.landmarks[idx].copy()
        if zone == "chin":
            centre[1] -= 0.07 * fh
        if zone == "t_zone":
            centre[1] += 0.10 * fh
        if zone in ("cheek_left", "cheek_right"):  # pull in from face edge
            centre[0] += (0.10 * fw if zone == "cheek_left" else -0.10 * fw)
        rx, ry = ZONE_SIZE[zone]
        masks[zone] = _ellipse_mask(shape, centre, rx * fw, ry * fh)
    # Clip every zone to the eroded face hull so hair/background never count.
    hull = cv2.convexHull(face.landmarks.astype(np.int32))
    face_mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(face_mask, [hull], 255)
    face_mask = cv2.erode(face_mask, np.ones((15, 15), np.uint8))
    for zone in masks:
        masks[zone] = cv2.bitwise_and(masks[zone], face_mask)
    for idx, rx, ry in EXCLUDE.values():
        cut = _ellipse_mask(shape, face.landmarks[idx], rx * fw, ry * fh)
        for zone in masks:
            masks[zone] = cv2.bitwise_and(masks[zone], cv2.bitwise_not(cut))
    return masks


def _spot_candidates(gray, lab_a, mask, face_w):
    """Dark-spot candidates via blackhat + redness gate. Not acne detection."""
    k = max(9, int(face_w * 0.045) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    zone_a = lab_a[mask > 0]
    a_gate = float(np.mean(zone_a) + 4) if zone_a.size else 128
    cand = np.where((blackhat > 34) & (lab_a > a_gate) & (mask > 0),
                    255, 0).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(cand, 8)
    spots = []
    max_area = max(40, int(0.0012 * face_w * face_w))
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 3 <= area <= max_area:
            spots.append({"x": round(float(centroids[i][0]), 1),
                          "y": round(float(centroids[i][1]), 1),
                          "area_px": area})
    return spots


def analyze(bgr: np.ndarray) -> dict:
    face = detect_face(bgr)
    masks = zone_masks(face, bgr.shape)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F, ksize=3))
    face_w = face.bbox[2] - face.bbox[0]

    acne = detect_acne_spots(bgr)
    zones, readings = {}, {}
    for zone, mask in masks.items():
        m = mask > 0
        if m.sum() < 50:
            continue
        spots = _spot_candidates(gray, lab[:, :, 1], mask, face_w)
        acne_in_zone = sum(
            1 for d in acne["detections"]
            if 0 <= int(d["cy"]) < mask.shape[0]
            and 0 <= int(d["cx"]) < mask.shape[1]
            and mask[int(d["cy"]), int(d["cx"])] > 0)
        z = {
            "label": ZONE_LABEL[zone],
            "brightness_pct": round(float(lab[:, :, 0][m].mean() / 255 * 100), 2),
            "redness_a_star": round(float(lab[:, :, 1][m].mean() - 128), 2),
            "texture_laplacian_mean": round(float(lap[m].mean()), 2),
            "shine_proxy_pct": round(float(
                ((hsv[:, :, 2] > 238) & (hsv[:, :, 1] < 50))[m].mean() * 100), 2),
            "uniformity_l_std": round(float(lab[:, :, 0][m].std()), 2),
            "spot_candidates": len(spots),
            "spots": spots,
            "acne_spots_detected": acne_in_zone if acne["available"] else None,
        }
        zones[zone] = z
        for key in ("brightness_pct", "redness_a_star", "texture_laplacian_mean",
                    "shine_proxy_pct", "uniformity_l_std", "spot_candidates",
                    "acne_spots_detected"):
            if z[key] is not None:
                readings[f"{zone}.{key}"] = z[key]

    def mean(key):
        return round(float(np.mean([z[key] for z in zones.values()])), 2)

    cheek_diff = abs(zones["cheek_left"]["brightness_pct"]
                     - zones["cheek_right"]["brightness_pct"])
    oil_balance = round(zones["t_zone"]["shine_proxy_pct"]
                        - (zones["cheek_left"]["shine_proxy_pct"]
                           + zones["cheek_right"]["shine_proxy_pct"]) / 2, 2)
    evenness = round(max(0.0, 100 - 1.2 * mean("uniformity_l_std")
                         - 1.0 * cheek_diff), 2)  # cosmetic proxy, see README
    overall = {
        "brightness_pct": mean("brightness_pct"),
        "redness_a_star": mean("redness_a_star"),
        "texture_laplacian_mean": mean("texture_laplacian_mean"),
        "shine_proxy_pct": mean("shine_proxy_pct"),
        "spot_candidates_total": int(sum(z["spot_candidates"]
                                         for z in zones.values())),
        "cheek_symmetry_brightness_diff": round(float(cheek_diff), 2),
        "tzone_vs_cheek_shine_diff": oil_balance,
        "evenness_proxy_score": evenness,
        "acne_spots_detected": acne["count"],
    }
    readings.update({f"overall.{k}": v for k, v in overall.items()
                     if v is not None})

    concerns = concern_readings(bgr, face, masks, zones, overall)
    for name, c in concerns.items():
        for key, v in c.items():
            if isinstance(v, (int, float)):
                readings[f"concerns.{name}.{key}"] = v

    return {
        "engine": face.engine,
        "face_bbox_xyxy": list(face.bbox),
        "zones": zones,
        "overall": overall,
        "concerns": concerns,
        "acne_spots": acne,
        "readings": readings,
        "readings_count": len(readings),
        "disclaimer": DISCLAIMER,
    }


def compare(before_bgr: np.ndarray, after_bgr: np.ndarray) -> dict:
    """Progress compare: same person, similar light. Delta = after - before."""
    a, b = analyze(before_bgr), analyze(after_bgr)
    deltas = {k: round(float(b["readings"][k] - a["readings"][k]), 2)
              for k in a["readings"] if k in b["readings"]}
    light_shift = abs(deltas.get("overall.brightness_pct", 0))
    return {
        "before": {"overall": a["overall"], "concerns": a["concerns"],
                   "readings_count": a["readings_count"]},
        "after": {"overall": b["overall"], "concerns": b["concerns"],
                  "readings_count": b["readings_count"]},
        "deltas_after_minus_before": deltas,
        "lighting_warning": (
            "brightness shifted a lot - retake in similar light before "
            "trusting colour deltas" if light_shift > 8 else None),
        "disclaimer": DISCLAIMER,
    }
