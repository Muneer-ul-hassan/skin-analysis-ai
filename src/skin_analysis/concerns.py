"""Concern readings: wrinkles, dark circles, pores, oiliness/shine,
pigmentation spot candidates and skin-tone evenness.

Every value is a transparent image metric computed on a canonical-size
copy of the face (face width rescaled to 600 px, so camera resolution
does not inflate counts). These are cosmetic proxies / candidates,
NOT trained dermatology models and NOT a medical diagnosis. Lighting,
makeup, expression, facial hair and camera processing move them.
Formulas are documented in README.md ("Concern readings").
"""
from __future__ import annotations

import cv2
import numpy as np

CANON_FACE_W = 600


def _clamp(v, lo=0.0, hi=100.0):
    return round(float(min(hi, max(lo, v))), 2)


def _ellipse(shape, centre, rx, ry):
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (int(centre[0]), int(centre[1])),
                (max(int(rx), 2), max(int(ry), 2)), 0, 0, 360, 255, -1)
    return m


def _components(cand, min_area, max_area):
    n, _, stats, centroids = cv2.connectedComponentsWithStats(cand, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            out.append({"x": round(float(centroids[i][0]), 1),
                        "y": round(float(centroids[i][1]), 1),
                        "area_px": area})
    return out


def concern_readings(bgr, face, masks, zones, overall):
    """face/masks/zones/overall come from analyzer.analyze internals."""
    face_w = face.bbox[2] - face.bbox[0]
    scale = CANON_FACE_W / max(face_w, 1)
    img = cv2.resize(bgr, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_AREA if scale < 1
                     else cv2.INTER_LINEAR)
    pts = face.landmarks * scale
    cmasks = {z: cv2.resize(m, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
              for z, m in masks.items()}
    fh = (face.bbox[3] - face.bbox[1]) * scale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    skin = np.zeros(gray.shape, np.uint8)
    for m in cmasks.values():
        skin = cv2.bitwise_or(skin, m)

    # --- Wrinkle / line density: horizontal blackhat (dark thin lines)
    # in the forehead zone + small blackhat beside the eyes (crow's feet).
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (37, 3))
    hlines = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, hk)
    fh_mask = cmasks["forehead"] > 0
    forehead_line_pct = float((hlines[fh_mask] > 18).mean() * 100) \
        if fh_mask.any() else 0.0
    sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    sblack = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, sk)
    crow_pcts = []
    for idx, sign in ((33, -1), (263, 1)):  # outer eye corners
        c = pts[idx].copy()
        c[0] += sign * 0.10 * CANON_FACE_W
        m = _ellipse(gray.shape, c, 0.09 * CANON_FACE_W, 0.06 * fh) > 0
        m &= skin > 0
        if m.sum() > 100:
            crow_pcts.append(float((sblack[m] > 18).mean() * 100))
    crow_pct = float(np.mean(crow_pcts)) if crow_pcts else 0.0
    wrinkle_pct = 0.65 * forehead_line_pct + 0.35 * crow_pct

    # --- Dark circles: under-eye median L* vs same-side cheek median L*.
    deltas = []
    for eye_idx, cheek in ((145, "cheek_left"), (374, "cheek_right")):
        c = pts[eye_idx].copy()
        c[1] += 0.055 * fh
        m = _ellipse(gray.shape, c, 0.13 * CANON_FACE_W, 0.045 * fh) > 0
        cm = cmasks[cheek] > 0
        if m.sum() > 100 and cm.sum() > 100:
            deltas.append(float(np.percentile(lab[:, :, 0][cm], 60)
                                - np.median(lab[:, :, 0][m])) / 2.55)
    dark_delta = float(np.mean(deltas)) if deltas else 0.0

    # --- Pores: tiny dark-dot candidates on cheeks + T-zone.
    pore_mask = cv2.bitwise_or(
        cv2.bitwise_or(cmasks["cheek_left"], cmasks["cheek_right"]),
        cmasks["t_zone"])
    pk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pblack = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, pk)
    cand = np.where((pblack > 16) & (pore_mask > 0), 255, 0).astype(np.uint8)
    pore_spots = _components(cand, 1, 10)
    pore_area = max(int((pore_mask > 0).sum()), 1)
    pore_density = len(pore_spots) / pore_area * 10000

    # --- Pigmentation spot candidates: larger dark blobs on skin zones,
    # no redness gate (brown/dark spots; moles/freckles/shadow also count).
    gk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
    gblack = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, gk)
    cand = np.where((gblack > 30) & (skin > 0), 255, 0).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    pig_spots = _components(cand, 8, 430)
    pig_area_pct = sum(s["area_px"] for s in pig_spots) \
        / max(int((skin > 0).sum()), 1) * 100

    # --- Oiliness / shine: existing specular-highlight proxy.
    shine = overall["shine_proxy_pct"]
    tzone_shine = zones["t_zone"]["shine_proxy_pct"]

    # --- Skin-tone evenness: within-zone L* spread + zone-to-zone spread
    # + chroma (a*/b*) spread over skin. Cosmetic proxy score.
    zone_l = [z["brightness_pct"] for z in zones.values()]
    chroma_std = float(np.sqrt(lab[:, :, 1][skin > 0].var()
                               + lab[:, :, 2][skin > 0].var()))
    mean_uniformity = float(np.mean(
        [z["uniformity_l_std"] for z in zones.values()]))
    evenness = _clamp(100 - 1.1 * mean_uniformity
                      - 0.9 * float(np.std(zone_l)) - 1.5 * chroma_std)

    concerns = {
        "wrinkles_lines": {
            "label": "Wrinkle / line density (proxy)",
            "value": round(wrinkle_pct, 2), "unit": "% of forehead+crow's-feet pixels",
            "forehead_line_pct": round(forehead_line_pct, 2),
            "crows_feet_line_pct": round(crow_pct, 2),
            "score_0_100": _clamp(100 - 6 * wrinkle_pct),
            "method": "horizontal blackhat >18 in forehead zone (65%) + "
                      "7px blackhat >18 beside outer eye corners (35%), "
                      "canonical 600px face width",
            "note": "Expression, hair strands and shadow also register as lines."},
        "dark_circles": {
            "label": "Dark circles (under-eye darkness vs cheek)",
            "value": round(dark_delta, 2),
            "unit": "L* points darker than cheek (positive = darker)",
            "score_0_100": _clamp(100 - 7 * max(dark_delta, 0)),
            "method": "60th-percentile cheek LAB L* minus median under-eye "
                      "L*, averaged over both eyes",
            "note": "Side lighting and eye shadow move this a lot."},
        "pores": {
            "label": "Pore candidates (tiny dark dots)",
            "value": round(pore_density, 2),
            "unit": "candidates per 10k cheek+T-zone pixels",
            "candidates": len(pore_spots),
            "score_0_100": _clamp(100 - 1.2 * pore_density),
            "method": "5px blackhat >16, components 1-10px, cheeks+T-zone, "
                      "canonical 600px face width",
            "note": "Stubble, freckles and sensor noise also count."},
        "oiliness_shine": {
            "label": "Oiliness / shine (specular highlight proxy)",
            "value": shine, "unit": "% near-white low-saturation skin pixels",
            "t_zone_shine_pct": tzone_shine,
            "score_0_100": _clamp(100 - 2.0 * shine),
            "method": "HSV V>238 and S<50 share of skin-zone pixels "
                      "(same proxy as shine_proxy_pct)",
            "note": "Flash and window light look like shine."},
        "pigmentation_spots": {
            "label": "Pigmentation spot candidates",
            "value": len(pig_spots), "unit": "dark spot candidates on skin zones",
            "area_pct_of_skin": round(float(pig_area_pct), 3),
            "spots_canonical_px": pig_spots,
            "score_0_100": _clamp(100 - 4 * len(pig_spots)
                                  - 20 * pig_area_pct),
            "method": "27px blackhat >30, components 8-430px at canonical "
                      "600px face width, no redness gate",
            "note": "Moles, freckles and shadow also count; not a diagnosis."},
        "skin_tone_evenness": {
            "label": "Skin-tone evenness (proxy score)",
            "value": evenness, "unit": "score 0-100 (higher = more even)",
            "chroma_std": round(chroma_std, 2),
            "zone_brightness_std": round(float(np.std(zone_l)), 2),
            "score_0_100": evenness,
            "method": "100 - 1.1*mean within-zone L* std - 0.9*zone "
                      "brightness std - 1.5*LAB a*/b* chroma std",
            "note": "Uneven lighting lowers this even on even skin."},
    }
    return concerns
