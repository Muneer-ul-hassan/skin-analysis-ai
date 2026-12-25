"""Overlay rendering + 13s vertical demo video (1080x1920).

Scenes: final-result hook -> mesh/zone scan -> metric bars ->
spot candidates + API JSON -> progress compare card -> final frame (loop).
All numbers shown come from analyzer.analyze() on the sample photo.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analyzer import analyze, compare, detect_face, zone_masks, ZONE_LABEL

W, H, FPS, DUR = 1080, 1920, 30, 13.0
BG, RED, WHITE, GREY = (12, 12, 14), (230, 30, 45), (245, 245, 245), (170, 170, 175)
ZONE_COLOUR = {"forehead": (255, 190, 60), "t_zone": (60, 200, 255),
               "cheek_left": (80, 230, 140), "cheek_right": (255, 110, 200),
               "chin": (160, 130, 255)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _font(size, bold=True):
    return ImageFont.truetype(FONT if bold else FONT_R, size)


def overlay(bgr, result, upto_zone=None, show_spots=True, scan_y=None):
    """Draw mesh dots, zone tints/labels and spot candidates on the photo."""
    face = detect_face(bgr)
    masks = zone_masks(face, bgr.shape)
    out = bgr.copy()
    zones = list(masks)
    if upto_zone is not None:
        zones = zones[:upto_zone]
    for zone in zones:
        colour = np.array(ZONE_COLOUR[zone][::-1], np.uint8)  # RGB->BGR
        m = masks[zone] > 0
        out[m] = (0.62 * out[m] + 0.38 * colour).astype(np.uint8)
        contours, _ = cv2.findContours(masks[zone], cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, colour.tolist(), 3)
    for x, y in face.landmarks[::4]:
        cv2.circle(out, (int(x), int(y)), 2, (255, 255, 255), -1)
    if show_spots:
        for zone in zones:
            for s in result["zones"][zone]["spots"]:
                cv2.circle(out, (int(s["x"]), int(s["y"])), 9, (0, 0, 255), 3)
    if scan_y is not None:
        cv2.line(out, (0, scan_y), (out.shape[1], scan_y), (0, 255, 255), 4)
    return out


def _crop_face(bgr):
    x0, y0, x1, y1 = detect_face(bgr).bbox
    pad_x, pad_y = int((x1-x0)*0.55), int((y1-y0)*0.35)
    return bgr[max(0,y0-pad_y):y1+pad_y, max(0,x0-pad_x):x1+pad_x]


def _fit_photo(bgr, box_w, box_h):
    h, w = bgr.shape[:2]
    scale = min(box_w / w, box_h / h)
    return cv2.resize(bgr, (int(w * scale), int(h * scale)))


def _canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 14], fill=RED)
    d.text((60, 70), title, font=_font(64), fill=WHITE)
    d.text((60, 150), subtitle, font=_font(36, False), fill=GREY)
    d.text((60, H - 90), "Cosmetic metrics only - not a medical diagnosis",
           font=_font(30, False), fill=GREY)
    return img, d


def _paste(canvas, bgr, cx, top):
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    canvas.paste(rgb, (cx - rgb.width // 2, top))
    return top + rgb.height


def _bar(d, x, y, w, label, value, vmax, colour):
    d.text((x, y), label, font=_font(34, False), fill=WHITE)
    d.rounded_rectangle([x, y + 48, x + w, y + 82], 16, fill=(45, 45, 50))
    fill = int(w * max(0.0, min(1.0, value / vmax)))
    if fill > 20:
        d.rounded_rectangle([x, y + 48, x + fill, y + 82], 16, fill=colour)
    d.text((x + w + 24, y + 40), f"{value:g}", font=_font(36), fill=WHITE)


def make_video(photo_path, out_path):
    bgr = cv2.imread(photo_path)
    result = analyze(bgr)
    # Simulated re-capture for the compare card (labelled on screen):
    # same photo, mild exposure/colour shift, deltas computed for real.
    recapture = cv2.convertScaleAbs(bgr, alpha=0.96, beta=6)
    comp = compare(bgr, recapture)
    final = overlay(bgr, result)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (W, H))
    total = int(FPS * DUR)
    for i in range(total):
        t = i / FPS
        if t < 1.0 or t >= 12.0:  # hook = final frame (loop)
            img, d = _canvas("SKIN ANALYSIS",
                             f"{result['readings_count']} readings from one selfie")
            y = _paste(img, _fit_photo(_crop_face(final), 960, 1180), W // 2, 240)
            d.text((60, y + 40),
                   f"Evenness proxy {result['overall']['evenness_proxy_score']}"
                   f"   Spots {result['overall']['spot_candidates_total']}",
                   font=_font(44), fill=WHITE)
        elif t < 5.0:  # scan: zones appear one by one
            prog = (t - 1.0) / 4.0
            upto = min(5, int(prog * 5) + 1)
            scan_y = int(bgr.shape[0] * prog)
            frame = overlay(bgr, result, upto_zone=upto, show_spots=False,
                            scan_y=scan_y)
            img, d = _canvas("FACE MESH + ZONES", "478 landmarks, 5 skin zones")
            y = _paste(img, _fit_photo(_crop_face(frame), 960, 1180), W // 2, 240)
            names = "  ".join(ZONE_LABEL[z] for z in list(result["zones"])[:upto])
            d.text((60, y + 40), names[:52], font=_font(34, False), fill=WHITE)
        elif t < 9.0:  # metric bars per zone
            img, d = _canvas("ZONE METRICS", "brightness / redness / shine proxy")
            y = _paste(img, _fit_photo(_crop_face(final), 700, 760), W // 2, 230)
            yy = y + 50
            for zone, z in result["zones"].items():
                _bar(d, 60, yy, 640, f"{ZONE_LABEL[zone]} brightness %",
                     z["brightness_pct"], 100, ZONE_COLOUR[zone])
                yy += 118
        elif t < 11.0:  # spots + API
            img, d = _canvas("SPOTS + API", "blob candidates, honest label")
            y = _paste(img, _fit_photo(_crop_face(final), 760, 840), W // 2, 230)
            lines = ["POST /analyze  ->  JSON",
                     f"readings_count: {result['readings_count']}",
                     f"spot_candidates_total: "
                     f"{result['overall']['spot_candidates_total']}",
                     f"tzone_vs_cheek_shine: "
                     f"{result['overall']['tzone_vs_cheek_shine_diff']}",
                     "POST /compare  ->  progress deltas"]
            yy = y + 46
            for line in lines:
                d.text((60, yy), line, font=_font(38, False), fill=WHITE)
                yy += 62
        else:  # progress compare card
            img, d = _canvas("PROGRESS COMPARE", "simulated re-capture, real deltas")
            y = _paste(img, _fit_photo(_crop_face(final), 700, 760), W // 2, 230)
            deltas = comp["deltas_after_minus_before"]
            lines = [f"brightness delta  {deltas['overall.brightness_pct']:+g}",
                     f"redness delta     {deltas['overall.redness_a_star']:+g}",
                     f"shine delta       {deltas['overall.shine_proxy_pct']:+g}",
                     f"spots delta       "
                     f"{deltas['overall.spot_candidates_total']:+g}",
                     "Same light = trustworthy deltas"]
            yy = y + 50
            for line in lines:
                d.text((60, yy), line, font=_font(40, False), fill=WHITE)
                yy += 70
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    writer.release()
    return result
