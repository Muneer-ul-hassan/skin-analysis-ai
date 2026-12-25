"""Mapped-zone skin analysis demo. Zones are face-mesh landmark polygons
(forehead / T-zone / cheeks / chin following the face shape), NOT ovals.
Simple flow: 1 Selfie in -> 2 Face found -> 3 Skin zones -> 4 Zone readings
-> 5 Result. Labels sit outside the face with a leader line to each zone.
Real MediaPipe 478-pt mesh + real per-zone image metrics. Demo only."""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE = os.path.join(os.path.dirname(__file__), "..")
IMG = os.path.expanduser(
    "~/workspace/cv-projects/bluesense-skin-demo/assets/face_nomakeup_10540869.jpg")
MODEL = os.path.join(BASE, "assets/face_landmarker.task")
OUT = os.path.join(BASE, "output/skin_analysis_FINAL.mp4")
W, H, FPS = 1080, 1920, 30
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BG = (10, 18, 32); TEAL = (64, 224, 255)
WHITE = (240, 246, 255); GREY = (170, 188, 212)

img_bgr = cv2.imread(IMG); ih, iw = img_bgr.shape[:2]
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL), num_faces=1))
res = lm.detect(mp.Image.create_from_file(IMG))
assert res.face_landmarks
pts = np.array([[p.x * iw, p.y * ih] for p in res.face_landmarks[0]], np.float32)

# Zone rings: explicit face-mesh landmark chains around each skin region.
# Outer edges follow the face oval / jaw, inner edges follow brow, nose,
# nasolabial and mouth landmarks, so each polygon takes the face's shape.
ZONE_RINGS = [
    ("Forehead", [162, 21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251,
                  389, 300, 293, 334, 296, 336, 9, 107, 66, 105, 63, 70, 71],
     (255, 196, 64), 151, "left", 0),
    ("T-Zone", [55, 8, 285, 417, 351, 419, 399, 456, 420, 363, 360, 279,
                294, 327, 326, 2, 97, 98, 64, 48, 49, 131, 134, 198, 236,
                217, 174, 196, 188, 122, 193],
     (64, 224, 255), 4, "right", -110),
    ("Right Cheek", [127, 234, 93, 132, 58, 172, 136, 150, 149, 170, 211,
                     202, 43, 57, 216, 206, 203, 64, 48, 49, 131, 134, 198,
                     236, 217, 174, 196, 188, 122, 233, 232, 230, 228, 31,
                     111, 116],
     (96, 255, 160), 50, "left", 0),
    ("Left Cheek", [356, 454, 323, 361, 288, 397, 365, 379, 395, 421, 422,
                    287, 322, 391, 423, 294, 279, 360, 363, 420, 456, 399,
                    419, 412, 357, 451, 450, 449, 448, 340],
     (255, 128, 200), 280, "right", 80),
    ("Chin", [181, 84, 17, 314, 405, 313, 421, 428, 378, 377, 152, 148,
              176, 149, 170, 211, 194, 182],
     (176, 148, 255), 32, "left", 0),
]


def chaikin(p, iters=3):
    """Smooth a landmark ring so edges follow the face, not straight chords."""
    p = np.array(p, float)
    for _ in range(iters):
        q = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            q.append(a * 0.75 + b * 0.25)
            q.append(a * 0.25 + b * 0.75)
        p = np.array(q)
    return p


lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
zones = []
for name, ring, col, anchor, side, dy in ZONE_RINGS:
    poly = chaikin(pts[ring], 3)
    mask = np.zeros((ih, iw), np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    m = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0  # metrics off the edge
    red = float(lab[:, :, 1][m].mean()) - 128.0
    tex = float(lap[m].var())
    s = 95 - max(red, 0) * 1.4 - min(tex / 700, 22)
    zones.append(dict(name=name, poly=poly, col=col, anchor=pts[anchor],
                      side=side, dy=dy,
                      score=int(max(35, min(97, round(s))))))
overall = int(round(np.mean([z["score"] for z in zones])))
print([(z["name"], z["score"]) for z in zones], "overall", overall)

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skin_analysis import analyze
analysis = analyze(img_bgr)
concerns = analysis["concerns"]
spot_pts = [(s["x"], s["y"]) for z in analysis["zones"].values()
            for s in z["spots"]]
print("spots", analysis["overall"]["spot_candidates_total"],
      {k: c["value"] for k, c in concerns.items()})

# Portrait crop around the face; side margins hold the outside labels.
cx = float((pts[234][0] + pts[454][0]) / 2)
top, chin = float(pts[10][1]), float(pts[152][1])
cw, ch = 560, 760
x1 = int(min(max(0, cx - cw / 2), iw - cw)); x2 = x1 + cw
y1 = int(min(max(0, top - 95), ih - ch)); y2 = y1 + ch
if y2 < chin + 55:
    y1 = int(min(ih - ch, chin + 55 - ch)); y2 = y1 + ch
crop = img_bgr[y1:y2, x1:x2]
PW, PH = 700, 950
PX, PY = (W - PW) // 2, 345
photo = cv2.resize(crop, (PW, PH))
scx, scy = PW / cw, PH / ch
C = lambda px, py: (PX + (px - x1) * scx, PY + (py - y1) * scy)


def fnt(s, b=True):
    return ImageFont.truetype(FONT if b else FONT_R, s)


def canvas(step, title, line):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im, "RGBA")
    d.rounded_rectangle([W / 2 - 150, 70, W / 2 + 150, 150], 40, fill=TEAL + (255,))
    d.text((W / 2, 110), f"STEP {step} / 5", font=fnt(44), fill=(6, 20, 34), anchor="mm")
    d.text((W / 2, 245), title, font=fnt(88), fill=WHITE, anchor="mm")
    d.rounded_rectangle([PX - 6, PY - 6, PX + PW + 6, PY + PH + 6], 36,
                        outline=TEAL, width=4)
    im.paste(Image.fromarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)), (PX, PY))
    d = ImageDraw.Draw(im, "RGBA")
    d.text((W / 2, 1435), line, font=fnt(46, False), fill=GREY, anchor="mm")
    for i in range(5):
        x = W / 2 + (i - 2) * 70
        d.ellipse([x - 16, 1545, x + 16, 1577],
                  fill=(TEAL if i < step else (52, 72, 104)) + (255,))
    d.text((W / 2, H - 60), "Demo only. Not a medical diagnosis.",
           font=fnt(30, False), fill=GREY, anchor="mm")
    return im, d


def draw_mesh(d, frac=1.0):
    conns = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    n = int(len(conns) * frac)
    for c in conns[:n]:
        a, b = C(*pts[c.start]), C(*pts[c.end])
        d.line([a, b], fill=TEAL + (70,), width=1)
    for i in range(int(468 * frac)):
        x, y = C(*pts[i])
        if PX <= x <= PX + PW and PY <= y <= PY + PH:
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=TEAL + (210,))


def draw_zone(d, z, label=True, score=False):
    poly = [C(float(x), float(y)) for x, y in z["poly"]]
    d.polygon(poly, fill=z["col"] + (88,), outline=z["col"] + (255,), width=4)
    if not label:
        return
    ax, ay = C(*z["anchor"])
    ly = ay + z["dy"]
    lines = [(z["name"], 30, WHITE)]
    if score:
        lines.append((str(z["score"]), 40, z["col"]))
    tw = max(d.textlength(t, font=fnt(s)) for t, s, _ in lines)
    pw, ph = tw + 34, (98 if score else 60)
    lx = 98 if z["side"] == "left" else W - 98
    lx = min(max(lx, pw / 2 + 8), W - pw / 2 - 8)
    edge_x = lx + pw / 2 if z["side"] == "left" else lx - pw / 2
    d.line([(edge_x, ly), (ax, ay)], fill=z["col"] + (255,), width=3)
    d.ellipse([ax - 7, ay - 7, ax + 7, ay + 7], fill=z["col"] + (255,),
              outline=WHITE + (255,), width=2)
    d.rounded_rectangle([lx - pw / 2, ly - ph / 2, lx + pw / 2, ly + ph / 2],
                        28, fill=(8, 14, 26, 235), outline=z["col"] + (255,),
                        width=3)
    if score:
        d.text((lx, ly - 24), z["name"], font=fnt(30), fill=WHITE, anchor="mm")
        d.text((lx, ly + 24), str(z["score"]), font=fnt(40),
               fill=z["col"], anchor="mm")
    else:
        d.text((lx, ly), z["name"], font=fnt(30), fill=WHITE, anchor="mm")


ROWS = [
    ("Acne-like spots", f"{analysis['overall']['spot_candidates_total']} found", (255, 96, 96)),
    ("Wrinkle lines", f"{concerns['wrinkles_lines']['value']:.1f}%", (255, 196, 64)),
    ("Dark circles", f"+{concerns['dark_circles']['value']:.1f} L*", (64, 224, 255)),
    ("Pores", f"{concerns['pores']['value']:.1f} /10k", (96, 255, 160)),
    ("Oiliness / shine", f"{concerns['oiliness_shine']['value']:.1f}%", (255, 128, 200)),
    ("Pigment spots", f"{concerns['pigmentation_spots']['value']} found", (176, 148, 255)),
    ("Tone evenness", f"{concerns['skin_tone_evenness']['value']:.0f} / 100", (255, 220, 120)),
]

def result_frame(count=None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im, "RGBA")
    d.rounded_rectangle([W/2-150, 55, W/2+150, 135], 40, fill=TEAL+(255,))
    d.text((W/2, 95), "STEP 5 / 5", font=fnt(44), fill=(6,20,34), anchor="mm")
    d.text((W/2, 215), "Result", font=fnt(84), fill=WHITE, anchor="mm")
    base, bd = canvas(3, "", "")
    for z in zones:
        draw_zone(bd, z, label=False)
    for sx, sy in spot_pts:
        x, y = C(sx, sy)
        bd.ellipse([x-13, y-13, x+13, y+13], outline=(255,70,70,255), width=5)
    face_im = base.crop((PX, PY, PX+PW, PY+PH)).resize((350, 475))
    im.paste(face_im, ((W-350)//2, 300))
    d = ImageDraw.Draw(im, "RGBA")
    d.rounded_rectangle([(W-350)//2-5, 295, (W+350)//2+5, 780], 32, outline=TEAL, width=4)
    ry = 835
    for name, value, col in ROWS:
        d.ellipse([150, ry-14, 178, ry+14], fill=col+(255,))
        d.text((205, ry), name, font=fnt(42), fill=WHITE, anchor="lm")
        d.text((930, ry), value, font=fnt(42), fill=col, anchor="rm")
        ry += 78
    # routine + progress panels
    d.rounded_rectangle([90, ry+8, 990, ry+92], 24, fill=(18,30,52,255), outline=TEAL+(255,), width=2)
    d.text((W/2, ry+50), "Routine: cleanser, moisturiser, SPF daily.", font=fnt(34), fill=WHITE, anchor="mm")
    d.text((W/2, ry+140), "Progress: scan again in 4 weeks, compare readings.", font=fnt(36, False), fill=GREY, anchor="mm")
    for i in range(5):
        x = W/2 + (i-2)*70
        d.ellipse([x-15, 1745, x+15, 1775], fill=TEAL+(255,))
    d.text((W/2, H-55), "Demo only. Not a medical diagnosis.", font=fnt(30, False), fill=GREY, anchor="mm")
    return im

frames = []


def hold(im, sec):
    frames.extend([im] * int(sec * FPS))


# 1 selfie
im, d = canvas(1, "Selfie in", "One normal selfie. No makeup.")
hold(im, 2.2)
# 2 face found (mesh appears)
for i in range(int(2.6 * FPS)):
    t = i / (2.6 * FPS)
    im, d = canvas(2, "Face found", "The system maps the face.")
    draw_mesh(d, min(1.0, t * 1.4))
    frames.append(im)
# 3 zones mapped one by one, then hold
for k in range(1, 6):
    im, d = canvas(3, "Skin zones", "Zones follow the face shape.")
    for z in zones[:k]:
        draw_zone(d, z)
    hold(im, 0.4)
im, d = canvas(3, "Skin zones", "Zones follow the face shape.")
for z in zones:
    draw_zone(d, z)
hold(im, 1.0)
# 4 readings
im, d = canvas(4, "Readings", "Spots, lines, pores and shine.")
for z in zones:
    draw_zone(d, z, score=True)
for sx, sy in spot_pts:
    x, y = C(sx, sy)
    d.ellipse([x-16, y-16, x+16, y+16], outline=(255,70,70,255), width=5)
hold(im, 2.8)
# 5 result
hold(result_frame(), 3.9)
print("frames", len(frames), "sec", len(frames) / FPS)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for fr in frames:
    vw.write(cv2.cvtColor(np.array(fr), cv2.COLOR_RGB2BGR))
vw.release()
checks = [0, int(3.6 * FPS), int(7.6 * FPS), int(9.5 * FPS), len(frames) - 1]
for k, idx in enumerate(checks, 1):
    frames[idx].save(os.path.join(BASE, f"output/final_step{k}.jpg"), quality=92)
print("written", OUT)
