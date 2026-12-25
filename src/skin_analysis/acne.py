"""Acne-like spot detection with a trained YOLOv8n model (ONNX, CPU).

Model: YOLOv8n fine-tuned on ACNE04 (Wu et al., ICCV 2019; 1,457 facial
photos, 18,983 expert-annotated lesion boxes), fold-0 split. See
training/EVAL.md for held-out numbers and training/train_acne.py to retrain.

Honest label: detections are "acne-like spots" from a cosmetic demo model.
This is NOT a medical diagnosis, NOT acne grading, and misses/false alarms
happen, especially on makeup, beards, glasses and harsh light.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

MODEL_NAME = "yolov8n_acne04_fold0_onnx"
LABEL = "acne-like spot (cosmetic demo model, not a medical diagnosis)"
INPUT_SIZE = 640
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

_session = None
_session_failed = False


def _model_path() -> str:
    env = os.environ.get("ACNE_MODEL_ONNX")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", "..", "assets", "acne_yolov8n.onnx")


def _load_session():
    global _session, _session_failed
    if _session is not None or _session_failed:
        return _session
    path = _model_path()
    if not os.path.exists(path):
        _session_failed = True
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        _session = ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception:
        _session_failed = True
        return None
    return _session


def _letterbox(bgr: np.ndarray, size: int = INPUT_SIZE):
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None]
    return blob, scale, dx, dy


def detect_acne_spots(bgr: np.ndarray,
                      conf_threshold: float = CONF_THRESHOLD) -> dict:
    """Run the acne-spot model. Returns count + boxes in image pixels."""
    session = _load_session()
    if session is None:
        return {"available": False, "model": MODEL_NAME, "label": LABEL,
                "count": None, "detections": [],
                "note": "acne model file not found (assets/acne_yolov8n.onnx)"}
    blob, scale, dx, dy = _letterbox(bgr)
    input_name = session.get_inputs()[0].name
    out = session.run(None, {input_name: blob})[0]  # (1, 5, N) cx,cy,w,h,conf
    pred = np.squeeze(out, axis=0).T                  # (N, 5)
    if pred.ndim != 2 or pred.shape[1] < 5:
        return {"available": True, "model": MODEL_NAME, "label": LABEL,
                "count": 0, "detections": []}
    confs = pred[:, 4]
    keep = confs >= conf_threshold
    pred, confs = pred[keep], confs[keep]
    boxes_xywh, scores = [], []
    h_img, w_img = bgr.shape[:2]
    for (cx, cy, w, h), conf in zip(pred[:, :4], confs):
        x = (cx - w / 2 - dx) / scale
        y = (cy - h / 2 - dy) / scale
        bw, bh = w / scale, h / scale
        x = float(min(max(x, 0.0), w_img - 1))
        y = float(min(max(y, 0.0), h_img - 1))
        bw = float(min(bw, w_img - x))
        bh = float(min(bh, h_img - y))
        if bw > 1 and bh > 1:
            boxes_xywh.append([x, y, bw, bh])
            scores.append(float(conf))
    detections = []
    if boxes_xywh:
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores,
                                conf_threshold, NMS_THRESHOLD)
        for i in np.array(idxs).flatten():
            x, y, bw, bh = boxes_xywh[int(i)]
            detections.append({
                "x": round(x, 1), "y": round(y, 1),
                "w": round(bw, 1), "h": round(bh, 1),
                "cx": round(x + bw / 2, 1), "cy": round(y + bh / 2, 1),
                "confidence": round(scores[int(i)], 3),
                "label": LABEL,
            })
    detections.sort(key=lambda d: -d["confidence"])
    return {"available": True, "model": MODEL_NAME, "label": LABEL,
            "conf_threshold": conf_threshold,
            "count": len(detections), "detections": detections}
