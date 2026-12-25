"""FastAPI service: POST /analyze and POST /compare (multipart images).

Run:  uvicorn skin_analysis.api:app --host 0.0.0.0 --port 8000
"""
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from .analyzer import DISCLAIMER, analyze, compare

app = FastAPI(title="Skin Analysis System",
              description="Explainable selfie skin-zone metrics. " + DISCLAIMER)


async def _decode(upload: UploadFile) -> np.ndarray:
    data = np.frombuffer(await upload.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, f"{upload.filename}: not a readable image")
    return img


@app.get("/health")
def health():
    return {"status": "ok", "disclaimer": DISCLAIMER}


@app.post("/analyze")
async def analyze_endpoint(file: UploadFile = File(...)):
    img = await _decode(file)
    try:
        return analyze(img)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/compare")
async def compare_endpoint(before: UploadFile = File(...),
                           after: UploadFile = File(...)):
    try:
        return compare(await _decode(before), await _decode(after))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
