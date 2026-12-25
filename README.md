# Skin Analysis AI

Explainable selfie skin analysis. A face mesh finds the face, the skin is
mapped into zones that follow the face shape, and each zone returns named
readings through a CLI and a FastAPI service. Two scans can be compared to
show progress.

**Cosmetic guidance only. Not a medical diagnosis.**

![Mapped skin zones](examples/zones.jpg)
![Result readings](examples/result.jpg)

## How it works

1. **Face found** — MediaPipe Face Landmarker detects a 478-point face mesh.
2. **Skin zones mapped** — forehead, T-zone, right cheek, left cheek and
   chin are built from landmark polygons, so the zones follow each face
   shape. No fixed ovals or rectangles.
3. **Readings computed** — every number is a named image metric with an
   open formula (below). No black-box score.
4. **Result and routine** — readings are listed per concern with a simple
   routine suggestion.
5. **Progress compare** — a second scan returns per-reading deltas plus a
   lighting-shift warning, so before/after claims stay honest.

## Readings

Per zone (5 zones): brightness (LAB L*), redness (LAB a*), texture
(Laplacian), shine proxy, uniformity, spot candidates.

Overall concerns: acne-like spot candidates, wrinkle lines, dark circles,
pores, oiliness/shine, pigmentation spots, skin tone evenness, cheek
symmetry and T-zone vs cheek shine. One `/analyze` call returns 57
readings; the count is in the JSON itself. See
[`examples/api_analyze_sample.json`](examples/api_analyze_sample.json) and
[`examples/api_compare_sample.json`](examples/api_compare_sample.json).

Concern formulas are documented in `src/skin_analysis/concerns.py` and each
reading carries its method and an honest note in the JSON.

## Run it

```bash
pip install -r requirements.txt

# Model file (not committed, 3.6 MB, Google MediaPipe):
curl -L -o assets/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# CLI
PYTHONPATH=src python -m skin_analysis.cli assets/face1.jpg
PYTHONPATH=src python -m skin_analysis.cli assets/face1.jpg --compare assets/face2.jpg

# API
PYTHONPATH=src uvicorn skin_analysis.api:app --port 8000
curl -F file=@assets/face1.jpg localhost:8000/analyze
curl -F before=@assets/face1.jpg -F after=@assets/face2.jpg localhost:8000/compare

# Tests
python tests/test_analyzer.py
```

Sample photos in `assets/` are Pexels stock photos.

## Honest limits

- This is a working pilot, not a finished product.
- There is no trained dermatology model yet. Spot output is
  "acne-like spot candidates" from image processing, not a diagnosis.
  Moles, freckles, stubble and shadow can count as candidates.
- Lighting, makeup, glasses and camera processing move the numbers.
  Side lighting lowers the evenness score even on even skin.
- No clinical validation, no product catalogue, no app.
- Next step: train a spot/acne model on a labelled dataset and publish
  the evaluation report with it.

## Layout

- `src/skin_analysis/analyzer.py` — mesh, mapped zones, metrics, compare
- `src/skin_analysis/concerns.py` — concern readings and formulas
- `src/skin_analysis/api.py` — FastAPI `/health`, `/analyze`, `/compare`
- `src/skin_analysis/cli.py` — command line entry point
- `src/render_final.py`, `src/render_mapped.py` — demo video renderers
- `examples/` — sample API JSON and result frames
- `tests/test_analyzer.py` — analyzer tests

## License

MIT
