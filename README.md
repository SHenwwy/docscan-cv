# docscan-cv

[![CI](https://github.com/SHenwwy/docscan-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/SHenwwy/docscan-cv/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A document scanner built on classical computer vision: **find the page in a photo, flatten the perspective, straighten the text, and score the capture quality.** It ships with a reproducible benchmark on synthetic scenes where the true page corners are known, so every accuracy number below is measured, not claimed.

![pipeline](assets/pipeline.png)

## Results

100 scenes per difficulty level, fixed seed, 900x900 images. Reproduce with `docscan benchmark --n 100 --seed 0`.

| Difficulty | Detected | Correct (< 2% of diagonal) | Clean 4-corner fit | Mean corner error (px) | Mean IoU | Mean NCC |
|---|---|---|---|---|---|---|
| easy | 100% | 100% | 100% | 1.3 | 0.994 | 0.725 |
| medium | 100% | 100% | 100% | 1.7 | 0.991 | 0.571 |
| hard | 100% | 100% | 100% | 3.6 | 0.982 | 0.444 |
| extreme | 100% | **86%** | 100% | 25.6 | 0.909 | 0.232 |

Deskew, on 100 pages rotated by random angles within +/-8 degrees: **mean absolute error 0.07 degrees, 100% within 1 degree.**

![difficulty](assets/difficulty.png)

*Green is the detected page, orange is ground truth. Presets add rotation, corner jitter, sensor noise, blur and distractor blobs; see `src/docscan/synth.py`.*

How to read the metrics:

- **Correct** means the mean distance between detected and true corners is under 2% of the image diagonal.
- **IoU** is the overlap of the detected and true page polygons.
- **NCC** compares the flattened page with the original reference page pixel by pixel. The text is one pixel thin, so a one or two pixel offset or any blur drops it sharply even when the page is found correctly. Treat it as a strict sanity signal, not the headline metric.
- **`extreme`** exists to show where the method breaks. Detection still fires on every scene, but 14% of the boxes are off by more than 2% of the diagonal. I have not separated the causes (heavy jitter, blur at 5 px sigma, or the distractor blobs).

## How it works

1. **Detect** (`detect.py`): grayscale, Gaussian blur, Otsu threshold, morphological close to fill the text holes, external contours, convex hull, then `approxPolyDP` at increasing tolerances until it finds four corners. If none fits, it falls back to the minimum-area rectangle and reports `method="min_area_rect"` so callers can tell the difference. Flat images with no contrast return `None`.
2. **Rectify** (`geometry.py`): order the corners (top-left, top-right, bottom-right, bottom-left) and apply a perspective warp to a flat rectangle.
3. **Deskew** (`deskew.py`): binarize the ink, rotate through candidate angles, and keep the angle whose row-sum profile has the highest variance, since text lines align into sharp peaks when level.
4. **Quality** (`quality.py`): Laplacian variance (blur) and gray-level standard deviation (contrast).

## Usage

```bash
pip install -e ".[dev]"

docscan scan photo.jpg --out scanned.png   # detect, rectify, deskew
docscan benchmark --n 100                  # reproduce the table above
docscan samples --out assets               # regenerate the figures
```

```python
import cv2
from docscan import scan

result = scan(cv2.imread("photo.jpg"))
if result is not None:
    cv2.imwrite("scanned.png", result.deskewed)
    print(result.method, result.skew_deg, result.blur_score)
```

## Limitations

- **The page must be brighter than its background.** Detection uses a global Otsu threshold. A white page on a white desk will fail.
- **The benchmark is synthetic.** Scenes are generated with known geometry, which makes the numbers reproducible but not a substitute for real photos. Real-world performance (shadows, curled paper, hands, glare) is untested here.
- **Corner ordering assumes the page is rotated less than about 45 degrees.**
- **Deskew searches +/-10 degrees** and expects text-like content; pages with no ink return a correction of 0.
- **No OCR and no learned models.** This is a classical-CV baseline, a good first stage for an OCR or document-AI pipeline.

## Project layout

```
src/docscan/
  detect.py     page detection
  geometry.py   corner ordering, warp, error and IoU metrics
  deskew.py     skew estimation and rotation
  quality.py    blur and contrast scores
  pipeline.py   scan(): the end-to-end entry point
  synth.py      synthetic scenes with ground truth
  benchmark.py  metrics and report
  cli.py        docscan command
tests/          14 tests (geometry, detection, deskew, benchmark thresholds, CLI)
```

## License

MIT
