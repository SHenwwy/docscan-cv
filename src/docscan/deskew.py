"""Skew estimation by projection-profile search."""

from __future__ import annotations

import cv2
import numpy as np


def rotate(image: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    """Rotate counter-clockwise by ``angle`` degrees about the center, same output size."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    value = (border,) * 3 if image.ndim == 3 else border
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=value
    )


def estimate_skew(
    image: np.ndarray, max_angle: float = 10.0, step: float = 0.25, work_width: int = 500
) -> float:
    """Estimate the correction angle (degrees, counter-clockwise positive) that levels text lines.

    Rotates the binarized ink through candidate angles and keeps the one whose row-sum
    profile has the highest variance: text lines align into sharp peaks when level.
    Returns 0.0 when the image has too little ink to judge.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = min(1.0, work_width / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if int(np.count_nonzero(ink)) < 50:
        return 0.0
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-9, step):
        rows = rotate(ink, float(angle), border=0).sum(axis=1, dtype=np.float64)
        score = float(np.var(rows))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle
