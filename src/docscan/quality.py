"""Image-quality measures used to flag unusable scans."""

from __future__ import annotations

import cv2
import numpy as np


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def blur_score(image: np.ndarray) -> float:
    """Variance of the Laplacian. Higher means sharper; compare scores on the same kind of image."""
    return float(cv2.Laplacian(_gray(image), cv2.CV_64F).var())


def contrast_score(image: np.ndarray) -> float:
    """Standard deviation of gray levels. Very low values indicate a washed-out capture."""
    return float(_gray(image).std())
