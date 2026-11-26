"""Document detection: find the page quadrilateral in a photo."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import order_points

_EPSILONS = (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)
_MIN_STD = 5.0  # gray-level std below this means there is no page/background contrast to find


@dataclass(frozen=True)
class Detection:
    quad: np.ndarray  # (4, 2) float32, ordered tl, tr, br, bl
    method: str  # "polygon" (clean 4-corner fit) or "min_area_rect" (fallback)


def find_document_quad(image: np.ndarray, min_area_frac: float = 0.15) -> Detection | None:
    """Locate a bright page on a darker background.

    Pipeline: grayscale -> blur -> Otsu threshold -> morphological close (fills the text
    holes inside the page) -> external contours -> convex hull -> polygon approximation
    to four corners. If no clean 4-corner fit exists, falls back to the minimum-area
    rectangle and reports ``method="min_area_rect"`` so callers can tell the difference.

    Assumption: the page is brighter than its surroundings. Returns None if no region
    covers at least ``min_area_frac`` of the image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if float(gray.std()) < _MIN_STD:  # flat image: Otsu would split noise and call it a page
        return None
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * gray.shape[0] * gray.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(contour) < min_area:
            break
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for eps in _EPSILONS:
            approx = cv2.approxPolyDP(hull, eps * perimeter, True)
            if len(approx) == 4:
                return Detection(order_points(approx.reshape(4, 2)), "polygon")
        box = cv2.boxPoints(cv2.minAreaRect(hull))
        return Detection(order_points(box), "min_area_rect")
    return None
