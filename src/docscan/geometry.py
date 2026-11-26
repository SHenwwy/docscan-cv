"""Quadrilateral geometry: corner ordering, perspective warp, and overlap/error metrics."""

from __future__ import annotations

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left.

    Uses coordinate sums (top-left smallest, bottom-right largest) and differences
    y - x (top-right smallest, bottom-left largest). Stable for page rotations under ~45 degrees.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def quad_size(quad: np.ndarray) -> tuple[int, int]:
    """Output (width, height) for a rectified page, from the longer of each pair of edges."""
    tl, tr, br, bl = quad
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(round(float(width)), 1), max(round(float(height)), 1)


def warp_to_rectangle(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-correct the region inside ``quad`` (ordered tl, tr, br, bl) to a flat rectangle."""
    quad = np.asarray(quad, dtype=np.float32)
    width, height = quad_size(quad)
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(image, matrix, (width, height))


def corner_error(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Euclidean distance in pixels between corresponding corners."""
    a = np.asarray(a, dtype=np.float32).reshape(4, 2)
    b = np.asarray(b, dtype=np.float32).reshape(4, 2)
    return float(np.linalg.norm(a - b, axis=1).mean())


def polygon_iou(shape: tuple[int, int], a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two polygons rasterized on an image of ``shape`` (h, w)."""
    mask_a = np.zeros(shape, dtype=np.uint8)
    mask_b = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask_a, [np.round(a).astype(np.int32).reshape(-1, 1, 2)], 1)
    cv2.fillPoly(mask_b, [np.round(b).astype(np.int32).reshape(-1, 1, 2)], 1)
    union = np.logical_or(mask_a, mask_b).sum()
    return float(np.logical_and(mask_a, mask_b).sum() / union) if union else 0.0
