"""End-to-end scan: detect -> rectify -> deskew -> quality."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .deskew import estimate_skew, rotate
from .detect import find_document_quad
from .geometry import warp_to_rectangle
from .quality import blur_score, contrast_score


@dataclass(frozen=True)
class ScanResult:
    quad: np.ndarray  # detected page corners in the input image
    method: str  # "polygon" or "min_area_rect"
    rectified: np.ndarray  # perspective-corrected page
    deskewed: np.ndarray  # rectified page after skew correction
    skew_deg: float  # correction applied (counter-clockwise positive)
    blur_score: float
    contrast_score: float


def scan(image: np.ndarray, min_area_frac: float = 0.15, deskew: bool = True) -> ScanResult | None:
    """Scan a photo of a page. Returns None when no page is found."""
    detection = find_document_quad(image, min_area_frac=min_area_frac)
    if detection is None:
        return None
    rectified = warp_to_rectangle(image, detection.quad)
    skew = estimate_skew(rectified) if deskew else 0.0
    deskewed = rotate(rectified, skew) if skew else rectified
    return ScanResult(
        quad=detection.quad,
        method=detection.method,
        rectified=rectified,
        deskewed=deskewed,
        skew_deg=skew,
        blur_score=blur_score(rectified),
        contrast_score=contrast_score(rectified),
    )
