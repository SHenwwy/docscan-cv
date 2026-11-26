"""docscan: classical-CV document scanner with a reproducible synthetic benchmark."""

from .deskew import estimate_skew, rotate
from .detect import Detection, find_document_quad
from .geometry import corner_error, order_points, polygon_iou, warp_to_rectangle
from .pipeline import ScanResult, scan
from .quality import blur_score, contrast_score

__version__ = "0.1.0"

__all__ = [
    "Detection",
    "ScanResult",
    "blur_score",
    "contrast_score",
    "corner_error",
    "estimate_skew",
    "find_document_quad",
    "order_points",
    "polygon_iou",
    "rotate",
    "scan",
    "warp_to_rectangle",
]
