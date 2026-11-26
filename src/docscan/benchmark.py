"""Reproducible benchmark on synthetic scenes with known ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .deskew import estimate_skew, rotate
from .detect import find_document_quad
from .geometry import corner_error, polygon_iou, warp_to_rectangle
from .synth import LEVELS, make_reference_page, render_scene

SUCCESS_FRAC = 0.02  # a detection counts as correct if mean corner error < 2% of the image diagonal


@dataclass(frozen=True)
class LevelResult:
    level: str
    n: int
    detection_rate: float  # fraction of scenes where any page was found
    success_rate: float  # fraction with corner error under the threshold
    polygon_rate: float  # fraction of detections that were a clean 4-corner fit
    mean_corner_error_px: float  # over detected scenes
    mean_iou: float  # over detected scenes
    mean_ncc: float  # rectified page vs reference page, over detected scenes


@dataclass(frozen=True)
class DeskewResult:
    n: int
    max_angle: float
    mean_abs_error_deg: float
    within_1deg: float  # fraction with absolute error <= 1 degree


def run_level(level: str, n: int = 50, seed: int = 0, size: int = 900) -> LevelResult:
    diag = float(np.hypot(size, size))
    found = ok = polygon = 0
    errors: list[float] = []
    ious: list[float] = []
    nccs: list[float] = []
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        page = make_reference_page(rng)
        scene, gt = render_scene(page, rng, level, size=size)
        det = find_document_quad(scene)
        if det is None:
            continue
        found += 1
        polygon += det.method == "polygon"
        err = corner_error(det.quad, gt)
        errors.append(err)
        ious.append(polygon_iou((size, size), det.quad, gt))
        ok += err < SUCCESS_FRAC * diag
        rectified = warp_to_rectangle(scene, det.quad)
        ref = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        got = cv2.cvtColor(cv2.resize(rectified, (page.shape[1], page.shape[0])), cv2.COLOR_BGR2GRAY)
        nccs.append(float(cv2.matchTemplate(got, ref, cv2.TM_CCOEFF_NORMED)[0, 0]))

    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    return LevelResult(
        level=level,
        n=n,
        detection_rate=found / n,
        success_rate=ok / n,
        polygon_rate=polygon / found if found else 0.0,
        mean_corner_error_px=mean(errors),
        mean_iou=mean(ious),
        mean_ncc=mean(nccs),
    )


def run_deskew(n: int = 50, seed: int = 0, max_angle: float = 8.0) -> DeskewResult:
    errors: list[float] = []
    for i in range(n):
        rng = np.random.default_rng(1000 + seed + i)
        page = make_reference_page(rng)
        angle = float(rng.uniform(-max_angle, max_angle))
        tilted = rotate(page, angle)
        # The correction that levels the page is the negative of the applied rotation.
        errors.append(abs(estimate_skew(tilted) + angle))
    arr = np.asarray(errors)
    return DeskewResult(
        n=n,
        max_angle=max_angle,
        mean_abs_error_deg=float(arr.mean()),
        within_1deg=float((arr <= 1.0).mean()),
    )


def run_all(n: int = 50, seed: int = 0) -> tuple[list[LevelResult], DeskewResult]:
    return [run_level(level, n=n, seed=seed) for level in LEVELS], run_deskew(n=n, seed=seed)


def format_report(levels: list[LevelResult], deskew: DeskewResult) -> str:
    header = (
        "| Difficulty | Scenes | Detected | Correct (<2% diag) | Clean 4-corner | "
        "Corner err (px) | IoU | NCC |\n|---|---|---|---|---|---|---|---|"
    )
    rows = [
        f"| {r.level} | {r.n} | {r.detection_rate:.0%} | {r.success_rate:.0%} | {r.polygon_rate:.0%} | "
        f"{r.mean_corner_error_px:.1f} | {r.mean_iou:.3f} | {r.mean_ncc:.3f} |"
        for r in levels
    ]
    skew = (
        f"\nDeskew (random rotations within +/-{deskew.max_angle:g} deg, n={deskew.n}): "
        f"mean abs error {deskew.mean_abs_error_deg:.2f} deg, within 1 deg: {deskew.within_1deg:.0%}"
    )
    return header + "\n" + "\n".join(rows) + skew
