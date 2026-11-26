"""Command line: scan an image, run the benchmark, or render sample figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .benchmark import format_report, run_all
from .pipeline import scan
from .synth import LEVELS, make_reference_page, render_scene


def _draw_quad(image: np.ndarray, quad: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = image.copy()
    cv2.polylines(out, [np.round(quad).astype(np.int32).reshape(-1, 1, 2)], True, color, 3, cv2.LINE_AA)
    return out


def _fit(image: np.ndarray, height: int) -> np.ndarray:
    scale = height / image.shape[0]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def cmd_scan(args: argparse.Namespace) -> int:
    image = cv2.imread(args.image)
    if image is None:
        print(f"cannot read image: {args.image}", file=sys.stderr)
        return 2
    result = scan(image)
    if result is None:
        print("no page found", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), result.deskewed)
    print(
        f"saved {out}  method={result.method}  skew_correction={result.skew_deg:+.2f}deg  "
        f"blur={result.blur_score:.0f}  contrast={result.contrast_score:.0f}"
    )
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    levels, deskew = run_all(n=args.n, seed=args.seed)
    print(format_report(levels, deskew))
    return 0


def cmd_samples(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    page = make_reference_page(rng)
    scene, _ = render_scene(page, rng, "medium")
    result = scan(scene)
    if result is None:
        print("sample scene failed to scan", file=sys.stderr)
        return 1
    h = 520
    panels = [
        _label(_fit(_draw_quad(scene, result.quad, (0, 200, 0)), h), "1. detected page"),
        _label(_fit(result.rectified, h), "2. perspective-corrected"),
        _label(_fit(result.deskewed, h), f"3. deskewed ({result.skew_deg:+.2f} deg)"),
    ]
    cv2.imwrite(str(out / "pipeline.png"), np.hstack(panels))

    strip = []
    for level in LEVELS:
        r = np.random.default_rng(args.seed + 7)
        s, gt = render_scene(make_reference_page(r), r, level)
        det = scan(s, deskew=False)
        view = _draw_quad(s, gt, (255, 140, 0))  # ground truth in blue-orange
        if det is not None:
            view = _draw_quad(view, det.quad, (0, 200, 0))  # detection in green
        strip.append(_label(_fit(view, 360), level))
    cv2.imwrite(str(out / "difficulty.png"), np.hstack(strip))
    cv2.imwrite(str(out / "sample_scene.png"), scene)
    print(f"wrote figures to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docscan", description="Classical-CV document scanner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="detect, rectify and deskew a page in a photo")
    p_scan.add_argument("image")
    p_scan.add_argument("--out", default="scan.png")
    p_scan.set_defaults(func=cmd_scan)

    p_bench = sub.add_parser("benchmark", help="run the synthetic benchmark")
    p_bench.add_argument("--n", type=int, default=50, help="scenes per difficulty level")
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.set_defaults(func=cmd_benchmark)

    p_samples = sub.add_parser("samples", help="render README figures")
    p_samples.add_argument("--out", default="assets")
    p_samples.add_argument("--seed", type=int, default=3)
    p_samples.set_defaults(func=cmd_samples)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
