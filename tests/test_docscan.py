import cv2
import numpy as np
import pytest

from docscan import (
    blur_score,
    corner_error,
    estimate_skew,
    find_document_quad,
    order_points,
    polygon_iou,
    rotate,
    scan,
    warp_to_rectangle,
)
from docscan.benchmark import run_deskew, run_level
from docscan.cli import main
from docscan.synth import LEVELS, make_reference_page, render_scene


def _scene(level="easy", seed=0):
    rng = np.random.default_rng(seed)
    page = make_reference_page(rng)
    scene, gt = render_scene(page, rng, level)
    return page, scene, gt


def test_order_points_is_permutation_invariant():
    quad = np.array([[10, 10], [200, 20], [210, 300], [5, 290]], np.float32)
    shuffled = quad[[2, 0, 3, 1]]
    assert np.allclose(order_points(shuffled), quad)


def test_warp_output_matches_quad_size():
    image = np.zeros((300, 400, 3), np.uint8)
    quad = np.array([[50, 50], [250, 50], [250, 200], [50, 200]], np.float32)
    assert warp_to_rectangle(image, quad).shape[:2] == (150, 200)


def test_corner_error_and_iou_basics():
    quad = np.array([[10, 10], [100, 10], [100, 100], [10, 100]], np.float32)
    assert corner_error(quad, quad) == 0.0
    assert corner_error(quad, quad + 3) == pytest.approx(np.hypot(3, 3))
    assert polygon_iou((120, 120), quad, quad) == pytest.approx(1.0)
    far = quad + 500
    assert polygon_iou((1200, 1200), quad, far) == 0.0


def test_synthetic_scene_is_deterministic():
    _, a, gt_a = _scene("medium", seed=5)
    _, b, gt_b = _scene("medium", seed=5)
    assert np.array_equal(a, b) and np.array_equal(gt_a, gt_b)


def test_detects_page_on_easy_scene():
    _, scene, gt = _scene("easy", seed=1)
    det = find_document_quad(scene)
    assert det is not None and det.method == "polygon"
    assert corner_error(det.quad, gt) < 0.02 * np.hypot(*scene.shape[:2])


def test_blank_image_returns_none():
    assert find_document_quad(np.full((400, 400, 3), 128, np.uint8)) is None
    assert scan(np.full((400, 400, 3), 128, np.uint8)) is None


def test_skew_estimate_within_one_degree():
    rng = np.random.default_rng(0)
    page = make_reference_page(rng)
    for angle in (-6.0, -2.5, 3.0, 7.0):
        est = estimate_skew(rotate(page, angle))
        assert abs(est + angle) <= 1.0


def test_blank_page_has_zero_skew():
    assert estimate_skew(np.full((400, 300, 3), 255, np.uint8)) == 0.0


def test_blur_score_orders_sharp_above_blurred():
    page = make_reference_page(np.random.default_rng(0))
    assert blur_score(page) > blur_score(cv2.GaussianBlur(page, (0, 0), 3.0))


def test_scan_pipeline_returns_flat_page():
    _, scene, _ = _scene("medium", seed=2)
    result = scan(scene)
    assert result is not None
    assert result.rectified.shape[0] > result.rectified.shape[1]  # portrait page
    assert abs(result.skew_deg) <= 10.0


def test_benchmark_thresholds():
    easy = run_level("easy", n=15, seed=0)
    hard = run_level("hard", n=15, seed=0)
    assert easy.success_rate >= 0.95 and easy.mean_iou > 0.95
    assert hard.success_rate >= 0.90 and hard.mean_iou > 0.90
    assert run_deskew(n=15, seed=0).within_1deg >= 0.95


def test_levels_cover_all_presets():
    assert set(LEVELS) == {"easy", "medium", "hard", "extreme"}


def test_cli_scan_round_trip(tmp_path):
    _, scene, _ = _scene("medium", seed=3)
    src, dst = tmp_path / "in.png", tmp_path / "out.png"
    cv2.imwrite(str(src), scene)
    assert main(["scan", str(src), "--out", str(dst)]) == 0
    assert cv2.imread(str(dst)) is not None


def test_cli_scan_missing_file_fails(tmp_path):
    assert main(["scan", str(tmp_path / "nope.png")]) == 2
