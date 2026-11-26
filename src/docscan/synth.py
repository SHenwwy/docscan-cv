"""Synthetic benchmark scenes with known ground truth.

A reference page is rendered with text-like lines, then warped into a cluttered scene by a
random rotation + perspective, with noise, blur and shading. Because the page corners are
known exactly, detection accuracy can be measured without manual labelling.
"""

from __future__ import annotations

import string

import cv2
import numpy as np

# Difficulty presets: corner jitter (fraction of page size), max rotation (degrees),
# noise sigma, blur sigma, and number of distractor blobs.
LEVELS: dict[str, dict[str, float]] = {
    "easy": {"jitter": 0.04, "rot": 5, "noise": 3, "blur": 0.0, "clutter": 0},
    "medium": {"jitter": 0.09, "rot": 15, "noise": 8, "blur": 1.5, "clutter": 0},
    "hard": {"jitter": 0.14, "rot": 25, "noise": 14, "blur": 3.0, "clutter": 6},
    "extreme": {"jitter": 0.22, "rot": 40, "noise": 24, "blur": 5.0, "clutter": 16},
}


def make_reference_page(rng: np.random.Generator, width: int = 600, height: int = 800) -> np.ndarray:
    """A white page with ~20 lines of random lowercase 'words'."""
    page = np.full((height, width, 3), 255, np.uint8)
    letters = list(string.ascii_lowercase)
    y = 70
    while y < height - 60:
        words = " ".join(
            "".join(rng.choice(letters, size=int(rng.integers(3, 9)))) for _ in range(int(rng.integers(4, 8)))
        )
        cv2.putText(page, words[:42], (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        y += 32
    return page


def _background(rng: np.random.Generator, size: int, clutter: int) -> np.ndarray:
    base = float(rng.integers(35, 80))
    gradient = np.linspace(0, 30, size, dtype=np.float32)[None, :]
    texture = cv2.GaussianBlur(rng.normal(0, 25, (size, size)).astype(np.float32), (0, 0), 25)
    gray = np.clip(base + gradient + texture, 0, 255)
    bg = np.stack([gray] * 3, axis=-1).astype(np.uint8)
    for _ in range(int(clutter)):  # mid-gray distractors near the borders
        angle = rng.uniform(0, 2 * np.pi)
        cx = int(size / 2 + np.cos(angle) * size * 0.46)
        cy = int(size / 2 + np.sin(angle) * size * 0.46)
        shade = int(rng.integers(110, 170))
        cv2.circle(bg, (cx, cy), int(rng.integers(20, 50)), (shade,) * 3, -1)
    return bg


def render_scene(
    page: np.ndarray, rng: np.random.Generator, level: str = "easy", size: int = 900
) -> tuple[np.ndarray, np.ndarray]:
    """Place ``page`` into a noisy scene. Returns (image, ground-truth quad tl, tr, br, bl)."""
    p = LEVELS[level]
    ph, pw = page.shape[:2]
    scale = 0.62 * size / max(pw, ph)
    w, h = pw * scale, ph * scale
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], np.float32)

    theta = np.deg2rad(rng.uniform(-p["rot"], p["rot"]))
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32)
    quad = corners @ rotation.T + size / 2
    quad += rng.uniform(-1, 1, quad.shape).astype(np.float32) * p["jitter"] * min(w, h)
    quad = quad.astype(np.float32)

    source = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(source, quad)
    shade = np.linspace(1.0, 0.85, pw, dtype=np.float32)[None, :, None]  # uneven lighting on the page
    lit = np.clip(page.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    warped = cv2.warpPerspective(lit, matrix, (size, size))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), matrix, (size, size)) > 127

    scene = _background(rng, size, int(p["clutter"]))
    scene[mask] = warped[mask]
    scene = scene.astype(np.float32) + rng.normal(0, p["noise"], scene.shape).astype(np.float32)
    scene = np.clip(scene, 0, 255).astype(np.uint8)
    if p["blur"] > 0:
        scene = cv2.GaussianBlur(scene, (0, 0), p["blur"])
    return scene, quad
