"""unit tests for kalma.vision."""

import numpy as np

from kalma.vision import (
    canny_edges,
    gaussian_blur,
    harris_corners,
    lucas_kanade,
    ransac,
    sobel_gradients,
)


def test_blur_sobel_harris_canny() -> None:
    const = np.full((20, 20), 42.0)
    assert np.allclose(gaussian_blur(const), const, atol=1e-12)

    img = np.zeros((40, 40), dtype=np.float64)
    img[10:30, 10:30] = 255.0
    gx, _, mag, _ = sobel_gradients(img)
    assert np.max(np.abs(gx)) > 200.0
    assert np.max(mag) > 200.0

    corners = harris_corners(img, threshold_ratio=0.05, nms_radius=3)
    assert corners.shape[0] == 4
    expected = {(10, 10), (10, 29), (29, 10), (29, 29)}
    for r, c in corners:
        assert any(abs(r - er) <= 2 and abs(c - ec) <= 2 for er, ec in expected)

    edges = canny_edges(img, low_thresh=40.0, high_thresh=100.0, sigma=0.8)
    assert edges.dtype == bool
    assert np.sum(edges) > 40


def test_lucas_kanade_recovers_translation() -> None:
    yy, xx = np.mgrid[0:64, 0:64]
    # smooth textured pattern shifted by (dr=0.5, dc=1.0)
    def pattern(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.sin(0.25 * x) * np.cos(0.2 * y) + 0.5 * np.sin(0.15 * x + 0.3 * y)

    dr_true, dc_true = 0.4, 0.8
    img1 = pattern(yy, xx)
    img2 = pattern(yy - dr_true, xx - dc_true)
    pts = np.array([[20, 20], [32, 32], [44, 44]], dtype=np.float64)
    flows, valid = lucas_kanade(img1, img2, pts, window_size=9)
    assert np.all(valid)
    assert np.allclose(flows[:, 0], dr_true, atol=0.15)
    assert np.allclose(flows[:, 1], dc_true, atol=0.15)


def test_ransac_line_fitting_with_outliers(rng: np.random.Generator) -> None:
    xs = np.linspace(0.0, 10.0, 60)
    ys = 2.0 * xs - 1.0 + rng.normal(0.0, 0.05, size=60)
    # 40% severe outliers
    out_idx = rng.choice(60, size=24, replace=False)
    ys[out_idx] += rng.uniform(10.0, 25.0, size=24)
    data = np.column_stack([xs, ys])

    def fit(sample: np.ndarray) -> np.ndarray | None:
        if sample.shape[0] < 2:
            return None
        x, y = sample[:, 0], sample[:, 1]
        if np.std(x) < 1e-9:
            return None
        a = np.column_stack([x, np.ones_like(x)])
        params, *_ = np.linalg.lstsq(a, y, rcond=None)
        return params

    def err(model: np.ndarray, pts: np.ndarray) -> np.ndarray:
        return np.abs(model[0] * pts[:, 0] + model[1] - pts[:, 1])

    model, inliers = ransac(data, fit, err, min_samples=2, threshold=0.25, max_iter=300, rng=rng)
    assert model is not None
    assert np.allclose(model, [2.0, -1.0], atol=0.1)
    assert int(np.sum(inliers)) >= 34
