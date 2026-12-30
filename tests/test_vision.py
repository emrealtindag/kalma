"""unit tests for kalma.vision."""

import numpy as np

from kalma.vision import (
    brief_descriptors,
    canny_edges,
    fast_corners,
    gaussian_blur,
    harris_corners,
    horn_schunck,
    lucas_kanade,
    match_hamming,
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


def test_fast_brief_matching_and_horn_schunck() -> None:
    img1 = np.zeros((80, 80), dtype=np.float64)
    # distinct bright rectangles to create repeatable corners
    for r0, c0, h, w, val in (
        (18, 18, 14, 14, 240.0),
        (42, 22, 12, 18, 200.0),
        (24, 46, 16, 12, 220.0),
    ):
        img1[r0 : r0 + h, c0 : c0 + w] = val
    img2 = np.roll(np.roll(img1, shift=2, axis=0), shift=3, axis=1)

    kp1 = fast_corners(img1, threshold=30.0, border=16)
    kp2 = fast_corners(img2, threshold=30.0, border=16)
    assert kp1.shape[0] >= 4 and kp2.shape[0] >= 4

    d1, vk1 = brief_descriptors(img1, kp1, patch_size=21, n_bits=256)
    d2, vk2 = brief_descriptors(img2, kp2, patch_size=21, n_bits=256)
    matches = match_hamming(d1, d2, max_ratio=0.75)
    assert matches.shape[0] >= 3
    shifts = vk2[matches[:, 1]] - vk1[matches[:, 0]]
    assert np.allclose(np.median(shifts, axis=0), [2.0, 3.0], atol=1.0)

    # dense horn-schunck flow direction check
    yy, xx = np.mgrid[0:48, 0:48]
    p1 = np.sin(0.25 * xx) * np.cos(0.25 * yy)
    p2 = np.sin(0.25 * (xx - 0.6)) * np.cos(0.25 * (yy - 0.3))
    vr, uc = horn_schunck(p1, p2, alpha=0.5, num_iter=80)
    assert float(np.mean(vr[10:-10, 10:-10])) > 0.1
    assert float(np.mean(uc[10:-10, 10:-10])) > 0.2
