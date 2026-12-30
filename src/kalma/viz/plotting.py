"""optional matplotlib 3d helpers for frames, trajectories, covariances, and logs."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.numerics import symmetrize
from kalma.core.types import as_matrix, as_vector
from kalma.flight.simulator import FlightLog
from kalma.lie.se3 import SE3


def _import_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("install optional viz dependencies: pip install kalma[viz]") from exc
    return plt


def plot_frame(ax: Any, pose: SE3, *, scale: float = 0.5, label: str | None = None) -> None:
    """draw an se(3) coordinate triad (x=red, y=green, z=blue) on a 3d axis."""
    _import_matplotlib()
    origin = pose.translation
    r = pose.rotation.as_matrix()
    for i, color in enumerate(("r", "g", "b")):
        axis_end = origin + scale * r[:, i]
        ax.plot(
            [origin[0], axis_end[0]],
            [origin[1], axis_end[1]],
            [origin[2], axis_end[2]],
            color=color,
            linewidth=2.0,
        )
    if label is not None:
        ax.text(origin[0], origin[1], origin[2], label)


def plot_trajectory(ax: Any, positions: Any, *, label: str | None = None, **kwargs: Any) -> Any:
    """plot a (n, 3) position trajectory on a 3d axis."""
    _import_matplotlib()
    pts = as_matrix(positions, cols=3, name="positions")
    return ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], label=label, **kwargs)


def plot_covariance_ellipsoid(
    ax: Any,
    mean: Any,
    cov: Any,
    *,
    n_std: float = 2.0,
    alpha: float = 0.25,
    color: str = "C0",
    resolution: int = 20,
) -> Any:
    """draw a 3d wireframe/surface ellipsoid representing a 3x3 covariance matrix."""
    _import_matplotlib()
    mu = as_vector(mean, dim=3, name="mean")
    p = symmetrize(as_matrix(cov, rows=3, cols=3, name="cov"))
    eigvals, eigvecs = np.linalg.eigh(p)
    radii = n_std * np.sqrt(np.maximum(eigvals, 0.0))

    u = np.linspace(0.0, 2.0 * np.pi, resolution)
    v = np.linspace(0.0, np.pi, resolution)
    sphere = np.stack(
        [
            np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones_like(u), np.cos(v)),
        ],
        axis=-1,
    )
    ell = sphere @ np.diag(radii) @ eigvecs.T + mu
    return ax.plot_surface(ell[..., 0], ell[..., 1], ell[..., 2], alpha=alpha, color=color, linewidth=0.0)


def plot_flight_log(log: FlightLog) -> tuple[Any, Any]:
    """create a summary figure showing 3d path, position vs time, and thrust."""
    plt = _import_matplotlib()
    fig = plt.figure(figsize=(10, 4))
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    plot_trajectory(ax3d, log.p, label="path")
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")

    ax_pos = fig.add_subplot(1, 3, 2)
    for i, lbl in enumerate(("x", "y", "z")):
        ax_pos.plot(log.t, log.p[:, i], label=lbl)
    ax_pos.set_xlabel("t (s)")
    ax_pos.set_ylabel("position (m)")
    ax_pos.legend()

    ax_u = fig.add_subplot(1, 3, 3)
    ax_u.plot(log.t, log.thrust, label="thrust (n)")
    ax_u.set_xlabel("t (s)")
    ax_u.set_ylabel("thrust (n)")
    ax_u.legend()

    fig.tight_layout()
    return fig, (ax3d, ax_pos, ax_u)
