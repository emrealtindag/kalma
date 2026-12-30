"""smoke tests for optional kalma.viz module."""

import numpy as np
import pytest

from kalma.flight import FlightLog
from kalma.lie import SE3, SO3
from kalma.viz import plot_covariance_ellipsoid, plot_flight_log, plot_frame, plot_trajectory


def test_viz_smoke() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    plot_frame(ax, SE3.identity(), scale=0.5, label="world")
    plot_trajectory(ax, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), label="traj")
    plot_covariance_ellipsoid(ax, [0.0, 0.0, 0.0], np.diag([0.1, 0.2, 0.3]))
    plt.close(fig)

    log = FlightLog(
        t=np.array([0.0, 0.1]),
        p=np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]),
        v=np.zeros((2, 3)),
        rot=[SO3.identity(), SO3.identity()],
        omega=np.zeros((2, 3)),
        thrust=np.array([11.7, 11.7]),
        moment=np.zeros((2, 3)),
    )
    fig2, axes = plot_flight_log(log)
    assert len(axes) == 3
    plt.close(fig2)
