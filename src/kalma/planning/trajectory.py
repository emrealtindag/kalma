"""minimum-snap polynomial and clamped uniform b-spline trajectories."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_float64, as_matrix, as_vector


def _poly_basis(t: float, deriv: int = 0, order: int = 7) -> ArrayF64:
    row = np.zeros(order + 1, dtype=np.float64)
    for i in range(deriv, order + 1):
        coeff = float(math.factorial(i) // math.factorial(i - deriv))
        row[i] = coeff * (t ** (i - deriv))
    return row


def _snap_hessian(duration: float, order: int = 7, deriv: int = 4) -> ArrayF64:
    q = np.zeros((order + 1, order + 1), dtype=np.float64)
    for i in range(deriv, order + 1):
        fi = float(math.factorial(i) // math.factorial(i - deriv))
        for j in range(deriv, order + 1):
            fj = float(math.factorial(j) // math.factorial(j - deriv))
            power = i + j - 2 * deriv + 1
            q[i, j] = fi * fj * (duration**power) / power
    return q


class MinimumSnap:
    """7th-order piecewise polynomial minimum-snap trajectory (mellinger & kumar 2011)."""

    def __init__(self, waypoints: Any, segment_times: Any) -> None:
        pts = as_matrix(waypoints, name="waypoints")
        if pts.shape[0] < 2:
            raise ValueError("at least 2 waypoints are required")
        times = as_vector(segment_times, dim=pts.shape[0] - 1, name="segment_times")
        if np.any(times <= 0.0):
            raise NumericalError("all segment_times must be strictly positive")

        self.waypoints = pts.copy()
        self.segment_times = times.copy()
        self.dim = pts.shape[1]
        self.n_seg = times.shape[0]
        self.cum_times = np.concatenate([[0.0], np.cumsum(times)])
        self.total_time = float(self.cum_times[-1])
        self._coeffs = self._solve_coefficients()

    def _solve_coefficients(self) -> ArrayF64:
        m = self.n_seg
        n_vars = 8 * m
        n_constraints = 6 * m + 2

        q = np.zeros((n_vars, n_vars), dtype=np.float64)
        for k in range(m):
            q[8 * k : 8 * (k + 1), 8 * k : 8 * (k + 1)] = _snap_hessian(float(self.segment_times[k]))
        q += 1e-12 * np.eye(n_vars, dtype=np.float64)

        a = np.zeros((n_constraints, n_vars), dtype=np.float64)
        b = np.zeros((n_constraints, self.dim), dtype=np.float64)
        row = 0

        # segment endpoint positions
        for k in range(m):
            tk = float(self.segment_times[k])
            a[row, 8 * k : 8 * (k + 1)] = _poly_basis(0.0, 0)
            b[row] = self.waypoints[k]
            row += 1
            a[row, 8 * k : 8 * (k + 1)] = _poly_basis(tk, 0)
            b[row] = self.waypoints[k + 1]
            row += 1

        # zero start and end velocity, acceleration, jerk
        for deriv in (1, 2, 3):
            a[row, 0:8] = _poly_basis(0.0, deriv)
            row += 1
            t_end = float(self.segment_times[-1])
            a[row, 8 * (m - 1) : 8 * m] = _poly_basis(t_end, deriv)
            row += 1

        # interior c^4 continuity (vel, acc, jerk, snap)
        for k in range(m - 1):
            tk = float(self.segment_times[k])
            for deriv in (1, 2, 3, 4):
                a[row, 8 * k : 8 * (k + 1)] = _poly_basis(tk, deriv)
                a[row, 8 * (k + 1) : 8 * (k + 2)] = -_poly_basis(0.0, deriv)
                row += 1

        kkt = np.block(
            [
                [q, a.T],
                [a, np.zeros((n_constraints, n_constraints), dtype=np.float64)],
            ]
        )
        rhs = np.vstack([np.zeros((n_vars, self.dim), dtype=np.float64), b])
        sol = np.linalg.solve(kkt, rhs)
        return sol[:n_vars].reshape(m, 8, self.dim)

    def _eval(self, t: float, deriv: int) -> ArrayF64:
        tc = float(np.clip(t, 0.0, self.total_time))
        seg = int(np.searchsorted(self.cum_times, tc, side="right")) - 1
        seg = int(np.clip(seg, 0, self.n_seg - 1))
        tau = tc - float(self.cum_times[seg])
        basis = _poly_basis(tau, deriv)
        return basis @ self._coeffs[seg]

    def position(self, t: float) -> ArrayF64:
        return self._eval(t, 0)

    def velocity(self, t: float) -> ArrayF64:
        return self._eval(t, 1)

    def acceleration(self, t: float) -> ArrayF64:
        return self._eval(t, 2)

    def jerk(self, t: float) -> ArrayF64:
        return self._eval(t, 3)

    def snap(self, t: float) -> ArrayF64:
        return self._eval(t, 4)


def _eval_bspline_basis(u: float, knots: ArrayF64, ctrl: ArrayF64, degree: int) -> ArrayF64:
    n = ctrl.shape[0] - 1
    if u >= knots[n + 1]:
        return ctrl[-1].copy()
    if u <= knots[degree]:
        return ctrl[0].copy()
    span = int(np.searchsorted(knots, u, side="right")) - 1
    span = int(np.clip(span, degree, n))

    # de boor algorithm
    d = ctrl[span - degree : span + 1].copy()
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            left = knots[span - degree + j]
            right = knots[span + j + 1 - r]
            denom = right - left
            alpha = 0.0 if denom == 0.0 else (u - left) / denom
            d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
    return d[degree]


def _derivative_bspline(knots: ArrayF64, ctrl: ArrayF64, degree: int) -> tuple[ArrayF64, ArrayF64, int]:
    n = ctrl.shape[0] - 1
    d_ctrl = np.empty((n, ctrl.shape[1]), dtype=np.float64)
    for i in range(n):
        denom = knots[i + degree + 1] - knots[i + 1]
        d_ctrl[i] = np.zeros(ctrl.shape[1]) if denom == 0.0 else (degree / denom) * (ctrl[i + 1] - ctrl[i])
    return knots[1:-1].copy(), d_ctrl, degree - 1


class BSplineTrajectory:
    """clamped uniform b-spline with exact analytical derivative splines."""

    def __init__(self, control_points: Any, *, degree: int = 3, duration: float = 1.0) -> None:
        pts = as_matrix(control_points, name="control_points")
        if degree < 1:
            raise ValueError("degree must be >= 1")
        if pts.shape[0] <= degree:
            raise ValueError(f"need at least degree + 1 ({degree + 1}) control points")
        if duration <= 0.0 or not np.isfinite(duration):
            raise NumericalError(f"duration must be positive and finite, got {duration}")

        self.control_points = pts.copy()
        self.degree = int(degree)
        self.duration = float(duration)
        n_ctrl = pts.shape[0]
        n_internal = n_ctrl - self.degree - 1
        internal = np.linspace(0.0, self.duration, n_internal + 2)[1:-1]
        self.knots = np.concatenate(
            [
                np.zeros(self.degree + 1, dtype=np.float64),
                internal,
                np.full(self.degree + 1, self.duration, dtype=np.float64),
            ]
        )
        self._v_knots, self._v_ctrl, self._v_deg = _derivative_bspline(self.knots, self.control_points, self.degree)
        if self._v_deg >= 1:
            self._a_knots, self._a_ctrl, self._a_deg = _derivative_bspline(self._v_knots, self._v_ctrl, self._v_deg)
        else:
            self._a_knots = as_float64([], name="a_knots")
            self._a_ctrl = np.zeros((0, pts.shape[1]), dtype=np.float64)
            self._a_deg = 0

    def position(self, t: float) -> ArrayF64:
        return _eval_bspline_basis(float(np.clip(t, 0.0, self.duration)), self.knots, self.control_points, self.degree)

    def velocity(self, t: float) -> ArrayF64:
        return _eval_bspline_basis(float(np.clip(t, 0.0, self.duration)), self._v_knots, self._v_ctrl, self._v_deg)

    def acceleration(self, t: float) -> ArrayF64:
        if self._a_deg < 0 or self._a_ctrl.shape[0] == 0:
            return np.zeros(self.control_points.shape[1], dtype=np.float64)
        return _eval_bspline_basis(float(np.clip(t, 0.0, self.duration)), self._a_knots, self._a_ctrl, self._a_deg)
