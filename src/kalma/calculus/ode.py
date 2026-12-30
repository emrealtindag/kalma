"""numerical quadrature and ode integrators (rk4 and adaptive dormand-prince rk45)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_vector


def simpson(func: Callable[[float], float], a: float, b: float, n: int = 100) -> float:
    """composite simpson rule over [a, b] with even subinterval count n."""
    if n < 2 or n % 2 != 0:
        raise ValueError("simpson requires even n >= 2")
    h = (b - a) / n
    xs = np.linspace(a, b, n + 1)
    ys = np.array([float(func(float(x))) for x in xs], dtype=np.float64)
    return float((h / 3.0) * (ys[0] + ys[-1] + 4.0 * np.sum(ys[1:-1:2]) + 2.0 * np.sum(ys[2:-2:2])))


def gauss_legendre(func: Callable[[float], float], a: float, b: float, order: int = 16) -> float:
    """gauss-legendre quadrature over [a, b]."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    total = sum(float(w) * float(func(float(mid + half * x))) for x, w in zip(nodes, weights))
    return float(half * total)


def rk4_step(
    ode_fn: Callable[[float, ArrayF64], Any],
    t: float,
    y: Any,
    dt: float,
) -> ArrayF64:
    """single classical 4th-order runge-kutta step."""
    y0 = as_vector(y, name="y")
    k1 = as_vector(ode_fn(t, y0), dim=y0.shape[0], name="k1")
    k2 = as_vector(ode_fn(t + 0.5 * dt, y0 + 0.5 * dt * k1), dim=y0.shape[0], name="k2")
    k3 = as_vector(ode_fn(t + 0.5 * dt, y0 + 0.5 * dt * k2), dim=y0.shape[0], name="k3")
    k4 = as_vector(ode_fn(t + dt, y0 + dt * k3), dim=y0.shape[0], name="k4")
    return y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_solve(
    ode_fn: Callable[[float, ArrayF64], Any],
    y0: Any,
    t_span: tuple[float, float],
    dt: float,
) -> tuple[ArrayF64, ArrayF64]:
    """fixed-step rk4 integration returning (t, y) arrays."""
    t0, tf = float(t_span[0]), float(t_span[1])
    if dt <= 0.0 or tf <= t0:
        raise NumericalError("require dt > 0 and t_span[1] > t_span[0]")
    n_steps = int(np.ceil((tf - t0) / dt))
    y = as_vector(y0, name="y0").copy()
    ts = np.empty(n_steps + 1, dtype=np.float64)
    ys = np.empty((n_steps + 1, y.shape[0]), dtype=np.float64)
    t = t0
    ts[0] = t
    ys[0] = y
    for i in range(1, n_steps + 1):
        h = min(dt, tf - t)
        y = rk4_step(ode_fn, t, y, h)
        t += h
        ts[i] = t
        ys[i] = y
    return ts, ys


def rk45_solve(
    ode_fn: Callable[[float, ArrayF64], Any],
    y0: Any,
    t_span: tuple[float, float],
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    dt_init: float | None = None,
    max_steps: int = 100000,
) -> tuple[ArrayF64, ArrayF64]:
    """adaptive dormand-prince rk45 ode integrator returning (t, y) arrays."""
    t0, tf = float(t_span[0]), float(t_span[1])
    if tf <= t0:
        raise NumericalError("require t_span[1] > t_span[0]")
    y = as_vector(y0, name="y0").copy()
    dim = y.shape[0]
    h = (tf - t0) * 0.05 if dt_init is None else float(dt_init)

    ts = [t0]
    ys = [y.copy()]
    t = t0

    for _ in range(max_steps):
        if t >= tf:
            break
        h = min(h, tf - t)

        k1 = as_vector(ode_fn(t, y), dim=dim, name="k1")
        k2 = as_vector(ode_fn(t + h * (1 / 5), y + h * (1 / 5) * k1), dim=dim, name="k2")
        k3 = as_vector(ode_fn(t + h * (3 / 10), y + h * ((3 / 40) * k1 + (9 / 40) * k2)), dim=dim, name="k3")
        k4 = as_vector(
            ode_fn(t + h * (4 / 5), y + h * ((44 / 45) * k1 - (56 / 15) * k2 + (32 / 9) * k3)),
            dim=dim,
            name="k4",
        )
        k5 = as_vector(
            ode_fn(
                t + h * (8 / 9),
                y + h * ((19372 / 6561) * k1 - (25360 / 2187) * k2 + (64448 / 6561) * k3 - (212 / 729) * k4),
            ),
            dim=dim,
            name="k5",
        )
        k6 = as_vector(
            ode_fn(
                t + h,
                y
                + h
                * (
                    (9017 / 3168) * k1
                    - (355 / 33) * k2
                    + (46732 / 5247) * k3
                    + (49 / 176) * k4
                    - (5103 / 18656) * k5
                ),
            ),
            dim=dim,
            name="k6",
        )
        y5 = y + h * (
            (35 / 384) * k1 + (500 / 1113) * k3 + (125 / 192) * k4 - (2187 / 6784) * k5 + (11 / 84) * k6
        )
        k7 = as_vector(ode_fn(t + h, y5), dim=dim, name="k7")
        y4 = y + h * (
            (5179 / 57600) * k1
            + (7571 / 16695) * k3
            + (393 / 640) * k4
            - (92097 / 339200) * k5
            + (187 / 2100) * k6
            + (1 / 40) * k7
        )

        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err = float(np.sqrt(np.mean(((y5 - y4) / scale) ** 2)))
        if err <= 1.0 or h <= 1e-14:
            t += h
            y = y5
            ts.append(t)
            ys.append(y.copy())
        factor = 5.0 if err == 0.0 else float(np.clip(0.9 * (err**-0.2), 0.2, 5.0))
        h *= factor

    return np.array(ts, dtype=np.float64), np.array(ys, dtype=np.float64)
