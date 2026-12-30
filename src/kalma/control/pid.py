"""discrete-time pid controller with conditional integration anti-windup."""

from __future__ import annotations

import numpy as np

from kalma.core.exceptions import NumericalError


class PID:
    """scalar pid controller with anti-windup and optional derivative low-pass filter."""

    def __init__(
        self,
        kp: float,
        ki: float = 0.0,
        kd: float = 0.0,
        *,
        u_min: float = -np.inf,
        u_max: float = np.inf,
        d_filter_tau: float = 0.0,
    ) -> None:
        if u_min > u_max:
            raise NumericalError(f"u_min ({u_min}) must be <= u_max ({u_max})")
        if d_filter_tau < 0.0 or not np.isfinite(d_filter_tau):
            raise NumericalError(f"d_filter_tau must be finite and non-negative, got {d_filter_tau}")
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        self.d_filter_tau = float(d_filter_tau)
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error: float | None = None
        self._d_filtered = 0.0

    def step(self, error: float, dt: float, *, d_error: float | None = None) -> float:
        """advance controller by one step dt and return saturated control output."""
        if dt <= 0.0 or not np.isfinite(dt):
            raise NumericalError(f"dt must be positive and finite, got {dt}")
        e = float(error)

        if d_error is not None:
            raw_d = float(d_error)
        elif self._prev_error is None:
            raw_d = 0.0
        else:
            raw_d = (e - self._prev_error) / dt
        self._prev_error = e

        if self.d_filter_tau > 0.0:
            alpha = dt / (self.d_filter_tau + dt)
            self._d_filtered = (1.0 - alpha) * self._d_filtered + alpha * raw_d
        else:
            self._d_filtered = raw_d

        cand_integral = self._integral + e * dt
        u_unsat = self.kp * e + self.ki * cand_integral + self.kd * self._d_filtered
        u_sat = float(np.clip(u_unsat, self.u_min, self.u_max))

        # conditional integration: integrate only when not driving further into saturation
        sat_high = u_unsat > self.u_max and e > 0.0
        sat_low = u_unsat < self.u_min and e < 0.0
        if not (sat_high or sat_low):
            self._integral = cand_integral
            return u_sat

        return float(np.clip(self.kp * e + self.ki * self._integral + self.kd * self._d_filtered, self.u_min, self.u_max))
