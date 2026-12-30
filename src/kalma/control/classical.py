"""classical continuous-time transfer function and frequency response utilities."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_vector


class TransferFunction:
    """single-input single-output transfer function g(s) = num(s) / den(s).

    coefficients are ordered in descending powers of s.
    """

    def __init__(self, num: Any, den: Any) -> None:
        num_arr = np.trim_zeros(as_vector(num, name="num"), trim="f")
        den_arr = np.trim_zeros(as_vector(den, name="den"), trim="f")
        if den_arr.size == 0 or den_arr[0] == 0.0:
            raise NumericalError("denominator polynomial must be non-zero")
        scale = float(den_arr[0])
        self.num: ArrayF64 = (num_arr / scale) if num_arr.size > 0 else np.zeros(1, dtype=np.float64)
        self.den: ArrayF64 = den_arr / scale

    def evaluate(self, s: complex | Any) -> complex | np.ndarray:
        """evaluate g(s) at scalar or array complex frequencies."""
        return np.polyval(self.num, s) / np.polyval(self.den, s)

    def poles(self) -> np.ndarray:
        return np.roots(self.den) if self.den.size > 1 else np.zeros(0, dtype=np.complex128)

    def zeros(self) -> np.ndarray:
        return np.roots(self.num) if self.num.size > 1 else np.zeros(0, dtype=np.complex128)

    def is_stable(self, tol: float = 0.0) -> bool:
        """return true if all poles lie strictly in the open left-half plane."""
        p = self.poles()
        return bool(np.all(np.real(p) < -tol))

    def dc_gain(self) -> float:
        if abs(self.den[-1]) < 1e-15:
            return float("inf")
        return float(self.num[-1] / self.den[-1])

    def bode(self, omegas: Any) -> tuple[ArrayF64, ArrayF64]:
        """return (magnitude_db, phase_deg) evaluated along j*omega."""
        w = as_vector(omegas, name="omegas")
        if np.any(w <= 0.0):
            raise NumericalError("bode frequencies must be strictly positive")
        resp = np.asarray(self.evaluate(1j * w), dtype=np.complex128)
        mag = np.maximum(np.abs(resp), 1e-15)
        mag_db = 20.0 * np.log10(mag)
        phase_deg = np.rad2deg(np.unwrap(np.angle(resp)))
        return mag_db.astype(np.float64), phase_deg.astype(np.float64)
