"""imu measurement and continuous-time noise models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_vector


@dataclass(frozen=True)
class IMUNoiseModel:
    """allan-variance continuous-time imu noise parameters.

    units:
        accel_noise_density: m / s^2 / sqrt(hz)
        gyro_noise_density: rad / s / sqrt(hz)
        accel_random_walk: m / s^3 / sqrt(hz)
        gyro_random_walk: rad / s^2 / sqrt(hz)
    """

    accel_noise_density: float
    gyro_noise_density: float
    accel_random_walk: float
    gyro_random_walk: float

    def __post_init__(self) -> None:
        for name, val in (
            ("accel_noise_density", self.accel_noise_density),
            ("gyro_noise_density", self.gyro_noise_density),
            ("accel_random_walk", self.accel_random_walk),
            ("gyro_random_walk", self.gyro_random_walk),
        ):
            if val < 0.0 or not np.isfinite(val):
                raise NumericalError(f"{name} must be finite and non-negative, got {val}")

    @classmethod
    def default_mems(cls) -> IMUNoiseModel:
        """typical consumer mems imu noise densities."""
        return cls(
            accel_noise_density=2.0e-3,
            gyro_noise_density=1.7e-4,
            accel_random_walk=3.0e-4,
            gyro_random_walk=2.0e-5,
        )

    def discrete_noise_cov(self, dt: float) -> ArrayF64:
        """12x12 discrete-time process covariance for [dv, dtheta, dba, dbg]."""
        if dt <= 0.0 or not np.isfinite(dt):
            raise NumericalError(f"dt must be positive and finite, got {dt}")
        diag = np.array(
            [
                *(3 * [self.accel_noise_density**2 * dt]),
                *(3 * [self.gyro_noise_density**2 * dt]),
                *(3 * [self.accel_random_walk**2 * dt]),
                *(3 * [self.gyro_random_walk**2 * dt]),
            ],
            dtype=np.float64,
        )
        return np.diag(diag)


@dataclass(frozen=True)
class IMUMeasurement:
    """single body-frame imu sample."""

    accel: ArrayF64
    gyro: ArrayF64
    dt: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "accel", as_vector(self.accel, dim=3, name="accel"))
        object.__setattr__(self, "gyro", as_vector(self.gyro, dim=3, name="gyro"))
        if self.dt <= 0.0 or not np.isfinite(self.dt):
            raise NumericalError(f"dt must be positive and finite, got {self.dt}")
