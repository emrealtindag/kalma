"""pwm and dshot digital esc protocol helpers."""

from __future__ import annotations

import numpy as np

from kalma.core.exceptions import NumericalError


def pwm_to_normalized(
    pulse_us: float,
    *,
    min_us: float = 1000.0,
    max_us: float = 2000.0,
) -> float:
    """convert pwm pulse width in microseconds to [0, 1]."""
    if max_us <= min_us:
        raise NumericalError("max_us must be > min_us")
    return float(np.clip((float(pulse_us) - min_us) / (max_us - min_us), 0.0, 1.0))


def normalized_to_pwm(
    value: float,
    *,
    min_us: float = 1000.0,
    max_us: float = 2000.0,
) -> float:
    """convert normalized throttle [0, 1] to pwm pulse width in microseconds."""
    if max_us <= min_us:
        raise NumericalError("max_us must be > min_us")
    u = float(np.clip(float(value), 0.0, 1.0))
    return float(min_us + u * (max_us - min_us))


def _dshot_crc(packet: int) -> int:
    return (packet ^ (packet >> 4) ^ (packet >> 8)) & 0x0F


def dshot_encode(throttle: int, *, telemetry: bool = False) -> int:
    """encode 11-bit throttle [0..2047] and telemetry bit into 16-bit dshot frame."""
    thr = int(throttle)
    if not (0 <= thr <= 2047):
        raise NumericalError(f"dshot throttle must be in [0, 2047], got {thr}")
    packet = (thr << 1) | (1 if telemetry else 0)
    crc = _dshot_crc(packet)
    return (packet << 4) | crc


def dshot_decode(frame: int) -> tuple[int, bool]:
    """decode and verify a 16-bit dshot frame into (throttle, telemetry)."""
    raw = int(frame) & 0xFFFF
    packet = raw >> 4
    crc_recv = raw & 0x0F
    crc_exp = _dshot_crc(packet)
    if crc_recv != crc_exp:
        raise NumericalError(f"dshot crc mismatch: expected {crc_exp:#x}, got {crc_recv:#x}")
    telemetry = bool(packet & 0x01)
    throttle = packet >> 1
    return throttle, telemetry
