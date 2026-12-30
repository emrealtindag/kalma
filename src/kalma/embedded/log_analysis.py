"""flight log vibration spectral analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64, as_vector


def vibration_fft(signal: Any, sample_rate_hz: float) -> tuple[ArrayF64, ArrayF64]:
    """compute hann-windowed one-sided amplitude spectrum (freqs_hz, amplitudes)."""
    sig = as_vector(signal, name="signal")
    if sig.shape[0] < 4:
        raise NumericalError("signal must have at least 4 samples")
    if sample_rate_hz <= 0.0 or not np.isfinite(sample_rate_hz):
        raise NumericalError(f"sample_rate_hz must be positive and finite, got {sample_rate_hz}")

    centered = sig - float(np.mean(sig))
    window = np.hanning(centered.shape[0])
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(centered.shape[0], d=1.0 / float(sample_rate_hz))
    scale = 2.0 / float(np.sum(window))
    amps = np.abs(spectrum) * scale
    return freqs.astype(np.float64), amps.astype(np.float64)


def dominant_frequency(signal: Any, sample_rate_hz: float) -> tuple[float, float]:
    """return (freq_hz, amplitude) of the strongest non-dc spectral peak."""
    freqs, amps = vibration_fft(signal, sample_rate_hz)
    idx = 1 + int(np.argmax(amps[1:]))
    return float(freqs[idx]), float(amps[idx])
