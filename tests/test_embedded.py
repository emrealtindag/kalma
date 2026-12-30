"""unit tests for kalma.embedded."""

import numpy as np
import pytest

from kalma.core import NumericalError
from kalma.embedded import (
    HexXMixer,
    QuadXMixer,
    decode_mavlink_v2,
    dominant_frequency,
    dshot_decode,
    dshot_encode,
    encode_mavlink_v2,
    normalized_to_pwm,
    parse_ulog,
    pwm_to_normalized,
    write_ulog,
)


def test_quad_x_mixer_roundtrip_and_clamp() -> None:
    mixer = QuadXMixer(arm_length=0.25, k_yaw=0.02, f_min=0.0, f_max=8.0)
    motors_in = np.array([3.0, 2.5, 2.0, 3.5])
    thrust, moment = mixer.mix_forward(motors_in)
    motors_out = mixer.allocate(thrust, moment)
    assert np.allclose(motors_out, motors_in, atol=1e-12)

    clamped = mixer.allocate(100.0, [5.0, -5.0, 2.0])
    assert np.all(clamped >= 0.0) and np.all(clamped <= 8.0)


def test_pwm_and_dshot_roundtrip_and_crc() -> None:
    for u in (0.0, 0.25, 0.5, 0.9, 1.0):
        assert np.isclose(pwm_to_normalized(normalized_to_pwm(u)), u, atol=1e-12)

    for thr, telem in ((0, False), (48, True), (1024, False), (2047, True)):
        frame = dshot_encode(thr, telemetry=telem)
        dec_thr, dec_telem = dshot_decode(frame)
        assert dec_thr == thr and dec_telem is telem

    corrupt = dshot_encode(512, telemetry=True) ^ 0x0001
    with pytest.raises(NumericalError):
        dshot_decode(corrupt)


def test_mavlink_v2_roundtrip_and_crc_check() -> None:
    payload = b"\x01\x02\x03\x04hello"
    frame = encode_mavlink_v2(msg_id=30, payload=payload, sys_id=7, comp_id=1, seq=42, crc_extra=39)
    decoded = decode_mavlink_v2(frame, crc_extra=39)
    assert decoded["msg_id"] == 30
    assert decoded["sys_id"] == 7
    assert decoded["comp_id"] == 1
    assert decoded["seq"] == 42
    assert decoded["payload"] == payload

    bad = bytearray(frame)
    bad[10] ^= 0x01
    with pytest.raises(NumericalError):
        decode_mavlink_v2(bytes(bad), crc_extra=39)


def test_vibration_fft_detects_dominant_frequency(rng: np.random.Generator) -> None:
    fs = 1000.0
    t = np.arange(0.0, 2.0, 1.0 / fs)
    sig = 2.5 * np.sin(2.0 * np.pi * 120.0 * t) + 0.4 * rng.standard_normal(t.shape[0])
    freq, amp = dominant_frequency(sig, fs)
    assert abs(freq - 120.0) < 1.0
    assert 2.0 < amp < 3.0


def test_hex_x_mixer_roundtrip() -> None:
    mixer = HexXMixer(arm_length=0.35, k_yaw=0.02, f_min=0.0, f_max=10.0)
    target_t = 18.0
    target_m = np.array([0.25, -0.15, 0.04])
    motors = mixer.allocate(target_t, target_m)
    assert motors.shape == (6,)
    assert np.all(motors >= 0.0) and np.all(motors <= 10.0)
    t_out, m_out = mixer.mix_forward(motors)
    assert np.isclose(t_out, target_t, atol=1e-12)
    assert np.allclose(m_out, target_m, atol=1e-12)


def test_ulog_binary_writer_and_parser() -> None:
    ts = np.array([1000, 2000, 3000], dtype=np.uint64)
    ax = np.array([0.1, 0.2, -0.3], dtype=np.float32)
    px = np.array([1.25, 2.5, 3.75], dtype=np.float64)
    blob = write_ulog(
        topics={
            "sensor_accel": {"timestamp": ts, "x": ax},
            "vehicle_local_position": {"timestamp": ts, "x": px},
        },
        params={"MC_ROLL_P": 6.5, "MPC_Z_P": 1.25},
        start_timestamp_us=500,
    )
    parsed = parse_ulog(blob)
    assert parsed.start_timestamp_us == 500
    assert np.isclose(parsed.parameters["MC_ROLL_P"], 6.5)
    assert np.isclose(parsed.parameters["MPC_Z_P"], 1.25)
    assert np.array_equal(parsed.topics["sensor_accel"]["timestamp"], ts)
    assert np.allclose(parsed.topics["sensor_accel"]["x"], ax, atol=1e-6)
    assert np.allclose(parsed.topics["vehicle_local_position"]["x"], px, atol=1e-12)

    with pytest.raises(NumericalError):
        parse_ulog(b"not a valid ulog file")
