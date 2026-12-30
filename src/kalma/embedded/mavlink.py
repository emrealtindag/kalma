"""mavlink v2 packet framing and x.25 (mcrf4xx) crc-16 checksum."""

from __future__ import annotations

from typing import Any

from kalma.core.exceptions import NumericalError

MAVLINK_V2_STX = 0xFD


def crc16_x25(data: bytes, *, crc_extra: int | None = None) -> int:
    """compute mavlink x.25 (mcrf4xx) crc-16 with optional crc_extra seed byte."""
    crc = 0xFFFF
    seq = data if crc_extra is None else data + bytes([crc_extra & 0xFF])
    for byte in seq:
        tmp = byte ^ (crc & 0xFF)
        tmp ^= (tmp << 4) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def encode_mavlink_v2(
    msg_id: int,
    payload: bytes,
    *,
    sys_id: int = 1,
    comp_id: int = 1,
    seq: int = 0,
    incompat_flags: int = 0,
    compat_flags: int = 0,
    crc_extra: int = 0,
) -> bytes:
    """encode a mavlink v2 frame without signature."""
    if not (0 <= msg_id <= 0xFFFFFF):
        raise NumericalError("msg_id must fit in 24 bits")
    if len(payload) > 255:
        raise NumericalError("mavlink v2 payload length must be <= 255 bytes")
    header = bytes(
        [
            len(payload),
            incompat_flags & 0xFF,
            compat_flags & 0xFF,
            seq & 0xFF,
            sys_id & 0xFF,
            comp_id & 0xFF,
            msg_id & 0xFF,
            (msg_id >> 8) & 0xFF,
            (msg_id >> 16) & 0xFF,
        ]
    )
    crc = crc16_x25(header + payload, crc_extra=crc_extra)
    return bytes([MAVLINK_V2_STX]) + header + payload + crc.to_bytes(2, "little")


def decode_mavlink_v2(frame: bytes, *, crc_extra: int = 0) -> dict[str, Any]:
    """decode and crc-check a mavlink v2 frame."""
    if len(frame) < 12:
        raise NumericalError(f"mavlink v2 frame too short ({len(frame)} bytes)")
    if frame[0] != MAVLINK_V2_STX:
        raise NumericalError(f"invalid mavlink v2 start byte: {frame[0]:#x}")
    payload_len = frame[1]
    expected_len = 1 + 9 + payload_len + 2
    if len(frame) != expected_len:
        raise NumericalError(f"frame length mismatch: expected {expected_len}, got {len(frame)}")

    header = frame[1:10]
    payload = frame[10 : 10 + payload_len]
    crc_recv = int.from_bytes(frame[10 + payload_len :], "little")
    crc_exp = crc16_x25(header + payload, crc_extra=crc_extra)
    if crc_recv != crc_exp:
        raise NumericalError(f"mavlink v2 crc mismatch: expected {crc_exp:#06x}, got {crc_recv:#06x}")

    msg_id = header[6] | (header[7] << 8) | (header[8] << 16)
    return {
        "incompat_flags": header[1],
        "compat_flags": header[2],
        "seq": header[3],
        "sys_id": header[4],
        "comp_id": header[5],
        "msg_id": msg_id,
        "payload": payload,
    }
