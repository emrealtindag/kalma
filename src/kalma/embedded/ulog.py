"""px4 ulog binary format writer and parser."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any

import numpy as np

from kalma.core.exceptions import NumericalError
from kalma.core.types import ArrayF64

ULOG_MAGIC = b"ULog\x01\x12\x35"
ULOG_VERSION = 1

_TYPE_STRUCT: dict[str, tuple[str, Any]] = {
    "int8_t": ("b", np.int8),
    "uint8_t": ("B", np.uint8),
    "int16_t": ("h", np.int16),
    "uint16_t": ("H", np.uint16),
    "int32_t": ("i", np.int32),
    "uint32_t": ("I", np.uint32),
    "int64_t": ("q", np.int64),
    "uint64_t": ("Q", np.uint64),
    "float": ("f", np.float32),
    "double": ("d", np.float64),
    "bool": ("?", np.bool_),
}


@dataclass(frozen=True)
class ULogData:
    """parsed px4 ulog container."""

    start_timestamp_us: int
    parameters: dict[str, float]
    topics: dict[str, dict[str, np.ndarray]]


def _pack_msg(msg_type: bytes, payload: bytes) -> bytes:
    return struct.pack("<Hc", len(payload), msg_type) + payload


def _dtype_to_ulog_type(dtype: np.dtype[Any]) -> str:
    if dtype == np.float64:
        return "double"
    if dtype == np.float32:
        return "float"
    if dtype == np.uint64:
        return "uint64_t"
    if dtype == np.int64:
        return "int64_t"
    if dtype == np.uint32:
        return "uint32_t"
    if dtype == np.int32:
        return "int32_t"
    if dtype == np.uint16:
        return "uint16_t"
    if dtype == np.int16:
        return "int16_t"
    if dtype == np.uint8:
        return "uint8_t"
    if dtype == np.int8:
        return "int8_t"
    if dtype == np.bool_:
        return "bool"
    return "double"


def write_ulog(
    topics: dict[str, dict[str, Any]],
    *,
    params: dict[str, float] | None = None,
    start_timestamp_us: int = 0,
) -> bytes:
    """serialize topics and float parameters into a px4 ulog binary stream."""
    out = bytearray(ULOG_MAGIC + struct.pack("<BQ", ULOG_VERSION, int(start_timestamp_us)))
    # flag bits message ('B'): 8 compat + 8 incompat + 24 appended offsets
    out += _pack_msg(b"B", bytes(40))

    if params is not None:
        for key, val in params.items():
            key_bytes = f"float {key}".encode("ascii")
            payload = struct.pack("<B", len(key_bytes)) + key_bytes + struct.pack("<f", float(val))
            out += _pack_msg(b"P", payload)

    msg_id = 0
    for topic_name, fields in topics.items():
        if not fields:
            continue
        arrays: dict[str, np.ndarray] = {}
        fmt_parts: list[str] = []
        struct_fmt = "<"
        n_rows: int | None = None

        for fname, raw in fields.items():
            arr = np.asarray(raw)
            if arr.ndim != 1:
                raise NumericalError(f"ulog field '{topic_name}.{fname}' must be 1d")
            if n_rows is None:
                n_rows = int(arr.shape[0])
            elif arr.shape[0] != n_rows:
                raise NumericalError(f"ulog topic '{topic_name}' field length mismatch")
            ulog_t = _dtype_to_ulog_type(arr.dtype)
            code, np_dt = _TYPE_STRUCT[ulog_t]
            arrays[fname] = arr.astype(np_dt)
            fmt_parts.append(f"{ulog_t} {fname}")
            struct_fmt += code

        fmt_str = f"{topic_name}:" + ";".join(fmt_parts) + ";"
        out += _pack_msg(b"F", fmt_str.encode("ascii"))
        sub_payload = struct.pack("<BH", 0, msg_id) + topic_name.encode("ascii")
        out += _pack_msg(b"A", sub_payload)

        field_names = list(arrays.keys())
        packer = struct.Struct(struct_fmt)
        assert n_rows is not None
        for i in range(n_rows):
            row_vals = [arrays[fn][i].item() for fn in field_names]
            data_payload = struct.pack("<H", msg_id) + packer.pack(*row_vals)
            out += _pack_msg(b"D", data_payload)
        msg_id += 1

    return bytes(out)


def parse_ulog(data: bytes) -> ULogData:
    """parse a px4 ulog binary stream into parameters and per-topic numpy arrays."""
    if len(data) < 16 or data[:7] != ULOG_MAGIC:
        raise NumericalError("invalid px4 ulog magic header")
    _, start_ts = struct.unpack_from("<BQ", data, 7)

    formats: dict[str, list[tuple[str, str]]] = {}
    subscriptions: dict[int, str] = {}
    raw_rows: dict[str, dict[str, list[Any]]] = {}
    parameters: dict[str, float] = {}

    offset = 16
    total = len(data)
    while offset + 3 <= total:
        msg_size, msg_type = struct.unpack_from("<Hc", data, offset)
        offset += 3
        if offset + msg_size > total:
            raise NumericalError("truncated ulog message payload")
        payload = data[offset : offset + msg_size]
        offset += msg_size

        if msg_type == b"F":
            text = payload.decode("ascii")
            name, rest = text.split(":", 1)
            fields: list[tuple[str, str]] = []
            for item in rest.split(";"):
                item = item.strip()
                if not item:
                    continue
                ftype, fname = item.split()
                if ftype not in _TYPE_STRUCT:
                    raise NumericalError(f"unsupported ulog field type '{ftype}'")
                fields.append((ftype, fname))
            formats[name] = fields
        elif msg_type == b"P":
            key_len = payload[0]
            key_str = payload[1 : 1 + key_len].decode("ascii")
            val_bytes = payload[1 + key_len :]
            ptype, pname = key_str.split(" ", 1)
            if ptype == "float":
                parameters[pname] = float(struct.unpack("<f", val_bytes)[0])
            elif ptype == "int32_t":
                parameters[pname] = float(struct.unpack("<i", val_bytes)[0])
        elif msg_type == b"A":
            _, msg_id = struct.unpack_from("<BH", payload, 0)
            topic_name = payload[3:].decode("ascii")
            subscriptions[msg_id] = topic_name
            if topic_name in formats:
                raw_rows.setdefault(topic_name, {fname: [] for _, fname in formats[topic_name]})
        elif msg_type == b"D":
            (msg_id,) = struct.unpack_from("<H", payload, 0)
            topic_name = subscriptions.get(msg_id)
            if topic_name is None or topic_name not in formats:
                continue
            fields = formats[topic_name]
            fmt = "<" + "".join(_TYPE_STRUCT[ft][0] for ft, _ in fields)
            vals = struct.unpack_from(fmt, payload, 2)
            bucket = raw_rows[topic_name]
            for (_, fname), v in zip(fields, vals):
                bucket[fname].append(v)

    topics: dict[str, dict[str, np.ndarray]] = {}
    for topic_name, bucket in raw_rows.items():
        fields = formats[topic_name]
        topics[topic_name] = {
            fname: np.array(bucket[fname], dtype=_TYPE_STRUCT[ft][1]) for ft, fname in fields
        }

    return ULogData(start_timestamp_us=int(start_ts), parameters=parameters, topics=topics)
