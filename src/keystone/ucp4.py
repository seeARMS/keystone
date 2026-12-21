"""UCP4 binary two-record WebSocket framing for UniFi Protect AI Key."""

from __future__ import annotations

import json
import math
import secrets
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any

MAX_RECORD_BYTES = 2 * 1024 * 1024
_RECORD_HEADER = struct.Struct(">BBBBI")
_FORMAT_JSON = 1
_FORMAT_STRING = 2
_FORMAT_BUFFER = 3
_FLAG_COMPRESSED = 1


class UCP4Error(ValueError):
    """Malformed or unsupported UCP4 wire message."""


@dataclass(frozen=True)
class UCP4Message:
    header: dict[str, Any]
    body: dict[str, Any]


def _reject_non_finite(token: str) -> Any:
    raise UCP4Error(f"Non-finite JSON constant: {token}")


def _parse_finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise UCP4Error("Non-finite float in UCP4 JSON")
    return val


def _encode_json(obj: dict[str, Any]) -> bytes:
    if not isinstance(obj, dict):
        raise UCP4Error("UCP4 record must be a JSON object")
    try:
        return json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise UCP4Error(f"Failed to serialize UCP4 JSON: {exc}") from exc


def _decode_json(raw: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_non_finite,
            parse_float=_parse_finite_float,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise UCP4Error(f"Invalid UCP4 JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise UCP4Error("UCP4 record must decode to a JSON object")
    return parsed


def encode_message(
    header: dict[str, Any],
    body: dict[str, Any],
    *,
    max_record_bytes: int = MAX_RECORD_BYTES,
) -> bytes:
    """Encode (header, body) as two uncompressed UCP4 JSON records."""
    chunks: list[bytes] = []
    for rec_type, payload in ((1, header), (2, body)):
        raw = _encode_json(payload)
        if len(raw) > max_record_bytes:
            raise UCP4Error(f"Record type {rec_type} exceeds {max_record_bytes} bytes")
        chunks.append(_RECORD_HEADER.pack(rec_type, _FORMAT_JSON, 0, 0, len(raw)))
        chunks.append(raw)
    return b"".join(chunks)


def _decode_record(raw: bytes, fmt: int, flags: int, max_record_bytes: int) -> dict[str, Any]:
    if flags == _FLAG_COMPRESSED:
        try:
            decomp = zlib.decompressobj()
            out = decomp.decompress(raw, max_record_bytes + 1)
            if len(out) > max_record_bytes or decomp.unconsumed_tail:
                raise UCP4Error("Decompressed UCP4 record exceeds size limit")
            rem = max_record_bytes + 1 - len(out)
            tail = decomp.flush(rem)
            if len(out) + len(tail) > max_record_bytes or decomp.unconsumed_tail:
                raise UCP4Error("Decompressed UCP4 record exceeds size limit")
            raw = out + tail
        except zlib.error as exc:
            raise UCP4Error(f"Invalid compressed UCP4 record: {exc}") from exc
    if fmt == _FORMAT_JSON:
        return _decode_json(raw)
    if fmt == _FORMAT_STRING:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UCP4Error(f"Invalid UTF-8 UCP4 string payload: {exc}") from exc
        return {"text": text} if text else {}
    if fmt == _FORMAT_BUFFER:
        return {"data": raw}
    raise UCP4Error(f"Unsupported UCP4 record format: fmt={fmt}")


def decode_message(
    wire: bytes,
    *,
    max_record_bytes: int = MAX_RECORD_BYTES,
) -> UCP4Message:
    """Decode one binary UCP4 frame containing header (type 1) + body (type 2)."""
    if not isinstance(wire, (bytes, bytearray, memoryview)):
        raise UCP4Error("UCP4 wire payload must be bytes")
    data = bytes(wire)
    offset = 0
    records: list[dict[str, Any]] = []
    for expected_type in (1, 2):
        if offset + _RECORD_HEADER.size > len(data):
            raise UCP4Error("Truncated UCP4 record header")
        rec_type, fmt, flags, reserved, length = _RECORD_HEADER.unpack_from(data, offset)
        offset += _RECORD_HEADER.size
        if rec_type != expected_type:
            raise UCP4Error(f"Expected record type {expected_type}, got {rec_type}")
        if fmt not in (_FORMAT_JSON, _FORMAT_STRING, _FORMAT_BUFFER) or flags not in (0, _FLAG_COMPRESSED) or reserved != 0:
            raise UCP4Error(
                f"Unsupported UCP4 record format/flags: fmt={fmt} flags={flags} res={reserved}"
            )
        if expected_type == 1 and fmt != _FORMAT_JSON:
            raise UCP4Error(f"UCP4 header record must be JSON, got fmt={fmt}")
        if length > max_record_bytes or offset + length > len(data):
            raise UCP4Error("Truncated or oversized UCP4 record body")
        records.append(_decode_record(data[offset : offset + length], fmt, flags, max_record_bytes))
        offset += length
    if offset != len(data):
        raise UCP4Error("Trailing bytes after UCP4 message")
    return UCP4Message(header=records[0], body=records[1])


class StreamDecoder:
    """Decode complete UCP4 messages independently of WebSocket frame boundaries."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes):
        self.buffer.extend(data)
        while True:
            offset = 0
            for expected_type in (1, 2):
                if len(self.buffer) < offset + _RECORD_HEADER.size:
                    return
                kind, _, _, _, length = _RECORD_HEADER.unpack_from(self.buffer, offset)
                if kind != expected_type or length > MAX_RECORD_BYTES:
                    raise UCP4Error("Invalid UCP4 record")
                offset += _RECORD_HEADER.size + length
                if len(self.buffer) < offset:
                    return
            message = decode_message(self.buffer[:offset])
            del self.buffer[:offset]
            yield message


def now_ms() -> int:
    return int(time.time() * 1000)


def make_request(action: str, body: dict[str, Any], *, req_id: str | None = None) -> tuple[str, bytes]:
    rid = req_id or secrets.token_hex(16)
    header = {
        "id": rid,
        "type": "request",
        "action": action,
        "timestamp": now_ms(),
    }
    return rid, encode_message(header, body)


def make_response(
    req_id: str,
    body: dict[str, Any],
    *,
    error: str | None = None,
    error_code: int = 0,
) -> bytes:
    header = {
        "id": req_id,
        "type": "response",
        "timestamp": now_ms(),
        "error": error,
        "errorCode": error_code,
    }
    return encode_message(header, body)
