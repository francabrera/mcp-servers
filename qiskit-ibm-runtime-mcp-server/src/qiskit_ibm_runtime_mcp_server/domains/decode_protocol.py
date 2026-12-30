# This code is part of Qiskit.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Frames for the messages between the server and its decode worker.

Each frame is a 4-byte big-endian length followed by that many bytes of UTF-8 JSON.
"""

from __future__ import annotations

import json
import struct
from typing import TYPE_CHECKING, Any, BinaryIO


if TYPE_CHECKING:
    import asyncio

# A job's params can hold several encoded strings of up to 64 MiB each.
MAX_FRAME_BYTES = 256 * 1024 * 1024
# The worker's answers are much smaller (the response text budget is 200,000 characters), and the
# parent parses them on its event loop, so a larger answer is refused on both sides.
MAX_RESPONSE_BYTES = 16 * 2**20
_LENGTH = struct.Struct("!I")


class FrameError(ValueError):
    """A frame is malformed, truncated, too large, or not JSON."""


class FrameTooLargeError(FrameError):
    """A frame is over its size limit."""


def _check_length(length: int, max_bytes: int | None) -> None:
    limit = MAX_FRAME_BYTES if max_bytes is None else max_bytes
    if length > limit:
        raise FrameTooLargeError(f"frame of {length} bytes is over the limit of {limit} bytes")


def encode_frame(message: Any, *, max_bytes: int | None = None) -> bytes:
    """Encode ``message`` as one frame of at most ``max_bytes`` (default ``MAX_FRAME_BYTES``)."""
    try:
        body = json.dumps(message, separators=(",", ":")).encode()
    except (TypeError, ValueError, RecursionError) as error:
        raise FrameError(f"message is not representable as JSON: {error}") from error
    _check_length(len(body), max_bytes)
    return _LENGTH.pack(len(body)) + body


def _decode_body(body: bytes) -> Any:
    try:
        return json.loads(body)
    except (ValueError, RecursionError) as error:
        raise FrameError(f"frame is not valid JSON: {error}") from error


def _read_exactly(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame_sync(stream: BinaryIO, *, max_bytes: int | None = None) -> Any | None:
    """Read one frame from a blocking stream. Return ``None`` at end of file before a frame."""
    header = _read_exactly(stream, _LENGTH.size)
    if not header:
        return None
    if len(header) < _LENGTH.size:
        raise FrameError("truncated frame header")
    (length,) = _LENGTH.unpack(header)
    _check_length(length, max_bytes)
    body = _read_exactly(stream, length)
    if len(body) < length:
        raise FrameError("truncated frame")
    return _decode_body(body)


async def read_frame(reader: asyncio.StreamReader, *, max_bytes: int | None = None) -> Any:
    """Read one frame from an asyncio stream.

    Raises ``asyncio.IncompleteReadError`` at end of file, and ``FrameError`` on a bad frame,
    including one longer than ``max_bytes`` (default ``MAX_FRAME_BYTES``).
    """
    (length,) = _LENGTH.unpack(await reader.readexactly(_LENGTH.size))
    _check_length(length, max_bytes)
    return _decode_body(await reader.readexactly(length))
