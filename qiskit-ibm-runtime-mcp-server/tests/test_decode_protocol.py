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
"""Tests for the decode worker's frame protocol."""

from __future__ import annotations

import asyncio
import io
import struct

import pytest

from qiskit_ibm_runtime_mcp_server.domains import decode_protocol
from qiskit_ibm_runtime_mcp_server.domains.decode_protocol import (
    MAX_RESPONSE_BYTES,
    FrameError,
    FrameTooLargeError,
    encode_frame,
    read_frame,
    read_frame_sync,
)


_DEPTH = 200_000


def _nested_list(depth: int) -> list[object]:
    value: list[object] = []
    for _ in range(depth):
        value = [value]
    return value


def _frame(body: bytes) -> bytes:
    return struct.pack("!I", len(body)) + body


class TestSync:
    def test_round_trip(self) -> None:
        message = {"ok": True, "decoded": {"circuits": [1, 2]}, "reason": None}
        stream = io.BytesIO(encode_frame(message) + encode_frame([1]))
        assert read_frame_sync(stream) == message
        assert read_frame_sync(stream) == [1]
        assert read_frame_sync(stream) is None

    def test_a_truncated_frame_is_an_error(self) -> None:
        with pytest.raises(FrameError, match="truncated"):
            read_frame_sync(io.BytesIO(encode_frame({"a": 1})[:-1]))

    def test_a_truncated_header_is_an_error(self) -> None:
        with pytest.raises(FrameError, match="truncated"):
            read_frame_sync(io.BytesIO(b"\x00\x00"))

    def test_an_oversized_length_is_refused_before_reading(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(decode_protocol, "MAX_FRAME_BYTES", 10)
        with pytest.raises(FrameError, match="10 bytes"):
            read_frame_sync(io.BytesIO(struct.pack("!I", 11) + b"x" * 11))

    def test_encoding_refuses_an_oversized_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(decode_protocol, "MAX_FRAME_BYTES", 10)
        with pytest.raises(FrameError, match="10 bytes"):
            encode_frame("x" * 20)

    def test_encoding_refuses_a_value_json_cannot_represent(self) -> None:
        with pytest.raises(FrameError, match="JSON"):
            encode_frame({"value": object()})

    def test_encoding_a_deeply_nested_value_is_a_frame_error(self) -> None:
        with pytest.raises(FrameError, match="JSON"):
            encode_frame(_nested_list(_DEPTH))

    def test_reading_deeply_nested_json_is_a_frame_error(self) -> None:
        body = b"[" * _DEPTH + b"]" * _DEPTH
        with pytest.raises(FrameError, match="JSON"):
            read_frame_sync(io.BytesIO(_frame(body)))

    def test_a_per_call_limit_overrides_the_default(self) -> None:
        with pytest.raises(FrameTooLargeError, match="10 bytes"):
            encode_frame("x" * 20, max_bytes=10)
        with pytest.raises(FrameTooLargeError, match="10 bytes"):
            read_frame_sync(io.BytesIO(_frame(b'"' + b"x" * 18 + b'"')), max_bytes=10)
        assert read_frame_sync(io.BytesIO(encode_frame("x" * 20)), max_bytes=22) == "x" * 20

    def test_the_response_limit_is_16_mib(self) -> None:
        assert MAX_RESPONSE_BYTES == 16 * 2**20


class TestAsync:
    async def test_round_trip(self) -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(encode_frame({"ready": True}))
        reader.feed_eof()
        assert await read_frame(reader) == {"ready": True}
        with pytest.raises(asyncio.IncompleteReadError):
            await read_frame(reader)

    async def test_an_oversized_length_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(decode_protocol, "MAX_FRAME_BYTES", 10)
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack("!I", 11))
        with pytest.raises(FrameError, match="10 bytes"):
            await read_frame(reader)

    async def test_a_per_call_limit_overrides_the_default(self) -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(encode_frame("x" * 20))
        with pytest.raises(FrameTooLargeError, match="10 bytes"):
            await read_frame(reader, max_bytes=10)

    async def test_deeply_nested_json_is_a_frame_error(self) -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(_frame(b"[" * _DEPTH + b"]" * _DEPTH))
        with pytest.raises(FrameError, match="JSON"):
            await read_frame(reader)
