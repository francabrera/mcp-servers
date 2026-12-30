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
"""The decode worker: decodes job circuits in a child process of the server.

The server's :class:`~qiskit_ibm_runtime_mcp_server.domains.decode_sandbox.DecodeSandbox` runs it as
``python -I -c <bootstrap> ...`` (see ``decode_sandbox.worker_command``), which sets ``sys.path``
to the server's import path and then runs this module with ``<cpu_seconds>`` as its argument. The
sandbox watches the worker's memory and CPU, and kills it on a limit breach. Before each request the worker also sets ``RLIMIT_CPU`` to its CPU
time so far plus ``cpu_seconds``, so the kernel stops a runaway decode even without the server.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, BinaryIO

from qiskit_ibm_runtime_mcp_server.domains.decode_protocol import (
    MAX_RESPONSE_BYTES,
    FrameError,
    FrameTooLargeError,
    encode_frame,
    read_frame_sync,
)


def _set_cpu_limit(cpu_seconds: float) -> None:
    try:
        import resource  # noqa: PLC0415 - Unix only, so it stays lazy
    except ImportError:  # Windows: the server's watchdog is the only CPU limit.
        return
    usage = resource.getrusage(resource.RUSAGE_SELF)
    soft = math.ceil(usage.ru_utime + usage.ru_stime + cpu_seconds)
    _, hard = resource.getrlimit(resource.RLIMIT_CPU)
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))


def _answer(request: Any) -> dict[str, Any]:
    # Imported here, not at module level, so the slow import happens once, before "ready".
    from qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits import (  # noqa: PLC0415
        decode_job_circuits,
    )

    if not isinstance(request, dict):
        return {"ok": False, "decoded": None, "reason": "the decoder got a malformed request"}
    program_id = request.get("program_id")
    try:
        outcome = decode_job_circuits(
            program_id if isinstance(program_id, str) else None,
            request.get("params"),
            include_drawing=request.get("include_drawing") is True,
        )
    except Exception as error:  # decode_job_circuits returns its failures; this is a backstop
        return {"ok": False, "decoded": None, "reason": f"decoding failed: {error}"}
    return {"ok": outcome.ok, "decoded": outcome.decoded, "reason": outcome.reason}


def _response_frame(response: dict[str, Any]) -> bytes:
    """Encode an answer, replacing one over ``MAX_RESPONSE_BYTES`` or not JSON with a failure."""
    try:
        return encode_frame(response, max_bytes=MAX_RESPONSE_BYTES)
    except FrameTooLargeError as error:
        reason = f"the decoded output was too large to return ({error})"
    except FrameError as error:
        reason = f"the decoded circuits could not be returned: {error}"
    return encode_frame({"ok": False, "decoded": None, "reason": reason})


def serve(stdin: BinaryIO, stdout: BinaryIO, cpu_seconds: float) -> None:
    """Announce readiness, then answer requests until ``stdin`` ends."""
    import qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits  # noqa: F401, PLC0415  (the slow part, done once)

    stdout.write(encode_frame({"ready": True}))
    stdout.flush()
    while True:
        request = read_frame_sync(stdin)
        if request is None:
            return
        _set_cpu_limit(cpu_seconds)
        stdout.write(_response_frame(_answer(request)))
        stdout.flush()


def main(argv: list[str]) -> int:
    cpu_seconds = float(argv[1])
    # Keep the real stdout for frames, and send anything a library prints to stderr instead.
    protocol_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    serve(sys.stdin.buffer, protocol_out, cpu_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
