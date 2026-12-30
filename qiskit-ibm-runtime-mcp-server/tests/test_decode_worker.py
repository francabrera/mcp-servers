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
"""Tests for the decode worker process, run as a real child process."""

from __future__ import annotations

import io
import json
import subprocess  # nosec B404 - tests start the worker on purpose
import sys
from typing import TYPE_CHECKING

import pytest

from qiskit_ibm_runtime_mcp_server.domains import _decode_worker
from qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits import decode_job_circuits
from qiskit_ibm_runtime_mcp_server.domains.decode_protocol import encode_frame, read_frame_sync
from qiskit_ibm_runtime_mcp_server.domains.decode_sandbox import worker_command, worker_path


if TYPE_CHECKING:
    from collections.abc import Iterator


_QASM = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nh q[0];\n'
_PARAMS = {"version": 2, "pubs": [[_QASM, None, 10]]}


@pytest.fixture
def worker() -> Iterator[subprocess.Popen[bytes]]:
    process = subprocess.Popen(  # nosec B603 - fixed argv
        worker_command(20),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    assert read_frame_sync(process.stdout) == {"ready": True}
    yield process
    process.kill()
    process.wait()


def _ask(process: subprocess.Popen[bytes], request: object) -> object:
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(encode_frame(request))
    process.stdin.flush()
    return read_frame_sync(process.stdout)


def test_answers_like_the_in_process_decoder(worker: subprocess.Popen[bytes]) -> None:
    expected = decode_job_circuits("sampler", _PARAMS)

    response = _ask(worker, {"program_id": "sampler", "params": _PARAMS, "include_drawing": False})

    assert response == {"ok": True, "decoded": expected.decoded, "reason": None}


def test_answers_several_requests(worker: subprocess.Popen[bytes]) -> None:
    for _ in range(3):
        response = _ask(
            worker, {"program_id": "sampler", "params": _PARAMS, "include_drawing": True}
        )
        assert isinstance(response, dict) and response["ok"] is True


def test_a_decode_failure_is_an_answer_not_a_crash(worker: subprocess.Popen[bytes]) -> None:
    response = _ask(worker, {"program_id": "noise-learner", "params": {}, "include_drawing": False})

    assert response == {
        "ok": False,
        "decoded": None,
        "reason": decode_job_circuits("noise-learner", {}).reason,
    }


def test_exits_cleanly_at_end_of_input(worker: subprocess.Popen[bytes]) -> None:
    assert worker.stdin is not None
    worker.stdin.close()
    assert worker.wait(timeout=10) == 0


def test_a_malformed_request_gets_an_error_answer(worker: subprocess.Popen[bytes]) -> None:
    response = _ask(worker, ["not", "an", "object"])

    assert isinstance(response, dict)
    assert response["ok"] is False
    assert "request" in response["reason"]


def test_the_worker_does_not_import_the_server() -> None:
    """Importing the worker must not load fastmcp through ``qiskit_ibm_runtime_mcp_server/__init__.py``."""
    script = (
        "import json, sys\n"
        "sys.path[:] = json.loads(sys.argv[1])\n"
        "import qiskit_ibm_runtime_mcp_server.domains._decode_worker\n"
        "import qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits\n"
        "loaded = [m for m in sys.modules\n"
        "          if m.split('.')[0] == 'fastmcp' or m.startswith('qiskit_ibm_runtime_mcp_server.server')]\n"
        "print(json.dumps(loaded))\n"
    )
    result = subprocess.run(  # nosec B603 - fixed argv
        [sys.executable, "-I", "-c", script, json.dumps(worker_path())],
        capture_output=True,
        check=True,
        timeout=60,
    )

    assert json.loads(result.stdout) == []


class TestOversizedAnswers:
    def _serve(self, request: object) -> object:
        stdin = io.BytesIO(encode_frame(request))
        stdout = io.BytesIO()
        _decode_worker.serve(stdin, stdout, cpu_seconds=20)
        stdout.seek(0)
        assert read_frame_sync(stdout) == {"ready": True}
        return read_frame_sync(stdout)

    @pytest.fixture(autouse=True)
    def _no_cpu_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # serve() runs in the test process here, which must not get an RLIMIT_CPU.
        monkeypatch.setattr(_decode_worker, "_set_cpu_limit", lambda cpu_seconds: None)

    def test_an_answer_over_the_response_cap_is_replaced_by_a_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_decode_worker, "MAX_RESPONSE_BYTES", 100)

        response = self._serve(
            {"program_id": "sampler", "params": _PARAMS, "include_drawing": False}
        )

        assert isinstance(response, dict)
        assert response["ok"] is False
        assert response["decoded"] is None
        assert response["reason"].startswith("the decoded output was too large to return")

    def test_an_answer_under_the_cap_is_returned(self) -> None:
        response = self._serve(
            {"program_id": "sampler", "params": _PARAMS, "include_drawing": False}
        )

        assert response == {
            "ok": True,
            "decoded": decode_job_circuits("sampler", _PARAMS).decoded,
            "reason": None,
        }

    def test_an_answer_json_cannot_represent_is_replaced_by_a_failure(self) -> None:
        frame = _decode_worker._response_frame({"ok": True, "decoded": {"x": object()}})

        response = read_frame_sync(io.BytesIO(frame))

        assert isinstance(response, dict)
        assert response["ok"] is False
        assert response["reason"].startswith("the decoded circuits could not be returned")
