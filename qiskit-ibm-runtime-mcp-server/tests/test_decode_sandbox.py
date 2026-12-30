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
"""Tests for DecodeSandbox, with a real worker process."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import signal
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psutil
import pytest

from qiskit_ibm_runtime_mcp_server.domains import decode_sandbox as module
from qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits import decode_job_circuits
from qiskit_ibm_runtime_mcp_server.domains.decode_sandbox import (
    DecodeLimits,
    DecodeSandbox,
    kill_tree,
    process_tree,
    tree_usage,
    worker_command,
    worker_environment,
    worker_path,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


def _qasm(num_qubits: int) -> str:
    return f'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[{num_qubits}] q;\nh q[0];\n'


def _sampler(*qasm: str) -> dict[str, object]:
    return {"version": 2, "pubs": [[text, None, 10] for text in qasm]}


_LIMITS = DecodeLimits(memory_bytes=2000 * 2**20, cpu_seconds=20, timeout_seconds=30)


@pytest.fixture
async def sandbox() -> AsyncIterator[DecodeSandbox]:
    box = DecodeSandbox(_LIMITS)
    yield box
    await box.aclose()


@pytest.mark.slow
class TestRoundTrip:
    async def test_matches_the_in_process_decoder(self, sandbox: DecodeSandbox) -> None:
        params = _sampler(_qasm(3))
        expected = decode_job_circuits("sampler", params, include_drawing=True)

        outcome = await sandbox.decode("sampler", params, include_drawing=True)

        assert outcome == expected

    async def test_a_qpy_pub_matches_too(self, sandbox: DecodeSandbox) -> None:
        import base64
        import io
        import zlib

        from qiskit import QuantumCircuit, qpy

        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        buffer = io.BytesIO()
        qpy.dump(circuit, buffer)
        value = base64.b64encode(zlib.compress(buffer.getvalue())).decode()
        params = {"version": 2, "pubs": [[{"__type__": "QuantumCircuit", "__value__": value}]]}

        outcome = await sandbox.decode("sampler", params, include_drawing=False)

        assert outcome == decode_job_circuits("sampler", params)

    async def test_a_decode_failure_is_returned(self, sandbox: DecodeSandbox) -> None:
        outcome = await sandbox.decode("noise-learner", {}, include_drawing=False)

        assert outcome == decode_job_circuits("noise-learner", {})

    async def test_the_worker_is_started_lazily_and_reused(self, sandbox: DecodeSandbox) -> None:
        assert sandbox.worker_pid is None
        await sandbox.decode("sampler", _sampler(_qasm(2)), include_drawing=False)
        pid = sandbox.worker_pid
        assert pid is not None
        await sandbox.decode("sampler", _sampler(_qasm(2)), include_drawing=False)
        assert sandbox.worker_pid == pid


@pytest.mark.slow
class TestTurns:
    async def test_concurrent_calls_each_get_their_own_answer(self, sandbox: DecodeSandbox) -> None:
        outcomes = await asyncio.gather(
            *(
                sandbox.decode("sampler", _sampler(_qasm(n)), include_drawing=False)
                for n in (2, 3, 4, 5)
            )
        )

        assert [o.decoded["circuits"][0]["num_qubits"] for o in outcomes] == [2, 3, 4, 5]


@pytest.mark.slow
class TestStartup:
    async def test_a_worker_that_cannot_start_is_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            module, "_WORKER_MODULE", "qiskit_ibm_runtime_mcp_server.domains.does_not_exist"
        )
        box = DecodeSandbox(_LIMITS)

        outcome = await box.decode("sampler", _sampler(_qasm(2)), include_drawing=False)

        assert not outcome.ok
        assert outcome.reason.startswith("The decoder could not start: ")
        assert box.worker_pid is None

    async def test_a_worker_psutil_cannot_watch_is_a_startup_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started: list[asyncio.subprocess.Process] = []
        real_exec = asyncio.create_subprocess_exec

        async def _exec(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            process = await real_exec(*args, **kwargs)
            started.append(process)
            return process

        def _refuse(pid: int) -> psutil.Process:
            raise psutil.AccessDenied(pid)

        monkeypatch.setattr(module.asyncio, "create_subprocess_exec", _exec)
        monkeypatch.setattr(module.psutil, "Process", _refuse)
        box = DecodeSandbox(_LIMITS)

        outcome = await box.decode("sampler", _sampler(_qasm(2)), include_drawing=False)

        assert not outcome.ok
        assert outcome.reason.startswith(
            "The decoder could not start: its memory and CPU could not be watched"
        )
        assert box.worker_pid is None
        assert len(started) == 1
        assert started[0].returncode is not None  # the unwatched worker was killed
        monkeypatch.undo()
        assert (await _decode(box, _qasm(2))).ok
        await box.aclose()


@pytest.mark.slow
class TestCancelledStartup:
    async def test_a_cancelled_startup_does_not_poison_the_next_decode(
        self, sandbox: DecodeSandbox
    ) -> None:
        task = asyncio.ensure_future(
            sandbox.decode("sampler", _sampler(_qasm(2)), include_drawing=False)
        )
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sandbox.worker_pid is None

        outcome = await sandbox.decode("sampler", _sampler(_qasm(3)), include_drawing=False)

        assert outcome.ok
        assert outcome.decoded["circuits"][0]["num_qubits"] == 3


class TestEnvironment:
    def test_only_allow_listed_variables_reach_the_worker(self) -> None:
        environ = {
            "PATH": "/bin",
            "HOME": "/home/me",
            "LC_ALL": "C",
            "IBM_CLOUD_API_KEY": "secret",
            "IBM_QUANTUM_SERVICE_CRN": "crn:v1:x",
            "FOO": "bar",
        }

        assert worker_environment(environ) == {"PATH": "/bin", "HOME": "/home/me", "LC_ALL": "C"}


# Both get past the input checks. Each nesting level doubles the gate's expansion, so the first
# grows past any memory cap. The second costs about 0.12 ms of CPU per definition (about 24 s)
# and little memory.
_MEMORY_HOG = "\n".join(
    ["OPENQASM 3.0;", "gate g0 a { U(0, 0, 0) a; }"]
    + [f"gate g{i} a {{ g{i - 1} a; g{i - 1} a; }}" for i in range(1, 40)]
    + ["qubit[1] q;", "g39 q[0];", ""]
)
_CPU_HOG = "OPENQASM 3.0;\n" + "".join(f"gate g{i} a {{ U(0, 0, 0) a; }}\n" for i in range(200_000))


async def _decode(box: DecodeSandbox, qasm: str) -> module.DecodeOutcome:
    return await box.decode("sampler", _sampler(qasm), include_drawing=False)


def _wait_until_gone(pid: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return
        except psutil.NoSuchProcess:
            return
        time.sleep(0.05)
    raise AssertionError(f"process {pid} still running")


@pytest.mark.slow
class TestLimits:
    async def test_the_memory_cap_stops_the_decode_and_the_next_call_works(self) -> None:
        box = DecodeSandbox(
            DecodeLimits(memory_bytes=600 * 2**20, cpu_seconds=60, timeout_seconds=60)
        )
        try:
            outcome = await _decode(box, _MEMORY_HOG)

            assert not outcome.ok
            assert outcome.reason == module.MEMORY_MESSAGE.format(mb=600)
            assert box.worker_pid is None
            assert (await _decode(box, _qasm(2))).ok
        finally:
            await box.aclose()

    async def test_the_cpu_limit_stops_the_decode(self) -> None:
        box = DecodeSandbox(DecodeLimits(memory_bytes=None, cpu_seconds=3, timeout_seconds=60))
        try:
            assert (await _decode(box, _qasm(2))).ok  # start the worker, so startup is not timed
            start = time.monotonic()
            outcome = await _decode(box, _CPU_HOG)

            assert not outcome.ok
            assert outcome.reason == module.CPU_MESSAGE.format(seconds=3)
            assert time.monotonic() - start < 15
            assert (await _decode(box, _qasm(2))).ok
        finally:
            await box.aclose()

    async def test_the_timeout_stops_the_decode(self) -> None:
        box = DecodeSandbox(DecodeLimits(memory_bytes=None, cpu_seconds=60, timeout_seconds=2))
        try:
            await _decode(box, _qasm(2))  # start the worker, so startup is not timed
            outcome = await _decode(box, _CPU_HOG)

            assert not outcome.ok
            assert outcome.reason == module.TIMEOUT_MESSAGE.format(seconds=2)
        finally:
            await box.aclose()

    async def test_the_kernel_cpu_limit_is_reported_as_the_cpu_limit(self) -> None:
        # With polling effectively off, only RLIMIT_CPU in the worker can stop the decode.
        if not hasattr(signal, "SIGXCPU"):
            pytest.skip("no RLIMIT_CPU on this platform")
        box = DecodeSandbox(
            DecodeLimits(
                memory_bytes=None, cpu_seconds=2, timeout_seconds=60, poll_interval_seconds=30
            )
        )
        try:
            outcome = await _decode(box, _CPU_HOG)

            assert outcome.reason == module.CPU_MESSAGE.format(seconds=2)
        finally:
            await box.aclose()


@pytest.mark.slow
class TestCrashes:
    async def test_a_worker_killed_mid_decode_is_reported(self, sandbox: DecodeSandbox) -> None:
        await _decode(sandbox, _qasm(2))
        pid = sandbox.worker_pid
        assert pid is not None
        task = asyncio.ensure_future(_decode(sandbox, _CPU_HOG))
        await asyncio.sleep(0.5)
        psutil.Process(pid).kill()

        outcome = await task

        assert not outcome.ok
        assert outcome.reason == module.CRASH_MESSAGE.format(detail="signal SIGKILL")
        assert (await _decode(sandbox, _qasm(2))).ok

    async def test_a_worker_killed_between_calls_is_replaced(self, sandbox: DecodeSandbox) -> None:
        await _decode(sandbox, _qasm(2))
        pid = sandbox.worker_pid
        assert pid is not None
        psutil.Process(pid).kill()
        _wait_until_gone(pid)

        outcome = await _decode(sandbox, _qasm(3))

        assert outcome.ok
        assert sandbox.worker_pid not in (None, pid)

    async def test_a_cancelled_call_does_not_leave_a_stale_answer(
        self, sandbox: DecodeSandbox
    ) -> None:
        await _decode(sandbox, _qasm(2))
        task = asyncio.ensure_future(_decode(sandbox, _CPU_HOG))
        await asyncio.sleep(0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        outcome = await _decode(sandbox, _qasm(4))

        assert outcome.decoded["circuits"][0]["num_qubits"] == 4


@pytest.mark.slow
class TestRecycling:
    async def test_the_worker_is_replaced_after_a_decode_above_the_recycle_threshold(self) -> None:
        box = DecodeSandbox(
            DecodeLimits(memory_bytes=None, cpu_seconds=20, timeout_seconds=30, recycle_bytes=1)
        )
        try:
            assert (await _decode(box, _qasm(2))).ok
            assert box.worker_pid is None
        finally:
            await box.aclose()


# The first loop's transport is garbage collected after that loop closed, which warns. That is why
# production closes the worker on the serving loop, in the server lifespan.
@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnraisableExceptionWarning", "ignore::ResourceWarning"
)
@pytest.mark.slow
def test_aclose_works_from_a_different_event_loop() -> None:
    """main() closes the clients on a new loop after mcp.run() returns."""
    box = DecodeSandbox(_LIMITS)

    async def _decode_once() -> int | None:
        await _decode(box, _qasm(2))
        return box.worker_pid

    pid = asyncio.run(_decode_once())
    assert pid is not None

    asyncio.run(box.aclose())

    assert box.worker_pid is None
    _wait_until_gone(pid)
    gc.collect()  # let the warnings fire here, inside this test's filter


class TestCommand:
    def test_the_command_carries_the_servers_path_and_the_cpu_limit(self) -> None:
        command = worker_command(5)

        assert command[:4] == [sys.executable, "-I", "-c", module._BOOTSTRAP]
        assert command[5:] == [module._WORKER_MODULE, "5"]
        path = json.loads(command[4])
        assert path == worker_path()
        cwd = os.path.normpath(Path.cwd())
        assert "" not in path
        assert cwd not in path
        expected = [
            os.path.normpath(entry)
            for entry in sys.path
            if entry and Path(entry).is_absolute() and os.path.normpath(entry) != cwd
        ]
        assert all(entry in path for entry in expected)

    def test_empty_and_current_directory_entries_are_left_out(self, tmp_path: Path) -> None:
        cwd = str(tmp_path)
        entries = ["", ".", cwd, cwd + os.sep, "lib", "/opt/site", "/opt/site/"]

        assert worker_path(entries, cwd=cwd) == [
            str(tmp_path / "lib"),
            os.path.normpath("/opt/site"),
        ]

    def test_relative_entries_are_dropped_if_the_current_directory_is_gone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _gone() -> Path:
            raise FileNotFoundError

        monkeypatch.setattr(module.Path, "cwd", _gone)

        assert worker_path(["", "lib", "/opt/site"]) == [os.path.normpath("/opt/site")]


class _FakeProcess:
    """Enough of psutil.Process for the tree helpers. ``gone`` makes every call fail."""

    def __init__(
        self,
        rss: int,
        cpu: float,
        children: list[_FakeProcess] | None = None,
        *,
        gone: bool = False,
    ) -> None:
        self.rss, self.cpu, self.gone = rss, cpu, gone
        self._children = children or []
        self.killed: list[_FakeProcess] = []

    def _check(self) -> None:
        if self.gone:
            raise psutil.NoSuchProcess(0)

    def children(self, recursive: bool = False) -> list[_FakeProcess]:
        self._check()
        assert recursive
        result: list[_FakeProcess] = []
        for child in self._children:
            result.append(child)
            if not child.gone:
                result.extend(child.children(recursive=True))
        return result

    def oneshot(self) -> Any:
        import contextlib

        return contextlib.nullcontext()

    def memory_info(self) -> SimpleNamespace:
        self._check()
        return SimpleNamespace(rss=self.rss)

    def cpu_times(self) -> SimpleNamespace:
        self._check()
        return SimpleNamespace(user=self.cpu, system=0.0)

    def kill(self) -> None:
        _KILLED.append(self)
        self._check()


_KILLED: list[_FakeProcess] = []


@pytest.fixture
def killed() -> Iterator[list[_FakeProcess]]:
    _KILLED.clear()
    yield _KILLED
    _KILLED.clear()


class TestProcessTree:
    """The watchdog's view of a worker that is a launcher with the real interpreter as a child."""

    def _tree(self) -> tuple[_FakeProcess, _FakeProcess, _FakeProcess, _FakeProcess]:
        grandchild = _FakeProcess(rss=300, cpu=3.0)
        vanished = _FakeProcess(rss=10_000, cpu=100.0, gone=True)
        child = _FakeProcess(rss=200, cpu=2.0, children=[grandchild, vanished])
        root = _FakeProcess(rss=100, cpu=1.0, children=[child])
        return root, child, grandchild, vanished

    def test_usage_is_summed_over_the_tree_skipping_vanished_processes(self) -> None:
        root, *_ = self._tree()

        assert tree_usage(process_tree(root)) == (600, 6.0)  # type: ignore[arg-type]

    def test_usage_of_a_tree_that_is_all_gone_is_none(self) -> None:
        assert tree_usage([_FakeProcess(1, 1.0, gone=True)]) is None  # type: ignore[list-item]

    def test_a_root_whose_children_cannot_be_listed_is_its_own_tree(self) -> None:
        root = _FakeProcess(rss=1, cpu=1.0, gone=True)

        assert process_tree(root) == [root]  # type: ignore[arg-type]

    def test_kill_kills_the_descendants_then_the_root(self, killed: list[_FakeProcess]) -> None:
        root, child, grandchild, vanished = self._tree()

        kill_tree(root)  # type: ignore[arg-type]

        assert killed == [child, grandchild, vanished, root]

    def test_kill_can_leave_the_root(self, killed: list[_FakeProcess]) -> None:
        root, child, grandchild, vanished = self._tree()

        kill_tree(root, include_root=False)  # type: ignore[arg-type]

        assert killed == [child, grandchild, vanished]

    async def test_the_watchdog_counts_a_childs_memory(self) -> None:
        root = _FakeProcess(
            rss=10 * 2**20, cpu=0.0, children=[_FakeProcess(rss=600 * 2**20, cpu=0.0)]
        )
        box = DecodeSandbox(
            DecodeLimits(
                memory_bytes=512 * 2**20,
                cpu_seconds=60,
                timeout_seconds=5,
                poll_interval_seconds=0.001,
            )
        )
        box._watched = root  # type: ignore[assignment]

        reason = await box._watch(process_tree(root), 0.0)  # type: ignore[arg-type]

        assert reason == module.MEMORY_MESSAGE.format(mb=512)

    async def test_the_watchdog_counts_a_childs_cpu(self) -> None:
        root = _FakeProcess(rss=0, cpu=1.0, children=[_FakeProcess(rss=0, cpu=9.0)])
        box = DecodeSandbox(
            DecodeLimits(
                memory_bytes=None, cpu_seconds=5, timeout_seconds=5, poll_interval_seconds=0.001
            )
        )
        box._watched = root  # type: ignore[assignment]

        reason = await box._watch(process_tree(root), 1.0)  # type: ignore[arg-type]

        assert reason == module.CPU_MESSAGE.format(seconds=5)


class TestBadInput:
    async def test_deeply_nested_params_are_a_failure_not_an_exception(self) -> None:
        params: list[object] = []
        for _ in range(200_000):
            params = [params]
        box = DecodeSandbox(_LIMITS)

        outcome = await box.decode("sampler", params, include_drawing=False)

        assert not outcome.ok
        assert outcome.reason.startswith("the job's params could not be decoded")
        assert box.worker_pid is None  # refused before a worker started


@pytest.mark.slow
class TestBadAnswers:
    """A worker answer the parent cannot trust stops that worker, and the next call works."""

    async def _with_answer(
        self, sandbox: DecodeSandbox, monkeypatch: pytest.MonkeyPatch, answer: Any
    ) -> module.DecodeOutcome:
        assert (await _decode(sandbox, _qasm(2))).ok  # start a real worker
        pid = sandbox.worker_pid
        assert pid is not None

        async def _fake(frame: bytes) -> Any:
            return await answer()

        monkeypatch.setattr(sandbox, "_send_and_receive", _fake)
        outcome = await _decode(sandbox, _qasm(2))
        monkeypatch.undo()
        assert sandbox.worker_pid is None
        _wait_until_gone(pid)
        assert (await _decode(sandbox, _qasm(3))).ok
        return outcome

    async def test_an_oversized_answer_frame_is_rejected(
        self, sandbox: DecodeSandbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _decode(sandbox, _qasm(2))  # the ready frame is read under the normal cap
        monkeypatch.setattr(module, "MAX_RESPONSE_BYTES", 100)
        pid = sandbox.worker_pid

        outcome = await _decode(sandbox, _qasm(2))

        assert not outcome.ok
        assert outcome.reason.startswith(
            "The decoder stopped unexpectedly (it sent an answer that could not be read: frame of "
        )
        assert "over the limit of 100 bytes" in outcome.reason
        assert sandbox.worker_pid is None
        assert pid is not None
        _wait_until_gone(pid)
        monkeypatch.undo()
        assert (await _decode(sandbox, _qasm(3))).ok

    async def test_a_deeply_nested_answer_stops_the_worker(
        self, sandbox: DecodeSandbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _nested() -> Any:
            reader = asyncio.StreamReader()
            body = b"[" * 200_000 + b"]" * 200_000
            reader.feed_data(struct.pack("!I", len(body)) + body)
            return await module.read_frame(reader)

        outcome = await self._with_answer(sandbox, monkeypatch, _nested)

        assert outcome.reason.startswith(
            "The decoder stopped unexpectedly (it sent an answer that could not be read: "
        )

    async def test_an_unexpected_exception_stops_the_worker(
        self, sandbox: DecodeSandbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _boom() -> Any:
            raise RecursionError("too deep")

        outcome = await self._with_answer(sandbox, monkeypatch, _boom)

        assert outcome.reason == module.CRASH_MESSAGE.format(detail="RecursionError: too deep")

    async def test_ok_without_decoded_circuits_is_malformed(
        self, sandbox: DecodeSandbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _empty() -> Any:
            return {"ok": True, "decoded": None, "reason": None}

        outcome = await self._with_answer(sandbox, monkeypatch, _empty)

        assert outcome.reason == "the decoder sent a malformed answer"
