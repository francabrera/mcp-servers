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
"""Run circuit decoding in a child process with memory, CPU and time limits.

A job's params are untrusted, and a payload under 1 KB can cost several GB or minutes of CPU. The
sandbox keeps one warm worker process (``_decode_worker``), sends it one request at a time, and
kills it if it goes over a limit. A new worker starts on the next call. Every failure is returned as
``DecodeOutcome(ok=False, reason=...)``. A decode that leaves the worker above half the memory cap
also replaces it.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import psutil

from qiskit_ibm_runtime_mcp_server.domains.decode_job_results import DecodeOutcome
from qiskit_ibm_runtime_mcp_server.domains.decode_protocol import (
    MAX_RESPONSE_BYTES,
    FrameError,
    encode_frame,
    read_frame,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_WORKER_MODULE = "qiskit_ibm_runtime_mcp_server.domains._decode_worker"
# Run with ``python -I -c``: argv is [path as JSON, module, cpu_seconds]. ``-I`` keeps the current
# directory and ``PYTHON*`` variables out of ``sys.path``; the server's own import path is passed
# explicitly instead, so PYTHONPATH and user-site installs still import in the worker.
_BOOTSTRAP = (
    "import json, runpy, sys\n"
    "sys.path[:] = json.loads(sys.argv[1])\n"
    "module = sys.argv[2]\n"
    "sys.argv = [module, *sys.argv[3:]]\n"
    "runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
)
_WORKER_ENV_NAMES = frozenset(
    {"PATH", "HOME", "TMPDIR", "TMP", "TEMP", "LANG", "SYSTEMROOT", "WINDIR"}
)
_EXIT_WAIT_SECONDS = 5.0
# How often the watchdog re-lists the worker's descendants. Listing them scans every process
# (about 5 ms on a laptop), so it is not done on every 25 ms poll.
_TREE_REFRESH_SECONDS = 1.0

TIMEOUT_MESSAGE = (
    "Decoding stopped: it took longer than {seconds:g} s (the limit is set by "
    "IBM_QUANTUM_MCP_DECODE_TIMEOUT_SECONDS)."
)
MEMORY_MESSAGE = (
    "Decoding stopped: the circuits needed more than {mb:,} MB of memory (the limit is set by "
    "IBM_QUANTUM_MCP_DECODE_MEMORY_MB)."
)
CPU_MESSAGE = (
    "Decoding stopped: the circuits needed more than {seconds:g} s of CPU time (the limit is set "
    "by IBM_QUANTUM_MCP_DECODE_CPU_SECONDS)."
)
CRASH_MESSAGE = "The decoder stopped unexpectedly ({detail})."
STARTUP_MESSAGE = "The decoder could not start: {detail}"


@dataclass(frozen=True)
class DecodeLimits:
    """Limits for one decode. ``memory_bytes=None`` turns the memory cap off."""

    memory_bytes: int | None
    cpu_seconds: float
    timeout_seconds: float
    # Replace the worker after a decode that leaves it above this. None means half the memory cap.
    recycle_bytes: int | None = None
    startup_timeout_seconds: float = 60.0
    poll_interval_seconds: float = 0.025


class CircuitDecoder(Protocol):
    """Something that decodes a job's circuits, such as :class:`DecodeSandbox`."""

    async def decode(
        self, program_id: str | None, params: Any, *, include_drawing: bool
    ) -> DecodeOutcome: ...


def worker_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The worker's environment: only variables it needs, so it holds no credentials."""
    source = os.environ if environ is None else environ
    return {
        name: value
        for name, value in source.items()
        if name in _WORKER_ENV_NAMES or name.startswith("LC_")
    }


def worker_path(path: Sequence[str] | None = None, cwd: str | None = None) -> list[str]:
    """The import path to give the worker: ``path`` (default ``sys.path``) as absolute entries.

    Empty entries and the current directory are left out, so files there cannot shadow modules.
    """
    try:
        base: Path | None = Path.cwd() if cwd is None else Path(cwd).absolute()
    except OSError:  # the current directory was deleted
        base = None
    here = os.path.normcase(os.path.normpath(base)) if base is not None else None
    result: list[str] = []
    for entry in sys.path if path is None else path:
        if not entry:
            continue
        candidate = Path(entry)
        if not candidate.is_absolute():
            if base is None:
                continue
            candidate = base / candidate  # resolved as the server sees it
        absolute = os.path.normpath(candidate)
        if os.path.normcase(absolute) != here and absolute not in result:
            result.append(absolute)
    return result


def worker_command(cpu_seconds: float, path: Sequence[str] | None = None) -> list[str]:
    """The worker's command line."""
    return [
        sys.executable,
        "-I",
        "-c",
        _BOOTSTRAP,
        json.dumps(worker_path(path)),
        _WORKER_MODULE,
        repr(cpu_seconds),
    ]


def process_tree(root: psutil.Process) -> list[psutil.Process]:
    """``root`` and its descendants.

    On Windows in a venv, ``sys.executable`` can be a launcher that runs the real interpreter as a
    child, so the worker's memory and CPU are in its descendants. On POSIX there are none.
    """
    try:
        return [root, *root.children(recursive=True)]
    except psutil.Error:  # root is gone, or a child vanished while listing
        return [root]


def tree_usage(processes: Sequence[psutil.Process]) -> tuple[int, float] | None:
    """Total RSS and CPU seconds of ``processes``, skipping any that are gone or unreadable.

    ``None`` if none could be read.
    """
    rss = 0
    cpu = 0.0
    read_any = False
    for process in processes:
        try:
            with process.oneshot():
                process_rss = process.memory_info().rss
                times = process.cpu_times()
        except psutil.Error:  # NoSuchProcess, AccessDenied, ZombieProcess
            continue
        rss += process_rss
        cpu += times.user + times.system
        read_any = True
    return (rss, cpu) if read_any else None


def kill_tree(root: psutil.Process, *, include_root: bool = True) -> None:
    """Kill ``root``'s descendants, then ``root`` itself unless ``include_root`` is false."""
    descendants = process_tree(root)[1:]
    for process in [*descendants, root] if include_root else descendants:
        with contextlib.suppress(psutil.Error):
            process.kill()


class _StartupError(Exception):
    pass


class DecodeSandbox:
    """One warm decode worker, used one request at a time."""

    def __init__(self, limits: DecodeLimits) -> None:
        self._limits = limits
        self._lock = asyncio.Lock()
        self._process: asyncio.subprocess.Process | None = None
        self._watched: psutil.Process | None = None
        self._atexit_registered = False

    @property
    def worker_pid(self) -> int | None:
        """The running worker's pid, or ``None`` if there is none."""
        return self._process.pid if self._process is not None else None

    async def decode(
        self, program_id: str | None, params: Any, *, include_drawing: bool
    ) -> DecodeOutcome:
        """Decode a job's circuits in the worker. Never raises for a payload problem."""
        try:
            frame = encode_frame(
                {"program_id": program_id, "params": params, "include_drawing": include_drawing}
            )
        except FrameError as error:
            return DecodeOutcome(ok=False, reason=f"the job's params could not be decoded: {error}")
        async with self._lock:
            try:
                await self._ensure_started()
            except _StartupError as error:
                return DecodeOutcome(ok=False, reason=STARTUP_MESSAGE.format(detail=error))
            return await self._exchange(frame)

    async def aclose(self) -> None:
        """Stop the worker, if one is running."""
        await self._kill()

    def kill_now(self) -> None:
        """Stop the worker without awaiting it, for ``atexit`` and cancellation."""
        watched, process = self._watched, self._process
        self._watched = self._process = None
        if watched is not None:
            kill_tree(watched)
        elif process is not None:
            # No psutil handle: fall back to the asyncio process (the loop may already be closed).
            with contextlib.suppress(ProcessLookupError, RuntimeError):
                process.kill()

    def _worker_alive(self) -> bool:
        if self._process is None or self._process.returncode is not None or self._watched is None:
            return False
        try:
            return self._watched.status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False

    async def _ensure_started(self) -> None:
        if self._worker_alive():
            return
        await self._kill()
        try:
            process = await asyncio.create_subprocess_exec(
                *worker_command(self._limits.cpu_seconds),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                env=worker_environment(),
            )
        except OSError as error:
            raise _StartupError(str(error)) from error
        self._process = process
        if not self._atexit_registered:
            atexit.register(self.kill_now)
            self._atexit_registered = True
        try:
            self._watched = psutil.Process(process.pid)
        except psutil.Error as error:  # without the watchdog there would be no memory cap
            await self._kill()
            raise _StartupError(f"its memory and CPU could not be watched ({error})") from error
        assert process.stdout is not None
        try:
            ready = await asyncio.wait_for(
                read_frame(process.stdout, max_bytes=MAX_RESPONSE_BYTES),
                self._limits.startup_timeout_seconds,
            )
        except TimeoutError as error:
            await self._kill()
            raise _StartupError(
                f"it was not ready after {self._limits.startup_timeout_seconds:g} s"
            ) from error
        except (asyncio.IncompleteReadError, FrameError) as error:
            code = await self._kill()
            raise _StartupError(f"the worker exited ({_describe_exit(code)})") from error
        except Exception as error:  # a backstop: never keep a worker whose state is unknown
            await self._kill()
            raise _StartupError(f"{type(error).__name__}: {error}") from error
        except BaseException:  # cancelled while starting: the ready frame is never consumed
            self.kill_now()
            raise
        if ready != {"ready": True}:
            await self._kill()
            raise _StartupError("the worker sent an unexpected first message")

    async def _send_and_receive(self, frame: bytes) -> Any:
        process = self._process
        assert process is not None and process.stdin is not None and process.stdout is not None
        process.stdin.write(frame)
        await process.stdin.drain()
        return await read_frame(process.stdout, max_bytes=MAX_RESPONSE_BYTES)

    async def _watch(self, tree: list[psutil.Process], cpu_at_start: float) -> str:
        """Return a reason when the worker goes over a limit. Runs until cancelled otherwise.

        Memory and CPU are summed over the worker and its descendants (``tree``), re-listed every
        ``_TREE_REFRESH_SECONDS``.
        """
        limits = self._limits
        loop = asyncio.get_running_loop()
        deadline = loop.time() + limits.timeout_seconds
        next_refresh = loop.time() + _TREE_REFRESH_SECONDS
        while True:
            await asyncio.sleep(limits.poll_interval_seconds)
            watched = self._watched
            if watched is not None:
                if loop.time() >= next_refresh:
                    tree = process_tree(watched)
                    next_refresh = loop.time() + _TREE_REFRESH_SECONDS
                usage = tree_usage(tree)
                # None: the worker is gone; the read side reports how it ended.
                if usage is not None:
                    rss, cpu = usage
                    if limits.memory_bytes is not None and rss > limits.memory_bytes:
                        return MEMORY_MESSAGE.format(mb=limits.memory_bytes // 2**20)
                    if cpu - cpu_at_start > limits.cpu_seconds:
                        return CPU_MESSAGE.format(seconds=limits.cpu_seconds)
            if loop.time() > deadline:
                return TIMEOUT_MESSAGE.format(seconds=limits.timeout_seconds)

    async def _exchange(self, frame: bytes) -> DecodeOutcome:
        tree = process_tree(self._watched) if self._watched is not None else []
        usage = tree_usage(tree)
        cpu_at_start = usage[1] if usage is not None else 0.0
        io_task = asyncio.ensure_future(self._send_and_receive(frame))
        watch_task = asyncio.ensure_future(self._watch(tree, cpu_at_start))
        try:
            done, _ = await asyncio.wait({io_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:  # cancelled mid-request: the worker's answer would be stale
            io_task.cancel()
            watch_task.cancel()
            self.kill_now()
            raise
        watch_task.cancel()
        if io_task not in done:
            io_task.cancel()
            await self._kill()
            return DecodeOutcome(ok=False, reason=watch_task.result())
        try:
            response = io_task.result()
        except (asyncio.IncompleteReadError, ConnectionError):
            code = await self._kill()
            return DecodeOutcome(ok=False, reason=_crash_reason(code, self._limits))
        except FrameError as error:  # an oversized or unreadable answer: the stream is out of sync
            await self._kill()
            detail = f"it sent an answer that could not be read: {error}"
            return DecodeOutcome(ok=False, reason=CRASH_MESSAGE.format(detail=detail))
        except Exception as error:  # a backstop, so the worker never stays up in an unknown state
            await self._kill()
            detail = f"{type(error).__name__}: {error}"
            return DecodeOutcome(ok=False, reason=CRASH_MESSAGE.format(detail=detail))
        if not _well_formed(response):
            await self._kill()
            return DecodeOutcome(ok=False, reason="the decoder sent a malformed answer")
        outcome = DecodeOutcome(
            ok=response["ok"], decoded=response["decoded"], reason=response["reason"]
        )
        await self._recycle_if_large()
        return outcome

    async def _recycle_if_large(self) -> None:
        """Replace the worker if a decode left it holding much memory."""
        limits = self._limits
        threshold = limits.recycle_bytes
        if threshold is None and limits.memory_bytes is not None:
            threshold = limits.memory_bytes // 2
        if threshold is None or self._watched is None:
            return
        usage = tree_usage(process_tree(self._watched))
        if usage is not None and usage[0] > threshold:
            await self._kill()

    async def _kill(self) -> int | None:
        """Stop the worker and its descendants, and return its exit code, if it had one."""
        process, watched = self._process, self._watched
        self._process = self._watched = None
        if watched is not None:
            kill_tree(watched, include_root=False)
        if process is None:
            return None
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        try:
            return await asyncio.wait_for(process.wait(), _EXIT_WAIT_SECONDS)
        except (TimeoutError, RuntimeError):
            # RuntimeError: the process was started on another (or a closed) event loop, as when
            # main() closes the clients on a fresh loop. The kill was already sent above.
            return None


def _well_formed(response: Any) -> bool:
    """Whether ``response`` is a valid answer. An ``ok`` answer must carry a ``decoded`` object."""
    if not isinstance(response, dict):
        return False
    ok, decoded, reason = response.get("ok"), response.get("decoded"), response.get("reason")
    if not isinstance(ok, bool) or not isinstance(reason, (str, type(None))):
        return False
    return isinstance(decoded, dict) if ok else isinstance(decoded, (dict, type(None)))


def _describe_exit(code: int | None) -> str:
    if code is None:
        return "no exit code"
    if code < 0:
        try:
            return f"signal {signal.Signals(-code).name}"
        except ValueError:
            return f"signal {-code}"
    return f"exit code {code}"


def _crash_reason(code: int | None, limits: DecodeLimits) -> str:
    sigxcpu = getattr(signal, "SIGXCPU", None)
    if sigxcpu is not None and code == -sigxcpu:
        return CPU_MESSAGE.format(seconds=limits.cpu_seconds)
    return CRASH_MESSAGE.format(detail=_describe_exit(code))
