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
"""The payloads TODO.md listed as unbounded by the input checks, run through the sandbox.

Each would cost several GB or minutes of CPU in-process. Payloads the input checks still cannot
see must end in a clean "Decoding stopped" outcome from the sandbox. The rest are now refused by
an input check, and must fail fast.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import time
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Parameter
from qiskit_ibm_runtime.options_models import ExecutorOptions
from qiskit_ibm_runtime.quantum_program import QuantumProgram
from qiskit_ibm_runtime.quantum_program.params_converters import (
    QUANTUM_PROGRAM_PARAMS_CONVERTERS,
)

from qiskit_ibm_runtime_mcp_server.domains.decode_sandbox import DecodeLimits, DecodeSandbox


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


pytestmark = pytest.mark.slow

_LIMITS = DecodeLimits(memory_bytes=600 * 2**20, cpu_seconds=5, timeout_seconds=15)
_MAX_SECONDS = 40  # timeout plus worker startup, with margin


@pytest.fixture
async def sandbox() -> AsyncIterator[DecodeSandbox]:
    box = DecodeSandbox(_LIMITS)
    yield box
    await box.aclose()


def _sampler(*first: Any) -> dict[str, Any]:
    return {"version": 2, "pubs": [[value, None, 10] for value in first]}


def _qpy(circuits: list[QuantumCircuit], version: int) -> bytes:
    buffer = io.BytesIO()
    qpy.dump(circuits, buffer, version=version)
    return buffer.getvalue()


def _old_qpy_with_a_huge_second_circuit() -> bytes:
    """QPY v15 with two circuits. Only the first header is checked; the second declares 20M qubits."""
    one = _qpy([QuantumCircuit(2)], version=15)
    data = bytearray(_qpy([QuantumCircuit(2), QuantumCircuit(2)], version=15))
    second = len(one)  # v15 has no offset table: circuits follow the 20-byte header in order
    assert data[second + 5 : second + 9] == struct.pack("!I", 2)
    data[second + 5 : second + 9] = struct.pack("!I", 20_000_000)
    return bytes(data)


def _executor_with_an_old_shared_blob() -> dict[str, Any]:
    """Executor v2.0 params whose shared blob is the QPY v15 payload with a huge second circuit."""
    program = QuantumProgram(shots=10)
    for _ in range(2):
        program.append_circuit_item(QuantumCircuit(2))
    converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v2.0"]
    wire = json.loads(converter.encoder(program, ExecutorOptions()).model_dump_json(by_alias=True))
    blob = zlib.compress(_old_qpy_with_a_huge_second_circuit())
    wire["quantum_program"]["circuits"]["b64_data"] = base64.b64encode(blob).decode()
    wire["quantum_program"]["circuits"]["qpy_version"] = 15
    return wire


def _tensors(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        if isinstance(value.get("data"), str) and "dtype" in value:
            yield value
        for child in value.values():
            yield from _tensors(child)
    elif isinstance(value, list):
        for child in value:
            yield from _tensors(child)


def _executor_with_a_non_strict_tensor_bomb() -> dict[str, Any]:
    """Executor v2.0 params whose one tensor inflates to 1 GiB, in base64 that strict decoding rejects."""
    circuit = QuantumCircuit(1)
    circuit.rx(Parameter("a"), 0)
    circuit.measure_all()
    program = QuantumProgram(shots=10)
    program.append_circuit_item(circuit, circuit_arguments=np.zeros((5, 1)))
    converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v2.0"]
    wire = json.loads(converter.encoder(program, ExecutorOptions()).model_dump_json(by_alias=True))
    compressor = zlib.compressobj(9)
    chunk = b"\0" * 2**20
    bomb = b"".join(compressor.compress(chunk) for _ in range(1024)) + compressor.flush()
    encoded = base64.b64encode(bomb).decode()
    tensor = next(_tensors(wire["quantum_program"]))
    # A character outside the alphabet: strict decoding fails, lenient decoding drops it.
    tensor["data"] = encoded[:4] + "!" + encoded[4:]
    return wire


def _nested_gates(depth: int = 40) -> str:
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', "gate g0 a { x a; }"]
    lines += [f"gate g{i} a {{ g{i - 1} a; g{i - 1} a; }}" for i in range(1, depth)]
    lines += ["qubit[1] q;", f"g{depth - 1} q[0];"]
    return "\n".join(lines) + "\n"


_SANDBOX_ONLY = {
    "qasm_nested_gate_definitions": ("sampler", _sampler(_nested_gates())),
    "executor_old_qpy_shared_blob": ("executor", _executor_with_an_old_shared_blob()),
}

_INPUT_CHECKED = {
    "qasm_underscored_register_size": (
        "sampler",
        _sampler("OPENQASM 3.0;\nqubit[20_000_000] q;\n"),
    ),
    "qasm_many_bare_qubits": (
        "sampler",
        _sampler("OPENQASM 3.0;\n" + "".join(f"qubit r{i};\n" for i in range(20_000))),
    ),
    "old_qpy_pub_with_several_circuits": (
        "sampler",
        _sampler(
            {
                "__type__": "QuantumCircuit",
                "__value__": base64.b64encode(
                    zlib.compress(_old_qpy_with_a_huge_second_circuit())
                ).decode(),
            }
        ),
    ),
    "executor_tensor_non_strict_base64": ("executor", _executor_with_a_non_strict_tensor_bomb()),
}


@pytest.mark.parametrize("name", sorted(_SANDBOX_ONLY))
async def test_payloads_past_the_input_checks_are_stopped(
    sandbox: DecodeSandbox, name: str
) -> None:
    program_id, params = _SANDBOX_ONLY[name]
    reason = await _failure(sandbox, program_id, params)
    assert reason.startswith("Decoding stopped: "), reason


@pytest.mark.parametrize("name", sorted(_INPUT_CHECKED))
async def test_payloads_the_input_checks_see_fail_fast(sandbox: DecodeSandbox, name: str) -> None:
    program_id, params = _INPUT_CHECKED[name]
    reason = await _failure(sandbox, program_id, params)
    assert "InputLimitError" in reason, reason


async def _failure(sandbox: DecodeSandbox, program_id: str, params: Any) -> str:
    """Decode ``params`` and return why it failed: the job's reason, else the circuit's error."""
    start = time.monotonic()
    outcome = await sandbox.decode(program_id, params, include_drawing=False)

    assert time.monotonic() - start < _MAX_SECONDS
    if not outcome.ok:
        return str(outcome.reason)
    error = outcome.decoded["circuits"][0]["decode_error"]
    assert error, outcome.decoded
    return str(error)
