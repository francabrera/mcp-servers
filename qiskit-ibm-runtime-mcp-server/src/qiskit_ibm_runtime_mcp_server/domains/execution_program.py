"""Build an Executor ``QuantumProgram`` from OpenQASM 3 circuits.

Used by ``executor_estimate`` and ``executor_run``. Everything here is offline: it reads the
backend's target to transpile, and sends nothing.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from qiskit import qasm3
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.quantum_program import QuantumProgram
from samplomatic import build
from samplomatic.transpiler import generate_boxing_pass_manager

from qiskit_ibm_runtime_mcp_server.ibm_runtime import InvalidPathValueError, validate_instance_crn


if TYPE_CHECKING:
    from qiskit.circuit import QuantumCircuit
    from qiskit.providers import BackendV2

MAX_CIRCUITS = 20
MAX_QASM_CHARS = 200_000
MAX_RANDOMIZATIONS = 1_024
MAX_EXECUTION_TIME_LIMIT = 3_600
DEFAULT_SHOTS = 4_096
DEFAULT_RANDOMIZATIONS = 32
DEFAULT_OPTIMIZATION_LEVEL = 2
DEFAULT_MAX_EXECUTION_TIME = 300
DEFAULT_MAX_TOTAL_SHOTS = 10_000_000
# A fixed seed, so the same request always transpiles to the same program.
TRANSPILER_SEED = 1234
MCP_JOB_TAG = "mcp"
_MESSAGE_CHARS = 300


class ExecutionInputError(Exception):
    """A request refused before anything is sent to the service."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message[:_MESSAGE_CHARS]

    def content(self) -> dict[str, str]:
        """The tool's error answer."""
        return {"error": self.code, "message": self.message}


@dataclass
class ExecutorRequest:
    """What the agent asked to run. Field defaults are the tools' defaults."""

    circuits: list[str]
    backend: str
    instance_crn: str | None = None
    shots: int = DEFAULT_SHOTS
    parameter_values: list[list[list[float]]] | None = None
    twirl_gates: bool = False
    twirl_measures: bool = False
    randomizations: int = DEFAULT_RANDOMIZATIONS
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL
    initial_layout: list[int] | None = None
    max_execution_time: int = DEFAULT_MAX_EXECUTION_TIME

    @property
    def twirled(self) -> bool:
        """Whether any twirling is on."""
        return self.twirl_gates or self.twirl_measures


@dataclass
class PreparedProgram:
    """A program ready to submit, the summary the user confirms, and its fingerprint."""

    program: QuantumProgram
    summary: dict[str, Any]
    fingerprint: str


def _invalid(message: str) -> ExecutionInputError:
    return ExecutionInputError("invalid_arguments", message)


def check_request(request: ExecutorRequest) -> None:
    """Refuse a request whose arguments are out of range. Needs no backend, so it runs first."""
    if request.instance_crn:
        try:
            validate_instance_crn(request.instance_crn)
        except InvalidPathValueError as error:
            raise _invalid(error.body["message"]) from error
    count = len(request.circuits)
    if not 1 <= count <= MAX_CIRCUITS:
        raise _invalid(f"Pass 1 to {MAX_CIRCUITS} circuits; got {count}.")
    for index, text in enumerate(request.circuits):
        if len(text) > MAX_QASM_CHARS:
            raise ExecutionInputError(
                "too_large",
                f"Circuit {index} has {len(text):,} characters; the limit is {MAX_QASM_CHARS:,}.",
            )
    if request.shots < 1:
        raise _invalid("shots must be at least 1.")
    if request.twirled and not 1 <= request.randomizations <= MAX_RANDOMIZATIONS:
        raise _invalid(f"randomizations must be 1 to {MAX_RANDOMIZATIONS}.")
    if not 0 <= request.optimization_level <= 3:
        raise _invalid("optimization_level must be 0, 1, 2, or 3.")
    if not 1 <= request.max_execution_time <= MAX_EXECUTION_TIME_LIMIT:
        raise _invalid(f"max_execution_time must be 1 to {MAX_EXECUTION_TIME_LIMIT} seconds.")
    if request.parameter_values is not None and len(request.parameter_values) != count:
        raise _invalid(
            "parameter_values needs one entry per circuit, an empty list for a circuit without "
            f"parameters; got {len(request.parameter_values)} for {count} circuits."
        )


def _parse(index: int, text: str) -> QuantumCircuit:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            circuit = qasm3.loads(text)
    except Exception as error:
        raise ExecutionInputError("invalid_qasm", f"Circuit {index}: {error}") from error
    if circuit.num_clbits == 0:
        raise _invalid(f"Circuit {index} measures nothing; measure into classical bits.")
    return circuit


def _parameter_sets(
    request: ExecutorRequest, index: int, circuit: QuantumCircuit
) -> np.ndarray | None:
    names = [parameter.name for parameter in circuit.parameters]
    sets = request.parameter_values[index] if request.parameter_values else []
    if not names:
        if sets:
            raise _invalid(f"Circuit {index} has no parameters, but parameter_values has values.")
        return None
    if not sets:
        raise _invalid(
            f"Circuit {index} has parameters {names}; pass parameter_values[{index}] as lists "
            f"of {len(names)} values, in that order."
        )
    if any(len(values) != len(names) for values in sets):
        raise _invalid(f"Each set in parameter_values[{index}] needs {len(names)} values {names}.")
    return np.asarray(sets, dtype=float)


def _active_qubits(circuit: QuantumCircuit) -> int:
    used = {
        circuit.find_bit(qubit).index
        for instruction in circuit.data
        if instruction.operation.name != "barrier"
        for qubit in instruction.qubits
    }
    return len(used)


def _transpile(
    request: ExecutorRequest, index: int, circuit: QuantumCircuit, backend: BackendV2
) -> QuantumCircuit:
    if request.initial_layout is not None and len(request.initial_layout) != circuit.num_qubits:
        raise _invalid(
            f"initial_layout has {len(request.initial_layout)} qubits; circuit {index} uses "
            f"{circuit.num_qubits}."
        )
    manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=request.optimization_level,
        initial_layout=request.initial_layout,
        seed_transpiler=TRANSPILER_SEED,
    )
    if request.twirled:
        manager.post_scheduling = generate_boxing_pass_manager(
            enable_gates=request.twirl_gates, enable_measures=request.twirl_measures
        )
    try:
        return manager.run(circuit)
    except Exception as error:
        raise _invalid(
            f"Circuit {index} could not be transpiled for {request.backend}: {error}"
        ) from error


def _append_item(
    program: QuantumProgram,
    request: ExecutorRequest,
    index: int,
    isa: QuantumCircuit,
    kept: np.ndarray | None,
) -> None:
    try:
        if request.twirled:
            template, samplex = build(isa)
            if kept is not None and kept.shape[1] > 0:
                program.append_samplex_item(
                    template,
                    samplex=samplex,
                    samplex_arguments={"parameter_values": kept},
                    shape=(request.randomizations, kept.shape[0]),
                )
            else:
                program.append_samplex_item(
                    template, samplex=samplex, shape=(request.randomizations,)
                )
        else:
            program.append_circuit_item(isa, circuit_arguments=kept)
    except Exception as error:
        raise _invalid(
            f"Circuit {index} could not be prepared for the Executor: {error}"
        ) from error


def request_fingerprint(request: ExecutorRequest, instance_crn: str) -> str:
    """A SHA-256 over the normalized request and the instance it runs on."""
    payload = {**asdict(request), "instance_crn": instance_crn}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare_program(
    request: ExecutorRequest,
    backend: BackendV2,
    *,
    instance_crn: str,
    max_total_shots: int,
) -> PreparedProgram:
    """Check the request, transpile its circuits for ``backend``, and build the program.

    Raises:
        ExecutionInputError: If the request is refused. Nothing is sent in any case.
    """
    check_request(request)
    program = QuantumProgram(shots=request.shots)
    active: list[int] = []
    for index, text in enumerate(request.circuits):
        circuit = _parse(index, text)
        if circuit.num_qubits > backend.num_qubits:
            raise ExecutionInputError(
                "too_many_qubits",
                f"Circuit {index} uses {circuit.num_qubits} qubits; {request.backend} has "
                f"{backend.num_qubits}.",
            )
        values = _parameter_sets(request, index, circuit)
        names = [parameter.name for parameter in circuit.parameters]
        isa = _transpile(request, index, circuit, backend)
        active.append(_active_qubits(isa))
        kept = None
        if values is not None:
            kept = values[:, [names.index(parameter.name) for parameter in isa.parameters]]
        _append_item(program, request, index, isa, kept)
    configurations = sum(math.prod(item.shape) or 1 for item in program.items)
    total_shots = configurations * request.shots
    if total_shots > max_total_shots:
        raise ExecutionInputError(
            "too_large",
            f"{configurations:,} configurations x {request.shots:,} shots = {total_shots:,} "
            f"shots; the limit is {max_total_shots:,}.",
        )
    summary = {
        "backend": request.backend,
        "instance_crn": instance_crn,
        "circuits": len(request.circuits),
        "active_qubits": active,
        "shots": request.shots,
        "twirl_gates": request.twirl_gates,
        "twirl_measures": request.twirl_measures,
        "randomizations": request.randomizations if request.twirled else None,
        "configurations": configurations,
        "total_shots": total_shots,
        "max_execution_time": request.max_execution_time,
    }
    return PreparedProgram(program, summary, request_fingerprint(request, instance_crn))
