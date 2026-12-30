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
"""Decode the circuits a job was submitted with, from the job's ``params``.

Where a circuit lives, and how it is encoded, depends on the program and the schema version:

* Executor v0.1 and v0.2: ``quantum_program.items[i].circuit`` (QPY, base64, uncompressed).
* Executor v1.0 and v1.1: one shared ``quantum_program.circuits`` blob (QPY, uncompressed).
* Executor v2.0: the same shared blob, as zlib-compressed QPY or as OpenQASM3 text.
* Sampler and Estimator V2: ``pubs[i][0]``, as ``{"__type__": "QuantumCircuit", "__value__": ...}``
  (zlib-compressed QPY) or as a QASM string.

Decoding a QPY payload calls ``qiskit.qpy.load`` directly, with the samplomatic annotation
factories, instead of ``qiskit_ibm_runtime.json.RuntimeDecoder``. ``RuntimeDecoder`` is documented
as safe only for trusted input, its QPY loader has no annotation factories, and it emits warnings.

A job's params are untrusted input, and a tiny payload can declare millions of qubits or inflate
to gigabytes. Every input is bounded before it is decoded: encoded strings by length, zlib streams
by decompressed size, and QPY headers and QASM register declarations by qubit count.
"""

from __future__ import annotations

import base64
import io
import math
import re
import struct
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np
from ibm_quantum_schemas.common.annotation_serializer import OpenQASM3AnnotationSerializer
from ibm_quantum_schemas.common.qpy import ANNOTATION_FACTORIES
from pydantic import ValidationError
from qiskit import QuantumCircuit, qasm3, qpy
from qiskit.circuit import Gate
from qiskit.circuit.classical import types
from qiskit.converters import circuit_to_dag
from qiskit_ibm_runtime import __version__ as runtime_version
from qiskit_ibm_runtime.quantum_program.params_converters import (
    QUANTUM_PROGRAM_PARAMS_CONVERTERS,
)

from qiskit_ibm_runtime_mcp_server.domains.decode_job_results import DecodeOutcome


if TYPE_CHECKING:
    from collections.abc import Callable


_MAX_TEXT_CHARS = 20_000
_MAX_TOTAL_TEXT_CHARS = 200_000
_MAX_DRAWING_OPS = 2_000
# No device has more than a few hundred qubits; 1,000 leaves room for growth.
_MAX_QUBITS = 1_000
_MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024
_MAX_ENCODED_CHARS = 64 * 1024 * 1024
_SUPPORTED_PROGRAMS = ("sampler", "estimator", "executor")
# A full-width barrier, or dynamical-decoupling delays, would otherwise make every qubit look
# active.
_IGNORED_FOR_ACTIVITY = ["barrier", "delay"]
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
# QPY 10+ starts with a 19-byte file header (magic, version, qiskit version, num_programs,
# encoding) and a 1-byte type key. QPY 16+ then has one 8-byte offset per circuit. Each circuit
# header starts with name_size (H), global_phase_type (c), global_phase_size (H), num_qubits (I)
# and num_clbits (I), so the counts are 5 and 9 bytes after the circuit's start.
_QPY_NUM_PROGRAMS = struct.Struct("!Q")
_QPY_FIRST_CIRCUIT = 20
_QPY_COUNTS = struct.Struct("!II")
_QPY_COUNTS_OFFSET = 5
# Register declarations: OpenQASM 3 ``qubit[N] q;`` / ``bit[N] c;`` (or bare ``qubit q;`` /
# ``bit c;``, one each) and OpenQASM 2 ``qreg q[N];`` / ``creg c[N];``. Physical qubits are ``$N``.
_QASM_QUBIT_DECL = re.compile(
    r"\bqubit\s*\[([^\]]*)\]|\bqreg\s+\w+\s*\[([^\]]*)\]|\bqubit\s+()[A-Za-z_]"
)
_QASM_BIT_DECL = re.compile(r"\bbit\s*\[([^\]]*)\]|\bcreg\s+\w+\s*\[([^\]]*)\]|\bbit\s+()[A-Za-z_]")
_QASM_PHYSICAL = re.compile(r"\$(\d+)")
# OpenQASM 3 integer literals: decimal, hex, octal or binary, with ``_`` between digits. A size
# may combine them with arithmetic; anything else (a name, a float) is not checked and refused.
_QASM_INTEGER = r"0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+|\d[\d_]*"
_QASM_SIZE = re.compile(rf"(?:\s+|[-+*/%()]|(?:{_QASM_INTEGER})(?![\w.]))*")
_INTEGER = re.compile(_QASM_INTEGER)


def _describe_error(error: BaseException) -> str:
    """Turn a decode exception into one readable line.

    QPY parse errors carry terminal escape codes and a multi-line backtrace. A QPY version newer
    than the installed qiskit gets an upgrade hint, whether qiskit reports it or, for the
    executor v1.0 to v2.0 shared blob, the schema model rejects the ``qpy_version`` field.
    """
    text = " ".join(_ANSI_ESCAPE.sub("", str(error)).split())
    # v1.x rejects the field ("qpy_version Input should be less than or equal to 17"); v2.0
    # cross-checks it ("The qpy_version is 99 but the encoded QPY version is 17").
    newer_qpy = "QPY format version" in text or (
        isinstance(error, ValidationError)
        and ("qpy_version" in text or "QPY version" in text)
        and ("less than or equal" in text or "encoded QPY version" in text)
    )
    if newer_qpy:
        return (
            f"QPY version not supported by the installed qiskit (supports up to {qpy.QPY_VERSION}); "
            f"upgrade qiskit or qiskit-ibm-runtime: {text[:300]}"
        )
    return f"{type(error).__name__}: {text[:300]}"


# A run of more than this many ``input`` declarations is collapsed into one comment.
_MAX_INPUT_LINES = 10
_INPUT_LINE = re.compile(r"^input (\S+(?: \S+)*) (\w+);$")


def _collapse_inputs(text: str) -> tuple[str, int]:
    """Replace each long run of ``input <type> <name>;`` lines with one comment.

    A parameterised ISA circuit can declare thousands of inputs, which would fill the text budget
    before any gate. Returns the text and the number of declarations collapsed.
    """
    out: list[str] = []
    run: list[re.Match[str]] = []
    collapsed = 0

    def flush() -> None:
        nonlocal collapsed
        if len(run) > _MAX_INPUT_LINES:
            kinds = ", ".join(sorted({match.group(1) for match in run}))
            out.append(
                f"// {len(run)} input declarations ({kinds}), {run[0].group(2)} to "
                f"{run[-1].group(2)}, left out"
            )
            collapsed += len(run)
        else:
            out.extend(match.group(0) for match in run)
        run.clear()

    for line in text.split("\n"):
        match = _INPUT_LINE.match(line)
        if match is not None:
            run.append(match)
            continue
        flush()
        out.append(line)
    flush()
    return "\n".join(out), collapsed


def _truncate(text: str) -> tuple[str, bool]:
    if len(text) <= _MAX_TEXT_CHARS:
        return text, False
    return text[:_MAX_TEXT_CHARS], True


class InputLimitError(ValueError):
    """An input is over one of this module's size limits."""


def _check_encoded(text: str) -> None:
    """Refuse a base64 or QASM string that is too long to decode."""
    if len(text) > _MAX_ENCODED_CHARS:
        raise InputLimitError(
            f"encoded input of {len(text)} characters is over the limit of "
            f"{_MAX_ENCODED_CHARS} characters"
        )


def _check_width(kind: str, count: int) -> None:
    if count > _MAX_QUBITS:
        raise InputLimitError(f"circuit declares {count} {kind}, over the limit of {_MAX_QUBITS}")


def _decompress(data: bytes) -> bytes:
    """Inflate a zlib stream, refusing one that inflates past ``_MAX_DECOMPRESSED_BYTES``."""
    decompressor = zlib.decompressobj()
    out = decompressor.decompress(data, _MAX_DECOMPRESSED_BYTES)
    if decompressor.unconsumed_tail or (
        not decompressor.eof and len(out) >= _MAX_DECOMPRESSED_BYTES
    ):
        raise InputLimitError(
            f"compressed data inflates past the limit of {_MAX_DECOMPRESSED_BYTES} bytes"
        )
    if not decompressor.eof:
        raise ValueError("incomplete or truncated zlib stream")
    return out


def _check_qpy_header(data: bytes) -> None:
    """Refuse QPY whose circuit headers declare more qubits or clbits than ``_MAX_QUBITS``.

    Reads only the headers, before ``qpy.load`` allocates anything. Older or unreadable headers
    are left to ``qpy.load``, and the loaded circuit is checked again afterwards.
    """
    if len(data) < _QPY_FIRST_CIRCUIT or data[:6] != b"QISKIT" or data[6] < 10:
        return
    if data[6] >= 16:
        (num_programs,) = _QPY_NUM_PROGRAMS.unpack_from(data, 10)
        table_size = min(num_programs, (len(data) - _QPY_FIRST_CIRCUIT) // 8)
        starts = [
            _QPY_NUM_PROGRAMS.unpack_from(data, _QPY_FIRST_CIRCUIT + 8 * i)[0]
            for i in range(table_size)
        ]
    else:
        starts = [_QPY_FIRST_CIRCUIT]
    for start in starts:
        position = start + _QPY_COUNTS_OFFSET
        if position + _QPY_COUNTS.size <= len(data):
            num_qubits, num_clbits = _QPY_COUNTS.unpack_from(data, position)
            _check_width("qubits", num_qubits)
            _check_width("clbits", num_clbits)


def _qasm_integer(literal: str) -> int:
    """Read one OpenQASM 3 integer literal, refusing a malformed one such as ``3__0``."""
    try:
        return int(literal, 0 if literal[1:2].isalpha() else 10)
    except ValueError:
        raise InputLimitError(f"register size literal {literal!r} is not an integer") from None


def _register_total(pattern: re.Pattern[str], text: str) -> int:
    """Sum the sizes of the registers ``pattern`` finds, as an upper bound.

    A size that is one literal counts as its value. A size that is an expression is bounded by the
    product of its literals, each counted as at least 2, so that ``+``, ``-``, ``/`` and ``%`` stay
    under it too. A power or shift could grow past that bound, so it counts as over the limit. A
    size that is not built from integer literals (a constant's name, a float) is refused, since
    its value is unknown before parsing.
    """
    total = 0
    for match in pattern.finditer(text):
        size = next(group for group in match.groups() if group is not None)
        if not size:
            total += 1
            continue
        if "**" in size or "<<" in size:
            return _MAX_QUBITS + 1
        if not _QASM_SIZE.fullmatch(size):
            raise InputLimitError(f"register size {size.strip()!r} is not an integer literal")
        values = [_qasm_integer(literal) for literal in _INTEGER.findall(size)]
        if len(values) == 1:
            total += values[0]
        else:
            total += math.prod(max(value, 2) for value in values)
    return total


def _check_qasm(text: str) -> None:
    """Refuse a QASM string that is too long or declares too many qubits, before parsing it."""
    _check_encoded(text)
    physical = max((int(index) + 1 for index in _QASM_PHYSICAL.findall(text)), default=0)
    _check_width("qubits", max(_register_total(_QASM_QUBIT_DECL, text), physical))
    _check_width("clbits", _register_total(_QASM_BIT_DECL, text))


def _load_qasm3(text: str) -> QuantumCircuit:
    _check_qasm(text)
    circuit: QuantumCircuit = qasm3.loads(text)
    return circuit


def _active_qubits(circuit: QuantumCircuit) -> list[int]:
    """Return the indices of the qubits that have operations, ignoring barriers and delays.

    The indices are circuit qubit indices, which are physical qubits for an ISA circuit.
    """
    idle = set(circuit_to_dag(circuit).idle_wires(ignore=_IGNORED_FOR_ACTIVITY))
    return [index for index, qubit in enumerate(circuit.qubits) if qubit not in idle]


# IBM's non-unitary instructions, which the exporter does not know. Declared as implicit defcals,
# so they are written as calls, the way IBM Quantum's own services export them.
_IMPLICIT_DEFCALS = {
    "measure_2": qasm3.DefcalInstruction("measure_2", 0, 1, types.Bool()),
    "reset_2": qasm3.DefcalInstruction("reset_2", 0, 1, types.Bool()),
    "measure_reset": qasm3.DefcalInstruction("measure_reset", 0, 1, types.Bool()),
    "measure_reset_2": qasm3.DefcalInstruction("measure_reset_2", 0, 1, types.Bool()),
    "reset_3": qasm3.DefcalInstruction("reset_3", 0, 1, None),
}


def _with_opaque_gates_defined(circuit: QuantumCircuit) -> QuantumCircuit:
    """A copy where each opaque gate (such as ``xslow``) has an empty body.

    The exporter refuses a gate with no definition. Backends report unitary custom gates such as
    ``xslow`` as opaque, with an empty body (``gate xslow q0 {}``), so an empty body is how they
    are written. Only bare :class:`~qiskit.circuit.Gate` instances are patched: ``Measure`` and
    the other built-in instructions also have no definition but have their own classes. Boxes
    and other blocks are patched too.
    """
    patched = circuit.copy_empty_like()
    for instruction in circuit.data:
        operation = instruction.operation
        if getattr(operation, "blocks", ()):
            operation = operation.replace_blocks(
                [_with_opaque_gates_defined(block) for block in operation.blocks]
            )
        elif type(operation) is Gate and operation.definition is None:
            operation = Gate(operation.name, operation.num_qubits, list(operation.params))
            operation.definition = QuantumCircuit(operation.num_qubits)
        patched.append(instruction.replace(operation=operation), copy=False)
    return patched


def _export_qasm3(circuit: QuantumCircuit) -> str:
    # Plain qasm3.dumps raises on annotated boxes such as Twirl, on IBM's non-unitary
    # instructions such as measure_2, and on opaque gates such as xslow.
    exporter = qasm3.Exporter(
        includes=["stdgates.inc"],
        annotation_handlers={"samplomatic": OpenQASM3AnnotationSerializer()},
        implicit_defcals=_IMPLICIT_DEFCALS,
    )
    text: str = exporter.dumps(_with_opaque_gates_defined(circuit))
    return text


def _summarize(circuit: QuantumCircuit, *, include_drawing: bool) -> dict[str, Any]:
    """Summarize one circuit.

    ``qasm3`` is not stripped of idle qubits: the export is already compact, and an ISA circuit
    exports as ``$7``, ``$8``, so stripping would rename physical qubits.
    """
    # Defence in depth: the header checks can miss a format they do not know.
    _check_width("qubits", circuit.num_qubits)
    _check_width("clbits", circuit.num_clbits)
    num_ops = len(circuit.data)
    truncated = False

    qasm_text: str | None = None
    qasm_error: str | None = None
    collapsed = 0
    try:
        exported, collapsed = _collapse_inputs(_export_qasm3(circuit))
        qasm_text, cut = _truncate(exported)
        truncated = truncated or cut
    except Exception as error:  # an export failure must not null the other fields
        qasm_error = f"qasm3 export failed: {_describe_error(error)}"

    drawing: str | None = None
    skipped: str | None = None
    if include_drawing:
        if num_ops > _MAX_DRAWING_OPS:
            skipped = (
                f"circuit has {num_ops} operations, over the drawing limit of {_MAX_DRAWING_OPS}"
            )
        else:
            try:
                drawing, cut = _truncate(str(circuit.draw("text", idle_wires=False)))
                truncated = truncated or cut
            except Exception as error:  # a drawing failure must not null the other fields
                skipped = f"drawing failed: {_describe_error(error)}"

    return {
        "num_qubits": circuit.num_qubits,
        "active_qubits": _active_qubits(circuit),
        "num_clbits": circuit.num_clbits,
        "depth": circuit.depth(),
        "num_ops": num_ops,
        "count_ops": dict(circuit.count_ops()),
        "num_parameters": circuit.num_parameters,
        "qasm3": qasm_text,
        "qasm3_error": qasm_error,
        "qasm3_inputs_collapsed": collapsed,
        "drawing": drawing,
        "drawing_skipped_reason": skipped,
        "truncated": truncated,
    }


def _failing(error: Exception) -> Callable[[], QuantumCircuit]:
    """Return a loader that raises ``error``, so a malformed item reports through the same path."""

    def load() -> QuantumCircuit:
        raise error

    return load


def _circuit_entry(
    index: int,
    *,
    item_type: str,
    encoding: str,
    shots: int | None,
    load: Callable[[], QuantumCircuit],
    include_drawing: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one entry of the ``circuits`` list. A load failure stays inside the entry."""
    entry: dict[str, Any] = {
        "index": index,
        "item_type": item_type,
        "encoding": encoding,
        "shots": shots,
        "num_qubits": None,
        "active_qubits": None,
        "num_clbits": None,
        "depth": None,
        "num_ops": None,
        "count_ops": None,
        "num_parameters": None,
        "qasm3": None,
        "qasm3_error": None,
        "qasm3_inputs_collapsed": 0,
        "drawing": None,
        "drawing_skipped_reason": None,
        "truncated": False,
        "text_omitted_reason": None,
        "circuit_arguments_shape": None,
        "samplex_argument_names": None,
        "observables_count": None,
        "precision": None,
        "decode_error": None,
    }
    entry.update(extra or {})
    try:
        entry.update(_summarize(load(), include_drawing=include_drawing))
    except Exception as error:  # one bad circuit is data, not a crash
        entry["decode_error"] = _describe_error(error)
    return entry


def _apply_text_budget(circuits: list[dict[str, Any]]) -> None:
    """Keep the total ``qasm3`` and ``drawing`` text of one response under the budget.

    Entries are kept in order until one does not fit. That entry and every later one keep their
    counts but lose their text, with ``truncated`` set and a reason.
    """
    used = 0
    spent = False
    for entry in circuits:
        size = len(entry["qasm3"] or "") + len(entry["drawing"] or "")
        if size == 0:
            continue
        if not spent and used + size <= _MAX_TOTAL_TEXT_CHARS:
            used += size
            continue
        spent = True
        entry["qasm3"] = None
        entry["drawing"] = None
        entry["truncated"] = True
        entry["text_omitted_reason"] = (
            f"the response text budget of {_MAX_TOTAL_TEXT_CHARS} characters (qasm3 and drawing "
            "across all circuits) was spent by earlier circuits"
        )


def _check_single_circuit(data: bytes) -> None:
    """Refuse a PUB's QPY that holds more than one circuit.

    A PUB has one circuit and only the first is used, but ``qpy.load`` reads them all. Before
    QPY 16 there is no offset table, so the headers of later circuits cannot be checked first.
    """
    if len(data) < _QPY_FIRST_CIRCUIT or data[:6] != b"QISKIT" or data[6] < 10:
        return
    (num_programs,) = _QPY_NUM_PROGRAMS.unpack_from(data, 10)
    if num_programs > 1:
        raise InputLimitError(f"the circuit's QPY holds {num_programs} circuits, not one")


def _load_qpy_bytes(data: bytes) -> QuantumCircuit:
    _check_single_circuit(data)
    _check_qpy_header(data)
    return qpy.load(io.BytesIO(data), annotation_factories=ANNOTATION_FACTORIES)[0]


def _b64decode(b64: str) -> bytes:
    _check_encoded(b64)
    return base64.b64decode(b64)


def _load_plain_qpy(b64: str) -> QuantumCircuit:
    return _load_qpy_bytes(_b64decode(b64))


def _load_zlib_qpy(b64: str) -> QuantumCircuit:
    return _load_qpy_bytes(_decompress(_b64decode(b64)))


def _ndarray_shape(value: Any) -> list[int] | None:
    """Return the shape of a ``{"__type__": "ndarray", "__value__": ...}`` PUB value, else ``None``.

    The array is read with ``allow_pickle=False``, so a crafted payload cannot run code.
    """
    if not isinstance(value, dict) or value.get("__type__") != "ndarray":
        return None
    raw = value["__value__"]
    if isinstance(raw, list):
        return list(np.asarray(raw, dtype=object).shape)
    array = np.load(io.BytesIO(_decompress(_b64decode(raw))), allow_pickle=False)
    return list(array.shape)


def _pub_loader(first: Any) -> tuple[str, Callable[[], QuantumCircuit]]:
    """Pick the encoding and loader for the first element of a PUB."""
    if isinstance(first, str):
        return "qasm3", lambda: _load_qasm3(first)
    if isinstance(first, dict) and first.get("__type__") == "QuantumCircuit":
        return "qpy-zlib", lambda: _load_zlib_qpy(first["__value__"])
    raise ValueError(f"unrecognized circuit encoding: {type(first).__name__}")


def _decode_pubs(program_id: str, pubs: list[Any], include_drawing: bool) -> DecodeOutcome:
    """Decode the circuits of a Sampler or Estimator V2 job.

    Only ``pubs[i][0]`` and the neighbouring fields are read. The whole params model is not
    validated: a normal ``SamplerV2`` submission has ``pubs[i][2] = null``, which the schema
    model rejects.
    """
    circuits: list[dict[str, Any]] = []
    for index, pub in enumerate(pubs):
        extra: dict[str, Any] = {}
        shots: int | None = None
        try:
            encoding, load = _pub_loader(pub[0])
            if program_id == "sampler":
                values = pub[1] if len(pub) > 1 else None
                raw_shots = pub[2] if len(pub) > 2 else None
                shots = raw_shots if type(raw_shots) is int and raw_shots > 0 else None
            else:
                observables = pub[1] if len(pub) > 1 else None
                values = pub[2] if len(pub) > 2 else None
                precision = pub[3] if len(pub) > 3 else None
                extra["observables_count"] = (
                    len(observables)
                    if isinstance(observables, list)
                    else (1 if observables else None)
                )
                extra["precision"] = (
                    precision
                    if isinstance(precision, (int, float))
                    and not isinstance(precision, bool)
                    and precision >= 0
                    else None
                )
            try:
                extra["circuit_arguments_shape"] = _ndarray_shape(values)
            except Exception:  # a corrupt array must not hide a circuit that decodes
                extra["circuit_arguments_shape"] = None
        except Exception as error:  # a malformed PUB is data, not a crash
            encoding, load = "unknown", _failing(error)
        circuits.append(
            _circuit_entry(
                index,
                item_type="circuit",
                encoding=encoding,
                shots=shots,
                load=load,
                include_drawing=include_drawing,
                extra=extra,
            )
        )
    _apply_text_budget(circuits)
    return DecodeOutcome(
        ok=True, decoded={"schema_version": None, "semantic_role": None, "circuits": circuits}
    )


def _executor_encoding(schema_version: str, circuits_raw: Any) -> str:
    """Name the encoding of the shared circuit blob in executor v1.0 to v2.0."""
    if isinstance(circuits_raw, dict) and "data" in circuits_raw:
        return "qasm3"
    # v1.0 and v1.1 store uncompressed QPY. v2.0 stores zlib-compressed QPY.
    return "qpy-zlib" if schema_version == "v2.0" else "qpy"


def _raw_item_fields(item: Any) -> dict[str, Any]:
    """Read the argument shape and the samplex argument names from the raw JSON of one item.

    After decoding, ``samplex_arguments`` is a samplomatic ``TensorInterface`` that is pre-filled
    with defaults, so the names are read from the raw keys instead. Values are never returned.
    Malformed items yield ``None`` fields instead of raising.
    """
    if not isinstance(item, dict):
        return {}
    arguments = item.get("circuit_arguments")
    shape = arguments.get("shape") if isinstance(arguments, dict) else None
    if not isinstance(shape, list) or not all(type(size) is int and size >= 0 for size in shape):
        shape = None
    names = None
    if item.get("item_type") == "samplex":
        samplex_arguments = item.get("samplex_arguments")
        if isinstance(samplex_arguments, dict):
            names = sorted(str(key) for key in samplex_arguments)
    return {"circuit_arguments_shape": shape, "samplex_argument_names": names}


def _item_qpy_loader(item: Any) -> Callable[[], QuantumCircuit]:
    """Bind one raw v0.x item, so the load is deferred and fails alone."""

    def load() -> QuantumCircuit:
        return _load_plain_qpy(item["circuit"]["circuit_b64"])

    return load


def _item_type(item: Any) -> str:
    value = item.get("item_type") if isinstance(item, dict) else None
    return value if isinstance(value, str) else "circuit"


def _tensor_bytes(value: dict[str, Any]) -> int:
    """Return how many bytes a tensor's ``data`` inflates to, refusing one over the limit.

    Compressed tensor models call ``zlib.decompress`` without a limit while they validate. They
    decode base64 leniently (``pybase64.b64decode``, which drops characters outside the alphabet),
    so it is decoded the same way here. Data that is not base64 even so, or not zlib, is left for
    the model to judge, and counts as its decoded size.
    """
    try:
        raw = base64.b64decode(value["data"])
    except ValueError:
        return 0
    try:
        return len(_decompress(raw))
    except InputLimitError:
        raise
    except (ValueError, zlib.error):
        return len(raw)


def _check_shared_blob(quantum_program: dict[str, Any]) -> None:
    """Bound the executor v1.0 to v2.0 params before the schema model decodes them.

    Validating the model decodes every circuit, tensor and samplex at once and without limits,
    so each string is length-checked, tensors are inflated with a limit on their total, the
    shared QPY blob is decompressed with a limit and its circuit headers are read, and QASM3
    circuits have their register sizes checked.
    """
    tensor_total = 0
    pending: list[Any] = [quantum_program]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            _check_encoded(value)
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
            if isinstance(value.get("data"), str) and "dtype" in value:
                _check_encoded(value["data"])
                tensor_total += _tensor_bytes(value)
                if tensor_total > _MAX_DECOMPRESSED_BYTES:
                    raise InputLimitError(
                        f"the program's arrays inflate past the limit of "
                        f"{_MAX_DECOMPRESSED_BYTES} bytes"
                    )

    circuits = quantum_program.get("circuits")
    if not isinstance(circuits, dict):
        return
    texts = circuits.get("data")
    if isinstance(texts, list):
        for text in texts:
            if isinstance(text, str):
                _check_qasm(text)
    b64 = circuits.get("b64_data")
    if isinstance(b64, str):
        data = _b64decode(b64)
        if data[:6] != b"QISKIT":
            data = _decompress(data)
        _check_qpy_header(data)


def _circuit_getter(item: Any) -> Callable[[], QuantumCircuit]:
    """Bind one decoded program item."""

    def load() -> QuantumCircuit:
        circuit: QuantumCircuit = item.circuit
        return circuit

    return load


def _decode_executor(params: dict[str, Any], include_drawing: bool) -> DecodeOutcome:
    """Decode the circuits of an Executor job, for every schema version the runtime knows.

    v0.1 and v0.2 keep one circuit per item, so each item is decoded alone and a bad one fails
    alone. v1.0 to v2.0 keep all circuits in one blob, and validating the params model loads every
    circuit and samplex, so a failure there fails the whole job.
    """
    schema_version = params.get("schema_version")
    quantum_program = params.get("quantum_program")
    if not isinstance(quantum_program, dict) or not isinstance(quantum_program.get("items"), list):
        return DecodeOutcome(ok=False, reason="executor params have no quantum_program.items")

    if (
        not isinstance(schema_version, str)
        or schema_version not in QUANTUM_PROGRAM_PARAMS_CONVERTERS
    ):
        supported = ", ".join(sorted(QUANTUM_PROGRAM_PARAMS_CONVERTERS))
        return DecodeOutcome(
            ok=False,
            reason=(
                f"unsupported executor schema_version {schema_version!r}; the installed "
                f"qiskit-ibm-runtime {runtime_version} supports {supported}. Upgrade "
                "qiskit-ibm-runtime if the job is newer."
            ),
        )

    raw_shots = quantum_program.get("shots")
    shots = raw_shots if type(raw_shots) is int and raw_shots > 0 else None
    semantic_role = quantum_program.get("semantic_role")
    raw_items = quantum_program["items"]
    circuits: list[dict[str, Any]] = []

    if schema_version in ("v0.1", "v0.2"):
        for index, item in enumerate(raw_items):
            circuits.append(
                _circuit_entry(
                    index,
                    item_type=_item_type(item),
                    encoding="qpy",
                    shots=shots,
                    load=_item_qpy_loader(item),
                    include_drawing=include_drawing,
                    extra=_raw_item_fields(item),
                )
            )
    else:
        converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS[schema_version]
        try:
            _check_shared_blob(quantum_program)
            program, _ = converter.decoder(converter.model.model_validate(params))
        except Exception as error:
            return DecodeOutcome(ok=False, reason=_describe_error(error))
        if len(program.items) != len(raw_items):
            return DecodeOutcome(
                ok=False,
                reason=(
                    f"the decoded program has {len(program.items)} items but the params list "
                    f"{len(raw_items)}; the circuits cannot be matched to their items"
                ),
            )
        encoding = _executor_encoding(schema_version, quantum_program.get("circuits"))
        for index, (item, raw) in enumerate(zip(program.items, raw_items, strict=True)):
            circuits.append(
                _circuit_entry(
                    index,
                    item_type=_item_type(raw),
                    encoding=encoding,
                    shots=shots,
                    load=_circuit_getter(item),
                    include_drawing=include_drawing,
                    extra=_raw_item_fields(raw),
                )
            )

    _apply_text_budget(circuits)
    return DecodeOutcome(
        ok=True,
        decoded={
            "schema_version": schema_version,
            "semantic_role": semantic_role if isinstance(semantic_role, str) else None,
            "circuits": circuits,
        },
    )


def decode_job_circuits(
    program_id: str | None, params: Any, *, include_drawing: bool = False
) -> DecodeOutcome:
    """Decode the circuits a job was submitted with. On any failure, return the reason.

    Args:
        program_id: The job's program id (``program.id`` in the job response).
        params: The job's ``params``, as parsed JSON.
        include_drawing: Also build a text drawing of each circuit.

    Returns:
        ``DecodeOutcome(ok=True, decoded={"schema_version", "semantic_role", "circuits"})``, or
        ``DecodeOutcome(ok=False, reason=...)`` if nothing could be read. A circuit that fails on
        its own is reported inside ``circuits`` and does not make the outcome fail, except for
        executor v1.0 to v2.0, where all circuits share one blob.
    """
    if not isinstance(params, dict):
        return DecodeOutcome(
            ok=False, reason="the job response has no params; fetch it with exclude_params=false"
        )

    if program_id in ("sampler", "estimator"):
        pubs = params.get("pubs")
        # Older V1-primitive jobs reuse these program ids with a different params shape.
        if params.get("version") != 2 or not isinstance(pubs, list):
            return DecodeOutcome(
                ok=False,
                reason=(
                    f"the {program_id} job does not use the V2 primitive params shape (version 2 "
                    "with pubs); only V2 is supported"
                ),
            )
        return _decode_pubs(program_id, pubs, include_drawing)

    if program_id == "executor":
        return _decode_executor(params, include_drawing)

    return DecodeOutcome(
        ok=False,
        reason=(
            f"unsupported program {program_id!r}; supported programs: "
            f"{', '.join(_SUPPORTED_PROGRAMS)}"
        ),
    )
