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
"""Tests for domains/decode_job_circuits.py.

Fixtures are generated with the packages' own encoders, never copied from a live job.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import time
import warnings
import zlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm3, qpy, transpile
from qiskit.circuit import Gate, Instruction, Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import RuntimeEncoder
from qiskit_ibm_runtime.fake_provider import FakeFez
from qiskit_ibm_runtime.options_models import ExecutorOptions
from qiskit_ibm_runtime.quantum_program import QuantumProgram
from qiskit_ibm_runtime.quantum_program.params_converters import (
    QUANTUM_PROGRAM_PARAMS_CONVERTERS,
)

from qiskit_ibm_runtime_mcp_server.domains import decode_job_circuits as module
from qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits import (
    _active_qubits,
    _circuit_entry,
    _decode_executor,
    _decode_pubs,
    _describe_error,
    _export_qasm3,
    _failing,
    _load_plain_qpy,
    _load_zlib_qpy,
    _ndarray_shape,
    _raw_item_fields,
    _summarize,
    decode_job_circuits,
)


if TYPE_CHECKING:
    from collections.abc import Iterator


class TestDependencyContract:
    def test_executor_converters_registry_is_importable_and_non_empty(self) -> None:
        # params_converters is not exported from the package's top level. If a refactor moves it,
        # this fails first and says why.
        assert {"v0.1", "v0.2", "v1.0", "v1.1", "v2.0"} <= set(QUANTUM_PROGRAM_PARAMS_CONVERTERS)

    def test_direct_dependencies_are_importable(self) -> None:
        from ibm_quantum_schemas.common.annotation_serializer import (
            OpenQASM3AnnotationSerializer,
        )
        from ibm_quantum_schemas.common.qpy import ANNOTATION_FACTORIES
        from qiskit.circuit.annotation import OpenQASM3Serializer

        assert isinstance(OpenQASM3AnnotationSerializer(), OpenQASM3Serializer)
        assert "samplomatic" in ANNOTATION_FACTORIES


def _bell(num_qubits: int = 156, *, barrier: bool = True) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits, 4)
    circuit.h(0)
    circuit.cx(0, 1)
    if barrier:
        circuit.barrier()
    circuit.measure([0, 1], [0, 1])
    return circuit


def _qpy_bytes(circuit: QuantumCircuit) -> bytes:
    buffer = io.BytesIO()
    qpy.dump(circuit, buffer)
    return buffer.getvalue()


class TestLoaders:
    def test_plain_qpy_round_trips(self) -> None:
        encoded = base64.b64encode(_qpy_bytes(_bell(3))).decode()
        assert _load_plain_qpy(encoded).num_qubits == 3

    def test_zlib_qpy_round_trips(self) -> None:
        encoded = base64.b64encode(zlib.compress(_qpy_bytes(_bell(3)))).decode()
        assert _load_zlib_qpy(encoded).num_qubits == 3


class TestDescribeError:
    def test_strips_terminal_escape_codes_from_qpy_parse_errors(self) -> None:
        truncated = base64.b64encode(_qpy_bytes(_bell(3))[:30]).decode()
        with pytest.raises(Exception) as excinfo:
            _load_plain_qpy(truncated)
        assert "\x1b" not in _describe_error(excinfo.value)

    def test_newer_qpy_version_gets_an_upgrade_message_and_emits_no_warning(self) -> None:
        data = bytearray(_qpy_bytes(_bell(2)))
        data[6] = 99  # QPY version byte follows the 6-byte b"QISKIT" magic
        encoded = base64.b64encode(bytes(data)).decode()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(Exception) as excinfo:
                _load_plain_qpy(encoded)
        message = _describe_error(excinfo.value)
        assert "upgrade" in message.lower()
        assert str(qpy.QPY_VERSION) in message


class TestActiveQubits:
    def test_a_full_width_barrier_does_not_make_every_qubit_active(self) -> None:
        assert _active_qubits(_bell()) == [0, 1]


class TestSummarize:
    def test_reports_the_real_width_counts_and_unstripped_qasm3(self) -> None:
        summary = _summarize(_bell(), include_drawing=False)

        assert summary["num_qubits"] == 156
        assert summary["active_qubits"] == [0, 1]
        assert summary["num_clbits"] == 4
        assert summary["count_ops"]["h"] == 1
        assert summary["qasm3"].startswith("OPENQASM 3.0;")
        assert "qubit[156] q;" in summary["qasm3"]
        assert summary["qasm3_error"] is None
        assert summary["drawing"] is None
        assert summary["truncated"] is False

    def test_drawing_is_built_only_on_request_and_hides_idle_wires(self) -> None:
        summary = _summarize(_bell(barrier=False), include_drawing=True)

        assert "q_0:" in summary["drawing"]
        assert "q_100:" not in summary["drawing"]

    def test_drawing_is_skipped_above_the_operation_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_DRAWING_OPS", 1)

        summary = _summarize(_bell(), include_drawing=True)

        assert summary["drawing"] is None
        assert "drawing limit" in summary["drawing_skipped_reason"]

    def test_long_qasm3_is_cut_and_flagged_but_counts_are_complete(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_TEXT_CHARS", 50)

        summary = _summarize(_bell(), include_drawing=False)

        assert summary["qasm3"] == _export_qasm3(_bell())[:50]
        assert summary["truncated"] is True
        assert summary["count_ops"]["h"] == 1

    def test_a_failing_drawing_keeps_every_other_field(self) -> None:
        with patch.object(QuantumCircuit, "draw", side_effect=RuntimeError("no ink")):
            summary = _summarize(_bell(), include_drawing=True)

        assert summary["drawing"] is None
        assert summary["drawing_skipped_reason"].startswith("drawing failed: ")
        assert "no ink" in summary["drawing_skipped_reason"]
        assert summary["qasm3"] is not None
        assert summary["depth"] > 0
        assert summary["active_qubits"] == [0, 1]

    def test_a_truncated_drawing_still_shows_more_than_the_first_wire(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        circuit = QuantumCircuit(3)
        for _ in range(200):
            circuit.h(0)
            circuit.cx(0, 1)
            circuit.cx(1, 2)
        monkeypatch.setattr(module, "_MAX_TEXT_CHARS", 3_000)

        summary = _summarize(circuit, include_drawing=True)

        assert summary["truncated"] is True
        for label in ("q_0:", "q_1:", "q_2:"):
            assert label in summary["drawing"]

    def test_a_transpiled_circuit_reports_physical_qubits(self) -> None:
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        isa = transpile(circuit, FakeFez(), initial_layout=[7, 8], seed_transpiler=1)

        summary = _summarize(isa, include_drawing=False)

        assert summary["num_qubits"] == 156
        assert summary["active_qubits"] == [7, 8]
        # The exporter names physical qubits $7, $8 for a laid-out circuit, and they are kept.
        assert "$7" in summary["qasm3"]
        assert "$8" in summary["qasm3"]

    def test_a_failing_qasm3_export_keeps_every_other_field(self) -> None:
        with patch.object(module, "_export_qasm3", side_effect=RuntimeError("boom")):
            summary = _summarize(_bell(), include_drawing=False)

        assert summary["qasm3"] is None
        assert "boom" in summary["qasm3_error"]
        assert summary["depth"] > 0
        assert summary["active_qubits"] == [0, 1]

    def test_annotated_boxes_export_with_the_samplomatic_handler(self) -> None:
        from samplomatic.annotations import Twirl

        circuit = QuantumCircuit(2)
        with circuit.box([Twirl()]):
            circuit.cz(0, 1)

        summary = _summarize(circuit, include_drawing=False)

        assert summary["qasm3_error"] is None
        assert summary["qasm3"] is not None

    def test_ibm_non_unitary_instructions_and_opaque_gates_export(self) -> None:
        circuit = QuantumCircuit(2, 2)
        circuit.append(Gate("xslow", 1, []), [0])
        with circuit.box():
            circuit.append(Gate("xslow", 1, []), [1])
            circuit.cz(0, 1)
        circuit.append(Instruction("measure_2", 1, 1, []), [0], [0])
        circuit.append(Instruction("reset_3", 1, 0, []), [1])
        circuit.measure(1, 1)

        summary = _summarize(circuit, include_drawing=False)

        assert summary["qasm3_error"] is None
        text = summary["qasm3"]
        assert "gate xslow" in text
        assert "c[0] = measure_2 q[0];" in text
        assert "reset_3 q[1];" in text
        assert "c[1] = measure q[1];" in text
        # The summary describes the circuit as submitted, not the patched copy.
        assert summary["count_ops"]["xslow"] == 1

    def test_the_patched_copy_leaves_the_circuit_unchanged(self) -> None:
        circuit = QuantumCircuit(1)
        circuit.append(Gate("xslow", 1, []), [0])

        _export_qasm3(circuit)

        assert circuit.data[0].operation.definition is None


class TestCircuitEntry:
    def test_a_good_circuit_fills_the_summary_and_the_given_fields(self) -> None:
        entry = _circuit_entry(
            3,
            item_type="circuit",
            encoding="qpy",
            shots=100,
            load=lambda: _bell(2),
            include_drawing=False,
            extra={"circuit_arguments_shape": [0]},
        )

        assert entry["index"] == 3
        assert entry["encoding"] == "qpy"
        assert entry["shots"] == 100
        assert entry["circuit_arguments_shape"] == [0]
        assert entry["num_qubits"] == 2
        assert entry["decode_error"] is None

    def test_a_failing_circuit_gets_its_own_error_and_null_summary_fields(self) -> None:
        entry = _circuit_entry(
            0,
            item_type="circuit",
            encoding="qpy",
            shots=None,
            load=_failing(ValueError("bad circuit")),
            include_drawing=False,
        )

        assert "bad circuit" in entry["decode_error"]
        assert entry["num_qubits"] is None
        assert entry["qasm3"] is None


def _param_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.rx(Parameter("th"), 1)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def _wire(value: object) -> dict:
    """Encode ``value`` the way qiskit-ibm-runtime sends it, then parse it back as JSON."""
    return json.loads(json.dumps(value, cls=RuntimeEncoder))


class TestNdarrayShape:
    @pytest.mark.parametrize("shape", [(3, 2), (), (0,)])
    def test_reads_the_shape_without_executing_the_decoder(self, shape: tuple[int, ...]) -> None:
        assert _ndarray_shape(_wire(np.zeros(shape))) == list(shape)

    def test_reads_the_list_form_of_an_object_array(self) -> None:
        value = _wire(np.array([1, 2, 3], dtype=object))

        assert isinstance(value["__value__"], list)
        assert _ndarray_shape(value) == [3]

    def test_returns_none_for_anything_that_is_not_an_encoded_array(self) -> None:
        assert _ndarray_shape(None) is None
        assert _ndarray_shape(5) is None


class TestDecodePubs:
    def test_sampler_pub_with_typed_qpy_reports_shots_and_parameter_shape(self) -> None:
        pubs = _wire([(_param_circuit(), np.array([0.1, 0.2]), 64)])

        outcome = _decode_pubs("sampler", pubs, include_drawing=False)

        assert outcome.ok
        entry = outcome.decoded["circuits"][0]
        assert entry["encoding"] == "qpy-zlib"
        assert entry["num_qubits"] == 2
        assert entry["shots"] == 64
        assert entry["circuit_arguments_shape"] == [2]
        assert outcome.decoded["schema_version"] is None
        assert outcome.decoded["semantic_role"] is None

    def test_sampler_pub_with_null_shots_is_not_rejected(self) -> None:
        pubs = _wire([(_param_circuit(), None, None)])

        entry = _decode_pubs("sampler", pubs, include_drawing=False).decoded["circuits"][0]

        assert entry["shots"] is None
        assert entry["decode_error"] is None

    def test_sampler_pub_with_a_qasm3_string(self) -> None:
        text = qasm3.dumps(_bell(4))

        entry = _decode_pubs("sampler", [[text, None, 10]], include_drawing=False).decoded[
            "circuits"
        ][0]

        assert entry["encoding"] == "qasm3"
        assert entry["num_qubits"] == 4
        assert entry["shots"] == 10

    def test_estimator_pub_reports_observables_and_precision(self) -> None:
        pubs = _wire([(_param_circuit(), SparsePauliOp("ZZ"), np.array([0.1, 0.2]), 0.05)])

        entry = _decode_pubs("estimator", pubs, include_drawing=False).decoded["circuits"][0]

        assert entry["observables_count"] == 1
        assert entry["precision"] == 0.05
        assert entry["shots"] is None
        assert entry["circuit_arguments_shape"] == [2]

    @pytest.mark.parametrize(("raw", "expected"), [(True, None), (-5, None), (0, None), (64, 64)])
    def test_sampler_shots_must_be_a_positive_int(self, raw: object, expected: int | None) -> None:
        pubs = _wire([(_param_circuit(), None, None)])
        pubs[0][2] = raw

        entry = _decode_pubs("sampler", pubs, include_drawing=False).decoded["circuits"][0]

        assert entry["shots"] == expected
        assert entry["decode_error"] is None

    @pytest.mark.parametrize(("raw", "expected"), [(True, None), (0.05, 0.05), (-1.0, None)])
    def test_estimator_precision_rejects_bool_and_negatives(
        self, raw: object, expected: float | None
    ) -> None:
        pubs = _wire([(_param_circuit(), SparsePauliOp("ZZ"), None, None)])
        pubs[0][3] = raw

        entry = _decode_pubs("estimator", pubs, include_drawing=False).decoded["circuits"][0]

        assert entry["precision"] == expected

    def test_a_corrupt_array_only_nulls_the_shape(self) -> None:
        pubs = _wire([(_param_circuit(), None, None)])
        pubs[0][1] = {"__type__": "ndarray", "__value__": "garbage"}

        entry = _decode_pubs("sampler", pubs, include_drawing=False).decoded["circuits"][0]

        assert entry["encoding"] == "qpy-zlib"
        assert entry["decode_error"] is None
        assert entry["num_qubits"] == 2
        assert entry["circuit_arguments_shape"] is None

    def test_estimator_pub_with_a_list_of_observables(self) -> None:
        pubs = _wire([(_param_circuit(), None, None, None)])
        pubs[0][1] = [_wire(SparsePauliOp("ZZ")), _wire(SparsePauliOp("XX"))]

        entry = _decode_pubs("estimator", pubs, include_drawing=False).decoded["circuits"][0]

        assert entry["observables_count"] == 2

    @pytest.mark.parametrize("pub", [[], 5])
    def test_malformed_pubs_report_a_decode_error(self, pub: object) -> None:
        entry = _decode_pubs("sampler", [pub], include_drawing=False).decoded["circuits"][0]

        assert entry["decode_error"] is not None
        assert entry["encoding"] == "unknown"

    def test_a_bad_pub_fails_alone(self) -> None:
        pubs = _wire([(_param_circuit(), None, None)])
        pubs.append([{"__type__": "QuantumCircuit", "__value__": "garbage"}, None, 10])
        pubs.append([42, None, 10])

        circuits = _decode_pubs("sampler", pubs, include_drawing=False).decoded["circuits"]

        assert circuits[0]["decode_error"] is None
        assert circuits[1]["decode_error"] is not None
        assert circuits[1]["num_qubits"] is None
        assert "unrecognized circuit encoding" in circuits[2]["decode_error"]


_EXPECTED_ENCODING = {
    "v0.1": "qpy",
    "v0.2": "qpy",
    "v1.0": "qpy",
    "v1.1": "qpy",
    "v2.0": "qpy-zlib",
}


def _executor_wire(version: str, circuits: list[QuantumCircuit] | None = None) -> dict:
    """Encode an executor program the way the API stores its params."""
    program = QuantumProgram(shots=100)
    for circuit in circuits or [_bell(), _bell()]:
        program.append_circuit_item(circuit)
    converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS[version]
    model = converter.encoder(program, ExecutorOptions())
    return json.loads(model.model_dump_json(by_alias=True))


def _tensors(value: Any) -> Iterator[dict[str, Any]]:
    """Yield every tensor (a dict with ``data`` and ``dtype``) in executor wire params."""
    if isinstance(value, dict):
        if isinstance(value.get("data"), str) and "dtype" in value:
            yield value
        for child in value.values():
            yield from _tensors(child)
    elif isinstance(value, list):
        for child in value:
            yield from _tensors(child)


class TestDecodeExecutor:
    @pytest.mark.parametrize("version", sorted(QUANTUM_PROGRAM_PARAMS_CONVERTERS))
    def test_every_registered_schema_version_decodes(self, version: str) -> None:
        # Parametrized over the installed registry, so a version added by an upgrade is covered
        # automatically, and fails here if it does not decode.
        outcome = _decode_executor(_executor_wire(version), include_drawing=False)

        assert outcome.ok, outcome.reason
        assert outcome.decoded["schema_version"] == version
        assert len(outcome.decoded["circuits"]) == 2
        for entry in outcome.decoded["circuits"]:
            assert entry["decode_error"] is None
            assert entry["num_qubits"] == 156
            assert entry["active_qubits"] == [0, 1]
            assert entry["shots"] == 100
            assert entry["circuit_arguments_shape"] == [0]
            assert entry["encoding"] == _EXPECTED_ENCODING.get(version, entry["encoding"])

    def test_v2_with_qasm3_circuits_reports_the_qasm3_encoding(self) -> None:
        wire = _executor_wire("v2.0")
        wire["quantum_program"]["circuits"] = {"data": [qasm3.dumps(_bell()), qasm3.dumps(_bell())]}

        outcome = _decode_executor(wire, include_drawing=False)

        assert outcome.ok, outcome.reason
        assert [c["encoding"] for c in outcome.decoded["circuits"]] == ["qasm3", "qasm3"]

    def test_the_semantic_role_is_reported(self) -> None:
        wire = _executor_wire("v2.0")
        wire["quantum_program"]["semantic_role"] = "sampler_v2"

        outcome = _decode_executor(wire, include_drawing=False)

        assert outcome.decoded["semantic_role"] == "sampler_v2"

    def test_v0_x_decodes_each_item_alone_so_a_bad_one_fails_alone(self) -> None:
        wire = _executor_wire("v0.2")
        good = wire["quantum_program"]["items"][1]["circuit"]["circuit_b64"]
        wire["quantum_program"]["items"][1]["circuit"]["circuit_b64"] = good[:100]

        outcome = _decode_executor(wire, include_drawing=False)

        assert outcome.ok
        first, second = outcome.decoded["circuits"]
        assert first["decode_error"] is None
        assert second["decode_error"] is not None
        assert second["num_qubits"] is None

    def test_v2_with_a_corrupt_shared_blob_fails_the_whole_job(self) -> None:
        wire = _executor_wire("v2.0")
        blob = wire["quantum_program"]["circuits"]["b64_data"]
        wire["quantum_program"]["circuits"]["b64_data"] = blob[:80]

        outcome = _decode_executor(wire, include_drawing=False)

        assert not outcome.ok
        assert outcome.reason

    def test_an_unknown_schema_version_names_the_installed_runtime_and_supported_versions(
        self,
    ) -> None:
        wire = _executor_wire("v2.0")
        wire["schema_version"] = "v9.9"

        outcome = _decode_executor(wire, include_drawing=False)

        assert not outcome.ok
        assert "v9.9" in outcome.reason
        assert "qiskit-ibm-runtime" in outcome.reason
        assert "v2.0" in outcome.reason

    def test_params_without_items_are_reported(self) -> None:
        outcome = _decode_executor({"schema_version": "v0.2"}, include_drawing=False)

        assert not outcome.ok
        assert "quantum_program.items" in outcome.reason

    @pytest.mark.parametrize(("raw", "expected"), [(True, None), (-5, None), (0, None), (100, 100)])
    def test_shots_must_be_a_real_positive_int(self, raw: object, expected: int | None) -> None:
        wire = _executor_wire("v0.2")
        wire["quantum_program"]["shots"] = raw

        outcome = _decode_executor(wire, include_drawing=False)

        assert outcome.ok, outcome.reason
        assert [c["shots"] for c in outcome.decoded["circuits"]] == [expected, expected]

    def test_a_malformed_item_does_not_lose_the_decodable_circuit(self) -> None:
        wire = _executor_wire("v0.2")
        wire["quantum_program"]["items"][0]["circuit_arguments"] = "oops"
        wire["quantum_program"]["items"][0]["item_type"] = "samplex"
        wire["quantum_program"]["items"][0]["samplex_arguments"] = ["not", "a", "dict"]

        outcome = _decode_executor(wire, include_drawing=False)

        assert outcome.ok, outcome.reason
        first = outcome.decoded["circuits"][0]
        assert first["decode_error"] is None
        assert first["num_qubits"] == 156
        assert first["circuit_arguments_shape"] is None
        assert first["samplex_argument_names"] is None

    def test_samplex_argument_names_come_from_the_raw_json_and_values_are_not_returned(
        self,
    ) -> None:
        from samplomatic import build
        from samplomatic.annotations import Twirl

        circuit = QuantumCircuit(2)
        with circuit.box([Twirl()]):
            circuit.cz(0, 1)
        with circuit.box([Twirl()]):
            circuit.measure_all()
        template, samplex = build(circuit)
        program = QuantumProgram(shots=10)
        program.append_samplex_item(template, samplex=samplex, samplex_arguments={})
        converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v0.2"]
        wire = json.loads(
            converter.encoder(program, ExecutorOptions()).model_dump_json(by_alias=True)
        )
        # v0.x items are not validated against the model, so the names can be set directly.
        wire["quantum_program"]["items"][0]["samplex_arguments"] = {
            "b": "secret-value-b",
            "a": 987654321,
        }

        outcome = _decode_executor(wire, include_drawing=False)

        entry = outcome.decoded["circuits"][0]
        assert entry["item_type"] == "samplex"
        assert entry["samplex_argument_names"] == ["a", "b"]
        assert entry["num_qubits"] == 2
        serialized = json.dumps(entry)
        assert "secret-value-b" not in serialized
        assert "987654321" not in serialized

    def test_a_decoded_item_count_that_differs_from_the_raw_items_fails_the_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wire = _executor_wire("v2.0")
        real = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v2.0"]
        fake = SimpleNamespace(
            model=real.model, decoder=lambda _model: (SimpleNamespace(items=[]), None)
        )
        monkeypatch.setitem(module.QUANTUM_PROGRAM_PARAMS_CONVERTERS, "v2.0", fake)

        outcome = _decode_executor(wire, include_drawing=False)

        assert not outcome.ok
        assert "0 items" in outcome.reason
        assert "2" in outcome.reason

    @pytest.mark.parametrize("version", ["v1.0", "v2.0"])
    def test_a_newer_shared_blob_qpy_version_gets_the_upgrade_hint(self, version: str) -> None:
        wire = _executor_wire(version)
        wire["quantum_program"]["circuits"]["qpy_version"] = 99

        outcome = _decode_executor(wire, include_drawing=False)

        assert not outcome.ok
        assert "upgrade qiskit" in outcome.reason
        assert str(qpy.QPY_VERSION) in outcome.reason

    def test_a_missing_shared_blob_qpy_version_gets_no_upgrade_hint(self) -> None:
        wire = _executor_wire("v1.0")
        del wire["quantum_program"]["circuits"]["qpy_version"]

        outcome = _decode_executor(wire, include_drawing=False)

        assert not outcome.ok
        assert "upgrade" not in outcome.reason
        assert "qpy_version" in outcome.reason


class TestRawItemFields:
    @pytest.mark.parametrize("shape", ["<script>", [1, "x"], [-1], [True], {"a": 1}, [1.5], 7])
    def test_a_crafted_shape_is_not_passed_through(self, shape: object) -> None:
        fields = _raw_item_fields({"circuit_arguments": {"shape": shape}})

        assert fields["circuit_arguments_shape"] is None

    def test_a_real_shape_is_kept(self) -> None:
        assert _raw_item_fields({"circuit_arguments": {"shape": [3, 0]}})[
            "circuit_arguments_shape"
        ] == [3, 0]

    @pytest.mark.parametrize("item_type", [5, None, ["samplex"], {"x": 1}])
    def test_a_non_string_item_type_becomes_circuit(self, item_type: object) -> None:
        wire = _executor_wire("v0.2")
        wire["quantum_program"]["items"][0]["item_type"] = item_type

        outcome = _decode_executor(wire, include_drawing=False)

        assert outcome.decoded["circuits"][0]["item_type"] == "circuit"


def _patched_qubits_qpy(num_qubits: int) -> bytes:
    """Return a tiny QPY payload whose first circuit header declares ``num_qubits`` qubits.

    QPY 16+ writes the 19-byte file header, a 1-byte type key, then a table of 8-byte circuit
    offsets. Each circuit header starts with name_size (H), global_phase_type (c) and
    global_phase_size (H), so num_qubits is the uint32 five bytes after the circuit's offset.
    """
    data = bytearray(_qpy_bytes(QuantumCircuit(2)))
    (offset,) = struct.unpack("!Q", data[20:28])
    assert struct.unpack("!I", data[offset + 5 : offset + 9]) == (2,)
    data[offset + 5 : offset + 9] = struct.pack("!I", num_qubits)
    return bytes(data)


class TestBounds:
    def test_a_qpy_header_declaring_millions_of_qubits_is_refused_before_loading(self) -> None:
        data = _patched_qubits_qpy(5_000_000)
        assert len(data) < 400

        start = time.perf_counter()
        with pytest.raises(ValueError, match="limit of 1000") as excinfo:
            _load_plain_qpy(base64.b64encode(data).decode())
        assert time.perf_counter() - start < 1.0
        assert "5000000" in str(excinfo.value)

    def test_a_loaded_circuit_over_the_qubit_limit_is_refused_before_summarizing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_QUBITS", 5)

        entry = _circuit_entry(
            0,
            item_type="circuit",
            encoding="qpy",
            shots=None,
            load=lambda: _bell(6),
            include_drawing=False,
        )

        assert "limit of 5" in entry["decode_error"]
        assert entry["num_qubits"] is None
        assert entry["qasm3"] is None

    def test_qpy_over_the_qubit_limit_is_refused_by_the_header_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_QUBITS", 5)
        with patch.object(module.qpy, "load") as load:
            with pytest.raises(ValueError, match="limit of 5"):
                _load_plain_qpy(base64.b64encode(_qpy_bytes(_bell(6))).decode())
        load.assert_not_called()

    def test_a_zlib_bomb_is_refused_at_the_decompression_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_DECOMPRESSED_BYTES", 1000)
        bomb = base64.b64encode(zlib.compress(b"\0" * 100_000)).decode()

        with pytest.raises(ValueError, match="1000 bytes"):
            _load_zlib_qpy(bomb)

    def test_the_array_read_is_bounded_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(module, "_MAX_DECOMPRESSED_BYTES", 1000)
        value = _wire(np.zeros(10_000))

        with pytest.raises(ValueError, match="1000 bytes"):
            _ndarray_shape(value)

    def test_a_long_base64_string_is_refused_before_decoding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_ENCODED_CHARS", 100)
        encoded = base64.b64encode(_qpy_bytes(_bell(2))).decode()
        assert len(encoded) > 100

        with patch.object(module.base64, "b64decode") as b64decode:
            for loader in (_load_plain_qpy, _load_zlib_qpy):
                with pytest.raises(ValueError, match="100 characters"):
                    loader(encoded)
        b64decode.assert_not_called()

    def test_a_long_qasm3_pub_is_refused_before_parsing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_ENCODED_CHARS", 100)
        text = qasm3.dumps(_bell(4))
        assert len(text) > 100

        with patch.object(module.qasm3, "loads") as loads:
            entry = _decode_pubs("sampler", [[text, None, 10]], include_drawing=False).decoded[
                "circuits"
            ][0]
        loads.assert_not_called()
        assert "100 characters" in entry["decode_error"]

    @pytest.mark.parametrize(
        "text",
        [
            "OPENQASM 3.0;\nqubit[3000000] q;",
            "OPENQASM 3.0;\nbit[3000000] c;",
            "OPENQASM 2.0;\nqreg q[3000000];",
            "OPENQASM 2.0;\ncreg c[3000000];",
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nh $3000000;',
            "OPENQASM 3.0;\nqubit[15000] a;\nqubit[15000] b;",
            "OPENQASM 3.0;\nqubit[1000*1000] q;",
            "OPENQASM 3.0;\nqubit[3_000_000] q;",
            "OPENQASM 3.0;\nqubit[0x2DC6C0] q;",
            "OPENQASM 3.0;\nqubit[0X2D_C6C0] q;",
            "OPENQASM 3.0;\nqubit[0o13344700] q;",
            "OPENQASM 3.0;\nqubit[0b1011011100011011000000] q;",
            "OPENQASM 3.0;\nbit[3_000_000] c;",
            "OPENQASM 2.0;\nqreg q[3_000_000];",
            "OPENQASM 3.0;\nqubit[3000000+0] q;",
            "OPENQASM 3.0;\nqubit[1+1000*1000] q;",
            "OPENQASM 3.0;\n" + "".join(f"qubit r{i};\n" for i in range(1001)),
            "OPENQASM 3.0;\n" + "".join(f"bit r{i};\n" for i in range(1001)),
        ],
    )
    def test_huge_qasm3_registers_are_refused_before_parsing(self, text: str) -> None:
        with patch.object(module.qasm3, "loads") as loads:
            entry = _decode_pubs("sampler", [[text, None, 10]], include_drawing=False).decoded[
                "circuits"
            ][0]
        loads.assert_not_called()
        assert "limit of 1000" in entry["decode_error"]

    @pytest.mark.parametrize(
        "size",
        ["n", "n + 1", "2 * n", "3000000.0", "3e6", "size(q)", "3__0", "3_", "0x"],
    )
    def test_a_register_size_that_is_not_an_integer_literal_is_refused(self, size: str) -> None:
        text = f"OPENQASM 3.0;\nconst uint n = 3000000;\nqubit[{size}] q;"

        with patch.object(module.qasm3, "loads") as loads:
            entry = _decode_pubs("sampler", [[text, None, 10]], include_drawing=False).decoded[
                "circuits"
            ][0]
        loads.assert_not_called()
        assert "not an integer" in entry["decode_error"]
        assert size in entry["decode_error"]

    @pytest.mark.parametrize(
        ("size", "bound"),
        [
            ("12", 12),
            ("1_000", 1000),
            ("0x10", 16),
            ("0o10", 8),
            ("0b101", 5),
            ("2*3", 6),
            ("(2 + 3)", 6),
            ("8 - 1", 16),
        ],
    )
    def test_register_sizes_are_read_as_qasm_integer_literals(self, size: str, bound: int) -> None:
        assert module._register_total(module._QASM_QUBIT_DECL, f"qubit[{size}] q;") == bound

    def test_bare_qubit_and_bit_declarations_count_one_each(self) -> None:
        text = "qubit a;\nqubit b;\nqubit[3] c;\nbit d;\nbit[2] e;\n"

        assert module._register_total(module._QASM_QUBIT_DECL, text) == 5
        assert module._register_total(module._QASM_BIT_DECL, text) == 3

    def test_normal_qasm3_registers_still_parse(self) -> None:
        text = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nbit[2] c;\nh q[0];\nh q[2];'

        entry = _decode_pubs("sampler", [[text, None, 10]], include_drawing=False).decoded[
            "circuits"
        ][0]

        assert entry["decode_error"] is None
        assert entry["num_qubits"] == 3

    def test_a_v0_item_with_a_long_base64_string_fails_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wire = _executor_wire("v0.2", circuits=[_bell(2), _bell(2)])
        limit = len(wire["quantum_program"]["items"][0]["circuit"]["circuit_b64"])
        monkeypatch.setattr(module, "_MAX_ENCODED_CHARS", limit)
        wire["quantum_program"]["items"][1]["circuit"]["circuit_b64"] += "AAAA"

        first, second = _decode_executor(wire, include_drawing=False).decoded["circuits"]

        assert first["decode_error"] is None
        assert f"{limit} characters" in second["decode_error"]

    @pytest.mark.parametrize("version", ["v1.0", "v2.0"])
    def test_a_long_shared_blob_fails_the_job_before_validation(
        self, version: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "_MAX_ENCODED_CHARS", 100)
        converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS[version]

        with patch.object(converter.model, "model_validate") as validate:
            outcome = _decode_executor(_executor_wire(version), include_drawing=False)
        validate.assert_not_called()
        assert not outcome.ok
        assert "100 characters" in outcome.reason

    def test_long_v2_qasm3_data_fails_the_job_before_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wire = _executor_wire("v2.0")
        wire["quantum_program"]["circuits"] = {"data": [qasm3.dumps(_bell()), qasm3.dumps(_bell())]}
        monkeypatch.setattr(module, "_MAX_ENCODED_CHARS", 100)

        outcome = _decode_executor(wire, include_drawing=False)

        assert not outcome.ok
        assert "100 characters" in outcome.reason

    def test_huge_v2_qasm3_registers_fail_the_job_before_validation(self) -> None:
        wire = _executor_wire("v2.0", circuits=[_bell(2)])
        wire["quantum_program"]["circuits"] = {"data": ["OPENQASM 3.0;\nqubit[3000000] q;"]}

        start = time.perf_counter()
        outcome = _decode_executor(wire, include_drawing=False)

        assert time.perf_counter() - start < 1.0
        assert not outcome.ok
        assert "limit of 1000" in outcome.reason

    @pytest.mark.parametrize("version", ["v1.0", "v2.0"])
    def test_a_shared_blob_declaring_millions_of_qubits_fails_fast(self, version: str) -> None:
        wire = _executor_wire(version, circuits=[_bell(2)])
        data = _patched_qubits_qpy(5_000_000)
        if version == "v2.0":
            data = zlib.compress(data)
        wire["quantum_program"]["circuits"]["b64_data"] = base64.b64encode(data).decode()

        start = time.perf_counter()
        outcome = _decode_executor(wire, include_drawing=False)

        assert time.perf_counter() - start < 1.0
        assert not outcome.ok
        assert "limit of 1000" in outcome.reason

    def test_a_shared_blob_bomb_fails_at_the_decompression_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wire = _executor_wire("v2.0")
        monkeypatch.setattr(module, "_MAX_DECOMPRESSED_BYTES", 1000)

        outcome = _decode_executor(wire, include_drawing=False)

        assert not outcome.ok
        assert "1000 bytes" in outcome.reason

    def test_compressed_arrays_are_bounded_in_total_before_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        circuit = QuantumCircuit(1)
        circuit.rx(Parameter("a"), 0)
        circuit.measure_all()
        program = QuantumProgram(shots=10)
        for _ in range(3):
            program.append_circuit_item(circuit, circuit_arguments=np.zeros((50, 1)))
        converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v2.0"]
        wire = json.loads(
            converter.encoder(program, ExecutorOptions()).model_dump_json(by_alias=True)
        )
        # Each array inflates to 400 bytes: one fits under 1000, three together do not. The
        # QPY blob is under the limit, so only the array total can fail.
        monkeypatch.setattr(module, "_MAX_DECOMPRESSED_BYTES", 1000)

        with patch.object(converter.model, "model_validate") as validate:
            outcome = _decode_executor(wire, include_drawing=False)
        validate.assert_not_called()
        assert not outcome.ok
        assert "arrays" in outcome.reason
        assert "1000 bytes" in outcome.reason

    def test_arrays_that_fail_strict_base64_are_still_counted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        circuit = QuantumCircuit(1)
        circuit.rx(Parameter("a"), 0)
        circuit.measure_all()
        program = QuantumProgram(shots=10)
        for _ in range(3):
            program.append_circuit_item(circuit, circuit_arguments=np.zeros((50, 1)))
        converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v2.0"]
        wire = json.loads(
            converter.encoder(program, ExecutorOptions()).model_dump_json(by_alias=True)
        )
        # A character outside the alphabet: strict decoding fails, the model's lenient decoding
        # drops it. Each array still inflates to 400 bytes, so only the total (1200) can fail.
        for tensor in _tensors(wire["quantum_program"]):
            tensor["data"] = tensor["data"][:4] + "!" + tensor["data"][4:]
        monkeypatch.setattr(module, "_MAX_DECOMPRESSED_BYTES", 1000)

        with patch.object(converter.model, "model_validate") as validate:
            outcome = _decode_executor(wire, include_drawing=False)
        validate.assert_not_called()
        assert not outcome.ok
        assert "arrays" in outcome.reason

    def test_a_pub_qpy_with_several_circuits_is_refused_before_loading(self) -> None:
        buffer = io.BytesIO()
        qpy.dump([_bell(2), _bell(2)], buffer, version=15)

        with patch.object(module.qpy, "load") as load:
            with pytest.raises(ValueError, match="2 circuits"):
                _load_plain_qpy(base64.b64encode(buffer.getvalue()).decode())
        load.assert_not_called()

    @pytest.mark.parametrize("version", [15, qpy.QPY_VERSION])
    def test_a_pub_qpy_with_one_circuit_still_loads(self, version: int) -> None:
        buffer = io.BytesIO()
        qpy.dump(_bell(3), buffer, version=version)

        assert _load_plain_qpy(base64.b64encode(buffer.getvalue()).decode()).num_qubits == 3

    def test_a_decoded_shared_circuit_over_the_qubit_limit_gets_its_own_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wire = _executor_wire("v1.0", circuits=[_bell(2), _bell(8)])
        real = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v1.0"]
        program, _ = real.decoder(real.model.model_validate(wire))
        fake = SimpleNamespace(model=real.model, decoder=lambda _model: (program, None))
        monkeypatch.setitem(module.QUANTUM_PROGRAM_PARAMS_CONVERTERS, "v1.0", fake)
        monkeypatch.setattr(module, "_MAX_QUBITS", 5)
        # The header pre-check is bypassed here so the post-decode check is what is tested.
        monkeypatch.setattr(module, "_check_shared_blob", lambda *_args: None)

        outcome = _decode_executor(wire, include_drawing=False)

        assert outcome.ok, outcome.reason
        small, big = outcome.decoded["circuits"]
        assert small["decode_error"] is None
        assert "limit of 5" in big["decode_error"]


class TestTextBudget:
    def test_entries_after_the_budget_keep_counts_but_lose_their_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        one = len(_export_qasm3(_bell(3)))
        monkeypatch.setattr(module, "_MAX_TOTAL_TEXT_CHARS", one + 10)
        wire = _executor_wire("v0.2", circuits=[_bell(3), _bell(3), _bell(3)])

        circuits = decode_job_circuits("executor", wire).decoded["circuits"]

        first, second, third = circuits
        assert first["qasm3"] is not None
        assert first["text_omitted_reason"] is None
        assert first["truncated"] is False
        for later in (second, third):
            assert later["qasm3"] is None
            assert later["drawing"] is None
            assert later["truncated"] is True
            assert str(one + 10) in later["text_omitted_reason"]
            assert later["num_qubits"] == 3
            assert later["count_ops"]["h"] == 1

    def test_drawings_count_toward_the_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        one = len(_export_qasm3(_bell(3, barrier=False)))
        monkeypatch.setattr(module, "_MAX_TOTAL_TEXT_CHARS", one + 10)
        wire = _executor_wire("v0.2", circuits=[_bell(3, barrier=False)])

        entry = decode_job_circuits("executor", wire, include_drawing=True).decoded["circuits"][0]

        assert entry["qasm3"] is None
        assert entry["drawing"] is None
        assert entry["text_omitted_reason"]

    def test_the_budget_applies_to_sampler_pubs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(module, "_MAX_TOTAL_TEXT_CHARS", 10)
        params = {"version": 2, "pubs": _wire([(_param_circuit(), None, None)])}

        entry = decode_job_circuits("sampler", params).decoded["circuits"][0]

        assert entry["qasm3"] is None
        assert entry["text_omitted_reason"]


class TestDecodeJobCircuits:
    def test_dispatches_executor_jobs(self) -> None:
        outcome = decode_job_circuits("executor", _executor_wire("v0.2"))

        assert outcome.ok
        assert outcome.decoded["schema_version"] == "v0.2"

    def test_dispatches_sampler_v2_jobs(self) -> None:
        params = {"version": 2, "pubs": _wire([(_param_circuit(), None, None)])}

        outcome = decode_job_circuits("sampler", params)

        assert outcome.ok
        assert outcome.decoded["circuits"][0]["num_qubits"] == 2

    def test_dispatches_estimator_v2_jobs(self) -> None:
        params = {
            "version": 2,
            "pubs": _wire([(_param_circuit(), SparsePauliOp("ZZ"), None, None)]),
        }

        assert decode_job_circuits("estimator", params).ok

    @pytest.mark.parametrize("program_id", ["sampler", "estimator"])
    def test_v1_shaped_primitive_params_are_unsupported_not_a_crash(self, program_id: str) -> None:
        outcome = decode_job_circuits(program_id, {"circuits": "x", "parameters": []})

        assert not outcome.ok
        assert "V2" in outcome.reason

    @pytest.mark.parametrize("program_id", ["noise-learner", "calibrate", "something-else", None])
    def test_other_programs_are_unsupported_and_list_the_supported_ones(
        self, program_id: str | None
    ) -> None:
        outcome = decode_job_circuits(program_id, {"anything": 1})

        assert not outcome.ok
        assert "unsupported program" in outcome.reason
        assert "executor" in outcome.reason

    @pytest.mark.parametrize("params", [None, "text", []])
    def test_missing_params_tell_the_caller_how_to_fetch_them(self, params: object) -> None:
        outcome = decode_job_circuits("executor", params)

        assert not outcome.ok
        assert "exclude_params" in outcome.reason

    def test_include_drawing_is_passed_through(self) -> None:
        wire = _executor_wire("v0.2", circuits=[_bell(3, barrier=False)])

        without = decode_job_circuits("executor", wire).decoded["circuits"][0]
        with_drawing = decode_job_circuits("executor", wire, include_drawing=True).decoded[
            "circuits"
        ][0]

        assert without["drawing"] is None
        assert "q_0:" in with_drawing["drawing"]

    @pytest.mark.parametrize(
        ("program_id", "params"),
        [
            ("sampler", {"pubs": "not a list", "version": 2}),
            ("estimator", {"pubs": None, "version": 2}),
            ("executor", {"schema_version": ["unhashable"]}),
            ("executor", {"quantum_program": 5}),
            ("executor", {"schema_version": {"a": 1}, "quantum_program": [1]}),
            ("executor", {}),
        ],
    )
    def test_odd_param_shapes_never_raise(self, program_id: str, params: object) -> None:
        outcome = decode_job_circuits(program_id, params)

        assert not outcome.ok
        assert outcome.reason


class TestCollapseInputs:
    def test_a_long_run_of_inputs_becomes_one_comment(self) -> None:
        from qiskit.circuit import ParameterVector

        from qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits import _summarize

        params = ParameterVector("p", 30)
        circuit = QuantumCircuit(1)
        for param in params:
            circuit.rz(param, 0)

        summary = _summarize(circuit, include_drawing=False)

        assert summary["num_parameters"] == 30
        assert summary["qasm3_inputs_collapsed"] == 30
        assert "// 30 input declarations (float[64]), _p_0_ to _p_29_, left out" in summary["qasm3"]
        assert "input float" not in summary["qasm3"]
        assert "rz(_p_29_) q[0];" in summary["qasm3"]

    def test_a_few_inputs_are_kept(self) -> None:
        from qiskit_ibm_runtime_mcp_server.domains.decode_job_circuits import _collapse_inputs

        text = "OPENQASM 3.0;\ninput float[64] a;\ninput float[64] b;\nqubit[1] q;"

        assert _collapse_inputs(text) == (text, 0)
