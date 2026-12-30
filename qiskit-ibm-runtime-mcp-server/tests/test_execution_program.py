"""Tests for building an Executor program from OpenQASM 3 (offline, on a fake backend)."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit_ibm_runtime.fake_provider import FakeFez

from qiskit_ibm_runtime_mcp_server.domains.execution_program import (
    DEFAULT_MAX_TOTAL_SHOTS,
    ExecutionInputError,
    ExecutorRequest,
    prepare_program,
    request_fingerprint,
)


CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/acct:inst::"
BELL = (
    'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; '
    "h q[0]; cx q[0], q[1]; c = measure q;"
)
PARAM = (
    'OPENQASM 3.0; include "stdgates.inc"; input float theta; input float alpha; '
    "qubit[2] q; bit[2] c; h q[0]; cx q[0], q[1]; rx(theta) q[1]; rz(alpha) q[0]; "
    "c = measure q;"
)


@pytest.fixture(scope="module")
def backend() -> FakeFez:
    return FakeFez()


def _prepare(backend: FakeFez, **kwargs: object):
    request = ExecutorRequest(backend="ibm_fez", **kwargs)  # type: ignore[arg-type]
    return prepare_program(
        request, backend, instance_crn=CRN, max_total_shots=DEFAULT_MAX_TOTAL_SHOTS
    )


class TestPrepareProgram:
    def test_bell_without_twirling_is_one_circuit_item(self, backend: FakeFez) -> None:
        prepared = _prepare(backend, circuits=[BELL], shots=1000)
        assert len(prepared.program.items) == 1
        assert prepared.summary["configurations"] == 1
        assert prepared.summary["total_shots"] == 1000
        assert prepared.summary["active_qubits"] == [2]
        assert prepared.summary["randomizations"] is None

    def test_twirling_makes_a_samplex_item_with_randomizations(self, backend: FakeFez) -> None:
        prepared = _prepare(
            backend, circuits=[BELL], twirl_gates=True, twirl_measures=True, randomizations=8
        )
        assert prepared.program.items[0].shape == (8,)
        assert prepared.summary["configurations"] == 8
        assert prepared.summary["randomizations"] == 8

    def test_parameter_sweep_drops_values_of_removed_parameters(self, backend: FakeFez) -> None:
        # rz(alpha) just before a measurement is removed by the transpiler, so only theta stays.
        prepared = _prepare(
            backend, circuits=[PARAM], parameter_values=[[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]]
        )
        assert prepared.program.items[0].shape == (3,)
        # Parameters sort as (alpha, theta); alpha's column is dropped, theta's is kept.
        np.testing.assert_allclose(
            prepared.program.items[0].circuit_arguments, [[0.2], [0.4], [0.6]]
        )
        assert prepared.summary["configurations"] == 3

    def test_twirled_parameter_sweep_has_randomizations_by_sets(self, backend: FakeFez) -> None:
        prepared = _prepare(
            backend,
            circuits=[PARAM],
            parameter_values=[[[0.1, 0.2], [0.3, 0.4]]],
            twirl_gates=True,
            randomizations=4,
        )
        assert prepared.program.items[0].shape == (4, 2)
        assert prepared.summary["configurations"] == 8


class TestGuards:
    @pytest.mark.parametrize(
        ("kwargs", "code"),
        [
            ({"circuits": []}, "invalid_arguments"),
            ({"circuits": [BELL] * 21}, "invalid_arguments"),
            ({"circuits": ["x" * 200_001]}, "too_large"),
            ({"circuits": [BELL], "shots": 0}, "invalid_arguments"),
            ({"circuits": [BELL], "randomizations": 0, "twirl_gates": True}, "invalid_arguments"),
            ({"circuits": [BELL], "optimization_level": 4}, "invalid_arguments"),
            ({"circuits": [BELL], "max_execution_time": 3601}, "invalid_arguments"),
            ({"circuits": ["OPENQASM 3.0; qubit q; nonsense q;"]}, "invalid_qasm"),
            ({"circuits": [PARAM]}, "invalid_arguments"),
            ({"circuits": [PARAM], "parameter_values": [[[0.1]]]}, "invalid_arguments"),
            ({"circuits": [BELL], "parameter_values": [[[0.1]]]}, "invalid_arguments"),
            ({"circuits": [BELL, BELL], "parameter_values": [[]]}, "invalid_arguments"),
            ({"circuits": [BELL], "initial_layout": [0, 1, 2]}, "invalid_arguments"),
            (
                {"circuits": ['OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0];']},
                "invalid_arguments",
            ),
        ],
    )
    def test_refused_before_anything_is_sent(
        self, backend: FakeFez, kwargs: dict[str, object], code: str
    ) -> None:
        with pytest.raises(ExecutionInputError) as raised:
            _prepare(backend, **kwargs)
        assert raised.value.code == code
        assert len(raised.value.message) <= 300

    def test_too_many_qubits(self, backend: FakeFez) -> None:
        wide = (
            'OPENQASM 3.0; include "stdgates.inc"; qubit[200] q; bit[1] c; '
            "h q[0]; c[0] = measure q[0];"
        )
        with pytest.raises(ExecutionInputError) as raised:
            _prepare(backend, circuits=[wide])
        assert raised.value.code == "too_many_qubits"
        assert "200" in raised.value.message and "156" in raised.value.message

    def test_executor_build_failure_is_an_input_error(
        self, backend: FakeFez, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(_circuit: object) -> None:
            raise ValueError("boom")

        monkeypatch.setattr("qiskit_ibm_runtime_mcp_server.domains.execution_program.build", broken)
        with pytest.raises(ExecutionInputError) as raised:
            _prepare(backend, circuits=[BELL], twirl_gates=True)
        assert raised.value.code == "invalid_arguments"
        assert "boom" in raised.value.message

    def test_total_shot_cap(self, backend: FakeFez) -> None:
        request = ExecutorRequest(
            circuits=[BELL], backend="ibm_fez", shots=1000, twirl_gates=True, randomizations=20
        )
        with pytest.raises(ExecutionInputError) as raised:
            prepare_program(request, backend, instance_crn=CRN, max_total_shots=10_000)
        assert raised.value.code == "too_large"


class TestFingerprint:
    def test_same_request_same_fingerprint(self) -> None:
        one = ExecutorRequest(circuits=[BELL], backend="ibm_fez")
        two = ExecutorRequest(circuits=[BELL], backend="ibm_fez")
        assert request_fingerprint(one, CRN) == request_fingerprint(two, CRN)

    @pytest.mark.parametrize(
        "change",
        [
            {"shots": 1},
            {"backend": "ibm_kingston"},
            {"twirl_gates": True},
            {"max_execution_time": 10},
            {"circuits": [BELL + " "]},
        ],
    )
    def test_any_change_changes_fingerprint(self, change: dict[str, object]) -> None:
        base = {"circuits": [BELL], "backend": "ibm_fez"}
        before = request_fingerprint(ExecutorRequest(**base), CRN)  # type: ignore[arg-type]
        after = request_fingerprint(ExecutorRequest(**{**base, **change}), CRN)  # type: ignore[arg-type]
        assert before != after

    def test_instance_changes_fingerprint(self) -> None:
        request = ExecutorRequest(circuits=[BELL], backend="ibm_fez")
        assert request_fingerprint(request, CRN) != request_fingerprint(request, CRN + "x")
