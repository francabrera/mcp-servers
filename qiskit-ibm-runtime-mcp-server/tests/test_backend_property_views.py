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
"""Tests for the ``view`` parameter of ``get_backend_properties``."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.backends import (
    get_backend_configuration,
    get_backend_properties,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
}
_PLACEHOLDER_HEADERS = {
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
}
_PROPERTIES_URL = f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties"


def _param(name: str, value: float, unit: str = "") -> dict[str, Any]:
    return {"date": "2026-10-01T00:00:00Z", "name": name, "unit": unit, "value": value}


def _qubit(
    t1: float | None, t2: float | None, readout_error: float, init_error: float | None
) -> list[dict[str, Any]]:
    params = [_param("readout_error", readout_error), _param("readout_length", 2180, "ns")]
    if t1 is not None:
        params.append(_param("T1", t1, "us"))
    if t2 is not None:
        params.append(_param("T2", t2, "us"))
    if init_error is not None:
        params.append(_param("init_error", init_error))
    return params


def _gate(gate: str, qubits: list[int], error: float | None, length: float | None = 32) -> dict:
    parameters = []
    if error is not None:
        parameters.append(_param("gate_error", error))
    if length is not None:
        parameters.append(_param("gate_length", length, "ns"))
    return {"gate": gate, "name": f"{gate}{qubits}", "parameters": parameters, "qubits": qubits}


def _both_directions(gate: str, pair: tuple[int, int], error: float, length: float) -> list[dict]:
    a, b = pair
    return [_gate(gate, [a, b], error, length), _gate(gate, [b, a], error, length)]


def _properties() -> dict[str, Any]:
    """Four qubits in a line. Qubit 2 has no T1 or T2. Qubit 3 and the pair (2, 3) are broken."""
    gates: list[dict] = []
    for qubit, sx_error in enumerate([0.001, 0.003, 0.002, 1.0]):
        gates.append(_gate("sx", [qubit], sx_error))
        gates.append(_gate("x", [qubit], sx_error * 2))
        gates.append(_gate("measure", [qubit], 0.02, 1500))
    for pair, error in [((0, 1), 0.01), ((1, 2), 0.03), ((2, 3), 1.0)]:
        gates += _both_directions("cz", pair, error, 68)
        gates += _both_directions("rzz", pair, error / 10, 100)
    return {
        "backend_name": "ibm_test",
        "backend_version": "1.0.0",
        "last_update_date": "2026-10-01T16:00:00Z",
        "qubits": [
            _qubit(100.0, 200.0, 0.01, 0.001),
            _qubit(300.0, 150.0, 0.03, None),
            _qubit(None, None, 0.02, 0.002),
            _qubit(250.0, 250.0, 0.05, 0.003),
        ],
        "gates": gates,
        "general": [_param("jq_01", 0.0006, "GHz")],
        "general_qlists": [{"name": "lf_0", "qubits": [0, 1]}],
    }


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_token.return_value = "tok-123"
    provider.get_account_id.return_value = "account-1"
    provider.get_iam_id.return_value = "iam-id-1"
    return provider


@pytest.fixture
def call(http_client: httpx.AsyncClient, token_provider: AsyncMock) -> Any:
    """Call ``get_backend_properties`` against a mocked properties response."""

    async def _call(**kwargs: Any) -> Any:
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        return await get_backend_properties(
            client, policy_client, token_provider, id="ibm_test", **kwargs
        )

    return _call


class TestSummaryView:
    @pytest.mark.asyncio
    @respx.mock
    async def test_is_the_default_and_leaves_out_the_large_arrays(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call()

        assert result["backend_name"] == "ibm_test"
        assert result["last_update_date"] == "2026-10-01T16:00:00Z"
        assert "by_gate_type" in result["calibration_summary"]
        for large_field in ("qubits", "gates", "general", "general_qlists"):
            assert large_field not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_lists_the_other_views_with_row_counts_for_this_backend(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        views = (await call())["available_views"]

        assert set(views) == {"qubits", "couplers", "raw"}
        assert views["qubits"]["rows"] == 4
        # Four qubits in a line have three couplers, each listed once per gate type.
        assert views["couplers"]["rows_per_gate"] == {"cz": 3, "rzz": 3}
        assert "view" in views["qubits"]["how_to_request"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_two_qubit_counts_match_the_couplers_view(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        summary = (await call())["calibration_summary"]
        couplers = await call(view="couplers", gate="cz")

        cz = summary["by_gate_type"]["cz"]
        # Each pair is listed in both directions: 6 entries, 2 of them broken.
        assert (cz["count"], cz["broken_count"]) == (6, 2)
        assert cz["pair_count"] == couplers["total_rows"] + couplers["unusable_count"] == 3
        assert cz["broken_pair_count"] == couplers["unusable_count"] == 1
        assert "pair_count" in summary["count_note"]
        assert "pair_count" not in summary["by_gate_type"]["sx"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_ignores_the_row_parameters(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="summary", qubits=[0], sort_by="readout_error", limit=1)

        assert "rows" not in result
        assert "available_views" in result


class TestRawView:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_full_response_plus_the_summary(self, call: Any) -> None:
        properties = _properties()
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))

        result = await call(view="raw")

        assert result["gates"] == properties["gates"]
        assert result["qubits"] == properties["qubits"]
        assert "by_gate_type" in result["calibration_summary"]
        assert "available_views" not in result


class TestViewValidation:
    @pytest.mark.asyncio
    @respx.mock
    async def test_unknown_view_lists_the_valid_ones_without_calling_the_api(
        self, call: Any
    ) -> None:
        route = respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json={}))

        with pytest.raises(ValueError, match=r"view.*summary.*qubits.*couplers.*raw.*'bogus'"):
            await call(view="bogus")

        assert not route.called


def _rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    return result["rows"]


class TestQubitsView:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_one_compact_row_per_qubit_in_index_order(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits")

        assert [row["qubit"] for row in _rows(result)] == [0, 1, 2, 3]
        assert _rows(result)[0] == {
            "qubit": 0,
            "t1_us": 100.0,
            "t2_us": 200.0,
            "readout_error": 0.01,
            "init_error": 0.001,
        }
        assert result["total_rows"] == 4
        assert result["truncated"] is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_leaves_out_missing_values_instead_of_reporting_zero(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        rows = _rows(await call(view="qubits"))

        assert "t1_us" not in rows[2]
        assert "t2_us" not in rows[2]
        assert "init_error" not in rows[1]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_readout_error_of_exactly_zero_is_flagged_as_not_measured(
        self, call: Any
    ) -> None:
        properties = _properties()
        for row in properties["qubits"][:2]:
            for parameter in row:
                if parameter["name"] == "readout_error":
                    parameter["value"] = 0
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))

        result = await call(view="qubits")
        one = await call(view="qubits", qubits=[3])

        assert _rows(result)[0]["readout_error"] == 0
        assert result["unmeasured_readout_count"] == 2
        assert "not measure" in result["readout_note"]
        assert "readout_note" not in one

    @pytest.mark.asyncio
    @respx.mock
    async def test_measured_readout_errors_have_no_readout_note(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits")

        assert "unmeasured_readout_count" not in result
        assert "readout_note" not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_qubits_filter_selects_only_the_listed_qubits(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits", qubits=[3, 1])

        assert [row["qubit"] for row in _rows(result)] == [1, 3]
        assert result["total_rows"] == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_include_gates_adds_error_and_length_for_those_gates_only(
        self, call: Any
    ) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        row = _rows(await call(view="qubits", include_gates=["sx"]))[1]

        assert row["sx"] == {"gate_error": 0.003, "gate_length_ns": 32.0}
        assert "x" not in row
        assert "measure" not in row

    @pytest.mark.asyncio
    @respx.mock
    async def test_sort_by_orders_worst_first_for_error_metrics(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits", sort_by="readout_error")

        # Qubit 3 has the highest readout error, but it is unusable, so it is not ranked.
        assert [row["qubit"] for row in _rows(result)] == [1, 2, 0]

    @pytest.mark.asyncio
    @respx.mock
    async def test_sort_by_orders_lowest_first_for_coherence_times(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits", sort_by="t1_us")

        # Qubit 2 has no T1, so it cannot be ranked and goes last. Qubit 3 is unusable.
        assert [row["qubit"] for row in _rows(result)] == [0, 1, 2]

    @pytest.mark.asyncio
    @respx.mock
    async def test_limit_caps_the_rows_and_flags_the_truncation(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits", sort_by="readout_error", limit=2)

        assert [row["qubit"] for row in _rows(result)] == [1, 2]
        assert result["total_rows"] == 3
        assert result["truncated"] is True

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_limit_above_the_row_count_is_not_a_truncation(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits", limit=10)

        assert result["truncated"] is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_unusable_qubits_are_listed_apart_and_never_ranked(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        # Qubit 3 has an sx gate_error of 1, so it is unusable. Without it, qubit 1 is the worst.
        result = await call(view="qubits", include_gates=["sx"], sort_by="sx", limit=1)

        assert [row["qubit"] for row in _rows(result)] == [1]
        assert result["unusable"] == [{"qubit": 3, "gates": ["sx", "x"]}]
        assert result["unusable_count"] == 1
        assert "broken" not in result
        assert result["total_rows"] == 3
        assert result["truncated"] is True

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize("sort_by", ["readout_error", "t1_us", "init_error"])
    async def test_an_unusable_qubit_is_never_ranked_by_any_metric(
        self, call: Any, sort_by: str
    ) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits", sort_by=sort_by)

        # Qubit 3 is unusable because its sx gate_error is 1, which is not the metric sorted by.
        assert 3 not in [row["qubit"] for row in _rows(result)]
        assert [entry["qubit"] for entry in result["unusable"]] == [3]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_readout_error_of_one_makes_a_qubit_unusable(self, call: Any) -> None:
        properties = _properties()
        properties["qubits"][0] = _qubit(100.0, 200.0, 1.0, 0.001)
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))

        result = await call(view="qubits", sort_by="readout_error")

        assert {"qubit": 0, "gates": [], "readout_error": 1.0} in result["unusable"]
        assert 0 not in [row["qubit"] for row in _rows(result)]
        assert result["unusable_count"] == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_without_sort_by_the_rows_still_include_every_qubit(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        result = await call(view="qubits")

        assert [row["qubit"] for row in _rows(result)] == [0, 1, 2, 3]
        assert result["unusable_count"] == 1

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"sort_by": "bogus"}, r"sort_by.*readout_error.*'bogus'"),
            ({"include_gates": ["bogus"]}, r"include_gates.*sx.*'bogus'"),
            ({"limit": 0}, r"limit.*positive"),
        ],
    )
    async def test_invalid_arguments_name_the_valid_values(
        self, call: Any, kwargs: dict[str, Any], message: str
    ) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))

        with pytest.raises(ValueError, match=message):
            await call(view="qubits", **kwargs)


_CONFIGURATION_URL = f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/configuration"


def _configuration(*two_qubit_gates: tuple[str, list[str]]) -> dict[str, Any]:
    """A configuration with the given two-qubit gates, as (name, parameters) pairs."""
    pairs = [[0, 1], [1, 0]]
    gates = [{"name": "sx", "parameters": [], "coupling_map": [[0], [1]]}]
    gates += [
        {"name": name, "parameters": parameters, "coupling_map": pairs}
        for name, parameters in two_qubit_gates
    ]
    # A gate with an empty coupling map must not break the lookup.
    gates.append({"name": "delay", "parameters": ["t"], "coupling_map": []})
    return {
        "basis_gates": ["sx", *(name for name, _ in two_qubit_gates)],
        "gates": gates,
    }


def _mock_properties_and_configuration(configuration: dict[str, Any] | httpx.Response) -> Any:
    respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))
    response = (
        configuration
        if isinstance(configuration, httpx.Response)
        else httpx.Response(200, json=configuration)
    )
    return respx.get(_CONFIGURATION_URL).mock(return_value=response)


class TestCouplersView:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_one_row_per_undirected_pair_for_the_default_gate(
        self, call: Any
    ) -> None:
        _mock_properties_and_configuration(_configuration(("cz", []), ("rzz", ["theta"])))

        result = await call(view="couplers")

        assert result["gate"] == "cz"
        assert _rows(result) == [
            {"qubits": [0, 1], "gate_error": 0.01, "gate_length_ns": 68.0},
            {"qubits": [1, 2], "gate_error": 0.03, "gate_length_ns": 68.0},
        ]
        assert result["total_rows"] == 2
        assert result["truncated"] is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_default_gate_is_the_device_gate_without_parameters(self, call: Any) -> None:
        # rzz sorts after cz in every preference order, so only the parameters can pick it.
        _mock_properties_and_configuration(_configuration(("cz", ["theta"]), ("rzz", [])))

        result = await call(view="couplers")

        assert result["gate"] == "rzz"
        assert result["default_gate_source"] == "configuration"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_new_device_gate_is_chosen_without_any_server_change(self, call: Any) -> None:
        _mock_properties_and_configuration(_configuration(("zzz", []), ("rzz", ["theta"])))
        properties = _properties()
        properties["gates"] += _both_directions("zzz", (0, 1), 0.5, 10)
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))

        result = await call(view="couplers")

        assert result["gate"] == "zzz"

    @pytest.mark.asyncio
    @respx.mock
    async def test_reports_the_other_two_qubit_gates_that_can_be_requested(self, call: Any) -> None:
        _mock_properties_and_configuration(_configuration(("cz", []), ("rzz", ["theta"])))

        result = await call(view="couplers")

        assert result["available_gates"] == ["cz", "rzz"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_explicit_gate_skips_the_configuration_call(self, call: Any) -> None:
        config_route = _mock_properties_and_configuration(_configuration(("cz", [])))

        result = await call(view="couplers", gate="rzz")

        assert result["gate"] == "rzz"
        assert result["default_gate_source"] == "requested"
        assert _rows(result)[0]["gate_error"] == pytest.approx(0.001)
        assert not config_route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_configuration_call_uses_the_same_calibration_snapshot(
        self, call: Any
    ) -> None:
        config_route = _mock_properties_and_configuration(_configuration(("cz", [])))

        await call(view="couplers", calibration_id="cal-7", instance_crn=None)

        assert config_route.calls.last.request.url.params["calibration_id"] == "cal-7"

    @pytest.mark.asyncio
    @respx.mock
    async def test_falls_back_to_the_preference_order_when_the_configuration_fails(
        self, call: Any
    ) -> None:
        _mock_properties_and_configuration(httpx.Response(500, json={"error": "boom"}))

        result = await call(view="couplers")

        assert result["gate"] == "cz"
        assert result["default_gate_source"] == "properties"
        assert result["available_gates"] == ["cz", "rzz"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_qubits_filter_keeps_pairs_that_touch_any_listed_qubit(self, call: Any) -> None:
        _mock_properties_and_configuration(_configuration(("cz", [])))

        result = await call(view="couplers", qubits=[2])

        assert [row["qubits"] for row in _rows(result)] == [[1, 2]]

    @pytest.mark.asyncio
    @respx.mock
    async def test_sort_by_gate_error_ranks_worst_first_and_limit_caps(self, call: Any) -> None:
        _mock_properties_and_configuration(_configuration(("cz", [])))

        result = await call(view="couplers", sort_by="gate_error", limit=1)

        assert [row["qubits"] for row in _rows(result)] == [[1, 2]]
        assert result["total_rows"] == 2
        assert result["truncated"] is True

    @pytest.mark.asyncio
    @respx.mock
    async def test_unusable_pairs_are_listed_apart_and_never_ranked(self, call: Any) -> None:
        _mock_properties_and_configuration(_configuration(("cz", [])))

        result = await call(view="couplers", sort_by="gate_error")

        assert result["unusable"] == [{"qubits": [2, 3]}]
        assert result["unusable_count"] == 1
        assert "broken" not in result
        assert [2, 3] not in [row["qubits"] for row in _rows(result)]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"gate": "bogus"}, r"gate.*cz.*rzz.*'bogus'"),
            ({"sort_by": "bogus"}, r"sort_by.*gate_error.*gate_length_ns.*'bogus'"),
            ({"limit": -1}, r"limit.*positive"),
        ],
    )
    async def test_invalid_arguments_name_the_valid_values(
        self, call: Any, kwargs: dict[str, Any], message: str
    ) -> None:
        _mock_properties_and_configuration(_configuration(("cz", [])))

        with pytest.raises(ValueError, match=message):
            await call(view="couplers", **kwargs)

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_backend_without_two_qubit_gates_is_an_invalid_request(self, call: Any) -> None:
        properties = _properties()
        properties["gates"] = [g for g in properties["gates"] if len(g["qubits"]) == 1]
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))
        respx.get(_CONFIGURATION_URL).mock(return_value=httpx.Response(500, json={}))

        with pytest.raises(ValueError, match="no two-qubit gates"):
            await call(view="couplers")


class TestCalibrationContext:
    """The rows describe one calibration. Say which, and whether it is the latest."""

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize("view", ["qubits", "couplers"])
    async def test_the_latest_calibration_says_so_and_warns_that_it_changes(
        self, call: Any, view: str
    ) -> None:
        _mock_properties_and_configuration(_configuration(("cz", [])))

        result = await call(view=view)

        assert result["calibrated_at"] == "2026-10-01T16:00:00Z"
        assert result["is_latest"] is True
        assert result["calibration_note"].startswith("Latest calibration at 2026-10-01T16:00:00Z")
        assert "throughout the day" in result["calibration_note"]
        assert "monitoring flagged" in result["calibration_note"]
        assert "recalibrated often" not in result["calibration_note"]
        assert "hourly" not in result["calibration_note"]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize("view", ["qubits", "couplers"])
    @pytest.mark.parametrize(
        "kwargs", [{"updated_before": "2026-09-01T00:00:00Z"}, {"calibration_id": "cal-7"}]
    )
    async def test_a_historical_calibration_is_not_called_the_latest(
        self, call: Any, view: str, kwargs: dict[str, Any]
    ) -> None:
        _mock_properties_and_configuration(_configuration(("cz", [])))

        result = await call(view=view, **kwargs)

        assert result["is_latest"] is False
        assert result["calibration_note"].startswith(
            "Historical calibration at 2026-10-01T16:00:00Z"
        )
        assert "latest calibration" in result["calibration_note"]
        assert "now" not in result["calibration_note"].lower().split()

    @pytest.mark.asyncio
    @respx.mock
    async def test_without_a_calibration_date_the_note_does_not_invent_one(self, call: Any) -> None:
        properties = _properties()
        del properties["last_update_date"]
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))

        result = await call(view="qubits")

        assert "calibrated_at" not in result
        assert "None" not in result["calibration_note"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_unusable_is_an_empty_list_when_nothing_is_unusable(self, call: Any) -> None:
        properties = _properties()
        properties["gates"] = [
            g for g in properties["gates"] if g["qubits"] not in ([3], [2, 3], [3, 2])
        ]
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))

        result = await call(view="qubits", include_gates=["sx"])

        assert result["unusable"] == []
        assert result["unusable_count"] == 0


def _full_configuration() -> dict[str, Any]:
    """A four-qubit line, with every coupler listed in both directions, as the API does."""
    pairs = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
    return {
        "backend_name": "ibm_test",
        "n_qubits": 4,
        "basis_gates": ["sx", "cz", "rzz"],
        "coupling_map": pairs,
        "coords": [[1, 1], [2, 1], [3, 1], [4, 1]],
        "gates": [
            {"name": "sx", "parameters": [], "coupling_map": [[0], [1], [2], [3]]},
            {"name": "cz", "parameters": [], "coupling_map": pairs},
            {"name": "rzz", "parameters": ["theta"], "coupling_map": pairs},
            {"name": "delay", "parameters": ["t"], "coupling_map": []},
        ],
        "meas_map": [[0, 1, 2, 3]],
    }


@pytest.fixture
def call_configuration(http_client: httpx.AsyncClient, token_provider: AsyncMock) -> Any:
    async def _call(**kwargs: Any) -> Any:
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        return await get_backend_configuration(
            client, policy_client, token_provider, id="ibm_test", **kwargs
        )

    return _call


_BACKENDS_URL = f"{_RUNTIME_BASE_URL}/v1/backends"


def _backend_list(*devices: dict[str, Any]) -> httpx.Response:
    """A ``GET /v1/backends`` response with the fields the API really returns."""
    return httpx.Response(200, json={"devices": list(devices)})


def _listed(name: str = "ibm_test", physical_qubits: int | None = 11) -> dict[str, Any]:
    device: dict[str, Any] = {
        "name": name,
        "status": {"name": "online"},
        "qubits": 4,
        "processor_type": {"family": "Nighthawk", "revision": "2"},
        "queue_length": 0,
    }
    if physical_qubits is not None:
        device["physical_qubits"] = physical_qubits
    return device


class TestConfigurationTopologyView:
    @pytest.mark.asyncio
    @respx.mock
    async def test_the_full_view_is_the_default_and_unchanged(
        self, call_configuration: Any
    ) -> None:
        configuration = _full_configuration()
        respx.get(_CONFIGURATION_URL).mock(return_value=httpx.Response(200, json=configuration))

        assert await call_configuration() == configuration
        assert await call_configuration(view="full") == configuration

    @pytest.mark.asyncio
    @respx.mock
    async def test_topology_lists_each_coupler_once_with_the_smaller_qubit_first(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        result = await call_configuration(view="topology")

        assert result["view"] == "topology"
        assert result["n_qubits"] == 4
        assert result["couplers"] == [[0, 1], [1, 2], [2, 3]]
        assert result["coords"] == [[1, 1], [2, 1], [3, 1], [4, 1]]

    @pytest.mark.asyncio
    @respx.mock
    async def test_topology_names_the_two_qubit_gates_that_run_on_those_couplers(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        result = await call_configuration(view="topology")

        assert result["two_qubit_gates"] == ["cz", "rzz"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_topology_says_it_is_the_layout_and_not_a_health_check(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        note = (await call_configuration(view="topology"))["note"]

        assert "layout" in note
        assert "backend_get_properties" in note
        assert "unusable" in note
        assert "now" not in note.lower().split()

    @pytest.mark.asyncio
    @respx.mock
    async def test_topology_leaves_out_the_rest_of_the_configuration(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        result = await call_configuration(view="topology")

        for field in ("basis_gates", "gates", "meas_map", "coupling_map"):
            assert field not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_topology_tolerates_a_configuration_without_coupling_data(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(return_value=httpx.Response(200, json={"n_qubits": 1}))
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        result = await call_configuration(view="topology")

        assert result["couplers"] == []
        assert result["coupler_count"] == 0
        assert result["two_qubit_gates"] == []
        assert "coords" not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_topology_forwards_the_calibration_id(self, call_configuration: Any) -> None:
        route = respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        await call_configuration(view="topology", calibration_id="cal-7")

        assert route.calls.last.request.url.params["calibration_id"] == "cal-7"

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_unknown_view_lists_the_valid_ones_without_calling_the_api(
        self, call_configuration: Any
    ) -> None:
        route = respx.get(_CONFIGURATION_URL).mock(return_value=httpx.Response(200, json={}))

        with pytest.raises(ValueError, match=r"view.*full.*topology.*'bogus'"):
            await call_configuration(view="bogus")

        assert not route.called


class TestTopologyPlatformCounts:
    """``physical_qubits`` comes from the platform's backend list. ``couplers`` is counted here."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_merges_physical_qubits_from_the_backend_list_and_counts_the_couplers(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(
            return_value=_backend_list(_listed("ibm_other", 99), _listed("ibm_test", 11))
        )

        result = await call_configuration(view="topology")

        assert result["physical_qubits"] == 11
        assert result["physical_qubits_source"] == "backend_list"
        assert result["coupler_count"] == 3

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_list_call_targets_the_same_instance(self, call_configuration: Any) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:other::"
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        list_route = respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        await call_configuration(view="topology", instance_crn=crn)

        assert list_route.calls.last.request.headers["Service-CRN"] == crn

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_backend_missing_from_the_list_is_reported_as_unavailable(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed("ibm_other")))

        result = await call_configuration(view="topology")

        assert "physical_qubits" not in result
        assert result["physical_qubits_source"] == "unavailable"
        assert result["couplers"] == [[0, 1], [1, 2], [2, 3]]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_listed_backend_without_the_field_is_reported_as_unavailable(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed(physical_qubits=None)))

        result = await call_configuration(view="topology")

        assert "physical_qubits" not in result
        assert result["physical_qubits_source"] == "unavailable"

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(500, json={"error": "boom"}),
            httpx.Response(200, json={"devices": None}),
            httpx.Response(200, json={}),
        ],
    )
    async def test_a_failing_or_empty_list_does_not_fail_the_view(
        self, call_configuration: Any, response: httpx.Response
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=response)

        result = await call_configuration(view="topology")

        assert result["physical_qubits_source"] == "unavailable"
        assert result["couplers"] == [[0, 1], [1, 2], [2, 3]]

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_full_view_never_calls_the_backend_list(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        list_route = respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        await call_configuration(view="full")

        assert not list_route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_note_says_physical_qubits_is_the_platforms_figure(
        self, call_configuration: Any
    ) -> None:
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_full_configuration())
        )
        respx.get(_BACKENDS_URL).mock(return_value=_backend_list(_listed()))

        note = (await call_configuration(view="topology"))["note"]

        assert "physical_qubits" in note
        assert "not a count of anything in the calibration" in note


def _calibration_cache() -> TtlCache[str, Any]:
    return TtlCache(ttl_seconds=600, max_entries=16)


class TestCalibrationPayloadCache:
    """A downloaded calibration payload is reused for a while, and the views say how old it is."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_second_view_of_the_same_calibration_does_not_download_it_again(
        self, call: Any
    ) -> None:
        route = respx.get(_PROPERTIES_URL).mock(
            return_value=httpx.Response(200, json=_properties())
        )
        cache = _calibration_cache()

        await call(view="qubits", calibration_cache=cache)
        await call(view="qubits", sort_by="readout_error", limit=2, calibration_cache=cache)
        await call(view="summary", calibration_cache=cache)

        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_couplers_view_reuses_the_configuration_too(self, call: Any) -> None:
        properties_route = respx.get(_PROPERTIES_URL).mock(
            return_value=httpx.Response(200, json=_properties())
        )
        config_route = respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(200, json=_configuration(("cz", [])))
        )
        cache = _calibration_cache()

        await call(view="couplers", calibration_cache=cache)
        await call(view="couplers", sort_by="gate_error", calibration_cache=cache)

        assert properties_route.call_count == 1
        assert config_route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_no_cache_means_every_call_downloads(self, call: Any) -> None:
        route = respx.get(_PROPERTIES_URL).mock(
            return_value=httpx.Response(200, json=_properties())
        )

        await call(view="qubits")
        await call(view="qubits")

        assert route.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        "other",
        [
            {"calibration_id": "cal-7"},
            {"updated_before": "2026-09-01T00:00:00Z"},
            {"instance_crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:other::"},
        ],
    )
    async def test_a_different_calibration_or_instance_is_a_different_entry(
        self, call: Any, other: dict[str, Any]
    ) -> None:
        route = respx.get(_PROPERTIES_URL).mock(
            return_value=httpx.Response(200, json=_properties())
        )
        cache = _calibration_cache()

        await call(view="qubits", calibration_cache=cache)
        await call(view="qubits", calibration_cache=cache, **other)

        assert route.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_download_is_not_cached(self, call: Any) -> None:
        respx.get(_PROPERTIES_URL).mock(
            side_effect=[httpx.Response(500, json={}), httpx.Response(200, json=_properties())]
        )
        cache = _calibration_cache()

        with pytest.raises(ApiError):
            await call(view="qubits", calibration_cache=cache)
        result = await call(view="qubits", calibration_cache=cache)

        assert result["total_rows"] == 4

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_cache_hit_does_not_hide_an_access_check_failure_for_another_instance(
        self, call: Any
    ) -> None:
        other = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:other::"

        def reply(request: httpx.Request) -> httpx.Response:
            if request.headers["Service-CRN"] == other:
                return httpx.Response(403, json={"message": "no access"})
            return httpx.Response(200, json=_properties())

        respx.get(_PROPERTIES_URL).mock(side_effect=reply)
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(200, json={"policies": []})
        )
        cache = _calibration_cache()

        await call(view="qubits", calibration_cache=cache)
        with pytest.raises(ApiError) as error:
            await call(view="qubits", calibration_cache=cache, instance_crn=other)

        assert error.value.status == 403

    @pytest.mark.asyncio
    @respx.mock
    async def test_concurrent_views_share_one_download(self, call: Any) -> None:
        route = respx.get(_PROPERTIES_URL).mock(
            return_value=httpx.Response(200, json=_properties())
        )
        cache = _calibration_cache()

        await asyncio.gather(
            call(view="qubits", calibration_cache=cache),
            call(view="summary", calibration_cache=cache),
            call(view="qubits", sort_by="t1_us", calibration_cache=cache),
        )

        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_views_say_how_old_the_cached_data_is(
        self, call: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=_properties()))
        cache = _calibration_cache()
        clock = [1000.0]
        monkeypatch.setattr("qiskit_ibm_runtime_mcp_server.utils.time.monotonic", lambda: clock[0])

        first = await call(view="qubits", calibration_cache=cache)
        clock[0] += 125.0
        second = await call(view="qubits", calibration_cache=cache)

        assert first["data_age_seconds"] == 0
        assert second["data_age_seconds"] == 125
        assert second["calibrated_at"] == "2026-10-01T16:00:00Z"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_cached_payload_is_not_changed_by_the_views(self, call: Any) -> None:
        properties = _properties()
        respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=properties))
        cache = _calibration_cache()

        first = await call(view="qubits", sort_by="readout_error", calibration_cache=cache)
        again = await call(view="qubits", sort_by="readout_error", calibration_cache=cache)
        raw = await call(view="raw", calibration_cache=cache)

        assert first["rows"] == again["rows"]
        assert raw["gates"] == properties["gates"]
        assert raw["qubits"] == properties["qubits"]
