# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Tests for public mode: the server without an API key, on public data only."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from fastmcp import Client, FastMCP

from qiskit_ibm_runtime_mcp_server.domains import backends, layouts, plots, public
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, build_default_headers
from qiskit_ibm_runtime_mcp_server.public_client import (
    BackendNotPublicError,
    CalibrationNotAvailableError,
    PublicBackendClient,
)
from qiskit_ibm_runtime_mcp_server.server import (
    _PUBLIC_SERVER_INSTRUCTIONS,
    _build_server,
    _Clients,
    _PublicClients,
    _register_public_tools,
    _register_tools,
    _resolve_config,
    _server_instructions,
)
from qiskit_ibm_runtime_mcp_server.utils import EnvironmentVariables


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


_FIXTURES = Path(__file__).parent / "fixtures"
_API = "https://quantum.cloud.ibm.com/api"
_PUBLIC = f"{_API}/v1/public/backends"

_PUBLIC_TOOL_NAMES = {
    "docs_search",
    "docs_get_page",
    "docs_list",
    "get_versions",
    "backend_list",
    "backend_get_status",
    "backend_get_configuration",
    "backend_get_properties",
    "backend_find_layout",
    "plot",
    "account_connect",
}


# Tools of the 0.6.3 server that the authenticated descriptions mention.
_OLD_TOOL_NAMES = {
    "find_optimal_qubit_chains",
    "find_optimal_qv_qubits",
    "run_sampler_tool",
    "run_estimator_tool",
}


def _public_config(**overrides: object) -> EnvironmentVariables:
    return EnvironmentVariables.model_validate(overrides)


# A 2 x 2 square device: 0-1, 1-3, 3-2, 2-0, coupled by cz.
_SQUARE = [(0, 1), (1, 3), (3, 2), (2, 0)]


def _properties(name: str, gate_error: float = 0.002) -> dict[str, Any]:
    return {
        "backend_name": name,
        "backend_version": "1.0.0",
        "last_update_date": "2026-12-30T10:00:00Z",
        "qubits": [
            [
                {"name": "T1", "unit": "us", "value": 200.0},
                {"name": "T2", "unit": "us", "value": 150.0},
                {"name": "readout_error", "unit": "", "value": 0.01 + q / 1000},
            ]
            for q in range(4)
        ],
        "gates": [
            {
                "gate": "cz",
                "qubits": list(pair),
                "parameters": [
                    {"name": "gate_error", "unit": "", "value": gate_error},
                    {"name": "gate_length", "unit": "ns", "value": 68},
                ],
            }
            for a, b in _SQUARE
            for pair in ((a, b), (b, a))
        ],
        "general": [],
    }


def _configuration(name: str) -> dict[str, Any]:
    coupling = [list(pair) for a, b in _SQUARE for pair in ((a, b), (b, a))]
    return {
        "backend_name": name,
        "n_qubits": 4,
        "coupling_map": coupling,
        "coords": [[1, 1], [2, 1], [1, 2], [2, 2]],
        "gates": [{"name": "cz", "coupling_map": coupling, "parameters": []}],
    }


_DEVICES = [
    {
        "name": "ibm_alpha",
        "status": {"name": "online", "reason": "available"},
        "qubits": 4,
        "physical_qubits": 9,
        "queue_length": 7,
        "performance_metrics": {
            "two_q_error_best": {"value": 0.001},
            "two_q_error_median": {"value": 0.002},
            "readout_error_median": {"value": 0.01},
        },
    },
    {
        "name": "ibm_beta",
        "status": {"name": "paused", "reason": "maintenance"},
        "qubits": 4,
        "physical_qubits": 9,
        "queue_length": 0,
        "performance_metrics": {
            "two_q_error_best": {"value": 0.002},
            "two_q_error_median": {"value": 0.002},
            "readout_error_median": {"value": 0.01},
        },
    },
]


def _serve_public(gate_errors: dict[str, float] | None = None) -> dict[str, respx.Route]:
    """Mock the public routes of ibm_alpha and ibm_beta, and an unknown backend's 404."""
    routes = {
        "list": respx.get(_PUBLIC).mock(
            return_value=httpx.Response(200, json={"devices": _DEVICES})
        ),
    }
    for name, error in (gate_errors or {"ibm_alpha": 0.001, "ibm_beta": 0.01}).items():
        routes[f"{name}/properties"] = respx.get(f"{_PUBLIC}/{name}/properties").mock(
            return_value=httpx.Response(200, json=_properties(name, error))
        )
        routes[f"{name}/configuration"] = respx.get(f"{_PUBLIC}/{name}/configuration").mock(
            return_value=httpx.Response(200, json=_configuration(name))
        )
    respx.get(url__regex=rf"{re.escape(_PUBLIC)}/ibm_unknown/.*").mock(
        return_value=httpx.Response(
            404, json={"errors": [{"code": "not_found", "message": "device not found"}]}
        )
    )
    return routes


def _assert_no_authorization() -> None:
    assert respx.calls, "no request was sent"
    for call in respx.calls:
        assert "Authorization" not in call.request.headers, call.request.url
        assert call.request.url.path.startswith("/api/v1/public/"), call.request.url


@pytest.fixture
async def public_clients() -> AsyncIterator[_PublicClients]:
    built = _PublicClients(_public_config())
    yield built
    await built.aclose()


@pytest.fixture
def public_mcp(public_clients: _PublicClients) -> FastMCP:
    server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
    _register_public_tools(server, public_clients)
    return server


async def _call(server: FastMCP, name: str, arguments: dict[str, Any]) -> Any:
    async with Client(server) as client:
        result = await client.call_tool(name, arguments)
    return result.structured_content


# ---- configuration and mode selection ------------------------------------------------------


class TestConfiguration:
    def test_no_key_is_public_mode(self) -> None:
        config = EnvironmentVariables.model_validate({})
        assert config.ibm_cloud_api_key is None
        assert config.public_mode is True

    def test_an_empty_key_is_public_mode(self) -> None:
        config = EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": ""})
        assert config.ibm_cloud_api_key is None
        assert config.public_mode is True

    def test_a_key_is_not_public_mode(self) -> None:
        config = EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "k"})
        assert config.public_mode is False

    def test_the_authenticated_clients_need_a_key(self) -> None:
        with pytest.raises(ValueError, match="API key"):
            _Clients(_public_config())

    async def test_build_server_without_a_key_is_public(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            server, clients = _build_server(
                _public_config(READ_ONLY_MODE="true", IBM_QUANTUM_SERVICE_CRN="crn:x")
            )
        try:
            assert isinstance(clients, _PublicClients)
            assert server.instructions == _PUBLIC_SERVER_INSTRUCTIONS
            assert {tool.name for tool in await server.list_tools()} == _PUBLIC_TOOL_NAMES
            messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
            assert sum("public mode" in message for message in messages) == 1
        finally:
            await clients.aclose()

    async def test_build_server_with_a_key_is_unchanged(self) -> None:
        server, clients = _build_server(
            EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "k"})
        )
        try:
            assert isinstance(clients, _Clients)
            assert server.instructions == _server_instructions(read_only=False)
            assert len(await server.list_tools()) == 45
        finally:
            await clients.aclose()


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


async def _authenticated_listing(read_only: bool) -> list[list[str]]:
    """``[name, sha256 of the full MCP tool definition]`` for each tool, in registration order."""
    clients = _Clients(
        EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "fake-key", "READ_ONLY_MODE": str(read_only).lower()}
        )
    )
    server = FastMCP(name="x", version="0.1.0")
    _register_tools(server, clients)
    try:
        tools = await server.list_tools()
    finally:
        await clients.aclose()
    return [
        [tool.name, _digest(tool.to_mcp_tool().model_dump(mode="json", exclude_none=True))]
        for tool in tools
    ]


async def _record_authenticated_listing() -> dict[str, Any]:
    return {
        "full": await _authenticated_listing(False),
        "read_only": await _authenticated_listing(True),
        "instructions_full": _digest(_server_instructions(False)),
        "instructions_read_only": _digest(_server_instructions(True)),
    }


class TestAuthenticatedListingIsUnchanged:
    """With a key, every tool's name, description, and schemas are exactly as recorded.

    After a deliberate change to an authenticated tool or the instructions, regenerate the
    recording with ``uv run python tests/test_public_mode.py --record``, and check in the diff of
    ``tests/fixtures/authenticated_tool_listing.json`` that only the intended tools changed.
    """

    @pytest.mark.parametrize("read_only", [False, True])
    async def test_matches_the_recorded_listing(self, read_only: bool) -> None:
        recorded = json.loads((_FIXTURES / "authenticated_tool_listing.json").read_text())
        key = "read_only" if read_only else "full"

        assert await _authenticated_listing(read_only) == recorded[key]

    @pytest.mark.parametrize("read_only", [False, True])
    def test_the_instructions_match_the_recorded_ones(self, read_only: bool) -> None:
        recorded = json.loads((_FIXTURES / "authenticated_tool_listing.json").read_text())
        key = "instructions_read_only" if read_only else "instructions_full"

        assert _digest(_server_instructions(read_only)) == recorded[key]


# ---- the public tool set and its wording ---------------------------------------------------


class TestPublicToolSet:
    async def test_registers_exactly_the_public_tools(self, public_mcp: FastMCP) -> None:
        assert {tool.name for tool in await public_mcp.list_tools()} == _PUBLIC_TOOL_NAMES

    async def test_no_tool_takes_an_instance_or_account(self, public_mcp: FastMCP) -> None:
        for tool in await public_mcp.list_tools():
            properties = tool.to_mcp_tool().input_schema.get("properties", {})
            for name in properties:
                assert "instance" not in name and "account" not in name, (tool.name, name)
                assert name not in {"region", "user_id", "job_id"}, (tool.name, name)

    async def test_descriptions_name_no_instance_account_or_missing_tool(
        self, public_mcp: FastMCP
    ) -> None:
        recorded = json.loads((_FIXTURES / "authenticated_tool_listing.json").read_text())
        missing = ({name for name, _ in recorded["full"]} - _PUBLIC_TOOL_NAMES) | _OLD_TOOL_NAMES
        for tool in await public_mcp.list_tools():
            text = json.dumps(tool.to_mcp_tool().model_dump(mode="json", exclude_none=True))
            assert "instance_crn" not in text, tool.name
            for name in missing:
                assert not re.search(rf"\b{name}\b", text), (tool.name, name)
            if tool.name != "account_connect":
                assert not re.search(r"\binstances?\b", text, re.IGNORECASE), tool.name
                assert not re.search(r"\baccounts?\b", text, re.IGNORECASE), tool.name

    async def test_plot_offers_only_the_backend_charts(self, public_mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await public_mcp.list_tools()}
        schema = tools["plot"].to_mcp_tool().input_schema

        assert schema["properties"]["chart"]["enum"] == ["backend_properties", "topology"]
        assert set(schema["properties"]) == {
            "chart",
            "format",
            "width",
            "height",
            "backend_id",
            "metric",
            "gate",
            "layout",
        }

    async def test_calibration_inputs_are_kept(self, public_mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await public_mcp.list_tools()}

        def inputs(name: str) -> set[str]:
            return set(tools[name].to_mcp_tool().input_schema["properties"])

        assert {"calibration_id", "updated_before"} <= inputs("backend_get_properties")
        assert {"calibration_id", "updated_before"} <= inputs("backend_find_layout")
        assert "calibration_id" in inputs("backend_get_configuration")
        assert inputs("backend_get_status") == {"id"}
        assert inputs("backend_list") == set()

    def test_the_public_instructions(self) -> None:
        text = " ".join(_PUBLIC_SERVER_INSTRUCTIONS.split())

        assert "without an API key" in text
        assert "account_connect" in text
        assert "IBM Cloud API key" in text
        for name in _PUBLIC_TOOL_NAMES - {"account_connect"}:
            assert name in text, name
        assert "instance_crn" not in text
        assert "Runtime API" not in text


# ---- the public client ---------------------------------------------------------------------


class TestPublicBackendClient:
    @pytest.fixture
    async def client(self) -> AsyncIterator[PublicBackendClient]:
        async with httpx.AsyncClient() as http:
            yield PublicBackendClient(http, _API, build_default_headers(None, None))

    @respx.mock
    async def test_reads_the_public_path_without_a_token(self, client: PublicBackendClient) -> None:
        route = respx.get(f"{_PUBLIC}/ibm_alpha/properties").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )

        result = await client.request(
            "GET",
            "/v1/backends/ibm_alpha/properties",
            params={"calibration_id": "slow_gates_ac", "updated_before": "2026-12-01T00:00:00Z"},
        )

        assert result == {"ok": True}
        request = route.calls.last.request
        assert "Authorization" not in request.headers
        assert "Service-CRN" not in request.headers
        assert (
            request.headers["IBM-API-Version"]
            == build_default_headers(None, None)["IBM-API-Version"]
        )
        assert request.url.params["calibration_id"] == "slow_gates_ac"
        assert request.url.params["updated_before"] == "2026-12-01T00:00:00Z"

    async def test_refuses_anything_but_a_backend_read(self, client: PublicBackendClient) -> None:
        with pytest.raises(ApiError) as raised:
            await client.request("GET", "/v1/jobs")
        assert raised.value.body["error"] == "needs_api_key"
        with pytest.raises(ApiError):
            await client.request("POST", "/v1/backends")

    @respx.mock
    async def test_an_unknown_calibration_id_is_not_found(
        self, client: PublicBackendClient
    ) -> None:
        respx.get(f"{_PUBLIC}/ibm_alpha/properties").mock(
            return_value=httpx.Response(
                403,
                json={
                    "errors": [
                        {
                            "code": 1366,
                            "message": "You are not authorized to use custom calibrations "
                            "with your current service plan.",
                        }
                    ]
                },
            )
        )

        with pytest.raises(CalibrationNotAvailableError) as raised:
            await client.request(
                "GET",
                "/v1/backends/ibm_alpha/properties",
                params={"calibration_id": "nope"},
            )

        error = raised.value
        assert error.status == 404
        assert error.body["error"] == "calibration_not_found"
        assert error.body["calibration_id"] == "nope"
        assert "not found or is not available" in error.body["message"]
        assert "plan" not in error.body["message"].lower()

    @respx.mock
    async def test_an_unknown_backend_names_the_public_backends(
        self, client: PublicBackendClient
    ) -> None:
        _serve_public()

        with pytest.raises(BackendNotPublicError) as raised:
            await client.request("GET", "/v1/backends/ibm_unknown/configuration")

        body = raised.value.body
        assert raised.value.status == 404
        assert body["error"] == "backend_not_found"
        assert body["backend"] == "ibm_unknown"
        assert body["public_backends"] == ["ibm_alpha", "ibm_beta"]
        assert "API key" in body["message"]

    @respx.mock
    async def test_the_listing_is_cached(self, client: PublicBackendClient) -> None:
        routes = _serve_public()

        await client.request("GET", "/v1/backends")
        await client.request("GET", "/v1/backends")

        assert routes["list"].call_count == 1


# ---- the public tools ----------------------------------------------------------------------


class TestPublicTools:
    @respx.mock
    async def test_backend_list(self, public_mcp: FastMCP) -> None:
        _serve_public()

        content = await _call(public_mcp, "backend_list", {})

        assert [device["name"] for device in content["devices"]] == ["ibm_alpha", "ibm_beta"]
        assert content["devices"][1]["placeholder_metrics"] is True
        assert "placeholder_metrics" not in content["devices"][0]
        assert "API key" in content["note"]
        _assert_no_authorization()

    @respx.mock
    async def test_backend_get_status(self, public_mcp: FastMCP) -> None:
        _serve_public()

        content = await _call(public_mcp, "backend_get_status", {"id": "ibm_beta"})

        assert content["name"] == "ibm_beta"
        assert content["status"] == {"name": "paused", "reason": "maintenance"}
        assert content["queue_length"] == 0
        _assert_no_authorization()

    @respx.mock
    async def test_backend_get_status_of_an_unknown_backend(self, public_mcp: FastMCP) -> None:
        _serve_public()

        content = await _call(public_mcp, "backend_get_status", {"id": "ibm_unknown"})

        assert content["status"] == 404
        assert content["body"]["error"] == "backend_not_found"
        assert content["body"]["public_backends"] == ["ibm_alpha", "ibm_beta"]

    @respx.mock
    async def test_backend_get_configuration_topology(self, public_mcp: FastMCP) -> None:
        routes = _serve_public()

        content = await _call(
            public_mcp,
            "backend_get_configuration",
            {"id": "ibm_alpha", "view": "topology", "calibration_id": "slow_gates_ac"},
        )

        assert content["couplers"] == [[0, 1], [0, 2], [1, 3], [2, 3]]
        assert content["physical_qubits"] == 9
        assert content["physical_qubits_source"] == "backend_list"
        request = routes["ibm_alpha/configuration"].calls.last.request
        assert request.url.params["calibration_id"] == "slow_gates_ac"
        _assert_no_authorization()

    @respx.mock
    async def test_backend_get_configuration_of_an_unknown_backend(
        self, public_mcp: FastMCP
    ) -> None:
        _serve_public()

        content = await _call(public_mcp, "backend_get_configuration", {"id": "ibm_unknown"})

        assert content["body"]["error"] == "backend_not_found"

    @respx.mock
    async def test_backend_get_properties_passes_the_calibration_through(
        self, public_mcp: FastMCP
    ) -> None:
        routes = _serve_public()

        summary = await _call(
            public_mcp,
            "backend_get_properties",
            {
                "id": "ibm_alpha",
                "calibration_id": "slow_gates_ac",
                "updated_before": "2026-12-01T00:00:00Z",
            },
        )
        couplers = await _call(
            public_mcp, "backend_get_properties", {"id": "ibm_alpha", "view": "couplers"}
        )

        assert summary["backend_name"] == "ibm_alpha"
        assert "cz" in summary["calibration_summary"]["by_gate_type"]
        params = routes["ibm_alpha/properties"].calls[0].request.url.params
        assert params["calibration_id"] == "slow_gates_ac"
        assert params["updated_before"] == "2026-12-01T00:00:00Z"
        assert couplers["gate"] == "cz"
        assert couplers["default_gate_source"] == "configuration"
        assert len(couplers["rows"]) == 4
        _assert_no_authorization()

    @respx.mock
    async def test_an_unknown_calibration_id(self, public_mcp: FastMCP) -> None:
        respx.get(f"{_PUBLIC}/ibm_alpha/properties").mock(
            return_value=httpx.Response(403, json={"errors": [{"code": 1366, "message": "x"}]})
        )

        content = await _call(
            public_mcp, "backend_get_properties", {"id": "ibm_alpha", "calibration_id": "nope"}
        )

        assert content["status"] == 404
        assert content["body"]["error"] == "calibration_not_found"
        assert "access_check" not in content["body"]

    @respx.mock
    async def test_backend_find_layout_on_one_backend(self, public_mcp: FastMCP) -> None:
        _serve_public()

        content = await _call(
            public_mcp, "backend_find_layout", {"id": "ibm_alpha", "num_qubits": 3}
        )

        assert len(content["layouts"]) == 3
        assert content["search"]["method"] == "exact"
        assert "instance_crn" not in content
        _assert_no_authorization()

    @respx.mock
    async def test_backend_find_layout_on_every_public_backend(self, public_mcp: FastMCP) -> None:
        _serve_public()

        content = await _call(
            public_mcp, "backend_find_layout", {"num_qubits": 4, "shape": "ladder"}
        )

        assert content["searched"] == "every_backend"
        assert content["backends_searched"] == 2
        assert content["backends_with_layout"] == ["ibm_alpha", "ibm_beta"]
        assert all("instance_crn" not in entry for entry in content["best"])
        assert "unsearched_instances" not in content
        _assert_no_authorization()

    @respx.mock
    async def test_plot_topology_as_text(self, public_mcp: FastMCP) -> None:
        _serve_public()

        async with Client(public_mcp) as client:
            result = await client.call_tool(
                "plot", {"chart": "topology", "backend_id": "ibm_alpha", "layout": [0, 1]}
            )

        content = result.structured_content
        assert content is not None
        assert content["chart"] == "topology"
        assert content["text"]
        assert "instance_crn" not in content
        _assert_no_authorization()

    @respx.mock
    async def test_plot_backend_properties(self, public_mcp: FastMCP) -> None:
        _serve_public()

        content = await _call(
            public_mcp,
            "plot",
            {"chart": "backend_properties", "backend_id": "ibm_alpha", "metric": "cz"},
        )

        assert content["chart"] == "backend_properties"
        _assert_no_authorization()

    async def test_account_connect(self, public_mcp: FastMCP) -> None:
        with respx.mock(assert_all_called=False) as router:
            content = await _call(public_mcp, "account_connect", {})
            assert not router.calls

        text = json.dumps(content)
        assert content["mode"] == "public"
        assert "https://quantum.cloud.ibm.com" in text
        assert "Open plan" in text
        assert "IBM_CLOUD_API_KEY" in text
        assert "restart" in text.lower()
        snippet = content["config_example"]
        server = snippet["mcpServers"]["qiskit-ibm-runtime"]
        assert server["command"] == "uvx"
        assert server["args"] == ["qiskit-ibm-runtime-mcp-server"]
        assert set(server["env"]) == {"IBM_CLOUD_API_KEY"}
        assert content["with_an_api_key"]

    async def test_account_connect_description_says_when_to_use_it(
        self, public_mcp: FastMCP
    ) -> None:
        tools = {tool.name: tool for tool in await public_mcp.list_tools()}
        description = " ".join((tools["account_connect"].description or "").split())

        for topic in ("account", "instances", "jobs", "sessions", "usage", "IBM Quantum Functions"):
            assert topic in description, topic
        assert "running circuits" in description


# ---- round 2: review fixes -----------------------------------------------------------------

# Backend ids that must not change the request path or query (review finding I1).
_ODD_IDS = ["x/../../../jobs/abc", "ibm_boston?x=1", "ibm_boston#frag", "..", "%2e%2e", "."]

_CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::"


@pytest.fixture
async def authenticated_mcp() -> AsyncIterator[FastMCP]:
    built = _Clients(
        EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "fake-key", "IBM_QUANTUM_SERVICE_CRN": _CRN}
        )
    )
    built.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
    server = FastMCP(name="x", version="0.1.0")
    _register_tools(server, built)
    yield server
    await built.aclose()


class TestOddBackendIds:
    """A backend id is one path segment: it cannot reach another path or add a query."""

    _AUTHENTICATED_CALLS: ClassVar[list[tuple[str, str]]] = [
        ("backend_get_properties", "id"),
        ("backend_get_configuration", "id"),
        ("backend_get_status", "id"),
        ("backend_get_defaults", "id"),
        ("backend_find_layout", "id"),
        ("plot", "backend_id"),
    ]
    _PUBLIC_CALLS: ClassVar[list[tuple[str, str]]] = [
        ("backend_get_properties", "id"),
        ("backend_get_configuration", "id"),
        ("backend_get_status", "id"),
        ("backend_find_layout", "id"),
        ("plot", "backend_id"),
    ]

    @staticmethod
    def _arguments(tool: str, key: str, backend: str) -> dict[str, Any]:
        arguments: dict[str, Any] = {key: backend}
        if tool == "backend_find_layout":
            arguments["num_qubits"] = 2
        if tool == "plot":
            arguments["chart"] = "topology"
        return arguments

    @staticmethod
    def _assert_invalid(content: Any) -> None:
        assert content["status"] == 400, content
        assert content["body"]["error"] == "invalid_arguments", content

    @pytest.mark.parametrize("backend", _ODD_IDS)
    @respx.mock
    async def test_authenticated_tools_send_nothing(
        self, authenticated_mcp: FastMCP, backend: str
    ) -> None:
        for tool, key in self._AUTHENTICATED_CALLS:
            content = await _call(authenticated_mcp, tool, self._arguments(tool, key, backend))
            self._assert_invalid(content)
        assert not respx.calls

    @pytest.mark.parametrize("backend", _ODD_IDS)
    @respx.mock
    async def test_public_tools_send_nothing(self, public_mcp: FastMCP, backend: str) -> None:
        for tool, key in self._PUBLIC_CALLS:
            content = await _call(public_mcp, tool, self._arguments(tool, key, backend))
            self._assert_invalid(content)
        assert not respx.calls

    @pytest.mark.parametrize("backend", _ODD_IDS)
    @respx.mock
    async def test_the_public_client_refuses_an_escaping_path(self, backend: str) -> None:
        async with httpx.AsyncClient() as http:
            client = PublicBackendClient(http, _API, build_default_headers(None, None))
            with pytest.raises(ApiError):
                await client.request("GET", f"/v1/backends/{backend}/properties")
        assert not respx.calls

    def test_a_valid_id_is_quoted_into_one_segment(self) -> None:
        assert backends.backend_path("ibm_boston", "properties") == (
            "/v1/backends/ibm_boston/properties"
        )
        assert backends.backend_path("ibm-x.v2_1", "status") == "/v1/backends/ibm-x.v2_1/status"


_VERSIONS = {"versions": [{"version": "2026-04-15", "status": "live"}]}


class TestGetVersionsInPublicMode:
    @respx.mock
    async def test_reads_the_versions_without_a_token(self, public_mcp: FastMCP) -> None:
        route = respx.get(f"{_API}/v1/versions").mock(
            return_value=httpx.Response(200, json=_VERSIONS)
        )

        content = await _call(public_mcp, "get_versions", {})

        assert content == _VERSIONS
        assert route.calls.last.request.url.path == "/api/v1/versions"
        assert "Authorization" not in route.calls.last.request.headers
        assert "Service-CRN" not in route.calls.last.request.headers


class TestNoAccessCheckSkipWithAKey:
    """With a key, no backend or plot call gets ``None`` for the access-check clients."""

    async def test_every_call_gets_the_policy_client_and_token_provider(
        self, authenticated_mcp: FastMCP, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[str, Any, Any]] = []

        def spy(name: str) -> Any:
            async def record(client: Any, policy: Any, token: Any, **_: Any) -> dict[str, Any]:
                seen.append((name, policy, token))
                return {}

            return record

        for name in (
            "get_backend_properties",
            "get_backend_configuration",
            "get_backend_status",
            "get_backend_defaults",
        ):
            monkeypatch.setattr(backends, name, spy(name))
        monkeypatch.setattr(layouts, "find_backend_layouts", spy("find_backend_layouts"))

        async def plot_spy(ctx: plots.PlotContext, **_: Any) -> plots.PlotOutput:
            seen.append(("plot", ctx.policy_client, ctx.token_provider))
            raise plots.PlotError("invalid_parameter", "recorded")

        monkeypatch.setattr(plots, "plot", plot_spy)

        for tool, key in TestOddBackendIds._AUTHENTICATED_CALLS:
            await _call(authenticated_mcp, tool, TestOddBackendIds._arguments(tool, key, "ibm_x"))

        assert {name for name, _, _ in seen} == {
            "get_backend_properties",
            "get_backend_configuration",
            "get_backend_status",
            "get_backend_defaults",
            "find_backend_layouts",
            "plot",
        }
        for name, policy, token in seen:
            assert policy is not None and token is not None, name


class TestKeyResolution:
    def test_qiskit_ibm_token_alone_selects_authenticated_mode(self) -> None:
        assert _resolve_config([], {"QISKIT_IBM_TOKEN": "t"}).public_mode is False

    def test_the_api_key_argument_selects_authenticated_mode(self) -> None:
        assert _resolve_config(["--api-key=k"], {}).public_mode is False

    def test_nothing_selects_public_mode(self) -> None:
        assert _resolve_config([], {}).public_mode is True

    def test_a_custom_key_variable_that_is_unset_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            config = _resolve_config([], {"IBM_CLOUD_API_KEY_ENV_VAR": "MY_KEY"})

        assert config.public_mode is True
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "MY_KEY" in warnings[0]
        assert "IBM_CLOUD_API_KEY_ENV_VAR" in warnings[0]

    def test_a_custom_key_variable_that_is_set_does_not_warn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            config = _resolve_config([], {"IBM_CLOUD_API_KEY_ENV_VAR": "MY_KEY", "MY_KEY": "k"})

        assert config.public_mode is False
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_account_connect_mentions_the_custom_key_variable(self) -> None:
        assert "IBM_CLOUD_API_KEY_ENV_VAR" in public.account_connect()["config_note"]


class TestPublicModeIgnoresTheDefaultInstance:
    @respx.mock
    async def test_a_public_call_sends_no_service_crn(self) -> None:
        _serve_public()
        server, clients = _build_server(_public_config(IBM_QUANTUM_SERVICE_CRN=_CRN))
        try:
            async with Client(server) as client:
                await client.call_tool("backend_get_configuration", {"id": "ibm_alpha"})
                await client.call_tool("backend_list", {})
                await client.call_tool("backend_get_properties", {"id": "ibm_alpha"})
        finally:
            await clients.aclose()

        assert len(respx.calls) >= 3
        for call in respx.calls:
            assert "Service-CRN" not in call.request.headers
            assert "Authorization" not in call.request.headers


class TestPublicPlotMisuse:
    async def test_the_parameter_error_names_no_instance_crn(self, public_mcp: FastMCP) -> None:
        content = await _call(
            public_mcp,
            "plot",
            {"chart": "backend_properties", "backend_id": "ibm_alpha", "gate": "cz"},
        )

        assert content["error"] == "invalid_parameter"
        assert "gate" in content["message"]
        assert "instance_crn" not in content["message"]


class TestCustomCalibrationErrorOnlyForACalibrationId:
    @respx.mock
    async def test_a_1366_without_a_calibration_id_is_not_renamed(self) -> None:
        respx.get(f"{_PUBLIC}/ibm_alpha/properties").mock(
            return_value=httpx.Response(403, json={"errors": [{"code": 1366, "message": "x"}]})
        )
        async with httpx.AsyncClient() as http:
            client = PublicBackendClient(http, _API, build_default_headers(None, None))
            with pytest.raises(ApiError) as raised:
                await client.request("GET", "/v1/backends/ibm_alpha/properties")

        assert not isinstance(raised.value, CalibrationNotAvailableError)
        assert raised.value.status == 403


if __name__ == "__main__":
    import asyncio
    import sys

    if sys.argv[1:] != ["--record"]:
        sys.exit("usage: python tests/test_public_mode.py --record")
    recording = asyncio.run(_record_authenticated_listing())
    path = _FIXTURES / "authenticated_tool_listing.json"
    path.write_text(json.dumps(recording, indent=1) + "\n")
    print(f"wrote {path}: {len(recording['full'])} tools, {len(recording['read_only'])} read-only")
