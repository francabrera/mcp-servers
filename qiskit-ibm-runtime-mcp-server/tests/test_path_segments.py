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
"""Caller-supplied ids stay in their own URL path segment, and a CRN cannot pick the host."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from fastmcp import Client, FastMCP

from qiskit_ibm_runtime_mcp_server.domains.execution_gateway import ExecutorGateway
from qiskit_ibm_runtime_mcp_server.domains.execution_program import ExecutionInputError
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    ApiError,
    path_segment,
    region_base_url,
    region_from_crn,
    validate_instance_crn,
)
from qiskit_ibm_runtime_mcp_server.server import _Clients, _register_tools
from qiskit_ibm_runtime_mcp_server.utils import EnvironmentVariables


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


_CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/abc123:inst-1::"
_ACCOUNT = "0123456789abcdef0123456789abcdef"

# Values that would leave their path segment (or add a query or fragment) if sent unquoted.
_ODD_IDS = ["x/../../../backends/abc", "abc?x=1", "abc#f", "..", ".", "", "%2e%2e", "a\\b"]
_ODD_CRNS = ["..", "crn?x=1", "crn#f", "%2e%2e"]

_ID_TOOLS: list[tuple[str, dict[str, Any]]] = [
    ("job_get", {}),
    ("job_wait_for", {"poll_timeout_seconds": 1}),
    ("job_delete", {}),
    ("job_get_results", {}),
    ("job_get_circuits", {}),
    ("job_get_logs", {}),
    ("job_cancel", {}),
    ("job_get_metrics", {}),
    ("job_replace_tags", {"tags": ["t"]}),
    ("session_get", {}),
    ("session_update", {"accepting_jobs": False}),
    ("session_close", {}),
    ("function_get", {}),
]
_ACCOUNT_TOOLS = ["account_get", "account_list_users"]
_CRN_TOOLS: list[tuple[str, dict[str, Any]]] = [
    ("instance_get", {}),
    ("instance_update", {"usage_allocation_ru": 10}),
    ("instance_delete", {}),
]


@pytest.fixture
async def mcp() -> AsyncIterator[FastMCP]:
    clients = _Clients(
        EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "fake-key", "IBM_QUANTUM_SERVICE_CRN": _CRN}
        )
    )
    clients.token_provider.get_token = AsyncMock(return_value="tok")  # type: ignore[method-assign]
    clients.token_provider.get_account_id = AsyncMock(return_value=_ACCOUNT)  # type: ignore[method-assign]
    server = FastMCP(name="x", version="0.1.0")
    _register_tools(server, clients)
    yield server
    await clients.aclose()


async def _call(server: FastMCP, name: str, arguments: dict[str, Any]) -> Any:
    async with Client(server) as client:
        result = await client.call_tool(name, arguments, raise_on_error=False)
    return result.structured_content


def _catch_all() -> None:
    respx.route().mock(return_value=httpx.Response(404, json={"errors": [{"message": "nope"}]}))


def _assert_refused(content: Any) -> None:
    assert isinstance(content, dict), content
    error = content.get("body", content)
    assert error.get("error") == "invalid_arguments", content


class TestPathSegment:
    @pytest.mark.parametrize("value", _ODD_IDS)
    def test_refuses_a_value_that_leaves_its_segment(self, value: str) -> None:
        with pytest.raises(ApiError) as raised:
            path_segment(value, "job id")
        assert raised.value.status == 400
        assert raised.value.body["error"] == "invalid_arguments"
        assert "job id" in raised.value.body["message"]

    def test_quotes_everything_else(self) -> None:
        assert path_segment("cq1abc0def", "job id") == "cq1abc0def"
        assert path_segment("a b:c", "id") == "a%20b%3Ac"

    def test_a_crn_keeps_its_slash_encoded(self) -> None:
        assert path_segment(_CRN, "instance crn", allow_slash=True) == (
            "crn%3Av1%3Abluemix%3Apublic%3Aquantum-computing%3Aus-east%3Aa%2Fabc123%3Ainst-1%3A%3A"
        )
        with pytest.raises(ApiError):
            path_segment(_CRN, "instance crn")


class TestIdTools:
    @pytest.mark.parametrize("value", _ODD_IDS)
    @pytest.mark.parametrize(("tool", "extra"), _ID_TOOLS)
    @respx.mock
    async def test_an_odd_id_sends_no_request(
        self, mcp: FastMCP, tool: str, extra: dict[str, Any], value: str
    ) -> None:
        _catch_all()

        content = await _call(mcp, tool, {"id": value, **extra})

        _assert_refused(content)
        assert not respx.calls

    @pytest.mark.parametrize(("tool", "extra"), _ID_TOOLS)
    @respx.mock
    async def test_a_valid_id_reaches_its_own_path(
        self, mcp: FastMCP, tool: str, extra: dict[str, Any]
    ) -> None:
        _catch_all()

        await _call(mcp, tool, {"id": "cq1abc0def", **extra})

        family = (
            "/api/v1/"
            + {"job": "jobs", "session": "sessions", "function": "functions"}[
                tool.split("_", maxsplit=1)[0]
            ]
        )
        assert respx.calls
        for call in respx.calls:
            if call.request.url.host == "quantum.cloud.ibm.com":
                assert call.request.url.raw_path.decode().startswith(f"{family}/cq1abc0def"), (
                    call.request.url
                )


class TestAccountTools:
    @pytest.mark.parametrize("value", [v for v in _ODD_IDS if v])
    @pytest.mark.parametrize("tool", _ACCOUNT_TOOLS)
    @respx.mock
    async def test_an_odd_account_id_sends_no_request(
        self, mcp: FastMCP, tool: str, value: str
    ) -> None:
        _catch_all()

        content = await _call(mcp, tool, {"account_id": value})

        _assert_refused(content)
        assert not respx.calls

    @pytest.mark.parametrize("tool", _ACCOUNT_TOOLS)
    @respx.mock
    async def test_a_valid_account_id_reaches_its_own_path(self, mcp: FastMCP, tool: str) -> None:
        _catch_all()

        await _call(mcp, tool, {"account_id": _ACCOUNT})

        assert respx.calls
        for call in respx.calls:
            assert f"/accounts/{_ACCOUNT}" in call.request.url.raw_path.decode(), call.request.url


class TestInstanceTools:
    @pytest.mark.parametrize("value", _ODD_CRNS)
    @pytest.mark.parametrize(("tool", "extra"), _CRN_TOOLS)
    @respx.mock
    async def test_an_odd_crn_sends_no_resource_controller_request(
        self, mcp: FastMCP, tool: str, extra: dict[str, Any], value: str
    ) -> None:
        _catch_all()

        await _call(mcp, tool, {"instance_crn": value, **extra})

        for call in respx.calls:
            assert "/resource_instances" not in call.request.url.path, call.request.url

    @pytest.mark.parametrize(("tool", "extra"), _CRN_TOOLS)
    @respx.mock
    async def test_a_crn_is_one_encoded_segment(
        self, mcp: FastMCP, tool: str, extra: dict[str, Any]
    ) -> None:
        _catch_all()

        await _call(mcp, tool, {"instance_crn": _CRN, **extra})

        encoded = path_segment(_CRN, "instance crn", allow_slash=True)
        sent = [
            call.request.url.raw_path.decode()
            for call in respx.calls
            if "/resource_instances" in call.request.url.path
        ]
        assert sent
        assert all(path.startswith(f"/v2/resource_instances/{encoded}") for path in sent), sent


class TestCrnRegionCannotPickTheHost:
    """A CRN's region is a host label: anything else is refused before the token is sent."""

    _EVIL: ClassVar[list[str]] = [
        "crn:v1:bluemix:public:quantum-computing:evil.example.com/x#:a/1:i::",
        "crn:v1:bluemix:public:quantum-computing:evil.example.com?:a/1:i::",
        "crn:v1:bluemix:public:quantum-computing:x.evil:a/1:i::",
        "crn:v1:bluemix:public:quantum-computing:user@evil.example.com:a/1:i::",
    ]

    def test_region_base_url_refuses_a_bad_region(self) -> None:
        for region in ("evil.example.com/x#", "a.b", "user@x", "", "eu de"):
            with pytest.raises(ApiError) as raised:
                region_base_url(region, "https://quantum.cloud.ibm.com/api")
            assert raised.value.body["error"] == "invalid_arguments"

    def test_region_base_url_keeps_real_regions(self) -> None:
        assert region_base_url("eu-de", "https://quantum.cloud.ibm.com/api") == (
            "https://eu-de.quantum.cloud.ibm.com/api"
        )
        assert region_base_url("us-east", "https://quantum.cloud.ibm.com/api") == (
            "https://quantum.cloud.ibm.com/api"
        )
        assert region_from_crn(_CRN) == "us-east"

    @pytest.mark.parametrize("crn", _EVIL)
    @respx.mock
    async def test_no_request_leaves_the_service_hosts(self, mcp: FastMCP, crn: str) -> None:
        _catch_all()

        for tool, extra in [("job_get", {"id": "cq1abc0def"}), ("instance_get_usage", {})]:
            await _call(mcp, tool, {"instance_crn": crn, **extra})

        for call in respx.calls:
            host = call.request.url.host
            assert host in {"quantum.cloud.ibm.com", "resource-controller.cloud.ibm.com"}, host


_EVIL_CRNS = TestCrnRegionCannotPickTheHost._EVIL


@pytest.fixture
async def clients() -> AsyncIterator[_Clients]:
    built = _Clients(
        EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "fake-key", "IBM_QUANTUM_SERVICE_CRN": _CRN}
        )
    )
    built.token_provider.get_token = AsyncMock(return_value="tok")  # type: ignore[method-assign]
    built.token_provider.get_account_id = AsyncMock(return_value=_ACCOUNT)  # type: ignore[method-assign]
    yield built
    await built.aclose()


class TestNoTokenForABadRegion:
    @pytest.mark.parametrize("crn", _EVIL_CRNS)
    @respx.mock
    async def test_the_token_is_never_fetched(self, clients: _Clients, crn: str) -> None:
        _catch_all()
        server = FastMCP(name="x", version="0.1.0")
        _register_tools(server, clients)

        content = await _call(server, "job_get", {"id": "cq1abc0def", "instance_crn": crn})

        _assert_refused(content)
        assert not respx.calls
        clients.token_provider.get_token.assert_not_awaited()  # type: ignore[attr-defined]


_BELL = (
    'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; '
    "h q[0]; cx q[0], q[1]; c = measure q;"
)


class TestExecutorInstanceCrn:
    """The SDK derives its host from the CRN region, so the executor checks the CRN first."""

    @pytest.mark.parametrize("crn", [*_EVIL_CRNS, "..", "crn?x=1"])
    async def test_the_gateway_refuses_it_before_the_sdk_sees_it(self, crn: str) -> None:
        factory = MagicMock()
        gateway = ExecutorGateway("key", service_factory=factory)

        with pytest.raises(ExecutionInputError) as raised:
            await gateway.backend("ibm_fez", crn)

        assert raised.value.code == "invalid_arguments"
        factory.assert_not_called()

    @pytest.mark.parametrize("tool", ["executor_estimate", "executor_run"])
    @pytest.mark.parametrize("crn", _EVIL_CRNS)
    @respx.mock
    async def test_the_tools_refuse_it_without_a_request(
        self, clients: _Clients, tool: str, crn: str
    ) -> None:
        _catch_all()
        factory = MagicMock()
        clients.executor_gateway._factory = factory
        server = FastMCP(name="x", version="0.1.0")
        _register_tools(server, clients)

        content = await _call(
            server, tool, {"circuits": [_BELL], "backend": "ibm_fez", "instance_crn": crn}
        )

        assert content["error"] == "invalid_arguments", content
        factory.assert_not_called()
        assert not respx.calls
        clients.token_provider.get_token.assert_not_awaited()  # type: ignore[attr-defined]

    def test_a_real_crn_passes(self) -> None:
        validate_instance_crn(_CRN)
