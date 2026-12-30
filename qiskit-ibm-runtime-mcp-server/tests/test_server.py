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
"""Tests for server.py: tool registration, wrapper wiring, and error conversion."""

from __future__ import annotations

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
from fastmcp.exceptions import ToolError

from qiskit_ibm_runtime_mcp_server.domains import (
    accounts,
    analytics,
    backends,
    jobs,
    plots,
    resource_controller,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError
from qiskit_ibm_runtime_mcp_server.server import (
    _READ_ONLY_SERVER_INSTRUCTIONS,
    _SERVER_INSTRUCTIONS,
    _Clients,
    _configure_logging,
    _decode_worker_lifespan,
    _mode_doc,
    _register_tools,
    _server_instructions,
)
from qiskit_ibm_runtime_mcp_server.utils import EnvironmentVariables


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_USER_MGMT_BASE_URL = "https://user-management.cloud.ibm.com"
_RESOURCE_CONTROLLER_BASE_URL = "https://resource-controller.cloud.ibm.com"


def _make_config(**overrides: object) -> EnvironmentVariables:
    values: dict[str, object] = {
        "IBM_CLOUD_API_KEY": "fake-key",
        "IBM_QUANTUM_SERVICE_CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
        **overrides,
    }
    return EnvironmentVariables.model_validate(values)


@pytest.fixture
async def clients() -> AsyncIterator[_Clients]:
    built = _Clients(_make_config())
    yield built
    await built.aclose()


@pytest.fixture
def mcp(clients: _Clients) -> FastMCP:
    server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
    _register_tools(server, clients)
    return server


class TestClientsClose:
    @pytest.mark.asyncio
    async def test_aclose_stops_a_running_decode_worker(self, clients: _Clients) -> None:
        qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\n'
        params = {"version": 2, "pubs": [[qasm, None, 10]]}

        await clients.decode_sandbox.decode("sampler", params, include_drawing=False)
        assert clients.decode_sandbox.worker_pid is not None

        await clients.aclose()

        assert clients.decode_sandbox.worker_pid is None

    @pytest.mark.asyncio
    async def test_the_lifespan_stops_a_running_decode_worker(
        self, clients: _Clients, mcp: FastMCP
    ) -> None:
        qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\n'
        params = {"version": 2, "pubs": [[qasm, None, 10]]}
        await clients.decode_sandbox.decode("sampler", params, include_drawing=False)
        assert clients.decode_sandbox.worker_pid is not None

        async with _decode_worker_lifespan(clients)(mcp):
            pass

        assert clients.decode_sandbox.worker_pid is None

    @pytest.mark.asyncio
    async def test_the_lifespan_closes_the_http_client_on_the_serving_loop(
        self, clients: _Clients, mcp: FastMCP
    ) -> None:
        # Its connections belong to the loop that served. Closing it later, on the fresh loop main
        # uses, fails with "Event loop is closed".
        async with _decode_worker_lifespan(clients)(mcp):
            assert not clients.http_client.is_closed

        assert clients.http_client.is_closed


class TestConfigureLogging:
    def test_quiets_qiskit_info_logs(self) -> None:
        root = logging.getLogger()
        saved_handlers, saved_level = root.handlers[:], root.level
        qiskit_logger = logging.getLogger("qiskit")
        saved_qiskit_level = qiskit_logger.level
        try:
            _configure_logging()
            # Each transpiler pass logs at INFO, dozens of lines per circuit.
            assert not logging.getLogger("qiskit.passmanager.base_tasks").isEnabledFor(logging.INFO)
            assert logging.getLogger(__name__).isEnabledFor(logging.INFO)
        finally:
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)
            qiskit_logger.setLevel(saved_qiskit_level)


class TestToolRegistration:
    @pytest.mark.asyncio
    async def test_registers_exactly_45_tools(self, mcp: FastMCP) -> None:
        tools = await mcp.list_tools()
        assert len(tools) == 45

    @pytest.mark.asyncio
    async def test_tool_names_match_expected_set(self, mcp: FastMCP) -> None:
        tools = await mcp.list_tools()
        names = {tool.name for tool in tools}
        expected = {
            "account_get",
            "account_get_current_user",
            "account_list",
            "account_list_resource_groups",
            "account_list_users",
            "analytics_get_filters",
            "analytics_get_usage",
            "analytics_get_usage_grouped",
            "analytics_get_usage_grouped_by_date",
            "backend_find_layout",
            "backend_get_configuration",
            "backend_get_defaults",
            "backend_get_instances",
            "backend_get_properties",
            "backend_get_status",
            "backend_list",
            "docs_get_page",
            "docs_list",
            "docs_search",
            "executor_estimate",
            "executor_run",
            "function_get",
            "get_versions",
            "instance_bulk_update",
            "instance_create",
            "instance_delete",
            "instance_get",
            "instance_get_usage",
            "instance_list",
            "instance_update",
            "job_cancel",
            "job_delete",
            "job_get",
            "job_get_circuits",
            "job_get_logs",
            "job_get_metrics",
            "job_get_results",
            "plot",
            "job_replace_tags",
            "job_tags_list",
            "job_wait_for",
            "session_close",
            "session_get",
            "session_update",
            "workload_find",
        }
        assert names == expected

    @pytest.mark.asyncio
    async def test_get_versions_declares_an_output_schema(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        output_schema = tools["get_versions"].output_schema

        assert output_schema is not None
        success_shape, error_shape = output_schema["anyOf"]
        assert success_shape["required"] == ["versions"]
        assert error_shape["required"] == ["status", "statusText", "body"]


class TestJobGetResultsTool:
    @pytest.mark.asyncio
    async def test_declares_an_output_schema_with_raw_under_one_key(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        output_schema = tools["job_get_results"].output_schema

        assert output_schema is not None
        success_shape, error_shape = output_schema["anyOf"]
        assert success_shape["required"] == [
            "raw",
            "decoded",
            "decode_error",
            "truncated",
            "truncation_notes",
            "raw_omitted",
            "plottable",
        ]
        assert error_shape["required"] == ["status", "statusText", "body"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_structured_content_within_the_configured_budget(self) -> None:
        clients = _Clients(_make_config(IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS="20000"))
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)
        payload = {"schema_version": "v0.2", "data": ["A" * 30_000], "decoded": "raw field"}
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/job-1/results").mock(
            return_value=httpx.Response(200, json=payload)
        )
        try:
            async with Client(server) as client:
                result = await client.call_tool("job_get_results", {"id": "job-1"})
        finally:
            await clients.aclose()

        content = result.structured_content
        assert content is not None
        assert content["raw"] == {"schema_version": "v0.2", "decoded": "raw field"}
        assert content["raw_omitted"] == ["data"]
        assert content["truncated"] is True
        assert len(json.dumps(content)) <= 20_000

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize("include_raw", [False, True])
    async def test_include_raw_keeps_the_decoded_data_arrays(self, include_raw: bool) -> None:
        clients = _Clients(_make_config())
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)
        fixture = Path(__file__).parent / "fixtures"
        payload = json.loads(
            (fixture / "sampler_v2_executor_v2_0_no_semantic_role_raw_result.json").read_text()
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/job-1/results").mock(
            return_value=httpx.Response(200, json=payload)
        )
        try:
            async with Client(server) as client:
                result = await client.call_tool(
                    "job_get_results", {"id": "job-1", "include_raw": include_raw}
                )
        finally:
            await clients.aclose()

        content = result.structured_content
        assert content is not None
        assert content["plottable"] is True
        tensor = content["raw"]["data"][0]["results"]["c"]
        if include_raw:
            assert tensor["data"] == payload["data"][0]["results"]["c"]["data"]
            assert content["raw_omitted"] == []
        else:
            assert tensor["data"]["omitted"] is True
            assert content["raw_omitted"] == ["data[0].results.c.data"]


_MUTATING_TOOL_NAMES = {
    "executor_estimate",
    "executor_run",
    "job_cancel",
    "job_delete",
    "job_replace_tags",
    "session_update",
    "session_close",
    "instance_create",
    "instance_update",
    "instance_delete",
    "instance_bulk_update",
}


class TestReadOnlyMode:
    @pytest.mark.asyncio
    async def test_default_config_registers_all_45_tools(self, clients: _Clients) -> None:
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)

        tools = await server.list_tools()

        assert len(tools) == 45

    @pytest.mark.asyncio
    async def test_read_only_mode_omits_mutating_tools_entirely(self) -> None:
        clients = _Clients(_make_config(READ_ONLY_MODE="true"))
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)

        tools = await server.list_tools()
        names = {tool.name for tool in tools}

        assert names.isdisjoint(_MUTATING_TOOL_NAMES)
        assert len(names) == 45 - len(_MUTATING_TOOL_NAMES)
        # every read-only tool must still be present
        assert "plot" in names
        assert "instance_get" in names
        assert "instance_list" in names
        assert "job_get" in names
        assert "session_get" in names
        assert "function_get" in names
        assert "docs_search" in names
        assert "docs_get_page" in names
        assert "docs_list" in names


class TestReadOnlyGuidance:
    """In read-only mode no description or instruction may send an agent to a write tool."""

    @staticmethod
    async def _tools(read_only: bool) -> dict[str, Any]:
        clients = _Clients(_make_config(READ_ONLY_MODE="true" if read_only else "false"))
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)
        try:
            return {tool.name: tool for tool in await server.list_tools()}
        finally:
            await clients.aclose()

    @pytest.mark.asyncio
    async def test_no_read_only_description_names_a_write_tool(self) -> None:
        for name, tool in (await self._tools(read_only=True)).items():
            description = tool.description or ""
            for write_tool in _MUTATING_TOOL_NAMES:
                # Whole words, so a status such as session_closed_early is not session_close.
                assert not re.search(rf"\b{write_tool}\b", description), (name, write_tool)

    @pytest.mark.asyncio
    async def test_read_only_instance_get_usage_points_to_the_web_ui(self) -> None:
        tools = await self._tools(read_only=True)
        description = " ".join((tools["instance_get_usage"].description or "").split())

        assert "This server is read-only" in description
        assert "IBM Quantum web UI" in description
        assert "To raise it, use the IBM Quantum web UI" in description

    @pytest.mark.asyncio
    async def test_the_full_mode_keeps_the_write_tool_guidance(self) -> None:
        tools = await self._tools(read_only=False)
        usage = " ".join((tools["instance_get_usage"].description or "").split())
        groups = " ".join((tools["account_list_resource_groups"].description or "").split())

        assert "instance_update with usage_allocation_ru=0" in usage
        assert "To raise it, use instance_update." in usage
        assert "read-only" not in usage
        assert "resource_group_id in instance_create" in groups

    def test_the_read_only_instructions_name_no_write_tool_and_say_where_to_change(
        self,
    ) -> None:
        instructions = " ".join(_READ_ONLY_SERVER_INSTRUCTIONS.split())

        for write_tool in _MUTATING_TOOL_NAMES:
            assert write_tool not in instructions, write_tool
        assert "This server is read-only" in instructions
        assert "IBM Quantum web UI" in instructions
        assert "cancelling jobs" in instructions
        assert "allocation is 0" in instructions

    def test_the_full_instructions_name_instance_update(self) -> None:
        assert _server_instructions(read_only=False) == _SERVER_INSTRUCTIONS
        assert "instance_update" in _SERVER_INSTRUCTIONS
        assert "read-only" not in _SERVER_INSTRUCTIONS

    def test_a_passage_missing_from_the_docstring_fails_at_registration(self) -> None:
        def tool() -> None:
            """Use instance_update."""

        with pytest.raises(ValueError, match="passage not in the docstring"):
            _mode_doc(False, {"Use instance_delete.": "Use the web UI."})(tool)

    def test_a_passage_matches_across_line_breaks(self) -> None:
        def tool() -> None:
            """Get it. To raise it, use
            instance_update. Then wait."""

        _mode_doc(True, {"To raise it, use instance_update.": "Use the web UI."})(tool)

        assert tool.__doc__ == "Get it. Use the web UI. Then wait."


class TestDocsTools:
    @pytest.mark.asyncio
    @respx.mock
    async def test_docs_search_tool_returns_grouped_pages_without_a_token(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.get("https://quantum.cloud.ibm.com/endpoints-docs-learning/api/search").mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://quantum.cloud.ibm.com/docs/en/guides/x#h",
                            "pageTitle": "X",
                            "module": "documentation",
                            "section": "Guides",
                            "title": "H",
                            "text": "t",
                        }
                    ]
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(side_effect=AssertionError("no token"))  # type: ignore[method-assign]

        result = await mcp.call_tool("docs_search", {"query": "x", "category": "guides"})

        assert route.calls.last.request.url.params["module"] == "documentation"
        assert result.structured_content is not None
        assert result.structured_content["pages"][0]["kind"] == "guide"

    @pytest.mark.asyncio
    async def test_docs_tools_return_invalid_arguments_as_content(self, mcp: FastMCP) -> None:
        search = await mcp.call_tool("docs_search", {"query": "x", "category": "nope"})
        page = await mcp.call_tool("docs_get_page", {"url": "https://evil.example.com/docs/a"})

        assert search.structured_content is not None
        assert search.structured_content["error"] == "invalid_arguments"
        assert page.structured_content is not None
        assert page.structured_content["error"] == "invalid_arguments"

    @pytest.mark.asyncio
    @respx.mock
    async def test_docs_get_page_tool_maps_404_to_api_error_content(self, mcp: FastMCP) -> None:
        respx.get("https://quantum.cloud.ibm.com/docs/guides/missing.md").mock(
            return_value=httpx.Response(404, text="nope")
        )
        respx.head("https://quantum.cloud.ibm.com/docs/guides/missing").mock(
            return_value=httpx.Response(404)
        )

        result = await mcp.call_tool("docs_get_page", {"url": "/docs/guides/missing"})

        assert result.structured_content is not None
        assert result.structured_content["status"] == 404
        assert "docs_search" in result.structured_content["body"]["message"]


class TestHappyPathToolCalls:
    @pytest.mark.asyncio
    @respx.mock
    async def test_get_versions_tool_returns_domain_response(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/versions").mock(
            return_value=httpx.Response(
                200,
                json={"versions": [{"version": "2026-04-15", "status": "live"}]},
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool("get_versions", {})

        assert result.structured_content == {
            "versions": [{"version": "2026-04-15", "status": "live"}]
        }
        assert result.is_error is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_instance_tool_forwards_instance_crn(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(200, json={"crn": "crn:v1:...", "name": "my-instance"})
        )
        record_route = respx.get(url__regex=r".*/v2/resource_instances/.+").mock(
            return_value=httpx.Response(200, json={"extensions": {"usage_allocation_ru": 10}})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool(
            "instance_get",
            {"instance_crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:other::"},
        )

        assert route.called
        assert "other" in record_route.calls.last.request.url.path
        assert result.structured_content is not None
        assert result.structured_content["crn"] == (
            "crn:v1:bluemix:public:quantum-computing:us-east:a/1:other::"
        )
        assert result.structured_content["usage_allocation_ru"] == 10
        assert result.structured_content["archived"] is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_list_tags_tool_bridges_type_param_to_domain_tag_type(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/tags").mock(
            return_value=httpx.Response(200, json={"tags": ["foo", "foobar"]})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool("job_tags_list", {"type": "job", "search": "foo"})

        assert route.called
        request = route.calls.last.request
        assert request.url.params["type"] == "job"
        assert request.url.params["search"] == "foo"
        assert result.structured_content == {"tags": ["foo", "foobar"]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_list_tags_tool_passes_instance_crn(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        eu_crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu-guid::"
        route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/tags").mock(
            return_value=httpx.Response(200, json={"tags": ["foo"]})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool(
            "job_tags_list", {"type": "job", "search": "foo", "instance_crn": eu_crn}
        )

        assert route.calls.last.request.headers["Service-CRN"] == eu_crn
        assert result.structured_content == {"tags": ["foo"]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_find_workloads_tool_accepts_next_param(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        result = await mcp.call_tool("workload_find", {"next": "cursor-123"})

        # next takes only the next_cursor of an earlier result.
        assert result.structured_content is not None
        assert result.structured_content["error"] == "invalid_arguments"
        assert "next_cursor" in result.structured_content["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_list_resource_groups_tool_returns_domain_response(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"id": "rg-1", "name": "Default", "crn": "crn:...", "state": "ACTIVE"}
                    ]
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        result = await mcp.call_tool("account_list_resource_groups", {})

        assert result.structured_content == {
            "resource_groups": [
                {
                    "id": "rg-1",
                    "name": "Default",
                    "crn": "crn:...",
                    "state": "ACTIVE",
                    "default": None,
                }
            ]
        }
        assert route.calls.last.request.url.params["account_id"] == "account-1"

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_list_tool_enriches_resource_group_name(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "inst-1",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::",
                            "guid": "guid-1",
                            "state": "active",
                            "resource_plan_id": "plan-1",
                            "resource_group_id": "rg-1",
                        }
                    ]
                },
            )
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"id": "rg-1", "name": "Research"}]}
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        result = await mcp.call_tool("instance_list", {})

        assert result.structured_content is not None
        instance = result.structured_content["instances"][0]
        assert instance["resource_group_id"] == "rg-1"
        assert instance["resource_group_name"] == "Research"

    @pytest.mark.asyncio
    @respx.mock
    async def test_job_get_circuits_tool_returns_decoded_circuits(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/job-1").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "job-1",
                    "program": {"id": "sampler"},
                    "params": {
                        "version": 2,
                        "pubs": [
                            [
                                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nh q[0];\n',
                                None,
                                10,
                            ]
                        ],
                    },
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool("job_get_circuits", {"id": "job-1"})

        assert route.called
        assert result.structured_content is not None
        assert result.structured_content["program"] == "sampler"
        assert result.structured_content["decode_error"] is None
        assert result.structured_content["circuits"][0]["encoding"] == "qasm3"

    @pytest.mark.asyncio
    @respx.mock
    async def test_job_get_circuits_tool_accepts_a_decode_failure(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/job-1").mock(
            return_value=httpx.Response(
                200, json={"id": "job-1", "program": {"id": "noise-learner"}, "params": {}}
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool("job_get_circuits", {"id": "job-1"})

        assert result.structured_content is not None
        assert result.structured_content["circuits"] == []
        assert result.structured_content["schema_version"] is None
        assert result.structured_content["semantic_role"] is None
        assert "unsupported program" in result.structured_content["decode_error"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_job_get_circuits_tool_accepts_a_non_object_job_response(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/job-1").mock(
            return_value=httpx.Response(
                200, content="raw text body", headers={"content-type": "text/plain"}
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool("job_get_circuits", {"id": "job-1"})

        assert result.structured_content is not None
        assert result.structured_content["program"] is None
        assert result.structured_content["circuits"] == []
        assert "not a JSON object" in result.structured_content["decode_error"]

    @pytest.mark.asyncio
    async def test_job_get_circuits_is_registered_in_read_only_mode(self) -> None:
        clients = _Clients(_make_config(READ_ONLY_MODE="true"))
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)

        names = {tool.name for tool in await server.list_tools()}

        assert "job_get_circuits" in names

    @pytest.mark.asyncio
    async def test_backend_get_instances_is_registered_in_read_only_mode(self) -> None:
        clients = _Clients(_make_config(READ_ONLY_MODE="true"))
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)

        names = {tool.name for tool in await server.list_tools()}

        assert "backend_get_instances" in names


class TestApiErrorConversion:
    @pytest.mark.asyncio
    @respx.mock
    async def test_upstream_4xx_is_returned_as_error_content_not_raised(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(404, json={"errors": [{"message": "not found"}]})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]
        clients.token_provider.get_iam_id = AsyncMock(return_value="iam-1")  # type: ignore[method-assign]

        result = await mcp.call_tool("instance_get", {})

        assert result.is_error is False
        assert result.structured_content is not None
        assert result.structured_content["status"] == 404
        assert result.structured_content["body"] == {"errors": [{"message": "not found"}]}

    @pytest.mark.asyncio
    async def test_missing_instance_error_is_returned_as_error_content_not_raised(
        self, clients: _Clients
    ) -> None:
        # No IBM_QUANTUM_SERVICE_CRN configured and no instance_crn passed -> MissingInstanceError,
        # a subclass of ApiError, must be caught the same way as any other ApiError.
        no_default_clients = _Clients(_make_config(IBM_QUANTUM_SERVICE_CRN=None))
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, no_default_clients)
        no_default_clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await server.call_tool("instance_get", {})

        assert result.is_error is False
        assert result.structured_content is not None
        assert result.structured_content["status"] == 400
        assert result.structured_content["body"]["error"] == "missing_instance"


class TestIdNotFoundHint:
    """A job, session, or function id belongs to one instance. A 404 says the instance may be why."""

    @staticmethod
    def _stub_identity(clients: _Clients) -> None:
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]
        clients.token_provider.get_iam_id = AsyncMock(return_value="iam-1")  # type: ignore[method-assign]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("tool", "path"),
        [
            ("job_get", "/v1/jobs/x-1"),
            ("job_get_results", "/v1/jobs/x-1/results"),
            ("session_get", "/v1/sessions/x-1"),
            ("function_get", "/v1/functions/x-1"),
        ],
    )
    async def test_a_404_names_the_instance_and_how_to_find_the_right_one(
        self, mcp: FastMCP, clients: _Clients, tool: str, path: str
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}{path}").mock(
            return_value=httpx.Response(404, json={"errors": [{"message": "not found"}]})
        )
        self._stub_identity(clients)

        result = await mcp.call_tool(tool, {"id": "x-1"})

        assert result.structured_content is not None
        assert result.structured_content["status"] == 404
        hint = result.structured_content["hint"]
        assert "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::" in hint
        assert "instance_crn" in hint
        assert "workload_find" in hint

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_hint_names_the_instance_the_call_passed(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        other_crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:other::"
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/x-1").mock(
            return_value=httpx.Response(404, json={"errors": [{"message": "not found"}]})
        )
        self._stub_identity(clients)

        result = await mcp.call_tool("job_get", {"id": "x-1", "instance_crn": other_crn})

        assert result.structured_content is not None
        assert other_crn in result.structured_content["hint"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_other_errors_have_no_hint(self, mcp: FastMCP, clients: _Clients) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/x-1").mock(
            return_value=httpx.Response(500, json={"errors": [{"message": "boom"}]})
        )
        self._stub_identity(clients)

        result = await mcp.call_tool("job_get", {"id": "x-1"})

        assert result.structured_content is not None
        assert result.structured_content["status"] == 500
        assert "hint" not in result.structured_content

    @pytest.mark.asyncio
    async def test_id_tools_tell_the_agent_to_pass_the_records_instance_crn(
        self, mcp: FastMCP
    ) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        for name in ("job_get", "job_get_results", "session_get", "function_get"):
            description = (
                tools[name].parameters["properties"]["instance_crn"].get("description", "")
            )
            assert "works only with its own" in description, name


class TestRequestTimeoutContent:
    @pytest.mark.asyncio
    @respx.mock
    async def test_a_workload_find_timeout_is_content_that_says_how_to_narrow_the_search(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        # Raised, FastMCP turns it into a bare "Upstream request timed out, please retry", and the
        # same search times out again. As content, it says what to change.
        respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            side_effect=httpx.ReadTimeout("no answer")
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool("workload_find", {"search": "job-1"})

        assert result.is_error is False
        assert result.structured_content is not None
        assert result.structured_content["status"] == 504
        assert result.structured_content["body"]["error"] == "timeout"
        assert "instance_crns" in result.structured_content["hint"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_big_job_result_gets_the_longer_limit_and_names_it_on_timeout(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs/job-1/results").mock(
            side_effect=httpx.ReadTimeout("no answer")
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        result = await mcp.call_tool("job_get_results", {"id": "job-1"})

        assert result.is_error is False
        assert result.structured_content is not None
        body = result.structured_content["body"]
        assert body["timeout_seconds"] == 120.0
        assert "IBM_QUANTUM_MCP_LARGE_RESPONSE_TIMEOUT_SECONDS" in body["message"]
        assert "hint" not in result.structured_content


class TestGetCurrentUserTool:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_user_id_account_id_name_and_email(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_iam_id = AsyncMock(return_value="IBMid-1")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "iam_id": "IBMid-1",
                            "firstname": "Ada",
                            "lastname": "Lovelace",
                            "email": "ada@example.com",
                        },
                    ]
                },
            )
        )

        result = await mcp.call_tool("account_get_current_user", {})

        assert result.structured_content == {
            "user_id": "IBMid-1",
            "account_id": "account-1",
            "user_name": "Ada Lovelace",
            "user_email": "ada@example.com",
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_profile_not_found_yields_none_name_and_email(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_iam_id = AsyncMock(return_value="IBMid-1")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )

        result = await mcp.call_tool("account_get_current_user", {})

        assert result.structured_content == {
            "user_id": "IBMid-1",
            "account_id": "account-1",
            "user_name": None,
            "user_email": None,
        }


class TestInstanceCreateSubscriptionResolution:
    @pytest.mark.asyncio
    @respx.mock
    async def test_ambiguous_subscription_without_subscription_id(self) -> None:
        config = _make_config(
            IBM_CLOUD_ACCOUNTS_API_BASE_URL="https://accounts.example.com",
            IBM_CLOUD_RESOURCE_CONTROLLER_API_BASE_URL="https://resource-controller.example.com",
            IBM_QUANTUM_API_BASE_URL="https://quantum.example.com/api",
        )
        clients = _Clients(config)
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)

        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]
        clients.token_provider.get_iam_id = AsyncMock(return_value="iam-1")  # type: ignore[method-assign]

        respx.get("https://accounts.example.com/v4/accounts/account-1").mock(
            return_value=httpx.Response(200, json={"id": "account-1", "name": "Acme"})
        )
        respx.get("https://resource-controller.example.com/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "inst-1",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:g1::",
                            "guid": "g1",
                            "state": "active",
                            "resource_plan_id": "flex-plan",
                        }
                    ]
                },
            )
        )
        respx.get("https://quantum.example.com/api/v1/accounts/account-1").mock(
            return_value=httpx.Response(
                200,
                json={
                    "plans": [
                        {
                            "plan_id": "flex-plan",
                            "subscription_id": "sub-a",
                            "subscription_name": "Subscription A",
                        },
                        {
                            "plan_id": "flex-plan",
                            "subscription_id": "sub-b",
                            "subscription_name": "Subscription B",
                        },
                    ]
                },
            )
        )
        # Global Catalog is not mocked: accounts.get_account degrades to None on any
        # failure there (including respx's "no route matched"), so this is intentional.

        result = await server.call_tool(
            "instance_create",
            {
                "name": "new-instance",
                "target": "us-east",
                "resource_plan_id": "flex-plan",
                "resource_group_id": "rg-1",
            },
        )

        assert result.is_error is False
        assert result.structured_content == {
            "error": "ambiguous_subscription",
            "message": (
                "This plan has multiple flex subscriptions; pass subscription_id to disambiguate."
            ),
            "available_subscriptions": [
                {"subscription_id": "sub-a", "subscription_name": "Subscription A"},
                {"subscription_id": "sub-b", "subscription_name": "Subscription B"},
            ],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_succeeds_when_subscription_id_disambiguates(self) -> None:
        config = _make_config(
            IBM_CLOUD_ACCOUNTS_API_BASE_URL="https://accounts.example.com",
            IBM_CLOUD_RESOURCE_CONTROLLER_API_BASE_URL="https://resource-controller.example.com",
            IBM_QUANTUM_API_BASE_URL="https://quantum.example.com/api",
        )
        clients = _Clients(config)
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)

        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]
        clients.token_provider.get_iam_id = AsyncMock(return_value="iam-1")  # type: ignore[method-assign]

        respx.get("https://accounts.example.com/v4/accounts/account-1").mock(
            return_value=httpx.Response(200, json={"id": "account-1", "name": "Acme"})
        )
        respx.get("https://resource-controller.example.com/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "inst-1",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:g1::",
                            "guid": "g1",
                            "state": "active",
                            "resource_plan_id": "flex-plan",
                        }
                    ]
                },
            )
        )
        respx.get("https://quantum.example.com/api/v1/accounts/account-1").mock(
            return_value=httpx.Response(
                200,
                json={
                    "plans": [
                        {
                            "plan_id": "flex-plan",
                            "subscription_id": "sub-a",
                            "subscription_name": "Subscription A",
                        },
                        {
                            "plan_id": "flex-plan",
                            "subscription_id": "sub-b",
                            "subscription_name": "Subscription B",
                        },
                    ]
                },
            )
        )
        create_route = respx.post(
            "https://resource-controller.example.com/v2/resource_instances"
        ).mock(
            return_value=httpx.Response(
                200,
                json={"crn": "crn:v1:...:g2::", "guid": "g2", "name": "new-instance"},
            )
        )

        result = await server.call_tool(
            "instance_create",
            {
                "name": "new-instance",
                "target": "us-east",
                "resource_plan_id": "flex-plan",
                "resource_group_id": "rg-1",
                "subscription_id": "sub-b",
            },
        )

        assert create_route.called
        assert result.structured_content == {
            "crn": "crn:v1:...:g2::",
            "guid": "g2",
            "name": "new-instance",
            "archived": False,
        }


class TestNonApiErrorPropagation:
    @pytest.mark.asyncio
    async def test_non_api_error_propagates_as_tool_error(self, clients: _Clients) -> None:
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)
        # get_account_id raising a bare ValueError (e.g. malformed JWT) is not an ApiError,
        # so it must propagate rather than being swallowed into an error-content dict.
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(side_effect=ValueError("no account"))  # type: ignore[method-assign]

        with pytest.raises(ToolError):
            await server.call_tool("account_list", {})


class TestBackendToolsSkipOutputValidation:
    """The backend tools must return what the API sends, even if it differs from our schemas."""

    _CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::"

    @pytest.mark.asyncio
    async def test_backend_tools_have_no_restrictive_output_schema(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        for name in (
            "backend_list",
            "backend_get_instances",
            "backend_find_layout",
            "backend_get_properties",
            "backend_get_configuration",
            "backend_get_status",
            "backend_get_defaults",
        ):
            # FastMCP derives a permissive object schema from a ``dict[str, Any]`` annotation.
            assert tools[name].output_schema in (
                None,
                {"type": "object", "additionalProperties": True},
            ), name

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_list_instances_view_returns_the_instances_payload(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": [{"name": "ibm_x"}]})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_list", {"instance_crns": [self._CRN], "view": "instances"}
            )

        assert result.structured_content == {
            "instances": [
                {"instance_crn": self._CRN, "region": "us-east", "devices": [{"name": "ibm_x"}]}
            ],
            "backends": {"ibm_x": [self._CRN]},
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_list_default_view_has_one_entry_per_backend(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": [{"name": "ibm_x"}]})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("backend_list", {"instance_crns": [self._CRN]})

        assert result.structured_content == {
            "view": "backends",
            "devices": [{"name": "ibm_x", "instance_count": 1}],
            "instances_queried": 1,
            "failed_instances": [],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_get_instances_returns_the_instances_that_list_the_backend(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": [{"name": "ibm_x"}]})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_get_instances", {"id": "ibm_x", "instance_crns": [self._CRN]}
            )

        assert result.structured_content == {
            "backend": "ibm_x",
            "instances": [{"instance_crn": self._CRN, "region": "us-east"}],
            "instance_count": 1,
            "instances_queried": 1,
            "failed_instances": [],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_list_reports_an_invalid_view_as_invalid_arguments(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_list", {"instance_crns": [self._CRN], "view": "bogus"}
            )

        assert result.structured_content is not None
        assert result.structured_content["error"] == "invalid_arguments"
        assert "instances" in result.structured_content["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_get_properties_accepts_object_general_entries(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        general = [{"name": "jq_1", "unit": "GHz", "value": 0.0006, "date": "2026-10-01T00:00:00Z"}]
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/properties").mock(
            return_value=httpx.Response(200, json={"backend_name": "ibm_x", "general": general})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_get_properties", {"id": "ibm_x", "view": "raw"}
            )

        assert result.structured_content is not None
        assert result.structured_content["general"] == general

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_get_properties_default_view_is_the_summary(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/properties").mock(
            return_value=httpx.Response(
                200, json={"backend_name": "ibm_x", "general": [{"name": "jq_1"}], "gates": []}
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("backend_get_properties", {"id": "ibm_x"})

        assert result.structured_content is not None
        assert "general" not in result.structured_content
        assert "available_views" in result.structured_content

    @pytest.mark.asyncio
    @respx.mock
    async def test_backend_get_properties_reports_an_invalid_view_as_invalid_arguments(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_get_properties", {"id": "ibm_x", "view": "bogus"}
            )

        assert result.structured_content is not None
        assert result.structured_content["error"] == "invalid_arguments"
        assert "summary" in result.structured_content["message"]


class TestBackendFindLayoutTool:
    _PROPERTIES: ClassVar[dict[str, Any]] = {
        "backend_name": "ibm_x",
        "last_update_date": "2026-10-01T16:00:00Z",
        "qubits": [[{"name": "readout_error", "unit": "", "value": r}] for r in (0.01, 0.02, 0.03)],
        "gates": [
            {
                "gate": "cz",
                "qubits": pair,
                "parameters": [{"name": "gate_error", "unit": "", "value": 0.002}],
            }
            for pair in ([0, 1], [1, 0], [1, 2], [2, 1])
        ],
    }

    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_layouts(self, mcp: FastMCP, clients: _Clients) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/properties").mock(
            return_value=httpx.Response(200, json=self._PROPERTIES)
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_find_layout", {"id": "ibm_x", "num_qubits": 3, "gate": "cz"}
            )

        assert result.structured_content is not None
        assert [layout["qubits"] for layout in result.structured_content["layouts"]] == [[0, 1, 2]]
        assert result.structured_content["search"]["method"] == "exact"

    @pytest.mark.asyncio
    @respx.mock
    async def test_passes_the_new_options_through(self, mcp: FastMCP, clients: _Clients) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/properties").mock(
            return_value=httpx.Response(200, json=self._PROPERTIES)
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_find_layout",
                {
                    "id": "ibm_x",
                    "num_qubits": 2,
                    "gate": "cz",
                    "shape": "compact",
                    "distinct": "disjoint",
                    "gate_weight": 0.5,
                    "coherence_weight": 0.0,
                    "connectivity_weight": 0.1,
                    "max_readout_error": 0.025,
                    "max_gate_error": 0.01,
                },
            )

        content = result.structured_content
        assert content is not None
        assert [layout["qubits"] for layout in content["layouts"]] == [[0, 1]]
        assert content["above_cutoff"] == {"qubits": [2], "couplers": []}
        assert content["gate_weight"] == 0.5
        assert content["connectivity_weight"] == 0.1
        assert content["distinct"] == "disjoint"

    @pytest.mark.asyncio
    @respx.mock
    async def test_scores_given_layouts(self, mcp: FastMCP, clients: _Clients) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/properties").mock(
            return_value=httpx.Response(200, json=self._PROPERTIES)
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_find_layout",
                {"id": "ibm_x", "gate": "cz", "score": [[2, 1, 0], [0, 2]]},
            )

        content = result.structured_content
        assert content is not None
        assert content["search"]["method"] == "given"
        found, uncoupled = content["layouts"]
        assert found["qubits"] == [2, 1, 0]
        assert found["rank"] == 1
        assert "not coupled" in uncoupled["problem"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_passes_position_weights_through(self, mcp: FastMCP, clients: _Clients) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/properties").mock(
            return_value=httpx.Response(200, json=self._PROPERTIES)
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_find_layout",
                {
                    "id": "ibm_x",
                    "num_qubits": 3,
                    "gate": "cz",
                    "qubit_weights": [1.0, 2.0, 1.0],
                    "link_weights": [3.0, 1.0],
                },
            )

        content = result.structured_content
        assert content is not None
        assert content["qubit_weights"] == [1.0, 2.0, 1.0]
        assert content["link_weights"] == [3.0, 1.0]

    @pytest.mark.asyncio
    async def test_reports_invalid_arguments_as_content(self, mcp: FastMCP) -> None:
        async with Client(mcp) as client:
            result = await client.call_tool(
                "backend_find_layout", {"id": "ibm_x", "num_qubits": 3, "shape": "star"}
            )

        assert result.structured_content is not None
        assert result.structured_content["error"] == "invalid_arguments"
        assert "shape" in result.structured_content["message"]

    @pytest.mark.asyncio
    async def test_backend_get_properties_points_to_it(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        assert "backend_find_layout" in (tools["backend_get_properties"].description or "")


class TestOutputSchemasAcceptRealResponses:
    """Shapes the API really returns. A schema that rejects one fails the whole call."""

    _CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::"

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_get_accepts_null_backends(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(200, json={"plan_id": "p1", "backends": None})
        )
        respx.get(url__regex=r".*/v2/resource_instances/.+").mock(
            return_value=httpx.Response(
                200,
                json={
                    "extensions": {
                        "backends": ["ANY"],
                        "instance_limit_ru": None,
                        "subscription_id": "s1",
                        "subscription_name": "direct-access",
                        "usage_allocation_ru": None,
                    }
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("instance_get", {})

        assert result.structured_content == {
            "name": None,
            "crn": self._CRN,
            "region": "us-east",
            "plan_id": "p1",
            "plan_name": "direct-access",
            "backends": None,
            "subscription_id": "s1",
            "subscription_name": "direct-access",
            "instance_limit_ru": None,
            "usage_allocation_ru": None,
            "archived": False,
            "functions": [],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_get_accepts_a_failed_record_lookup(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(200, json={"plan_id": "p1", "backends": None})
        )
        respx.get(url__regex=r".*/v2/resource_instances/.+").mock(
            return_value=httpx.Response(404, json={"message": "not found"})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("instance_get", {})

        assert result.structured_content is not None
        assert result.structured_content["usage_allocation_ru"] is None
        assert result.structured_content["extensions_error"]["status"] == 404
        assert result.structured_content["archived"] is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_workload_find_accepts_null_fields_and_function_mode(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        workload = {
            "id": "w1",
            "created": "2026-10-01T00:00:00Z",
            "backend": "ibm_x",
            "instance": self._CRN,
            "user_id": "IBMid-1",
            "status": "completed",
            "accepting_jobs": None,
            "tags": None,
        }
        respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(
                200,
                json={
                    "workloads": [
                        {**workload, "mode": "function"},
                        {**workload, "id": "w2", "mode": "job"},
                    ],
                    "total_count": 2,
                    "limit": 10,
                },
            )
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("workload_find", {"instance_crns": [self._CRN]})

        assert result.structured_content is not None
        modes = [w["mode"] for w in result.structured_content["workloads"]]
        assert modes == ["function", "job"]


class TestAnalyticsTools:
    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:us-guid::"
    _EU = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu-guid::"
    _GONE = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:gone-guid::"
    _EU_BASE_URL = "https://eu-de.quantum.cloud.ibm.com/api"
    # Every flat field the API sends, so the reshaped rows match the output schema.
    _STATS: ClassVar[dict[str, float]] = dict.fromkeys(analytics._USAGE_STATS_FIELDS, 0)

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_rows_from_every_region_get_names_from_one_cached_directory(
        self, mcp: FastMCP, clients: _Clients, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        names = AsyncMock(return_value={self._US: "us-inst", self._EU: "eu-inst"})
        monkeypatch.setattr(resource_controller, "list_instance_names", names)
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(
                200, json={"data": [{**self._STATS, "key": self._US, "usage_ru": 1.0}]}
            )
        )
        respx.get(f"{self._EU_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {**self._STATS, "key": self._EU, "usage_ru": 2.0},
                        {**self._STATS, "key": self._GONE},
                    ]
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("analytics_get_usage_grouped", {"group_by": "instance"})
            await client.call_tool("analytics_get_usage_grouped", {"group_by": "instance"})

        assert result.structured_content is not None
        rows = {row["key"]: row for row in result.structured_content["data"]}
        assert rows[self._EU]["instance_name"] == "eu-inst"
        assert rows[self._EU]["region"] == "eu-de"
        assert rows[self._GONE]["instance_name"] is None
        assert rows[self._GONE]["instance_in_directory"] is False
        assert result.structured_content["regions_queried"] == ["eu-de", "us-east"]
        assert names.await_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_user_rows_get_names(
        self, mcp: FastMCP, clients: _Clients, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            resource_controller, "list_instance_names", AsyncMock(return_value={self._US: "us"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(
                200, json={"data": [{**self._STATS, "key": "IBMid-1", "usage_ru": 1.0}]}
            )
        )
        users = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"iam_id": "IBMid-1", "firstname": "Ada", "lastname": "L", "email": "a@x"}
                    ]
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("analytics_get_usage_grouped", {"group_by": "user_id"})

        assert result.structured_content is not None
        row = result.structured_content["data"][0]
        assert (row["user_name"], row["user_email"]) == ("Ada L", "a@x")
        assert users.calls.last.request.url.params["search"] == "iam_id:IBMid-1"

    @pytest.mark.asyncio
    @respx.mock
    async def test_usage_total_reports_the_rolling_window_default(
        self, mcp: FastMCP, clients: _Clients, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            resource_controller, "list_instance_names", AsyncMock(return_value={self._US: "us"})
        )
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json={**self._STATS, "usage_ru": 1.0})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("analytics_get_usage", {"plan": ["premium"]})

        assert result.structured_content is not None
        assert result.structured_content["interval"]["source"] == "rolling_window_default"
        assert "interval_start" in route.calls.last.request.url.params

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_regions_come_from_the_global_catalog_minus_skipped_ones(
        self, mcp: FastMCP, clients: _Clients, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        catalog = "https://globalcatalog.cloud.ibm.com/api/v1"
        monkeypatch.setattr(
            resource_controller, "list_instance_names", AsyncMock(return_value={self._US: "us"})
        )
        monkeypatch.setattr(clients.client, "_skip_regions", frozenset({"in-che"}))
        plans = respx.get(f"{catalog}/{clients.resource_id}/plan").mock(
            return_value=httpx.Response(
                200, json={"count": 1, "resources": [{"id": "premium-plan"}]}
            )
        )
        respx.get(f"{catalog}/premium-plan/deployment").mock(
            return_value=httpx.Response(
                200,
                json={
                    "count": 3,
                    "resources": [
                        {"metadata": {"deployment": {"location": location}}}
                        for location in ("us-east", "eu-de", "in-che")
                    ],
                },
            )
        )
        us = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json={**self._STATS, "usage_ru": 1.0})
        )
        eu = respx.get(f"{self._EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json={**self._STATS, "usage_ru": 2.0})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("analytics_get_usage", {})
            await client.call_tool("analytics_get_usage", {})

        assert result.structured_content is not None
        assert result.structured_content["regions_queried"] == ["eu-de", "us-east"]
        assert result.structured_content["totals"]["usage_ru"] == 3.0
        assert us.called
        assert eu.called
        assert plans.call_count == 1
        assert plans.calls.last.request.url.params["account"] == "account-1"

    @pytest.mark.asyncio
    async def test_descriptions_warn_against_converting_resource_units_to_seconds(
        self, mcp: FastMCP
    ) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        for name in (
            "analytics_get_usage",
            "analytics_get_usage_grouped",
            "analytics_get_usage_grouped_by_date",
        ):
            description = tools[name].description or ""
            assert "Do not convert between RU and seconds" in description, name
            assert "usage.details" in description, name
            assert "job_get_metrics" in description, name
            assert "current period" not in description, name
            assert "never includes today" not in description, name
        assert '"unknown"' in (tools["analytics_get_usage_grouped"].description or "")


class TestEmptyBodyDeleteResponses:
    """A DELETE that answers 204 with no body must come back as {}, not fail the tool call."""

    _CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:abc-guid::"

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_delete_returns_empty_dict_on_204(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.delete(url__regex=r".*/v2/resource_instances/.*").mock(
            return_value=httpx.Response(204)
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("instance_delete", {"instance_crn": self._CRN})

        assert route.called
        assert result.structured_content == {}


class TestResourceUnitsAndArchivedInstances:
    """Instance tools take limits and allocations in RU, and flag an instance whose limit is 0."""

    _CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:abc-guid::"

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_get_flags_a_zero_allocation_as_archived_even_with_a_limit(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        # The real /v1/instance shape: seconds only, as strings, and no RU fields.
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(
                200,
                json={
                    "plan_id": "p1",
                    "instance_limit": 300,
                    "instance_limit_seconds": "300",
                    "usage_allocation_seconds": "0",
                },
            )
        )
        respx.get(url__regex=r".*/v2/resource_instances/.+").mock(
            return_value=httpx.Response(
                200, json={"extensions": {"instance_limit_ru": 5, "usage_allocation_ru": 0}}
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("instance_get", {})

        assert result.structured_content is not None
        assert result.structured_content["archived"] is True
        assert result.structured_content["instance_limit_ru"] == 5
        assert result.structured_content["usage_allocation_ru"] == 0
        assert "instance_limit_seconds" not in result.structured_content

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_get_usage_accepts_archived_and_ru_fields(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={
                    "instance_id": "i",
                    "plan_id": "p",
                    "usage_consumed_seconds": 0,
                    "usage_consumed_ru": 0,
                    "usage_limit_seconds": 0,
                    "usage_limit_ru": 0,
                    "usage_allocation_seconds": 600,
                    "usage_allocation_ru": 10,
                    "usage_limit_reached": True,
                },
            )
        )
        respx.get(url__regex=r".*/v2/resource_instances/.+").mock(
            return_value=httpx.Response(200, json={"extensions": {"usage_allocation_ru": 10}})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("instance_get_usage", {})

        assert result.structured_content is not None
        assert result.structured_content["archived"] is False
        assert result.structured_content["limit_reached_reason"] == "instance_usage_limit"

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_update_sends_ru_and_returns_archived(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.patch(url__regex=r".*/v2/resource_instances/.*").mock(
            return_value=httpx.Response(
                200,
                json={
                    "guid": "abc-guid",
                    "extensions": {"instance_limit_ru": 5, "usage_allocation_ru": 0},
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "instance_update", {"instance_crn": self._CRN, "usage_allocation_ru": 0}
            )

        sent = json.loads(route.calls.last.request.content)
        assert sent["parameters"]["usage_allocation_ru"] == 0
        assert result.structured_content is not None
        assert result.structured_content["archived"] is True

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_update_rejects_both_units_without_calling_the_api(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.patch(url__regex=r".*/v2/resource_instances/.*")
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool(
                "instance_update",
                {
                    "instance_crn": self._CRN,
                    "instance_limit_seconds": 60,
                    "instance_limit_ru": 1,
                },
            )

        assert not route.called
        assert result.structured_content is not None
        assert result.structured_content["error"] == "invalid_arguments"
        assert "instance_limit" in result.structured_content["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_bulk_update_orders_by_ru_and_rejects_bad_entries_up_front(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        # GET /v1/instance has the allocation in seconds only. The RU allocation comes from the
        # Resource Controller record.
        allocation_ru = {"grow": 1, "shrink": 3}
        get_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(200, json={"usage_allocation_seconds": "60"})
        )
        respx.get(url__regex=r".*/v2/resource_instances/.+").mock(
            side_effect=lambda request: httpx.Response(
                200,
                json={
                    "extensions": {
                        "usage_allocation_ru": next(
                            value for key, value in allocation_ru.items() if key in str(request.url)
                        )
                    }
                },
            )
        )
        patch_route = respx.patch(url__regex=r".*/v2/resource_instances/.*").mock(
            return_value=httpx.Response(200, json={"guid": "x"})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        grow = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:grow::"
        shrink = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:shrink::"

        async with Client(mcp) as client:
            result = await client.call_tool(
                "instance_bulk_update",
                {
                    "updates": [
                        {"instance_crn": grow, "usage_allocation_ru": 3},
                        {"instance_crn": shrink, "usage_allocation_ru": 0.5},
                    ]
                },
            )

        assert get_route.call_count == 2
        assert result.structured_content is not None
        assert len(result.structured_content["succeeded"]) == 2
        applied = [call.request.url.path for call in patch_route.calls]
        assert ["shrink" in path for path in applied] == [True, False]
        assert "grow" in applied[1]

        patch_route.reset()
        async with Client(mcp) as client:
            bad = await client.call_tool(
                "instance_bulk_update",
                {
                    "updates": [
                        {
                            "instance_crn": grow,
                            "usage_allocation_seconds": 10,
                            "usage_allocation_ru": 1,
                        }
                    ]
                },
            )

        assert bad.structured_content is not None
        assert bad.structured_content["error"] == "invalid_arguments"
        assert not patch_route.called


class TestBackendToolsPickAnInstance:
    """With no instance_crn and no default instance, the single-backend tools find one."""

    _A = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
    _B = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::"
    _TOOLS: ClassVar[tuple[str, ...]] = (
        "backend_find_layout",
        "backend_get_properties",
        "backend_get_configuration",
        "backend_get_status",
        "backend_get_defaults",
    )

    @pytest.fixture
    async def no_default(self) -> AsyncIterator[FastMCP]:
        built = _Clients(_make_config(IBM_QUANTUM_SERVICE_CRN=None))
        built.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        built.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, built)
        yield server
        await built.aclose()

    def _serve_account(self, devices: dict[str, list[str]]) -> None:
        """The account has the instances in ``devices``, each listing those backend names."""
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": c} for c in devices]})
        )

        def reply(request: httpx.Request) -> httpx.Response:
            crns = request.headers["Service-CRN"].split(",")
            if len(crns) > 1:  # no per-device instances: the tool asks each instance alone
                return httpx.Response(200, json={"devices": []})
            return httpx.Response(
                200, json={"devices": [{"name": name} for name in devices[crns[0]]]}
            )

        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(side_effect=reply)

    @pytest.mark.asyncio
    @respx.mock
    async def test_status_uses_the_first_instance_that_lists_the_backend(
        self, no_default: FastMCP
    ) -> None:
        self._serve_account({self._A: ["ibm_y"], self._B: ["ibm_x"]})
        status = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/status").mock(
            return_value=httpx.Response(200, json={"state": True, "length_queue": 3})
        )

        async with Client(no_default) as client:
            result = await client.call_tool("backend_get_status", {"id": "ibm_x"})

        assert status.calls.last.request.headers["Service-CRN"] == self._B
        content = result.structured_content
        assert content is not None
        assert content["instance_crn"] == self._B
        assert "instance_crn on later calls" in content["instance_note"]
        assert content["queue_length"] == 3

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_explicit_instance_crn_skips_the_lookup(self, no_default: FastMCP) -> None:
        listing = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        defaults = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/defaults").mock(
            return_value=httpx.Response(200, json={"qubit_freq_est": [5.0]})
        )

        async with Client(no_default) as client:
            result = await client.call_tool(
                "backend_get_defaults", {"id": "ibm_x", "instance_crn": self._A}
            )

        assert not listing.called
        assert defaults.calls.last.request.headers["Service-CRN"] == self._A
        assert result.structured_content == {"qubit_freq_est": [5.0]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_find_layout_reports_no_instance_for_the_backend(
        self, no_default: FastMCP
    ) -> None:
        self._serve_account({self._A: ["ibm_y"]})

        async with Client(no_default) as client:
            result = await client.call_tool("backend_find_layout", {"id": "ibm_x", "num_qubits": 2})

        content = result.structured_content
        assert content is not None
        assert content["status"] == 404
        assert content["body"]["error"] == "no_instance_for_backend"
        assert content["body"]["instances_queried"] == 1

    @staticmethod
    def _properties(name: str, pairs: list[tuple[int, int]], gate_error: float) -> dict[str, Any]:
        """A calibration of 4 qubits, with ``pairs`` coupled by cz at ``gate_error``."""
        return {
            "backend_name": name,
            "last_update_date": "2026-10-01T16:00:00Z",
            "qubits": [[{"name": "readout_error", "unit": "", "value": 0.01}] for _ in range(4)],
            "gates": [
                {
                    "gate": "cz",
                    "qubits": list(pair),
                    "parameters": [{"name": "gate_error", "unit": "", "value": gate_error}],
                }
                for a, b in pairs
                for pair in ((a, b), (b, a))
            ],
        }

    _SQUARE: ClassVar[list[tuple[int, int]]] = [(0, 1), (1, 3), (3, 2), (2, 0)]
    _LINE: ClassVar[list[tuple[int, int]]] = [(0, 1), (1, 2), (2, 3)]

    @pytest.mark.asyncio
    @respx.mock
    async def test_find_layout_without_id_searches_every_backend(self, no_default: FastMCP) -> None:
        self._serve_account({self._A: ["ibm_line", "ibm_good"], self._B: ["ibm_fair"]})
        for name, pairs, error in (
            ("ibm_line", self._LINE, 0.002),
            ("ibm_good", self._SQUARE, 0.001),
            ("ibm_fair", self._SQUARE, 0.01),
        ):
            respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/{name}/properties").mock(
                return_value=httpx.Response(200, json=self._properties(name, pairs, error))
            )

        async with Client(no_default) as client:
            result = await client.call_tool(
                "backend_find_layout", {"num_qubits": 4, "shape": "ladder", "gate": "cz"}
            )

        content = result.structured_content
        assert content is not None
        assert content["searched"] == "every_backend"
        assert content["backends_searched"] == 3
        assert content["backends_with_layout"] == ["ibm_good", "ibm_fair"]
        good, fair = content["best"]
        assert good["instance_crn"] == self._A
        assert fair["instance_crn"] == self._B
        assert len(good["layouts"]) == 1
        assert good["layouts"][0]["score"] < fair["layouts"][0]["score"]
        assert [entry["backend"] for entry in content["no_layout"]] == ["ibm_line"]
        assert content["no_layout"][0]["message"]
        assert "no_layout_reason" not in content["no_layout"][0]
        assert "readout_note" not in content
        assert "-log(1 - gate_error)" in content["score_definition"]
        assert content["fields_note"]
        assert "score_definition" not in good and "fields_note" not in good
        assert "failed_backends" not in content
        assert "unsearched_instances" not in content

    @pytest.mark.asyncio
    @respx.mock
    async def test_find_layout_without_id_marks_backends_without_measured_readout(
        self, no_default: FastMCP
    ) -> None:
        self._serve_account({self._A: ["ibm_good", "ibm_placeholder"]})
        placeholder = self._properties("ibm_placeholder", self._LINE, 0.002)
        for row in placeholder["qubits"]:
            row[0]["value"] = 0
        for name, payload in (
            ("ibm_good", self._properties("ibm_good", self._LINE, 0.001)),
            ("ibm_placeholder", placeholder),
        ):
            respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/{name}/properties").mock(
                return_value=httpx.Response(200, json=payload)
            )

        async with Client(no_default) as client:
            result = await client.call_tool("backend_find_layout", {"num_qubits": 3, "gate": "cz"})

        content = result.structured_content
        assert content is not None
        assert content["backends_with_layout"] == ["ibm_good"]
        (entry,) = content["no_layout"]
        assert entry["backend"] == "ibm_placeholder"
        assert entry["no_layout_reason"] == "readout_not_measured"
        assert "readout_weight=0" in entry["message"]
        assert "readout_weight=0" in content["readout_note"]
        assert "no_layout_reason" not in content["best"][0]

    @pytest.mark.asyncio
    @respx.mock
    async def test_find_layout_without_id_reports_what_it_could_not_search(
        self, no_default: FastMCP
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"crn": self._A}, {"crn": self._B}]}
            )
        )

        def reply(request: httpx.Request) -> httpx.Response:
            crns = request.headers["Service-CRN"].split(",")
            if len(crns) > 1:
                return httpx.Response(200, json={"devices": []})
            if crns[0] == self._B:
                return httpx.Response(502, json={"error": "upstream connect failed"})
            return httpx.Response(
                200, json={"devices": [{"name": "ibm_good"}, {"name": "ibm_down"}]}
            )

        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(side_effect=reply)
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_good/properties").mock(
            return_value=httpx.Response(200, json=self._properties("ibm_good", self._SQUARE, 0.001))
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_down/properties").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )

        async with Client(no_default) as client:
            result = await client.call_tool(
                "backend_find_layout", {"num_qubits": 4, "shape": "ladder", "gate": "cz"}
            )

        content = result.structured_content
        assert content is not None
        assert content["backends_with_layout"] == ["ibm_good"]
        assert [entry["backend"] for entry in content["failed_backends"]] == ["ibm_down"]
        assert content["failed_backends"][0]["error"]["status"] == 500
        assert len(content["unsearched_instances"]) == 1
        assert "retry" in content["unsearched_note"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments",
        [
            {"num_qubits": 3, "score": [[0, 1, 2]]},
            {"num_qubits": 3, "calibration_id": "cal-1"},
            {"shape": "ladder"},
        ],
    )
    async def test_find_layout_without_id_rejects_single_backend_options(
        self, no_default: FastMCP, arguments: dict[str, Any]
    ) -> None:
        async with Client(no_default) as client:
            result = await client.call_tool("backend_find_layout", arguments)

        assert result.structured_content is not None
        assert result.structured_content["error"] == "invalid_arguments"

    @pytest.mark.asyncio
    @respx.mock
    async def test_configuration_topology_gets_the_picked_instance(
        self, no_default: FastMCP
    ) -> None:
        self._serve_account({self._A: ["ibm_x"]})
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_x/configuration").mock(
            return_value=httpx.Response(200, json={"n_qubits": 2, "coupling_map": [[0, 1]]})
        )

        async with Client(no_default) as client:
            result = await client.call_tool(
                "backend_get_configuration", {"id": "ibm_x", "view": "topology"}
            )

        content = result.structured_content
        assert content is not None
        assert content["instance_crn"] == self._A
        assert content["couplers"] == [[0, 1]]

    @pytest.mark.asyncio
    async def test_descriptions_explain_the_instance_choice(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        for name in self._TOOLS:
            description = tools[name].description or ""
            assert "every instance that can use it gives the same numbers" in description, name
            assert "no_instance_for_backend" in description, name


class TestPlotTool:
    _RESULT: ClassVar[dict[str, Any]] = {
        "decoded": {
            "type": "primitive_result",
            "pubs": [
                {"data": {"c": {"num_shots": 980, "num_bits": 2, "counts": {"00": 500, "11": 480}}}}
            ],
        }
    }

    @pytest.fixture
    def results(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        mock = AsyncMock(return_value=self._RESULT)
        monkeypatch.setattr(jobs, "get_job_results", mock)
        return mock

    @pytest.mark.asyncio
    async def test_text_returns_the_chart_then_the_json(
        self, mcp: FastMCP, results: AsyncMock
    ) -> None:
        async with Client(mcp) as client:
            result = await client.call_tool("plot", {"chart": "job_results", "job_id": "j1"})

        assert [block.type for block in result.content] == ["text", "text"]
        chart, as_json = result.content[0].text, json.loads(result.content[1].text)
        assert result.structured_content is not None
        assert result.structured_content["text"] == chart
        assert "text" not in as_json
        assert as_json["data"]["registers"]["c"]["counts"] == {"00": 500, "11": 480}

    @pytest.mark.asyncio
    async def test_png_returns_an_image_then_the_json(
        self, mcp: FastMCP, results: AsyncMock
    ) -> None:
        pytest.importorskip("matplotlib")

        async with Client(mcp) as client:
            result = await client.call_tool(
                "plot", {"chart": "job_results", "job_id": "j1", "format": "png"}
            )

        assert [block.type for block in result.content] == ["image", "text"]
        assert result.content[0].mime_type == "image/png"  # mcp 2.x field name (alias mimeType)

    @pytest.mark.asyncio
    async def test_plot_errors_are_content(self, mcp: FastMCP) -> None:
        async with Client(mcp) as client:
            result = await client.call_tool("plot", {"chart": "job_results"})

        assert result.structured_content == {
            "error": "missing_parameter",
            "message": "chart='job_results' needs job_id. Get one from workload_find or session_get.",
        }
        assert result.is_error is False

    @pytest.mark.asyncio
    async def test_api_errors_are_content(
        self, mcp: FastMCP, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            jobs,
            "get_job_results",
            AsyncMock(side_effect=ApiError(404, "Not Found", {"message": "no job"})),
        )

        async with Client(mcp) as client:
            result = await client.call_tool("plot", {"chart": "job_results", "job_id": "j1"})

        assert result.structured_content == {
            "status": 404,
            "statusText": "Not Found",
            "body": {"message": "no job"},
        }

    @pytest.mark.asyncio
    async def test_source_tools_point_to_plot(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        for name, chart in (
            ("job_get_results", "job_results"),
            ("analytics_get_usage_grouped", "usage"),
            ("analytics_get_usage_grouped_by_date", "usage"),
            ("backend_get_properties", "backend_properties"),
            ("backend_get_configuration", "topology"),
        ):
            assert f'use plot with chart="{chart}"' in (tools[name].description or ""), name

    @pytest.mark.asyncio
    async def test_topology_draws_the_grid(
        self, mcp: FastMCP, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        configuration = {
            "n_qubits": 4,
            "coupling_map": [[0, 1], [0, 2], [1, 3], [2, 3]],
            "coords": [[1, 1], [2, 1], [1, 2], [2, 2]],
        }

        async def properties(*_: Any, view: str = "summary", **__: Any) -> Any:
            if view == "summary":
                return {
                    "available_views": {"couplers": {"rows_per_gate": {"cz": 4}}},
                    "calibration_summary": {"by_gate_type": {"cz": {}}},
                }
            if view == "qubits":
                return {"rows": [{"qubit": q, "readout_error": 0.01} for q in range(4)]}
            return {"gate": "cz", "rows": [{"qubits": [0, 1], "gate_error": 0.004}]}

        monkeypatch.setattr(
            backends, "get_backend_configuration", AsyncMock(return_value=configuration)
        )
        monkeypatch.setattr(backends, "get_backend_properties", AsyncMock(side_effect=properties))

        async with Client(mcp) as client:
            result = await client.call_tool("plot", {"chart": "topology", "backend_id": "b"})

        assert result.content[0].text.splitlines()[1:4] == [" 0──1", " │  │", " 2──3"]
        assert json.loads(result.content[1].text)["data"]["couplers"] == {"0-1": 0.004}

    @pytest.mark.asyncio
    async def test_gate_reaches_the_plot_domain(
        self, mcp: FastMCP, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plot = AsyncMock(side_effect=plots.PlotError("invalid_parameter", "stop here"))
        monkeypatch.setattr(plots, "plot", plot)

        async with Client(mcp) as client:
            await client.call_tool("plot", {"chart": "topology", "backend_id": "b", "gate": "ecr"})

        assert plot.await_args.kwargs["gate"] == "ecr"
        assert plot.await_args.kwargs["backend_id"] == "b"

    @pytest.mark.asyncio
    async def test_plan_and_subscription_id_reach_the_plot_domain(
        self, mcp: FastMCP, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plot = AsyncMock(side_effect=plots.PlotError("invalid_parameter", "stop here"))
        monkeypatch.setattr(plots, "plot", plot)

        async with Client(mcp) as client:
            await client.call_tool(
                "plot", {"chart": "usage", "plan": ["premium"], "subscription_id": ["s1"]}
            )

        assert plot.await_args.kwargs["plan"] == ["premium"]
        assert plot.await_args.kwargs["subscription_id"] == ["s1"]

    @pytest.mark.asyncio
    async def test_plot_schema_has_topology_and_gate(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        properties = tools["plot"].parameters["properties"]

        assert "topology" in json.dumps(properties["chart"])
        assert "gate" in properties


class TestInstanceListRegionAndPlanName:
    @pytest.mark.asyncio
    @respx.mock
    async def test_each_instance_has_its_region_and_plan_name(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "inst-us",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::",
                            "guid": "g1",
                            "state": "active",
                            "resource_plan_id": "plan-premium",
                        },
                        {
                            "name": "inst-eu",
                            "crn": "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i2::",
                            "guid": "g2",
                            "state": "active",
                            "resource_plan_id": "plan-hidden",
                            "extensions": {"subscription_name": "hidden-plan"},
                        },
                    ]
                },
            )
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        respx.get(url__regex=r".*/plan(\?.*)?$").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"id": "plan-premium", "name": "premium"}]}
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("instance_list", {})

        assert result.structured_content is not None
        assert [
            (item["region"], item["plan_name"]) for item in result.structured_content["instances"]
        ] == [("us-east", "premium"), ("eu-de", "hidden-plan")]


class TestInstanceListCapacity:
    @pytest.mark.asyncio
    @respx.mock
    async def test_each_instance_has_its_exact_limit_allocation_and_archived_flag(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "live",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::",
                            "guid": "g1",
                            "state": "active",
                            "resource_plan_id": "plan-premium",
                            "extensions": {
                                "instance_limit_ru": 1200,
                                "usage_allocation_ru": 1000.02,
                            },
                        },
                        {
                            "name": "archived",
                            "crn": "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i2::",
                            "guid": "g2",
                            "state": "active",
                            "resource_plan_id": "plan-premium",
                            "extensions": {"usage_allocation_ru": 0},
                        },
                    ]
                },
            )
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        respx.get(url__regex=r".*/plan(\?.*)?$").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"id": "plan-premium", "name": "premium"}]}
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("instance_list", {})

        assert result.structured_content is not None
        assert [
            (item["instance_limit_ru"], item["usage_allocation_ru"], item["archived"])
            for item in result.structured_content["instances"]
        ] == [(1200, 1000.02, False), (None, 0, True)]

    @pytest.mark.asyncio
    async def test_the_descriptions_point_to_one_call_for_many_instances(
        self, mcp: FastMCP
    ) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        listing = " ".join((tools["instance_list"].description or "").split())
        usage = " ".join((tools["instance_get_usage"].description or "").split())

        assert "instance_limit_ru, usage_allocation_ru, and archived" in listing
        assert 'analytics_get_usage_grouped once with group_by="instance"' in listing
        assert "no limit of its own" in usage
        assert "use instance_list (every instance in one call) or instance_get" in usage


class TestAnalyticsAccountConfig:
    """With a plan filter and no dates, the analytics tools read account_get's config once."""

    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:us-guid::"
    _EU = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu-guid::"
    _EU_BASE_URL = "https://eu-de.quantum.cloud.ibm.com/api"
    _STATS: ClassVar[dict[str, float]] = dict.fromkeys(analytics._USAGE_STATS_FIELDS, 0)
    _CONFIG: ClassVar[dict[str, Any]] = {
        "id": "account-1",
        "plans_by_region": [
            {
                "region": "us-east",
                "plans": [
                    {
                        "plan_id": "open-plan",
                        "plan_name": "open",
                        "subscription_name": "open",
                        "usage_allocation_ru": 180,
                        "usage_limit_ru": 180,
                        "start_time": "2026-03-13T18:06:44.992Z",
                        "end_time": "2027-03-13T18:06:44.992Z",
                    }
                ],
            },
            {
                "region": "eu-de",
                "plans": [
                    {
                        "plan_id": "open-plan",
                        "plan_name": "open",
                        "subscription_name": "open",
                        "usage_limit_ru": 10,
                    }
                ],
            },
        ],
    }

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_open_year_and_the_rolling_window_are_reported_per_region(
        self, mcp: FastMCP, clients: _Clients, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            resource_controller,
            "list_instance_names",
            AsyncMock(return_value={self._US: "us", self._EU: "eu"}),
        )
        get_account = AsyncMock(return_value=self._CONFIG)
        monkeypatch.setattr(accounts, "get_account", get_account)
        us = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json={**self._STATS, "usage_ru": 1.0})
        )
        eu = respx.get(f"{self._EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json={**self._STATS, "usage_ru": 2.0})
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("analytics_get_usage", {"plan": ["open"]})
            await client.call_tool("analytics_get_usage", {"plan": ["open"]})

        assert result.structured_content is not None
        interval = result.structured_content["interval"]
        assert interval["source"] == "per_region"
        assert {row["region"]: row["source"] for row in interval["by_region"]} == {
            "eu-de": "rolling_window_default",
            "us-east": "account_period",
        }
        assert us.calls.last.request.url.params["interval_start"] == "2026-03-13T00:00:00.000Z"
        assert eu.calls.last.request.url.params["interval_start"] != "2026-03-13T00:00:00.000Z"
        assert get_account.await_count == 1  # cached across calls

    @pytest.mark.asyncio
    async def test_the_descriptions_say_the_tools_follow_the_account_config(
        self, mcp: FastMCP
    ) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        for name in (
            "analytics_get_usage",
            "analytics_get_usage_grouped",
            "analytics_get_usage_grouped_by_date",
            "instance_get_usage",
            "account_get",
        ):
            description = " ".join((tools[name].description or "").split())
            assert "28-day rolling" in description, name
            assert "start_time and end_time" in description, name
            assert "Open subscription" in description, name
            assert "28-day rolling-window plans" not in description, name
        account = " ".join((tools["account_get"].description or "").split())
        assert "that region's own capacity" in account


class TestAccountGetCompactView:
    _PLAN: ClassVar[dict[str, object]] = {
        "plan_id": "plan-premium",
        "subscription_id": "sub-1",
        "subscription_name": "premium",
        "backends": ["ibm_boston"],
        "usage_allocation_ru": 16000,
        "functions": [
            {"provider": "ibm", "name": f"f{index}", "permissions": ["function.run"] * 9}
            for index in range(30)
        ],
        "custom_functions": {"permissions": ["function-custom.run"]},
    }

    def _mock(self) -> None:
        respx.get(url__regex=r".*/v4/accounts/account-1$").mock(
            return_value=httpx.Response(200, json={"name": "Acme", "state": "ACTIVE"})
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"}
                    ]
                },
            )
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-1").mock(
            return_value=httpx.Response(200, json={"plans": [self._PLAN]})
        )
        respx.get(url__regex=r".*/plan(\?.*)?$").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "id": "plan-premium",
                            "name": "premium",
                            "overview_ui": {
                                "en": {"display_name": "Premium", "description": "x" * 200}
                            },
                        }
                    ]
                },
            )
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_default_view_lists_functions_without_permissions_and_drops_descriptions(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        self._mock()
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("account_get", {})

        assert result.structured_content is not None
        assert "plans_by_region" not in result.structured_content
        (plan,) = result.structured_content["plans"]
        assert plan["function_count"] == 30
        assert plan["functions"][:2] == [
            {"provider": "ibm", "name": "f0"},
            {"provider": "ibm", "name": "f1"},
        ]
        assert all("permissions" not in function for function in plan["functions"])
        assert "plan_description" not in plan
        assert plan["plan_name"] == "premium"
        assert plan["plan_display_name"] == "Premium"
        assert plan["regions"] == [{"region": "us-east", "usage_allocation_ru": 16000}]

    @pytest.mark.asyncio
    @respx.mock
    async def test_expand_returns_the_full_plan_configuration(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        self._mock()
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        async with Client(mcp) as client:
            result = await client.call_tool("account_get", {"expand": True})

        assert result.structured_content is not None
        (plan,) = result.structured_content["plans_by_region"][0]["plans"]
        assert len(plan["functions"]) == 30
        assert plan["plan_description"] == "x" * 200
        assert plan["plan_name"] == "premium"
        assert "function_count" not in plan


class TestResourceUnitGuidance:
    """Agents must not convert between RU and seconds: the rate is not fixed."""

    _UNIT_TOOLS: ClassVar[list[str]] = [
        "instance_get",
        "instance_get_usage",
        "instance_create",
        "instance_update",
        "instance_bulk_update",
        "account_get",
    ]
    _NO_CONVERSION = "Do not convert between RU and seconds"

    @pytest.mark.asyncio
    async def test_unit_tools_say_not_to_convert_and_where_to_look(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}

        for name in self._UNIT_TOOLS:
            description = tools[name].description or ""
            assert self._NO_CONVERSION in description, name
            assert "usage.details" in description, name
            assert "job_get_metrics" in description, name
            assert "Prefer RU" in description, name

    def test_the_server_instructions_say_not_to_convert(self) -> None:
        assert self._NO_CONVERSION in _SERVER_INSTRUCTIONS
        assert "usage.details" in _SERVER_INSTRUCTIONS
        assert "job_get_metrics" in _SERVER_INSTRUCTIONS
        assert "Prefer RU" in _SERVER_INSTRUCTIONS


class TestArchiveGuidance:
    """Archiving sets the allocation to 0, as in the web UI. A limit of 0 does not archive."""

    @pytest.mark.asyncio
    async def test_no_tool_says_a_zero_limit_archives(self, mcp: FastMCP) -> None:
        for tool in await mcp.list_tools():
            description = " ".join((tool.description or "").split())
            assert "limit of 0 archives" not in description, tool.name
            assert "limit to 0 archives" not in description, tool.name
            assert "Limit in resource units. 0 archives" not in description, tool.name

    @pytest.mark.asyncio
    async def test_instance_update_explains_archiving_and_unarchiving(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        description = " ".join((tools["instance_update"].description or "").split())

        assert "usage_allocation_ru=0" in description
        assert "above 0" in description

    def test_the_server_instructions_explain_archiving(self) -> None:
        instructions = " ".join(_SERVER_INSTRUCTIONS.split())
        assert "usage_allocation_ru=0" in instructions


class TestWorkloadFindTool:
    _CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::"

    @staticmethod
    def _stub_identity(clients: _Clients) -> None:
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

    @pytest.mark.asyncio
    @respx.mock
    async def test_capitalized_and_british_statuses_are_sent_as_api_values(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": [], "total_count": 0, "limit": 10})
        )
        self._stub_identity(clients)

        async with Client(mcp) as client:
            result = await client.call_tool("workload_find", {"status": ["Failed", "Cancelled"]})

        assert route.calls.last.request.url.params.get_list("status") == ["failed", "canceled"]
        assert route.calls.last.request.url.params["sort"] == "-createdAt"
        assert result.structured_content is not None
        assert result.structured_content["order"] == "desc"
        assert result.structured_content["next_cursor"] is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_unknown_status_is_invalid_arguments_content_with_the_valid_values(
        self, mcp: FastMCP, clients: _Clients
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )
        self._stub_identity(clients)

        async with Client(mcp) as client:
            result = await client.call_tool("workload_find", {"status": ["done"]})

        assert result.is_error is False
        assert result.structured_content is not None
        assert result.structured_content["error"] == "invalid_arguments"
        assert "in_progress" in result.structured_content["message"]
        assert not route.called

    @pytest.mark.asyncio
    async def test_the_description_explains_order_nested_jobs_and_rus(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        description = " ".join((tools["workload_find"].description or "").split())
        properties = tools["workload_find"].parameters["properties"]

        assert "newest first" in description
        assert "session_get" in description
        assert "Do not convert between RU and seconds" in description
        assert "job_get_metrics" in description
        assert set(properties["order"]["anyOf"][0]["enum"]) == {"desc", "asc"}
        assert "previous" not in properties


class TestSessionGetTool:
    @pytest.mark.asyncio
    async def test_job_list_is_gone_and_session_get_lists_the_jobs(self, mcp: FastMCP) -> None:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        description = " ".join((tools["session_get"].description or "").split())
        properties = tools["session_get"].parameters["properties"]

        assert "job_list" not in tools
        assert {"include_jobs", "jobs_limit", "jobs_offset"} <= set(properties)
        assert "next_offset" in description
        assert "workload_find" in description

    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_session_with_its_jobs(self, mcp: FastMCP, clients: _Clients) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(
                200, json={"id": "sess-1", "backend_name": "ibm_fake", "mode": "batch"}
            )
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": "j1",
                            "created": "2026-01-01T00:00:00Z",
                            "program": {"id": "sampler"},
                            "state": {"status": "Completed"},
                            "status": "Completed",
                            "cost": 10,
                        }
                    ],
                    "count": 1,
                    "limit": 50,
                    "offset": 0,
                },
            )
        )
        clients.token_provider.get_token = AsyncMock(return_value="tok-123")  # type: ignore[method-assign]
        clients.token_provider.get_account_id = AsyncMock(return_value="account-1")  # type: ignore[method-assign]

        result = await mcp.call_tool("session_get", {"id": "sess-1"})

        assert result.structured_content is not None
        jobs = result.structured_content["jobs"]
        assert [job["id"] for job in jobs["jobs"]] == ["j1"]
        assert jobs["count"] == 1
        assert jobs["next_offset"] is None


class TestExecutorTools:
    @pytest.mark.asyncio
    async def test_registered_with_schemas(self, clients: _Clients) -> None:
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)
        tools = {tool.name: tool for tool in await server.list_tools()}
        for name in ("executor_estimate", "executor_run"):
            assert tools[name].output_schema is not None
            assert "OpenQASM 3" in (tools[name].description or "")
        assert "confirmation_token" in tools["executor_run"].parameters["properties"]
        assert "confirmation_token" not in tools["executor_estimate"].parameters["properties"]

    def test_instructions_describe_execution_only_when_not_read_only(self) -> None:
        assert "executor_run" in _server_instructions(read_only=False)
        assert "executor_run" not in _server_instructions(read_only=True)
        assert "do not submit workloads" in _server_instructions(read_only=True)

    @pytest.mark.asyncio
    async def test_estimate_tool_returns_input_errors(self, clients: _Clients) -> None:
        server = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
        _register_tools(server, clients)
        async with Client(server) as client:
            result = await client.call_tool(
                "executor_estimate",
                {"circuits": [], "backend": "ibm_kingston", "instance_crn": "crn:v1:x"},
                raise_on_error=False,
            )
        assert result.structured_content["error"] == "invalid_arguments"
