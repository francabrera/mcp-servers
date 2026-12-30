"""executor_run over a real in-memory MCP connection, with the SDK gateway mocked.

Which protocol each test covers (the FastMCP client picks it with ``mode``):

- ``mode="auto"`` (the default) negotiates the 2026-07-28 protocol: the server returns an
  ``InputRequiredResult`` and the client answers on the next round. Tests marked "modern".
- ``mode="legacy"`` negotiates the 2025-11-25 protocol: the server asks inline with ``ctx.elicit``
  and the answer arrives as the plain string "Run it". Tests marked "inline".
- A client with no elicitation handler gets the confirmation-token fallback. Tests marked "token".

The gateway is mocked, so nothing reaches the network and nothing is ever submitted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.elicitation import ElicitResult

from qiskit_ibm_runtime_mcp_server.domains.execution_confirm import RUN_CHOICE, SKIP_CHOICE
from qiskit_ibm_runtime_mcp_server.domains.execution_gateway import ResolvedBackend
from qiskit_ibm_runtime_mcp_server.server import _Clients, _register_tools
from tests.test_server import _make_config


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/acct:inst::"
BELL = (
    'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; '
    "h q[0]; cx q[0], q[1]; c = measure q;"
)
ARGS = {"circuits": [BELL], "backend": "ibm_fez", "instance_crn": CRN, "shots": 100}


@pytest.fixture
async def clients() -> AsyncIterator[_Clients]:
    built = _Clients(_make_config(READ_ONLY_MODE="false"))
    yield built
    await built.aclose()


@pytest.fixture
def server(clients: _Clients) -> Iterator[FastMCP]:
    from qiskit_ibm_runtime.fake_provider import FakeFez

    gateway = clients.executor_gateway
    gateway.backend = AsyncMock(return_value=ResolvedBackend("ibm_fez", CRN, FakeFez()))  # type: ignore[method-assign]
    gateway.dry_run = AsyncMock(  # type: ignore[method-assign]
        return_value={"available": True, "usage_ru": 0.5, "dry_run_job_id": "d"}
    )
    gateway.submit = AsyncMock(return_value="job-1")  # type: ignore[method-assign]
    mcp = FastMCP(name="qiskit-ibm-runtime-mcp-server", version="0.1.0")
    with patch(
        "qiskit_ibm_runtime_mcp_server.domains.instances.get_usage",
        AsyncMock(return_value={"usage_consumed_ru": 1.0, "usage_limit_ru": 11.0}),
    ):
        _register_tools(mcp, clients)
        yield mcp


def _handler(choice: str, seen: list[Any]) -> Any:
    async def handle(message: str, response_type: Any, params: Any, context: Any) -> Any:
        seen.append((message, response_type, params))
        assert "0.5 RU" in message
        return ElicitResult(action="accept", content={"choice": choice})

    return handle


def _submit(clients: _Clients) -> AsyncMock:
    return clients.executor_gateway.submit  # type: ignore[no-any-return]


@pytest.mark.asyncio
async def test_tools_are_registered(server: FastMCP) -> None:
    async with Client(server) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert {"executor_estimate", "executor_run"} <= names


@pytest.mark.asyncio
async def test_estimate_never_submits(server: FastMCP, clients: _Clients) -> None:
    async with Client(server) as client:
        result = await client.call_tool("executor_estimate", ARGS)
    assert result.structured_content["status"] == "estimated"
    assert result.structured_content["estimate"]["usage_ru"] == 0.5
    _submit(clients).assert_not_awaited()


@pytest.mark.asyncio
async def test_modern_yes_submits(server: FastMCP, clients: _Clients) -> None:
    seen: list[Any] = []
    async with Client(server, elicitation_handler=_handler(RUN_CHOICE, seen)) as client:
        assert client.protocol_version == "2026-07-28"
        result = await client.call_tool("executor_run", ARGS)
    assert len(seen) == 1
    assert result.structured_content["status"] == "submitted"
    assert result.structured_content["job_id"] == "job-1"
    _submit(clients).assert_awaited_once()


@pytest.mark.asyncio
async def test_modern_no_declines(server: FastMCP, clients: _Clients) -> None:
    async with Client(server, elicitation_handler=_handler(SKIP_CHOICE, [])) as client:
        result = await client.call_tool("executor_run", ARGS)
    assert result.structured_content["status"] == "declined"
    _submit(clients).assert_not_awaited()


@pytest.mark.asyncio
async def test_modern_cancel_declines(server: FastMCP, clients: _Clients) -> None:
    async def cancel(*_: Any) -> Any:
        return ElicitResult(action="cancel")

    async with Client(server, elicitation_handler=cancel) as client:
        result = await client.call_tool("executor_run", ARGS)
    assert result.structured_content["status"] == "declined"
    _submit(clients).assert_not_awaited()


@pytest.mark.asyncio
async def test_inline_yes_submits_from_plain_string(server: FastMCP, clients: _Clients) -> None:
    seen: list[Any] = []

    async def handle(message: str, response_type: Any, params: Any, context: Any) -> Any:
        seen.append(message)
        assert "0.5 RU" in message
        return RUN_CHOICE  # a plain string, as a classic elicitation answer

    async with Client(server, elicitation_handler=handle, mode="legacy") as client:
        assert client.protocol_version == "2025-11-25"
        result = await client.call_tool("executor_run", ARGS)
    assert len(seen) == 1
    assert result.structured_content["status"] == "submitted"
    _submit(clients).assert_awaited_once()


@pytest.mark.asyncio
async def test_inline_no_declines(server: FastMCP, clients: _Clients) -> None:
    async def handle(message: str, response_type: Any, params: Any, context: Any) -> Any:
        return SKIP_CHOICE

    async with Client(server, elicitation_handler=handle, mode="legacy") as client:
        result = await client.call_tool("executor_run", ARGS)
    assert result.structured_content["status"] == "declined"
    _submit(clients).assert_not_awaited()


@pytest.mark.asyncio
async def test_inline_decline_action_declines(server: FastMCP, clients: _Clients) -> None:
    async def handle(*_: Any) -> Any:
        return ElicitResult(action="decline")

    async with Client(server, elicitation_handler=handle, mode="legacy") as client:
        result = await client.call_tool("executor_run", ARGS)
    assert result.structured_content["status"] == "declined"
    _submit(clients).assert_not_awaited()


@pytest.mark.asyncio
async def test_token_without_handler(server: FastMCP, clients: _Clients) -> None:
    async with Client(server) as client:
        first = await client.call_tool("executor_run", ARGS)
        assert first.structured_content["status"] == "confirmation_required"
        _submit(clients).assert_not_awaited()
        token = first.structured_content["confirmation_token"]
        second = await client.call_tool("executor_run", {**ARGS, "confirmation_token": token})
    assert second.structured_content["status"] == "submitted"
    _submit(clients).assert_awaited_once()


@pytest.mark.asyncio
async def test_token_for_other_circuits_does_not_submit(server: FastMCP, clients: _Clients) -> None:
    async with Client(server) as client:
        first = await client.call_tool("executor_run", ARGS)
        token = first.structured_content["confirmation_token"]
        other = await client.call_tool(
            "executor_run", {**ARGS, "shots": 200, "confirmation_token": token}
        )
    assert other.structured_content["status"] == "confirmation_required"
    _submit(clients).assert_not_awaited()
