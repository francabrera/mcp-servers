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
"""Tests for domains/functions.py: the function_get tool."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.functions import get_function
from qiskit_ibm_runtime_mcp_server.domains.workloads import find_workloads
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_USER_MGMT_BASE_URL = "https://user-management.example.com"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
}
_PLACEHOLDER_HEADERS = {
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
}
_FUNCTION = {
    "function_id": "fn-1",
    "name": "circuit-function",
    "provider": "ibm",
    "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "user_id": "IBMid-1",
    "status": "completed",
    "events": [{"type": "status_change", "name": "completed", "timestamp": "2026-10-01T00:00:00Z"}],
    "usage": {"value": 3.5, "unit": "resource_units", "status": "complete"},
}
_USER = {
    "iam_id": "IBMid-1",
    "firstname": "Ada",
    "lastname": "Lovelace",
    "email": "ada@example.com",
}


def _workload_find_args(client: RuntimeClient) -> dict[str, Any]:
    """The arguments get_function passes on to find_workloads. With an instance, the Resource
    Controller is never asked."""
    return {
        "default_headers": _DEFAULT_HEADERS,
        "resource_controller_client": client,
        "resource_id": "resource-id",
        "instance_directory_cache": TtlCache(ttl_seconds=300),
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
def client(http_client: httpx.AsyncClient, token_provider: AsyncMock) -> RuntimeClient:
    return RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)


@pytest.fixture
def policy_client(http_client: httpx.AsyncClient, token_provider: AsyncMock) -> RuntimeClient:
    return RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS)


@pytest.fixture
def user_management_client(
    http_client: httpx.AsyncClient, token_provider: AsyncMock
) -> RuntimeClient:
    return RuntimeClient(http_client, token_provider, _USER_MGMT_BASE_URL, _PLACEHOLDER_HEADERS)


@pytest.fixture
def user_profiles_cache() -> TtlCache[str, dict[str, dict[str, object]]]:
    return TtlCache(ttl_seconds=300)


class TestGetFunction:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_function_with_its_jobs_and_sessions(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/functions/fn-1").mock(
            return_value=httpx.Response(200, json=_FUNCTION)
        )
        children_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(
                200,
                json={
                    "workloads": [
                        {"id": "s1", "mode": "session", "user_id": "IBMid-1"},
                        {"id": "j1", "mode": "job", "user_id": "IBMid-1"},
                    ],
                    "total_count": 2,
                    "limit": 50,
                },
            )
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": [_USER]})
        )

        result = await get_function(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            **_workload_find_args(client),
            id="fn-1",
        )

        sent_params = children_route.calls.last.request.url.params
        assert sent_params["function_id"] == "fn-1"
        assert sent_params["limit"] == "50"
        assert result["name"] == "circuit-function"
        assert result["user_name"] == "Ada Lovelace"
        assert result["usage"]["value"] == 3.5
        assert result["workloads"]["total_count"] == 2
        assert [w["id"] for w in result["workloads"]["workloads"]] == ["s1", "j1"]
        assert all(w["user_email"] == "ada@example.com" for w in result["workloads"]["workloads"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_skips_the_workloads_call_when_not_requested(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/functions/fn-1").mock(
            return_value=httpx.Response(200, json=_FUNCTION)
        )
        children_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": [_USER]})
        )

        result = await get_function(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            **_workload_find_args(client),
            id="fn-1",
            include_workloads=False,
        )

        assert not children_route.called
        assert "workloads" not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_targets_the_given_instance_for_both_calls(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:other::"
        function_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/functions/fn-1").mock(
            return_value=httpx.Response(200, json=_FUNCTION)
        )
        children_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": [_USER]})
        )

        await get_function(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            **_workload_find_args(client),
            id="fn-1",
            instance_crn=crn,
        )

        assert function_route.calls.last.request.headers["Service-CRN"] == crn
        assert children_route.calls.last.request.headers["Service-CRN"] == crn

    @pytest.mark.asyncio
    @respx.mock
    async def test_raises_api_error_when_the_function_is_not_found(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/functions/nope").mock(
            return_value=httpx.Response(404, json={"errors": [{"message": "not found"}]})
        )

        with pytest.raises(ApiError) as exc_info:
            await get_function(
                client,
                policy_client,
                token_provider,
                user_management_client,
                user_profiles_cache,
                **_workload_find_args(client),
                id="nope",
            )

        assert exc_info.value.status == 404

    @pytest.mark.asyncio
    @respx.mock
    async def test_lists_newest_first_and_says_so(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/functions/fn-1").mock(
            return_value=httpx.Response(200, json=_FUNCTION)
        )
        children_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(
                200,
                json={
                    "workloads": [
                        {"id": "j2", "created": "2026-10-02T00:00:00Z", "user_id": "IBMid-1"},
                        {"id": "j1", "created": "2026-10-01T00:00:00Z", "user_id": "IBMid-1"},
                    ],
                    "total_count": 2,
                },
            )
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": [_USER]})
        )

        result = await get_function(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            **_workload_find_args(client),
            id="fn-1",
        )

        assert children_route.calls.last.request.url.params["sort"] == "-createdAt"
        assert result["workloads"]["order"] == "desc"
        assert [w["id"] for w in result["workloads"]["workloads"]] == ["j2", "j1"]
        assert result["workloads"]["next_cursor"] is None
        assert result["workloads"]["next_page"] is None
        assert "next" not in result["workloads"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_next_page_is_accepted_by_workload_find(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:other::"
        eu_base_url = "https://eu-de.quantum.cloud.ibm.com/api"
        respx.get(f"{eu_base_url}/v1/functions/fn-1").mock(
            return_value=httpx.Response(200, json=_FUNCTION)
        )
        first_page = {
            "workloads": [
                {"id": "j3", "created": "2026-10-03T00:00:00Z", "user_id": "IBMid-1"},
                {"id": "j2", "created": "2026-10-02T00:00:00Z", "user_id": "IBMid-1"},
            ],
            "total_count": 3,
            "next": {"href": f"{eu_base_url}/v1/workloads?function_id=fn-1&next=API-CURSOR"},
        }
        second_page = {
            "workloads": [{"id": "j1", "created": "2026-10-01T00:00:00Z", "user_id": "IBMid-1"}],
            "total_count": 3,
        }
        children_route = respx.get(f"{eu_base_url}/v1/workloads").mock(
            side_effect=lambda request: httpx.Response(
                200, json=second_page if "next" in request.url.params else first_page
            )
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": [_USER]})
        )
        args = _workload_find_args(client)

        result = await get_function(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            **args,
            id="fn-1",
            instance_crn=crn,
            workloads_limit=2,
        )

        page = result["workloads"]
        assert [w["id"] for w in page["workloads"]] == ["j3", "j2"]
        assert page["next_page"] == {
            "function_id": "fn-1",
            "instance_crns": [crn],
            "order": "desc",
            "next": page["next_cursor"],
        }
        assert page["next_cursor"] is not None
        assert not page["next_cursor"].startswith("http")

        following = await find_workloads(
            client,
            args["default_headers"],
            args["resource_controller_client"],
            args["resource_id"],
            args["instance_directory_cache"],
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
            limit=2,
            **page["next_page"],
        )

        assert [w["id"] for w in following["workloads"]] == ["j1"]
        assert following["next_cursor"] is None
        last = children_route.calls.last.request
        assert last.url.params["next"] == "API-CURSOR"
        assert last.url.params["function_id"] == "fn-1"
        assert last.headers["Service-CRN"] == crn
