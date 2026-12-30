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
"""Tests for domains/resource_manager.py: resource group listing and name lookup."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.resource_manager import (
    fetch_resource_group_names,
    list_resource_groups,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_RESOURCE_MANAGER_BASE_URL = "https://resource-controller.example.com"
_PLACEHOLDER_HEADERS = {
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
}


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_token.return_value = "tok-123"
    provider.get_account_id.return_value = "account-123"
    provider.get_iam_id.return_value = "iam-id-1"
    return provider


class TestListResourceGroups:
    @pytest.mark.asyncio
    @respx.mock
    async def test_resolves_account_id_from_token_provider_by_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RESOURCE_MANAGER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "id": "rg-1",
                            "name": "Default",
                            "crn": "crn:v1:bluemix:public:resource-controller::a/1::resource-group:rg-1",
                            "state": "ACTIVE",
                            "default": True,
                        }
                    ]
                },
            )
        )
        client = RuntimeClient(
            http_client, token_provider, _RESOURCE_MANAGER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await list_resource_groups(client, token_provider, policy_client, cache)

        assert result == {
            "resource_groups": [
                {
                    "id": "rg-1",
                    "name": "Default",
                    "crn": "crn:v1:bluemix:public:resource-controller::a/1::resource-group:rg-1",
                    "state": "ACTIVE",
                    "default": True,
                }
            ]
        }
        assert route.calls.last.request.url.params["account_id"] == "account-123"

    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_name_filter_and_include_deleted(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RESOURCE_MANAGER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        client = RuntimeClient(
            http_client, token_provider, _RESOURCE_MANAGER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        await list_resource_groups(
            client, token_provider, policy_client, cache, name="my-group", include_deleted=True
        )

        sent_params = route.calls.last.request.url.params
        assert sent_params["name"] == "my-group"
        assert sent_params["include_deleted"] == "true"

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RESOURCE_MANAGER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {
                            "roles": [
                                {"actions": [{"id": "resource-controller.resource-group.retrieve"}]}
                            ]
                        }
                    ]
                },
            )
        )
        client = RuntimeClient(
            http_client, token_provider, _RESOURCE_MANAGER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        with pytest.raises(ApiError) as exc_info:
            await list_resource_groups(client, token_provider, policy_client, cache)

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "resource-controller.resource-group.retrieve",
            "allowed": True,
        }


class TestFetchResourceGroupNames:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_id_to_name_mapping(self, http_client: httpx.AsyncClient) -> None:
        respx.get(f"{_RESOURCE_MANAGER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"id": "rg-1", "name": "Default"},
                        {"id": "rg-2", "name": "Research"},
                    ]
                },
            )
        )
        token_provider = AsyncMock()
        client = RuntimeClient(
            http_client, token_provider, _RESOURCE_MANAGER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await fetch_resource_group_names(client, "account-123", cache)

        assert result == {"rg-1": "Default", "rg-2": "Research"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_degrades_to_none_on_failure(self, http_client: httpx.AsyncClient) -> None:
        respx.get(f"{_RESOURCE_MANAGER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(500, json={"message": "boom"})
        )
        token_provider = AsyncMock()
        client = RuntimeClient(
            http_client, token_provider, _RESOURCE_MANAGER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await fetch_resource_group_names(client, "account-123", cache)

        assert result is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_caches_by_account_id(self, http_client: httpx.AsyncClient) -> None:
        route = respx.get(f"{_RESOURCE_MANAGER_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(200, json={"resources": [{"id": "rg-1", "name": "A"}]})
        )
        token_provider = AsyncMock()
        client = RuntimeClient(
            http_client, token_provider, _RESOURCE_MANAGER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        await fetch_resource_group_names(client, "account-123", cache)
        await fetch_resource_group_names(client, "account-123", cache)

        assert route.call_count == 1
