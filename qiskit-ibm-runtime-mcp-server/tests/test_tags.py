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
"""Tests for domains/tags.py: the list_tags tool."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.tags import list_tags
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient


_BASE_URL = "https://quantum.cloud.ibm.com/api"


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


class TestListTags:
    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_type_and_search(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_BASE_URL}/v1/tags").mock(
            return_value=httpx.Response(200, json={"tags": ["abc"]})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {"Service-CRN": "crn"})
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        result = await list_tags(
            client, policy_client, token_provider, tag_type="job", search="abc"
        )

        assert result == {"tags": ["abc"]}
        sent_params = route.calls.last.request.url.params
        assert sent_params["type"] == "job"
        assert sent_params["search"] == "abc"

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BASE_URL}/v1/tags").mock(
            return_value=httpx.Response(403, json={"error": "forbidden"})
        )
        respx.get(f"{_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [{"roles": [{"actions": [{"id": "quantum-computing.job.read"}]}]}]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {"Service-CRN": "crn"})
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        with pytest.raises(ApiError) as exc_info:
            await list_tags(client, policy_client, token_provider, tag_type="job", search="abc")

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.job.read",
            "allowed": True,
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_auth_error_propagates_without_access_check(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BASE_URL}/v1/tags").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {"Service-CRN": "crn"})
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        with pytest.raises(ApiError) as exc_info:
            await list_tags(client, policy_client, token_provider, tag_type="job", search="abc")

        assert exc_info.value.status == 500
        assert "access_check" not in exc_info.value.body

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_crn_routes_to_its_region_with_its_service_crn(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        eu_crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu-guid::"
        route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/tags").mock(
            return_value=httpx.Response(200, json={"tags": ["abc"]})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        result = await list_tags(
            client,
            policy_client,
            token_provider,
            tag_type="job",
            search="abc",
            instance_crn=eu_crn,
        )

        assert result == {"tags": ["abc"]}
        assert route.calls.last.request.headers["Service-CRN"] == eu_crn

    @pytest.mark.asyncio
    async def test_no_instance_and_no_default_raises_missing_instance(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        with pytest.raises(ApiError) as exc_info:
            await list_tags(client, policy_client, token_provider, tag_type="job", search="abc")

        assert exc_info.value.body["error"] == "missing_instance"
