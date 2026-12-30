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
"""Tests for domains/versions.py: the get_versions tool."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.versions import get_versions
from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient


_BASE_URL = "https://quantum.cloud.ibm.com/api"


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_token.return_value = "tok-123"
    return provider


class TestGetVersions:
    @pytest.mark.asyncio
    @respx.mock
    async def test_calls_get_v1_versions_with_no_arguments(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_BASE_URL}/v1/versions").mock(
            return_value=httpx.Response(200, json={"versions": []})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {"Service-CRN": "crn"})

        result = await get_versions(client)

        assert result == {"versions": []}
        assert route.called
        assert route.calls.last.request.url.params == httpx.QueryParams()

    @pytest.mark.asyncio
    @respx.mock
    async def test_succeeds_with_no_default_service_crn(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """get_versions has no instance concept at all - it must not raise MissingInstanceError
        just because no default Service-CRN is configured, and it must not send one either.
        """
        route = respx.get(f"{_BASE_URL}/v1/versions").mock(
            return_value=httpx.Response(200, json={"versions": []})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        result = await get_versions(client)

        assert result == {"versions": []}
        assert "Service-CRN" not in route.calls.last.request.headers
