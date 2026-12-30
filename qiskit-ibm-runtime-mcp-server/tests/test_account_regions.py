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
"""Tests for domains/account_regions.py: the account's regions from the IBM Cloud Global Catalog."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.account_regions import (
    catalog_location_to_region,
    list_account_regions,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_CATALOG_BASE_URL = "https://globalcatalog.cloud.ibm.com/api/v1"
_RESOURCE_ID = "quantum-resource-id"


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_token.return_value = "tok-123"
    return provider


@pytest.fixture
def catalog_client(token_provider: AsyncMock) -> RuntimeClient:
    return RuntimeClient(httpx.AsyncClient(), token_provider, _CATALOG_BASE_URL, {})


def _page(resources: list[dict[str, Any]], *, count: int | None = None, offset: int = 0) -> Any:
    return httpx.Response(
        200,
        json={
            "offset": offset,
            "count": len(resources) if count is None else count,
            "resource_count": len(resources),
            "resources": resources,
        },
    )


def _deployment(location: str | None, target_crn: str | None = None) -> dict[str, Any]:
    deployment = {"location": location, "target_crn": target_crn}
    return {"id": f"dep-{location}", "metadata": {"deployment": deployment}}


class TestCatalogLocationToRegion:
    @pytest.mark.parametrize(
        ("location", "region"),
        [
            ("us-east", "us-east"),
            ("eu-de", "eu-de"),
            ("EU-DE", "eu-de"),
            ("eu-de-1", "eu-de"),
            ("in-che", "in-che"),
            ("global", None),
            ("", None),
        ],
    )
    def test_maps_catalog_locations_to_runtime_regions(
        self, location: str, region: str | None
    ) -> None:
        assert catalog_location_to_region(location) == region


class TestListAccountRegions:
    @pytest.mark.asyncio
    @respx.mock
    async def test_collects_the_distinct_deployment_locations_of_every_plan(
        self, catalog_client: RuntimeClient
    ) -> None:
        plans = respx.get(f"{_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=_page([{"id": "premium"}, {"id": "open"}])
        )
        premium = respx.get(f"{_CATALOG_BASE_URL}/premium/deployment").mock(
            return_value=_page([_deployment("us-east")])
        )
        respx.get(f"{_CATALOG_BASE_URL}/open/deployment").mock(
            return_value=_page([_deployment("eu-de"), _deployment("us-east")])
        )

        regions = await list_account_regions(
            catalog_client, _RESOURCE_ID, "acc-1", TtlCache(ttl_seconds=3600)
        )

        assert regions == ["eu-de", "us-east"]
        assert plans.calls.last.request.url.params["account"] == "acc-1"
        deployment_params = premium.calls.last.request.url.params
        assert deployment_params["account"] == "acc-1"
        assert deployment_params["include"] == "metadata.deployment"

    @pytest.mark.asyncio
    @respx.mock
    async def test_uses_the_target_crn_when_the_location_is_missing(
        self, catalog_client: RuntimeClient
    ) -> None:
        respx.get(f"{_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=_page([{"id": "premium"}])
        )
        respx.get(f"{_CATALOG_BASE_URL}/premium/deployment").mock(
            return_value=_page(
                [_deployment(None, "crn:v1:bluemix:public::eu-de:::environment:prod-eu-de")]
            )
        )

        regions = await list_account_regions(
            catalog_client, _RESOURCE_ID, "acc-1", TtlCache(ttl_seconds=3600)
        )

        assert regions == ["eu-de"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_reads_every_page(self, catalog_client: RuntimeClient) -> None:
        def plan_pages(request: httpx.Request) -> httpx.Response:
            offset = int(request.url.params.get("_offset", "0"))
            return _page([{"id": f"plan-{offset}"}], count=2, offset=offset)

        respx.get(f"{_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(side_effect=plan_pages)
        respx.get(f"{_CATALOG_BASE_URL}/plan-0/deployment").mock(
            return_value=_page([_deployment("us-east")])
        )
        respx.get(f"{_CATALOG_BASE_URL}/plan-1/deployment").mock(
            return_value=_page([_deployment("eu-de")])
        )

        regions = await list_account_regions(
            catalog_client, _RESOURCE_ID, "acc-1", TtlCache(ttl_seconds=3600)
        )

        assert regions == ["eu-de", "us-east"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_leaves_out_skipped_regions(self, catalog_client: RuntimeClient) -> None:
        respx.get(f"{_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=_page([{"id": "open"}])
        )
        respx.get(f"{_CATALOG_BASE_URL}/open/deployment").mock(
            return_value=_page([_deployment("eu-de"), _deployment("us-east")])
        )

        regions = await list_account_regions(
            catalog_client,
            _RESOURCE_ID,
            "acc-1",
            TtlCache(ttl_seconds=3600),
            skip_regions=frozenset({"eu-de"}),
        )

        assert regions == ["us-east"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_is_cached_per_account(self, catalog_client: RuntimeClient) -> None:
        plans = respx.get(f"{_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=_page([{"id": "open"}])
        )
        respx.get(f"{_CATALOG_BASE_URL}/open/deployment").mock(
            return_value=_page([_deployment("us-east")])
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=3600)

        await list_account_regions(catalog_client, _RESOURCE_ID, "acc-1", cache)
        await list_account_regions(catalog_client, _RESOURCE_ID, "acc-1", cache)
        await list_account_regions(catalog_client, _RESOURCE_ID, "acc-2", cache)

        assert plans.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_catalog_failure_raises_and_is_not_cached(
        self, catalog_client: RuntimeClient
    ) -> None:
        plans = respx.get(f"{_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(500, json={"message": "down"})
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=3600)

        for _ in range(2):
            with pytest.raises(ApiError):
                await list_account_regions(catalog_client, _RESOURCE_ID, "acc-1", cache)

        assert plans.call_count == 2
