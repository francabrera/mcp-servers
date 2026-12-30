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
"""Tests for domains/accounts.py: get_account, list_accounts, list_account_users."""

from __future__ import annotations

import asyncio
import time
from typing import ClassVar
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.accounts import (
    catalog_plan_names,
    compact_account,
    get_account,
    list_account_users,
    list_accounts,
    subscription_names_by_plan,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_BSS_BASE_URL = "https://accounts.example.com"
_USER_MGMT_BASE_URL = "https://user-management.example.com"
_RESOURCE_CONTROLLER_BASE_URL = "https://resource-controller.example.com"
_GLOBAL_CATALOG_BASE_URL = "https://globalcatalog.example.com"
_RESOURCE_ID = "resource-id-1"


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


class TestGetAccountRegionResilience:
    """One region that fails or times out must not fail the whole account lookup."""

    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
    _IN_CHE = "crn:v1:bluemix:public:quantum-computing:in-che:a/1:i2::"

    @staticmethod
    async def _get(
        http_client: httpx.AsyncClient, token_provider: AsyncMock, crns: list[str]
    ) -> dict[str, object]:
        respx.get(f"{_BSS_BASE_URL}/v4/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"name": "My Account", "state": "ACTIVE"})
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": c} for c in crns]})
        )
        respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        placeholder = {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:p::"}
        return await get_account(
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, {"Service-CRN": "crn"}),
            token_provider,
            RuntimeClient(http_client, token_provider, _BSS_BASE_URL, placeholder),
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, placeholder),
            RuntimeClient(http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, placeholder),
            RuntimeClient(http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {}),
            _RESOURCE_ID,
            TtlCache(ttl_seconds=300),
            TtlCache(ttl_seconds=300),
            _RUNTIME_BASE_URL,
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_timeout_in_one_region_is_reported_not_raised(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"plans": [{"plan_id": "plan-open"}]})
        )
        respx.get("https://in-che.quantum.cloud.ibm.com/api/v1/accounts/account-123").mock(
            side_effect=httpx.ReadTimeout("")
        )

        result = await self._get(http_client, token_provider, [self._US, self._IN_CHE])

        by_region = {r["region"]: r for r in result["plans_by_region"]}  # type: ignore[attr-defined,index]
        assert by_region["us-east"]["plans"][0]["plan_id"] == "plan-open"
        assert "plans" not in by_region["in-che"]
        assert "ReadTimeout" in by_region["in-che"]["error"]["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_api_error_in_one_region_is_reported_with_status_and_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )

        result = await self._get(http_client, token_provider, [self._US])

        (entry,) = result["plans_by_region"]  # type: ignore[misc]
        assert entry["region"] == "us-east"
        assert entry["error"]["status"] == 500
        assert entry["error"]["body"] == {"error": "boom"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_failed_region_does_not_get_plan_enrichment(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            side_effect=httpx.ConnectError("no route")
        )

        result = await self._get(http_client, token_provider, [self._US])

        assert result["plans_by_region"] == [
            {"region": "us-east", "error": {"message": "ConnectError: no route"}}
        ]


class TestGetAccountSkipAndDeadline:
    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
    _IN_CHE = "crn:v1:bluemix:public:quantum-computing:in-che:a/1:i2::"

    @staticmethod
    async def _get(
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        *,
        skip: frozenset[str] = frozenset(),
        timeout: float = 20.0,
    ) -> dict[str, object]:
        respx.get(f"{_BSS_BASE_URL}/v4/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"name": "My Account", "state": "ACTIVE"})
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"crn": TestGetAccountSkipAndDeadline._US},
                        {"crn": TestGetAccountSkipAndDeadline._IN_CHE},
                    ]
                },
            )
        )
        respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        placeholder = {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:p::"}
        return await get_account(
            RuntimeClient(
                http_client,
                token_provider,
                _RUNTIME_BASE_URL,
                {"Service-CRN": "crn"},
                skip_regions=skip,
                timeout_seconds=timeout,
            ),
            token_provider,
            RuntimeClient(http_client, token_provider, _BSS_BASE_URL, placeholder),
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, placeholder),
            RuntimeClient(http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, placeholder),
            RuntimeClient(http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {}),
            _RESOURCE_ID,
            TtlCache(ttl_seconds=300),
            TtlCache(ttl_seconds=300),
            _RUNTIME_BASE_URL,
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_skipped_region_is_not_queried(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"plans": [{"plan_id": "p"}]})
        )
        in_che_route = respx.get(
            "https://in-che.quantum.cloud.ibm.com/api/v1/accounts/account-123"
        ).mock(return_value=httpx.Response(200, json={"plans": []}))

        result = await self._get(http_client, token_provider, skip=frozenset({"in-che"}))

        assert not in_che_route.called
        by_region = {r["region"]: r for r in result["plans_by_region"]}  # type: ignore[attr-defined,index]
        assert by_region["in-che"]["error"]["body"]["error"] == "region_skipped"
        assert by_region["us-east"]["plans"][0]["plan_id"] == "p"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_hanging_region_is_cut_off_at_the_deadline(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        async def hang(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(5)
            return httpx.Response(200, json={"plans": []})

        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"plans": [{"plan_id": "p"}]})
        )
        respx.get("https://in-che.quantum.cloud.ibm.com/api/v1/accounts/account-123").mock(
            side_effect=hang
        )

        started = time.monotonic()
        result = await self._get(http_client, token_provider, timeout=0.05)

        assert time.monotonic() - started < 2
        by_region = {r["region"]: r for r in result["plans_by_region"]}  # type: ignore[attr-defined,index]
        assert "no response within" in by_region["in-che"]["error"]["message"]
        assert by_region["us-east"]["plans"][0]["plan_id"] == "p"


class TestGetAccount:
    @pytest.mark.asyncio
    @respx.mock
    async def test_skips_regional_plan_lookup_when_account_id_overrides_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BSS_BASE_URL}/v4/accounts/account-999").mock(
            return_value=httpx.Response(
                200, json={"id": "account-999", "name": "Other Account", "state": "ACTIVE"}
            )
        )
        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, {"Service-CRN": "crn"}
        )
        bss_client = RuntimeClient(
            http_client,
            token_provider,
            _BSS_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        global_catalog_client = RuntimeClient(
            http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {}
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=300)
        catalog_cache: TtlCache[str, list[dict[str, object]]] = TtlCache(ttl_seconds=300)

        result = await get_account(
            client,
            token_provider,
            bss_client,
            policy_client,
            resource_controller_client,
            global_catalog_client,
            _RESOURCE_ID,
            cache,
            catalog_cache,
            _RUNTIME_BASE_URL,
            account_id="account-999",
        )

        assert result == {
            "id": "account-999",
            "name": "Other Account",
            "account_status": "ACTIVE",
            "account_type": None,
            "plans_by_region": [],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_fetches_plan_per_region_for_default_account(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BSS_BASE_URL}/v4/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"name": "My Account", "state": "ACTIVE"})
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"},
                        {"crn": "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i2::"},
                    ]
                },
            )
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"plans": [{"plan_id": "plan-open"}]})
        )
        respx.get(
            f"https://eu-de.{_RUNTIME_BASE_URL.removeprefix('https://')}/v1/accounts/account-123"
        ).mock(return_value=httpx.Response(200, json={"plans": [{"plan_id": "plan-premium"}]}))
        respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "id": "plan-open",
                            "name": "open",
                            "overview_ui": {
                                "en": {"display_name": "Open", "description": "Free plan"}
                            },
                        }
                    ]
                },
            )
        )

        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, {"Service-CRN": "crn"}
        )
        bss_client = RuntimeClient(
            http_client,
            token_provider,
            _BSS_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        global_catalog_client = RuntimeClient(
            http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {}
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=300)
        catalog_cache: TtlCache[str, list[dict[str, object]]] = TtlCache(ttl_seconds=300)

        result = await get_account(
            client,
            token_provider,
            bss_client,
            policy_client,
            resource_controller_client,
            global_catalog_client,
            _RESOURCE_ID,
            cache,
            catalog_cache,
            _RUNTIME_BASE_URL,
        )

        assert result["id"] == "account-123"
        assert result["name"] == "My Account"
        assert result["account_status"] == "ACTIVE"
        regions = {plan["region"] for plan in result["plans_by_region"]}
        assert regions == {"us-east", "eu-de"}

        by_region = {plan["region"]: plan for plan in result["plans_by_region"]}
        open_plan = by_region["us-east"]["plans"][0]
        assert open_plan["plan_id"] == "plan-open"
        assert open_plan["plan_name"] == "open"
        assert open_plan["plan_display_name"] == "Open"
        assert open_plan["plan_description"] == "Free plan"
        assert open_plan["visible"] is True

        premium_plan = by_region["eu-de"]["plans"][0]
        assert premium_plan["plan_id"] == "plan-premium"
        assert premium_plan["plan_name"] is None
        assert premium_plan["plan_description"] is None
        assert premium_plan["visible"] is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_degrades_gracefully_when_catalog_lookup_fails(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BSS_BASE_URL}/v4/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"name": "My Account", "state": "ACTIVE"})
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"},
                    ]
                },
            )
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"plans": [{"plan_id": "plan-open"}]})
        )
        respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )

        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, {"Service-CRN": "crn"}
        )
        bss_client = RuntimeClient(
            http_client,
            token_provider,
            _BSS_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        global_catalog_client = RuntimeClient(
            http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {}
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=300)
        catalog_cache: TtlCache[str, list[dict[str, object]]] = TtlCache(ttl_seconds=300)

        result = await get_account(
            client,
            token_provider,
            bss_client,
            policy_client,
            resource_controller_client,
            global_catalog_client,
            _RESOURCE_ID,
            cache,
            catalog_cache,
            _RUNTIME_BASE_URL,
        )

        plan = result["plans_by_region"][0]["plans"][0]
        assert plan["plan_id"] == "plan-open"
        assert plan["plan_name"] is None
        assert plan["plan_description"] is None
        assert plan["visible"] is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_caches_catalog_lookup_across_calls(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BSS_BASE_URL}/v4/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"name": "My Account", "state": "ACTIVE"})
        )
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"},
                    ]
                },
            )
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"plans": [{"plan_id": "plan-open"}]})
        )
        catalog_route = respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(
                200,
                json={"resources": [{"id": "plan-open", "name": "open"}]},
            )
        )

        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, {"Service-CRN": "crn"}
        )
        bss_client = RuntimeClient(
            http_client,
            token_provider,
            _BSS_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        global_catalog_client = RuntimeClient(
            http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {}
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=300)
        catalog_cache: TtlCache[str, list[dict[str, object]]] = TtlCache(ttl_seconds=300)

        for _ in range(2):
            await get_account(
                client,
                token_provider,
                bss_client,
                policy_client,
                resource_controller_client,
                global_catalog_client,
                _RESOURCE_ID,
                cache,
                catalog_cache,
                _RUNTIME_BASE_URL,
            )

        assert catalog_route.call_count == 1


class TestListAccounts:
    @pytest.mark.asyncio
    @respx.mock
    async def test_lists_accounts_from_bss_and_flags_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BSS_BASE_URL}/coe/v2/accounts").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "metadata": {"guid": "account-123"},
                            "entity": {
                                "name": "My Account",
                                "type": "TRIAL",
                                "state": "ACTIVE",
                                "owner_iam_id": "iam-id-1",
                            },
                        },
                        {
                            "metadata": {"guid": "account-456"},
                            "entity": {"name": "Other", "owner_iam_id": "someone-else"},
                        },
                    ]
                },
            )
        )
        bss_client = RuntimeClient(
            http_client,
            token_provider,
            _BSS_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        result = await list_accounts(token_provider, bss_client)

        assert result == {
            "accounts": [
                {
                    "id": "account-123",
                    "name": "My Account",
                    "type": "TRIAL",
                    "state": "ACTIVE",
                    "is_default": True,
                    "is_owner": True,
                },
                {
                    "id": "account-456",
                    "name": "Other",
                    "type": None,
                    "state": None,
                    "is_default": False,
                    "is_owner": False,
                },
            ]
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_degrades_to_just_default_account_when_bss_call_fails(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BSS_BASE_URL}/coe/v2/accounts").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )
        bss_client = RuntimeClient(
            http_client,
            token_provider,
            _BSS_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        result = await list_accounts(token_provider, bss_client)

        assert result == {
            "accounts": [
                {
                    "id": "account-123",
                    "name": None,
                    "type": None,
                    "state": None,
                    "is_default": True,
                    "is_owner": False,
                }
            ]
        }


class TestListAccountUsers:
    @pytest.mark.asyncio
    @respx.mock
    async def test_resolves_account_id_from_token_provider_by_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-123/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "iam_id": "IBMid-1",
                            "firstname": "Ada",
                            "lastname": "Lovelace",
                            "email": "ada@example.com",
                            "state": "ACTIVE",
                        }
                    ],
                    "total_results": 1,
                },
            )
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        result = await list_account_users(
            token_provider, user_management_client, policy_client, cache
        )

        assert result == {
            "users": [
                {
                    "iam_id": "IBMid-1",
                    "name": "Ada Lovelace",
                    "email": "ada@example.com",
                    "state": "ACTIVE",
                }
            ],
            "total_results": 1,
            "next_cursor": None,
        }
        sent_params = route.calls.last.request.url.params
        assert "search" not in sent_params
        # limit defaults to 100 (mirroring the Zod schema's .default(100), which the real MCP SDK
        # applies before the handler ever runs) rather than being omitted like a truly unset param.
        assert sent_params["limit"] == "100"
        assert "_start" not in sent_params

    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_account_id_override(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-999/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        await list_account_users(
            token_provider, user_management_client, policy_client, cache, account_id="account-999"
        )

        assert route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_search_limit_and_next_cursor_using_underscore_start(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-123/users").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"iam_id": "IBMid-2", "state": "ACTIVE"}]}
            )
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        result = await list_account_users(
            token_provider,
            user_management_client,
            policy_client,
            cache,
            search="lovelace",
            limit=10,
            next_cursor="cursor-1",
        )

        sent_params = route.calls.last.request.url.params
        assert sent_params["search"] == "lovelace"
        assert sent_params["limit"] == "10"
        assert sent_params["_start"] == "cursor-1"
        assert result["users"] == [
            {"iam_id": "IBMid-2", "name": None, "email": None, "state": "ACTIVE"}
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_extracts_next_cursor_from_underscore_start_query_param(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-123/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [],
                    "next_url": "/v2/accounts/account-123/users?_start=abc123",
                },
            )
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        result = await list_account_users(
            token_provider, user_management_client, policy_client, cache
        )

        assert result["next_cursor"] == "abc123"

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-123/users").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "user-management.cloud-user.list"}]}]}
                    ]
                },
            )
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        with pytest.raises(ApiError) as exc_info:
            await list_account_users(token_provider, user_management_client, policy_client, cache)

        assert exc_info.value.status == 403
        assert exc_info.value.body == {
            "message": "not allowed",
            "access_check": {"checked_action": "user-management.cloud-user.list", "allowed": True},
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_does_not_check_access_for_non_auth_error(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-123/users").mock(
            return_value=httpx.Response(500, json={"message": "boom"})
        )
        policy_route = respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(200, json={"policies": []})
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        with pytest.raises(ApiError) as exc_info:
            await list_account_users(token_provider, user_management_client, policy_client, cache)

        assert exc_info.value.status == 500
        assert not policy_route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_caches_identical_requests_instead_of_refetching(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-123/users").mock(
            return_value=httpx.Response(200, json={"resources": [{"iam_id": "IBMid-1"}]})
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        await list_account_users(token_provider, user_management_client, policy_client, cache)
        await list_account_users(token_provider, user_management_client, policy_client, cache)

        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_does_not_cache_across_different_arguments(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-123/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, dict[str, object]] = TtlCache(ttl_seconds=300)

        await list_account_users(token_provider, user_management_client, policy_client, cache)
        await list_account_users(
            token_provider, user_management_client, policy_client, cache, search="lovelace"
        )

        assert route.call_count == 2


class TestCatalogPlanNames:
    @pytest.mark.asyncio
    @respx.mock
    async def test_maps_each_catalog_plan_id_to_its_name(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"id": "p-premium", "name": "premium", "overview_ui": {}},
                        {"id": "p-flex", "name": "flex"},
                        {"name": "no-id"},
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {})
        cache: TtlCache[str, list[dict[str, object]] | None] = TtlCache(ttl_seconds=3600)

        names = await catalog_plan_names(client, _RESOURCE_ID, "account-123", cache)

        assert names == {"p-premium": "premium", "p-flex": "flex"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_catalog_call_gives_no_names(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(500, json={})
        )
        client = RuntimeClient(http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {})
        cache: TtlCache[str, list[dict[str, object]] | None] = TtlCache(ttl_seconds=3600)

        assert await catalog_plan_names(client, _RESOURCE_ID, "account-123", cache) == {}


class TestSubscriptionNamesByPlan:
    def test_maps_plan_ids_to_subscription_names_across_regions(self) -> None:
        account = {
            "plans_by_region": [
                {
                    "region": "us-east",
                    "plans": [
                        {"plan_id": "p-int", "subscription_name": "hidden-plan"},
                        {"plan_id": "p-open", "subscription_name": "open"},
                    ],
                },
                {
                    "region": "eu-de",
                    "plans": [{"plan_id": "p-int", "subscription_name": "hidden-plan"}],
                },
                {"region": "jp-tok", "error": {"message": "timed out"}},
            ]
        }

        assert subscription_names_by_plan(account) == {"p-int": "hidden-plan", "p-open": "open"}

    def test_a_plan_with_several_subscription_names_is_left_out(self) -> None:
        account = {
            "plans_by_region": [
                {
                    "region": "us-east",
                    "plans": [
                        {"plan_id": "p-flex", "subscription_name": "flex"},
                        {"plan_id": "p-flex", "subscription_name": "flex-demo"},
                    ],
                }
            ]
        }

        assert subscription_names_by_plan(account) == {}


class TestPlanNaming:
    """plan_name is the catalog short name, the same naming instance_list uses."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_plan_missing_from_the_catalog_is_named_by_its_subscription(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BSS_BASE_URL}/v4/accounts/account-123").mock(
            return_value=httpx.Response(200, json={"name": "My Account"})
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
        respx.get(f"{_RUNTIME_BASE_URL}/v1/accounts/account-123").mock(
            return_value=httpx.Response(
                200,
                json={"plans": [{"plan_id": "plan-hidden", "subscription_name": "hidden-plan"}]},
            )
        )
        respx.get(f"{_GLOBAL_CATALOG_BASE_URL}/{_RESOURCE_ID}/plan").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, {"Service-CRN": "c"})
        other = RuntimeClient(http_client, token_provider, _BSS_BASE_URL, {})
        rc_client = RuntimeClient(http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, {})
        catalog_client = RuntimeClient(http_client, token_provider, _GLOBAL_CATALOG_BASE_URL, {})

        result = await get_account(
            client,
            token_provider,
            other,
            client,
            rc_client,
            catalog_client,
            _RESOURCE_ID,
            TtlCache(ttl_seconds=300),
            TtlCache(ttl_seconds=300),
            _RUNTIME_BASE_URL,
        )

        plan = result["plans_by_region"][0]["plans"][0]
        assert plan["plan_name"] == "hidden-plan"
        assert plan["plan_display_name"] is None
        assert plan["visible"] is False


class TestCompactAccount:
    _FUNCTION: ClassVar[dict[str, object]] = {
        "provider": "ibm",
        "name": "circuit-function",
        "business_model": "subsidized",
        "permissions": ["function.read", "function.run", "function-files.read"],
    }

    def _plan(self, **overrides: object) -> dict[str, object]:
        plan: dict[str, object] = {
            "plan_id": "p-premium",
            "subscription_id": "s-1",
            "subscription_name": "premium",
            "usage_allocation_seconds": 960000,
            "usage_allocation_ru": 16000,
            "unallocated_usage_seconds": 866145,
            "unallocated_usage_ru": 14435.75,
            "usage_limit_ru": None,
            "backends": ["ibm_boston"],
            "max_ttl": None,
            "functions": [self._FUNCTION, {**self._FUNCTION, "name": "f2"}],
            "custom_functions": {"permissions": ["function-custom.run"]},
            "plan_name": "premium",
            "plan_display_name": "Premium",
            "plan_description": "A long marketing description.",
            "visible": True,
        }
        plan.update(overrides)
        return plan

    def _account(self, *region_plans: tuple[str, list[dict[str, object]]]) -> dict[str, object]:
        return {
            "id": "account-123",
            "name": "My Account",
            "account_status": "ACTIVE",
            "account_type": None,
            "plans_by_region": [
                {"region": region, "plans": plans} for region, plans in region_plans
            ],
        }

    def test_a_plan_in_one_region_keeps_its_values_and_drops_the_bulky_and_null_fields(
        self,
    ) -> None:
        compact = compact_account(self._account(("us-east", [self._plan()])))

        assert compact == {
            "id": "account-123",
            "name": "My Account",
            "account_status": "ACTIVE",
            "plans": [
                {
                    "plan_id": "p-premium",
                    "plan_name": "premium",
                    "plan_display_name": "Premium",
                    "visible": True,
                    "subscription_id": "s-1",
                    "subscription_name": "premium",
                    "backends": ["ibm_boston"],
                    "functions": [
                        {
                            "provider": "ibm",
                            "name": "circuit-function",
                            "business_model": "subsidized",
                        },
                        {"provider": "ibm", "name": "f2", "business_model": "subsidized"},
                    ],
                    "function_count": 2,
                    "custom_functions": {"permissions": ["function-custom.run"]},
                    "regions": [
                        {
                            "region": "us-east",
                            "usage_allocation_ru": 16000,
                            "unallocated_usage_ru": 14435.75,
                        }
                    ],
                    "totals": {"usage_allocation_ru": 16000, "unallocated_usage_ru": 14435.75},
                }
            ],
            "totals": {
                "usage_allocation_ru": 16000,
                "unallocated_usage_ru": 14435.75,
                "plans_counted": 1,
            },
        }

    def test_totals_add_up_regions_per_plan_and_plans_for_the_account(self) -> None:
        hidden = self._plan(
            plan_id="p-hidden",
            subscription_id="s-2",
            visible=False,
            usage_allocation_ru=0.1,
            unallocated_usage_ru=0.2,
            usage_limit_ru=5,
        )
        empty = self._plan(
            plan_id="p-empty",
            subscription_id="s-3",
            usage_allocation_ru=None,
            unallocated_usage_ru=None,
        )
        account = self._account(
            ("us-east", [self._plan(), hidden, empty]),
            ("eu-de", [self._plan(unallocated_usage_ru=1000.25), hidden]),
        )

        compact = compact_account(account)

        premium, hidden_plan, empty_plan = compact["plans"]
        assert premium["totals"] == {"usage_allocation_ru": 32000, "unallocated_usage_ru": 15436}
        assert hidden_plan["totals"] == {
            "usage_allocation_ru": 0.2,
            "usage_limit_ru": 10,
            "unallocated_usage_ru": 0.4,
        }
        assert "totals" not in empty_plan
        assert compact["totals"] == {
            "usage_allocation_ru": 32000.2,
            "usage_limit_ru": 10,
            "unallocated_usage_ru": 15436.4,
            "plans_counted": 2,
        }

    def test_no_totals_when_there_is_nothing_to_add(self) -> None:
        compact = compact_account(self._account())

        assert compact["plans"] == []
        assert "totals" not in compact

    def test_a_plan_repeated_across_regions_becomes_one_entry_with_per_region_values(
        self,
    ) -> None:
        account = self._account(
            ("us-east", [self._plan()]),
            (
                "eu-de",
                [
                    self._plan(
                        usage_allocation_ru=500,
                        unallocated_usage_ru=0,
                        end_time="2027-01-01T00:00:00Z",
                    )
                ],
            ),
        )

        (plan,) = compact_account(account)["plans"]

        assert plan["backends"] == ["ibm_boston"]
        assert plan["regions"] == [
            {"region": "us-east", "usage_allocation_ru": 16000, "unallocated_usage_ru": 14435.75},
            {
                "region": "eu-de",
                "usage_allocation_ru": 500,
                "unallocated_usage_ru": 0,
                "end_time": "2027-01-01T00:00:00Z",
            },
        ]

    def test_a_field_that_differs_between_regions_moves_under_each_region(self) -> None:
        account = self._account(
            ("us-east", [self._plan()]),
            ("eu-de", [self._plan(backends=["ibm_kyiv"])]),
        )

        (plan,) = compact_account(account)["plans"]

        assert "backends" not in plan
        assert [region["backends"] for region in plan["regions"]] == [["ibm_boston"], ["ibm_kyiv"]]

    def test_different_subscriptions_of_one_plan_stay_separate(self) -> None:
        account = self._account(
            ("us-east", [self._plan(), self._plan(subscription_id="s-2", subscription_name="b")])
        )

        assert [plan["subscription_id"] for plan in compact_account(account)["plans"]] == [
            "s-1",
            "s-2",
        ]

    def test_failed_regions_are_listed_apart_and_the_input_is_not_changed(self) -> None:
        account = self._account(("us-east", [self._plan()]))
        account["plans_by_region"].append(  # type: ignore[attr-defined]
            {"region": "jp-tok", "error": {"message": "timed out"}}
        )

        compact = compact_account(account)

        assert compact["failed_regions"] == [
            {"region": "jp-tok", "error": {"message": "timed out"}}
        ]
        assert "functions" in account["plans_by_region"][0]["plans"][0]  # type: ignore[index]

    def test_no_failed_regions_gives_no_failed_regions_field(self) -> None:
        assert "failed_regions" not in compact_account(self._account(("us-east", [self._plan()])))
