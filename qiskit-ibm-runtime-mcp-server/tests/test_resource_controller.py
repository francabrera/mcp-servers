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
"""Tests for domains/resource_controller.py."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.resource_controller import (
    bulk_update_instances,
    create_instance,
    delete_instance,
    list_all_crns,
    list_crns_in_region,
    list_instance_names,
    list_instance_plans,
    list_instances,
    next_cursor_from_url,
    update_instance,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_BASE_URL = "https://resource-controller.example.com"
_RESOURCE_ID = "resource-id-1"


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


class TestNextCursorFromUrl:
    def test_returns_none_when_no_next_url(self) -> None:
        assert next_cursor_from_url(None, "start") is None

    def test_returns_none_when_empty_string(self) -> None:
        assert next_cursor_from_url("", "start") is None

    def test_parses_relative_path(self) -> None:
        assert (
            next_cursor_from_url("/v2/resource_instances?start=abc123&limit=10", "start")
            == "abc123"
        )

    def test_parses_absolute_url(self) -> None:
        assert (
            next_cursor_from_url("https://host/v2/resource_instances?start=xyz", "start") == "xyz"
        )

    def test_returns_none_when_param_missing(self) -> None:
        assert next_cursor_from_url("/v2/resource_instances?limit=10", "start") is None

    def test_uses_the_given_param_name_not_hardcoded_start(self) -> None:
        assert (
            next_cursor_from_url("/v2/accounts/a/users?_start=next-page", "_start") == "next-page"
        )
        assert next_cursor_from_url("/v2/accounts/a/users?_start=next-page", "start") is None


class TestListInstances:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_instances_and_next_cursor(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "inst-1",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/acc::inst-1",
                            "guid": "guid-1",
                            "state": "active",
                            "resource_plan_id": "plan-1",
                        }
                    ],
                    "next_url": "/v2/resource_instances?start=cursor-2&limit=100",
                },
            )
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        resource_manager_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        respx.get(f"{_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"id": "rg-1", "name": "Default"}]}
            )
        )
        resource_group_cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await list_instances(
            client,
            token_provider,
            _RESOURCE_ID,
            policy_client,
            resource_manager_client=resource_manager_client,
            resource_group_cache=resource_group_cache,
        )

        assert result == {
            "instances": [
                {
                    "name": "inst-1",
                    "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/acc::inst-1",
                    "guid": "guid-1",
                    "state": "active",
                    "resource_plan_id": "plan-1",
                    "resource_group_id": None,
                    "resource_group_name": None,
                    "region": "us-east",
                    "plan_name": None,
                    "instance_limit_ru": None,
                    "usage_allocation_ru": None,
                    "archived": False,
                    "functions": [],
                }
            ],
            "count": 1,
            "count_by_plan": {"unknown": 1},
            "next_cursor": "cursor-2",
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_pagination_and_account_id_params(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        resource_manager_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        respx.get(f"{_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        resource_group_cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await list_instances(
            client,
            token_provider,
            _RESOURCE_ID,
            policy_client,
            resource_manager_client=resource_manager_client,
            resource_group_cache=resource_group_cache,
            limit=25,
            next_cursor="cursor-1",
            account_id="other-account",
        )

        assert result == {"instances": [], "count": 0, "count_by_plan": {}, "next_cursor": None}
        sent_params = route.calls.last.request.url.params
        assert sent_params["resource_id"] == _RESOURCE_ID
        assert sent_params["limit"] == "25"
        assert sent_params["start"] == "cursor-1"
        assert sent_params["account_id"] == "other-account"

    @pytest.mark.asyncio
    @respx.mock
    async def test_merges_resource_group_id_and_resolved_name(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "inst-1",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/acc::inst-1",
                            "guid": "guid-1",
                            "state": "active",
                            "resource_plan_id": "plan-1",
                            "resource_group_id": "rg-1",
                        }
                    ]
                },
            )
        )
        respx.get(f"{_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"id": "rg-1", "name": "Research"}]}
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        resource_manager_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        resource_group_cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await list_instances(
            client,
            token_provider,
            _RESOURCE_ID,
            policy_client,
            resource_manager_client=resource_manager_client,
            resource_group_cache=resource_group_cache,
        )

        assert result["instances"][0]["resource_group_id"] == "rg-1"
        assert result["instances"][0]["resource_group_name"] == "Research"

    @pytest.mark.asyncio
    @respx.mock
    async def test_resource_group_name_is_null_when_lookup_fails(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "name": "inst-1",
                            "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/acc::inst-1",
                            "guid": "guid-1",
                            "state": "active",
                            "resource_plan_id": "plan-1",
                            "resource_group_id": "rg-1",
                        }
                    ]
                },
            )
        )
        respx.get(f"{_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(500, json={"message": "boom"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        resource_manager_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        resource_group_cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await list_instances(
            client,
            token_provider,
            _RESOURCE_ID,
            policy_client,
            resource_manager_client=resource_manager_client,
            resource_group_cache=resource_group_cache,
        )

        assert result["instances"][0]["resource_group_id"] == "rg-1"
        assert result["instances"][0]["resource_group_name"] is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(403, json={"error": "forbidden"})
        )
        respx.get(f"{_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "resource-controller.instance.retrieve"}]}]}
                    ]
                },
            )
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        resource_manager_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        resource_group_cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        with pytest.raises(ApiError) as exc_info:
            await list_instances(
                client,
                token_provider,
                _RESOURCE_ID,
                policy_client,
                resource_manager_client=resource_manager_client,
                resource_group_cache=resource_group_cache,
            )

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"]["checked_action"] == (
            "resource-controller.instance.retrieve"
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_succeeds_with_no_default_service_crn(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """list_instances is the tool used to discover instances in the first place, so it must
        not raise MissingInstanceError just because no default Service-CRN is configured yet -
        that would make instance discovery impossible to bootstrap.
        """
        route = respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        respx.get(f"{_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        resource_manager_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        resource_group_cache: TtlCache[str, object] = TtlCache(ttl_seconds=3600)

        result = await list_instances(
            client,
            token_provider,
            _RESOURCE_ID,
            policy_client,
            resource_manager_client=resource_manager_client,
            resource_group_cache=resource_group_cache,
        )

        assert result == {"instances": [], "count": 0, "count_by_plan": {}, "next_cursor": None}
        assert "Service-CRN" not in route.calls.last.request.headers


class TestListInstancesRegionAndPlanName:
    """Each instance gets its region from the CRN and a plan name from cached lookups."""

    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/acc:i-us::"
    _EU = "crn:v1:bluemix:public:quantum-computing:eu-de:a/acc:i-eu::"

    @staticmethod
    def _resource(crn: str, plan_id: str, extensions: dict[str, object] | None = None) -> dict:
        resource: dict[str, object] = {
            "name": crn.split(":")[-3],
            "crn": crn,
            "guid": crn.split(":")[-3],
            "state": "active",
            "resource_plan_id": plan_id,
        }
        if extensions is not None:
            resource["extensions"] = extensions
        return resource

    async def _list(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        resources: list[dict],
        **kwargs: object,
    ) -> dict:
        respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": resources})
        )
        respx.get(f"{_BASE_URL}/v2/resource_groups").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        return await list_instances(
            client,
            token_provider,
            _RESOURCE_ID,
            client,
            resource_manager_client=client,
            resource_group_cache=TtlCache(ttl_seconds=3600),
            **kwargs,  # type: ignore[arg-type]
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_region_comes_from_the_crn(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result = await self._list(
            http_client,
            token_provider,
            [self._resource(self._US, "plan-a"), self._resource(self._EU, "plan-a")],
        )

        assert [item["region"] for item in result["instances"]] == ["us-east", "eu-de"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_counts_the_instances_in_total_and_by_plan(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        eu_open = "crn:v1:bluemix:public:quantum-computing:eu-de:a/acc:i-eu2::"
        result = await self._list(
            http_client,
            token_provider,
            [
                self._resource(self._US, "plan-p"),
                self._resource(self._EU, "plan-p"),
                self._resource(eu_open, "plan-o"),
                self._resource("crn:v1:bluemix:public:quantum-computing:us-east:a/acc:i-x::", "x"),
            ],
            catalog_plan_names=AsyncMock(return_value={"plan-p": "premium", "plan-o": "open"}),
            account_plan_names=AsyncMock(return_value={}),
        )

        assert result["count"] == 4
        assert result["count_by_plan"] == {"open": 1, "premium": 2, "unknown": 1}

    @pytest.mark.asyncio
    @respx.mock
    async def test_plan_name_comes_from_the_catalog_first(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        account_plan_names = AsyncMock(return_value={"plan-a": "from-account"})

        result = await self._list(
            http_client,
            token_provider,
            [self._resource(self._US, "plan-a", {"subscription_name": "from-extensions"})],
            catalog_plan_names=AsyncMock(return_value={"plan-a": "premium"}),
            account_plan_names=account_plan_names,
        )

        assert result["instances"][0]["plan_name"] == "premium"
        account_plan_names.assert_not_called()

    @pytest.mark.asyncio
    @respx.mock
    async def test_lists_the_enabled_functions_without_their_permissions(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        function = {
            "provider": "ibm",
            "name": "circuit-function",
            "business_model": "trial",
            "permissions": ["function.read", "function.run"],
        }

        result = await self._list(
            http_client,
            token_provider,
            [
                self._resource(self._US, "plan-a", {"functions": [function]}),
                self._resource(self._EU, "plan-a", {}),
            ],
            catalog_plan_names=AsyncMock(return_value={"plan-a": "premium"}),
        )

        assert [instance["functions"] for instance in result["instances"]] == [
            [{"provider": "ibm", "name": "circuit-function", "business_model": "trial"}],
            [],
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_hidden_plan_falls_back_to_the_instance_subscription_name(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        account_plan_names = AsyncMock(return_value={"plan-hidden": "from-account"})

        result = await self._list(
            http_client,
            token_provider,
            [self._resource(self._US, "plan-hidden", {"subscription_name": "hidden-plan"})],
            catalog_plan_names=AsyncMock(return_value={}),
            account_plan_names=account_plan_names,
        )

        assert result["instances"][0]["plan_name"] == "hidden-plan"
        account_plan_names.assert_not_called()

    @pytest.mark.asyncio
    @respx.mock
    async def test_falls_back_to_the_account_plans_when_nothing_else_names_the_plan(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        account_plan_names = AsyncMock(return_value={"plan-hidden": "hidden-plan"})

        result = await self._list(
            http_client,
            token_provider,
            [self._resource(self._US, "plan-hidden"), self._resource(self._EU, "plan-hidden")],
            catalog_plan_names=AsyncMock(return_value={}),
            account_plan_names=account_plan_names,
        )

        assert [item["plan_name"] for item in result["instances"]] == ["hidden-plan", "hidden-plan"]
        account_plan_names.assert_awaited_once()

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_lookup_leaves_plan_name_null_and_the_list_succeeds(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result = await self._list(
            http_client,
            token_provider,
            [self._resource(self._US, "plan-a")],
            catalog_plan_names=AsyncMock(side_effect=RuntimeError("catalog down")),
            account_plan_names=AsyncMock(side_effect=ApiError(500, "boom", {})),
        )

        assert result["instances"][0]["plan_name"] is None
        assert result["instances"][0]["region"] == "us-east"

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_exact_limit_and_allocation_come_from_the_record(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """The usage endpoint rounds 1000.02 to 1000; the record has the exact value."""
        result = await self._list(
            http_client,
            token_provider,
            [
                self._resource(
                    self._US,
                    "plan-a",
                    {"instance_limit_ru": 1500.5, "usage_allocation_ru": 1000.02},
                ),
                self._resource(self._EU, "plan-a", {"usage_allocation_ru": 250}),
            ],
        )

        first, second = result["instances"]
        assert (first["instance_limit_ru"], first["usage_allocation_ru"]) == (1500.5, 1000.02)
        assert first["archived"] is False
        assert second["instance_limit_ru"] is None  # no limit of its own
        assert second["usage_allocation_ru"] == 250

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_zero_allocation_is_archived_and_a_zero_limit_is_not(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result = await self._list(
            http_client,
            token_provider,
            [
                self._resource(self._US, "plan-a", {"usage_allocation_ru": 0}),
                self._resource(
                    self._EU, "plan-a", {"usage_allocation_ru": 5, "instance_limit_ru": 0}
                ),
                self._resource(self._US, "plan-a"),
            ],
        )

        assert [item["archived"] for item in result["instances"]] == [True, False, False]

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_capacity_needs_no_extra_request(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        await self._list(
            http_client,
            token_provider,
            [self._resource(self._US, "plan-a", {"usage_allocation_ru": 1})] * 3,
        )

        paths = [call.request.url.path for call in respx.calls]
        assert paths.count("/v2/resource_instances") == 1
        assert not any(path.startswith("/v2/resource_instances/") for path in paths)


class TestListAllCrns:
    @pytest.mark.asyncio
    @respx.mock
    async def test_pages_through_all_results(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "resources": [{"crn": "crn:v1:bluemix:public:svc:us-east:a/acc::i1"}],
                        "next_url": "/v2/resource_instances?start=page2",
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "resources": [{"crn": "crn:v1:bluemix:public:svc:eu-de:a/acc::i2"}],
                    },
                ),
            ]
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=300)

        crns = await list_all_crns(client, token_provider, _RESOURCE_ID, cache)

        assert crns == [
            "crn:v1:bluemix:public:svc:us-east:a/acc::i1",
            "crn:v1:bluemix:public:svc:eu-de:a/acc::i2",
        ]
        assert route.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_caches_result_across_calls(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={"resources": [{"crn": "crn:v1:bluemix:public:svc:us-east:a/acc::i1"}]},
            )
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=300)

        first = await list_all_crns(client, token_provider, _RESOURCE_ID, cache)
        second = await list_all_crns(client, token_provider, _RESOURCE_ID, cache)

        assert first == second
        assert route.call_count == 1


class TestListCrnsInRegion:
    @pytest.mark.asyncio
    @respx.mock
    async def test_filters_by_region(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"crn": "crn:v1:bluemix:public:svc:us-east:a/acc::i1"},
                        {"crn": "crn:v1:bluemix:public:svc:eu-de:a/acc::i2"},
                    ]
                },
            )
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        cache: TtlCache[str, list[str]] = TtlCache(ttl_seconds=300)

        crns = await list_crns_in_region(client, token_provider, _RESOURCE_ID, cache, "eu-de")

        assert crns == ["crn:v1:bluemix:public:svc:eu-de:a/acc::i2"]


class TestCreateInstance:
    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_expected_body_omitting_none_fields(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.post(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                201,
                json={
                    "id": "crn:v1:bluemix:public:quantum-computing:us-east:a/acc::new-inst",
                    "crn": "crn:v1:bluemix:public:quantum-computing:us-east:a/acc::new-inst",
                    "guid": "guid-new",
                    "name": "my-instance",
                    "resource_plan_id": "plan-1",
                    "extensions": {"instance_limit_seconds": 3600},
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        result = await create_instance(
            client,
            token_provider,
            policy_client,
            name="my-instance",
            target="us-east",
            resource_plan_id="plan-1",
            resource_group_id="rg-1",
            instance_limit_seconds=3600,
        )

        assert result["guid"] == "guid-new"
        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body == {
            "name": "my-instance",
            "target": "us-east",
            "resource_plan_id": "plan-1",
            "resource_group": "rg-1",
            "parameters": {"instance_limit_seconds": 3600},
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.post(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(403, json={"error": "forbidden"})
        )
        respx.get(f"{_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "resource-controller.instance.create"}]}]}
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        with pytest.raises(ApiError) as exc_info:
            await create_instance(
                client,
                token_provider,
                policy_client,
                name="my-instance",
                target="us-east",
                resource_plan_id="plan-1",
                resource_group_id="rg-1",
            )

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"]["checked_action"] == (
            "resource-controller.instance.create"
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_ru_parameters_and_a_zero_limit_is_not_archived(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.post(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                201,
                json={
                    "guid": "guid-new",
                    "extensions": {"instance_limit_ru": 0, "usage_allocation_ru": 1.5},
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        result = await create_instance(
            client,
            token_provider,
            policy_client,
            name="my-instance",
            target="us-east",
            resource_plan_id="plan-1",
            resource_group_id="rg-1",
            instance_limit_ru=0,
            usage_allocation_ru=1.5,
        )

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body["parameters"] == {"instance_limit_ru": 0, "usage_allocation_ru": 1.5}
        assert result["archived"] is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_allows_the_limit_in_seconds_with_the_allocation_in_ru(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.post(f"{_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(201, json={"guid": "g"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        await create_instance(
            client,
            token_provider,
            policy_client,
            name="n",
            target="us-east",
            resource_plan_id="plan-1",
            resource_group_id="rg-1",
            instance_limit_seconds=60,
            usage_allocation_ru=2,
        )

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body["parameters"] == {"instance_limit_seconds": 60, "usage_allocation_ru": 2}

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("kwargs", "field"),
        [
            ({"instance_limit_seconds": 60, "instance_limit_ru": 1}, "instance_limit"),
            ({"usage_allocation_seconds": 60, "usage_allocation_ru": 1}, "usage_allocation"),
        ],
    )
    async def test_rejects_both_units_for_the_same_value_without_calling_the_api(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        kwargs: dict[str, float],
        field: str,
    ) -> None:
        route = respx.post(f"{_BASE_URL}/v2/resource_instances")
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        with pytest.raises(ValueError, match=field):
            await create_instance(
                client,
                token_provider,
                policy_client,
                name="n",
                target="us-east",
                resource_plan_id="plan-1",
                resource_group_id="rg-1",
                **kwargs,  # type: ignore[arg-type]
            )

        assert not route.called


class TestUpdateInstance:
    @pytest.mark.asyncio
    @respx.mock
    async def test_omits_unset_fields_and_includes_fresh_timestamp(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(
            f"{_BASE_URL}/v2/resource_instances/crn%3Av1%3Abluemix%3Apublic%3Aquantum-computing"
            "%3Aus-east%3Aa%2Facc%3A%3Ainst-1"
        ).mock(return_value=httpx.Response(200, json={"guid": "inst-1"}))
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        await update_instance(
            client,
            token_provider,
            policy_client,
            instance_id="crn:v1:bluemix:public:quantum-computing:us-east:a/acc::inst-1",
            backends=["ibm_brisbane"],
        )

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body["parameters"]["backends"] == ["ibm_brisbane"]
        assert "instance_limit_seconds" not in sent_body["parameters"]
        assert "usage_allocation_seconds" not in sent_body["parameters"]
        assert "timestamp" in sent_body["parameters"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_timestamp_differs_across_consecutive_calls(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(f"{_BASE_URL}/v2/resource_instances/inst-1").mock(
            return_value=httpx.Response(200, json={"guid": "inst-1"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        await update_instance(
            client, token_provider, policy_client, instance_id="inst-1", backends=["a"]
        )
        await update_instance(
            client, token_provider, policy_client, instance_id="inst-1", backends=["a"]
        )

        first_body = json.loads(route.calls[0].request.content)
        second_body = json.loads(route.calls[1].request.content)
        assert first_body["parameters"]["timestamp"] != second_body["parameters"]["timestamp"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.patch(f"{_BASE_URL}/v2/resource_instances/inst-1").mock(
            return_value=httpx.Response(403, json={"error": "forbidden"})
        )
        respx.get(f"{_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "resource-controller.instance.update"}]}]}
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        with pytest.raises(ApiError) as exc_info:
            await update_instance(
                client, token_provider, policy_client, instance_id="inst-1", backends=["a"]
            )

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"]["checked_action"] == (
            "resource-controller.instance.update"
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_ru_parameters_and_flags_a_zero_allocation_as_archived(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(url__regex=rf"{_BASE_URL}/v2/resource_instances/.*").mock(
            return_value=httpx.Response(
                200,
                json={
                    "guid": "inst-1",
                    "extensions": {"instance_limit_ru": 5, "usage_allocation_ru": 0},
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        result = await update_instance(
            client, token_provider, policy_client, instance_id="inst-1", usage_allocation_ru=0
        )

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body["parameters"]["usage_allocation_ru"] == 0
        assert "usage_allocation_seconds" not in sent_body["parameters"]
        assert result["archived"] is True

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_zero_seconds_limit_is_sent_and_not_dropped_as_unset(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(url__regex=rf"{_BASE_URL}/v2/resource_instances/.*").mock(
            return_value=httpx.Response(200, json={"guid": "inst-1"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        await update_instance(
            client, token_provider, policy_client, instance_id="inst-1", instance_limit_seconds=0
        )

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body["parameters"]["instance_limit_seconds"] == 0

    @pytest.mark.asyncio
    @respx.mock
    async def test_rejects_both_units_for_the_same_value_without_calling_the_api(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(url__regex=rf"{_BASE_URL}/v2/resource_instances/.*")
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        with pytest.raises(ValueError, match="usage_allocation"):
            await update_instance(
                client,
                token_provider,
                policy_client,
                instance_id="inst-1",
                usage_allocation_seconds=60,
                usage_allocation_ru=1,
            )

        assert not route.called


class TestDeleteInstance:
    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_no_recursive_param_by_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.delete(f"{_BASE_URL}/v2/resource_instances/inst-1").mock(
            return_value=httpx.Response(200, json={"id": "inst-1"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        await delete_instance(client, token_provider, policy_client, instance_id="inst-1")

        assert "recursive" not in route.calls.last.request.url.params

    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_recursive_param_when_true(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.delete(f"{_BASE_URL}/v2/resource_instances/inst-1").mock(
            return_value=httpx.Response(200, json={"id": "inst-1"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        await delete_instance(
            client, token_provider, policy_client, instance_id="inst-1", recursive=True
        )

        assert route.calls.last.request.url.params["recursive"] == "true"

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.delete(f"{_BASE_URL}/v2/resource_instances/inst-1").mock(
            return_value=httpx.Response(403, json={"error": "forbidden"})
        )
        respx.get(f"{_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "resource-controller.instance.delete"}]}]}
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        with pytest.raises(ApiError) as exc_info:
            await delete_instance(client, token_provider, policy_client, instance_id="inst-1")

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"]["checked_action"] == (
            "resource-controller.instance.delete"
        )


class TestBulkUpdateInstances:
    @pytest.mark.asyncio
    @respx.mock
    async def test_applies_decreases_before_increases(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(url__regex=rf"{_BASE_URL}/v2/resource_instances/.*").mock(
            return_value=httpx.Response(200, json={"guid": "updated"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        updates = [
            {
                "instance_id": "inst-increase",
                "current_usage_allocation_seconds": 1000,
                "usage_allocation_seconds": 2000,
            },
            {
                "instance_id": "inst-decrease",
                "current_usage_allocation_seconds": 2000,
                "usage_allocation_seconds": 500,
            },
        ]

        result = await bulk_update_instances(client, token_provider, policy_client, updates=updates)

        assert [call.request.url.path for call in route.calls] == [
            "/v2/resource_instances/inst-decrease",
            "/v2/resource_instances/inst-increase",
        ]
        assert len(result["succeeded"]) == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_stops_and_reports_partial_progress_on_failure(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.patch(f"{_BASE_URL}/v2/resource_instances/inst-decrease").mock(
            return_value=httpx.Response(200, json={"guid": "inst-decrease"})
        )
        respx.patch(f"{_BASE_URL}/v2/resource_instances/inst-increase").mock(
            return_value=httpx.Response(500, json={"error": "server_error"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        updates = [
            {
                "instance_id": "inst-increase",
                "current_usage_allocation_seconds": 1000,
                "usage_allocation_seconds": 2000,
            },
            {
                "instance_id": "inst-decrease",
                "current_usage_allocation_seconds": 2000,
                "usage_allocation_seconds": 500,
            },
        ]

        result = await bulk_update_instances(client, token_provider, policy_client, updates=updates)

        assert len(result["succeeded"]) == 1
        assert result["failed_at"] == "inst-increase"
        assert "error" in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_orders_ru_only_entries_by_their_ru_allocation(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(url__regex=rf"{_BASE_URL}/v2/resource_instances/.*").mock(
            return_value=httpx.Response(200, json={"guid": "updated"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        updates = [
            {
                "instance_id": "inst-increase",
                "current_usage_allocation_ru": 1.0,
                "usage_allocation_ru": 3.0,
            },
            {
                "instance_id": "inst-decrease",
                "current_usage_allocation_ru": 3.0,
                "usage_allocation_ru": 0.5,
            },
        ]

        await bulk_update_instances(client, token_provider, policy_client, updates=updates)

        assert [call.request.url.path for call in route.calls] == [
            "/v2/resource_instances/inst-decrease",
            "/v2/resource_instances/inst-increase",
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_compares_in_seconds_when_the_current_allocation_has_no_ru_value(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        # An older instance with no ru extension: the target is in RU, the current is in seconds,
        # so there is no common unit to compare. It runs with the non-decreases.
        route = respx.patch(url__regex=rf"{_BASE_URL}/v2/resource_instances/.*").mock(
            return_value=httpx.Response(200, json={"guid": "updated"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})

        updates = [
            {
                "instance_id": "inst-unknown",
                "current_usage_allocation_seconds": 600,
                "usage_allocation_ru": 0.1,
            },
            {
                "instance_id": "inst-decrease",
                "current_usage_allocation_seconds": 2000,
                "usage_allocation_seconds": 500,
            },
        ]

        await bulk_update_instances(client, token_provider, policy_client, updates=updates)

        assert [call.request.url.path for call in route.calls] == [
            "/v2/resource_instances/inst-decrease",
            "/v2/resource_instances/inst-unknown",
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_ru_fields_and_rejects_both_units_before_any_call(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(url__regex=rf"{_BASE_URL}/v2/resource_instances/.*").mock(
            return_value=httpx.Response(200, json={"guid": "updated"})
        )
        client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        policy_client = RuntimeClient(http_client, token_provider, _BASE_URL, {})
        updates = [
            {"instance_id": "ok", "instance_limit_ru": 0},
            {"instance_id": "bad", "instance_limit_seconds": 10, "instance_limit_ru": 1},
        ]

        with pytest.raises(ValueError, match="instance_limit"):
            await bulk_update_instances(client, token_provider, policy_client, updates=updates)

        # Nothing was applied, because the batch is validated up front. No half-applied batch.
        assert not route.called


class TestListInstanceNames:
    @staticmethod
    def _page(names: list[str], cursor: str | None) -> dict[str, object]:
        return {
            "instances": [{"crn": f"crn-{name}", "name": name} for name in names],
            "next_cursor": cursor,
        }

    async def test_pages_are_merged_and_the_account_is_passed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pages = AsyncMock(side_effect=[self._page(["a"], "c2"), self._page(["b"], None)])
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.domains.resource_controller.list_instances", pages
        )

        result = await list_instance_names(
            AsyncMock(),
            AsyncMock(),
            "rid",
            AsyncMock(),
            resource_manager_client=AsyncMock(),
            resource_group_cache=TtlCache(60),
            account_id="acc",
        )

        assert result == {"crn-a": "a", "crn-b": "b"}
        assert [call.kwargs["next_cursor"] for call in pages.await_args_list] == [None, "c2"]
        assert all(call.kwargs["account_id"] == "acc" for call in pages.await_args_list)

    async def test_a_repeated_cursor_stops_the_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pages = AsyncMock(return_value=self._page(["a"], "same"))
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.domains.resource_controller.list_instances", pages
        )

        result = await list_instance_names(
            AsyncMock(),
            AsyncMock(),
            "rid",
            AsyncMock(),
            resource_manager_client=AsyncMock(),
            resource_group_cache=TtlCache(60),
        )

        assert result == {"crn-a": "a"}
        assert pages.await_count == 2

    async def test_pages_are_capped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        counter = iter(range(1000))
        pages = AsyncMock(side_effect=lambda *a, **k: self._page(["a"], f"c{next(counter)}"))
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.domains.resource_controller.list_instances", pages
        )

        await list_instance_names(
            AsyncMock(),
            AsyncMock(),
            "rid",
            AsyncMock(),
            resource_manager_client=AsyncMock(),
            resource_group_cache=TtlCache(60),
        )

        assert pages.await_count == 50


class TestListInstancePlans:
    async def test_maps_each_crn_to_its_plan_name_with_the_plan_lookups(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        page = {
            "instances": [
                {"crn": "crn-a", "name": "a", "plan_name": "premium"},
                {"crn": "crn-b", "name": "b", "plan_name": None},
            ],
            "next_cursor": None,
        }
        pages = AsyncMock(return_value=page)
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.domains.resource_controller.list_instances", pages
        )
        catalog = AsyncMock(return_value={})

        result = await list_instance_plans(
            AsyncMock(),
            AsyncMock(),
            "rid",
            AsyncMock(),
            resource_manager_client=AsyncMock(),
            resource_group_cache=TtlCache(60),
            account_id="acc",
            catalog_plan_names=catalog,
        )

        assert result == {"crn-a": "premium", "crn-b": None}
        assert pages.await_args.kwargs["catalog_plan_names"] is catalog
