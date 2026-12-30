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
"""Tests for domains/instances.py: current-instance details, configuration, and usage."""

from __future__ import annotations

from unittest.mock import AsyncMock
from urllib.parse import quote

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.instances import (
    get_instance,
    get_usage,
    summarize_functions,
    with_archived,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, MissingInstanceError, RuntimeClient


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
}
_PLACEHOLDER_HEADERS = {
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
}
_RC_BASE_URL = "https://resource-controller.example.com"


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


class TestGetInstance:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_instance_details(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(200, json={"name": "my-instance"})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        rc_client = RuntimeClient(http_client, token_provider, _RC_BASE_URL, {})
        respx.get(url__regex=rf"{_RC_BASE_URL}/v2/resource_instances/.+").mock(
            return_value=httpx.Response(200, json={"name": "my-instance", "extensions": {}})
        )

        result = await get_instance(
            client, policy_client, token_provider, resource_controller_client=rc_client
        )

        assert result["name"] == "my-instance"
        assert result["archived"] is False

    @pytest.mark.asyncio
    @respx.mock
    async def test_uses_instance_crn_override(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/instance").mock(
            return_value=httpx.Response(200, json={"name": "eu-instance"})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        rc_client = RuntimeClient(http_client, token_provider, _RC_BASE_URL, {})
        respx.get(url__regex=rf"{_RC_BASE_URL}/v2/resource_instances/.+").mock(
            return_value=httpx.Response(200, json={"name": "my-instance", "extensions": {}})
        )
        crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i1::"

        await get_instance(
            client,
            policy_client,
            token_provider,
            instance_crn=crn,
            resource_controller_client=rc_client,
        )

        assert route.called
        assert route.calls.last.request.headers["Service-CRN"] == crn

    @pytest.mark.asyncio
    @respx.mock
    async def test_raises_missing_instance_error_with_no_instance_available(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        no_default_headers = {"Authorization": "apikey k", "IBM-API-Version": "2024-01-01"}
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, no_default_headers)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        rc_client = RuntimeClient(http_client, token_provider, _RC_BASE_URL, {})
        respx.get(url__regex=rf"{_RC_BASE_URL}/v2/resource_instances/.+").mock(
            return_value=httpx.Response(200, json={"name": "my-instance", "extensions": {}})
        )

        with pytest.raises(MissingInstanceError):
            await get_instance(
                client, policy_client, token_provider, resource_controller_client=rc_client
            )

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "quantum-computing.instance.read"}]}]}
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        rc_client = RuntimeClient(http_client, token_provider, _RC_BASE_URL, {})
        respx.get(url__regex=rf"{_RC_BASE_URL}/v2/resource_instances/.+").mock(
            return_value=httpx.Response(200, json={"name": "my-instance", "extensions": {}})
        )

        with pytest.raises(ApiError) as exc_info:
            await get_instance(
                client, policy_client, token_provider, resource_controller_client=rc_client
            )

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.instance.read",
            "allowed": True,
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_auth_error_propagates_without_access_check(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(500, json={"message": "boom"})
        )
        policy_route = respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(200, json={"policies": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        rc_client = RuntimeClient(http_client, token_provider, _RC_BASE_URL, {})
        respx.get(url__regex=rf"{_RC_BASE_URL}/v2/resource_instances/.+").mock(
            return_value=httpx.Response(200, json={"name": "my-instance", "extensions": {}})
        )

        with pytest.raises(ApiError) as exc_info:
            await get_instance(
                client, policy_client, token_provider, resource_controller_client=rc_client
            )

        assert exc_info.value.status == 500
        assert not policy_route.called


class TestGetInstanceShape:
    """instance_get: the RU fields and subscription from the Resource Controller, at the top level.

    Only backends and plan_id come from GET /v1/instance. Its seconds fields are dropped.
    """

    _CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::"

    def _rc_route(self, crn: str) -> respx.Route:
        return respx.get(f"{_RC_BASE_URL}/v2/resource_instances/{quote(crn, safe='')}")

    def _clients(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> tuple[RuntimeClient, RuntimeClient, RuntimeClient]:
        return (
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS),
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS),
            RuntimeClient(http_client, token_provider, _RC_BASE_URL, {}),
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_record_values_at_the_top_level_without_the_seconds(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(
                200,
                json={
                    "backends": None,
                    "plan_id": "p1",
                    "instance_limit": 720,
                    "instance_limit_seconds": "720",
                    "usage_allocation_seconds": "767",
                },
            )
        )
        self._rc_route(self._CRN).mock(
            return_value=httpx.Response(
                200,
                json={
                    "name": "Second flex",
                    "crn": self._CRN,
                    "resource_plan_id": "p1",
                    "extensions": {
                        "backends": ["ANY"],
                        "functions": [
                            {
                                "provider": "ibm",
                                "name": "f1",
                                "business_model": "trial",
                                "permissions": ["function.run"],
                            }
                        ],
                        "instance_limit_ru": 12,
                        "instance_limit_seconds": 720,
                        "subscription_id": "sub-1",
                        "subscription_name": "flex-demo",
                        "usage_allocation_ru": 12.789,
                        "usage_allocation_seconds": 767,
                    },
                },
            )
        )
        client, policy_client, rc_client = self._clients(http_client, token_provider)

        result = await get_instance(
            client,
            policy_client,
            token_provider,
            resource_controller_client=rc_client,
            plan_names=AsyncMock(return_value={"p1": "flex"}),
        )

        assert result == {
            "name": "Second flex",
            "crn": self._CRN,
            "region": "us-east",
            "plan_id": "p1",
            "plan_name": "flex",
            "backends": None,
            "subscription_id": "sub-1",
            "subscription_name": "flex-demo",
            "instance_limit_ru": 12,
            "usage_allocation_ru": 12.789,
            "archived": False,
            "functions": [
                {
                    "provider": "ibm",
                    "name": "f1",
                    "business_model": "trial",
                    "permissions": ["function.run"],
                }
            ],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_unnamed_plan_falls_back_to_the_subscription_name(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(200, json={"plan_id": "p-hidden"})
        )
        self._rc_route(self._CRN).mock(
            return_value=httpx.Response(
                200, json={"name": "x", "extensions": {"subscription_name": "hidden-plan"}}
            )
        )
        client, policy_client, rc_client = self._clients(http_client, token_provider)

        result = await get_instance(
            client,
            policy_client,
            token_provider,
            resource_controller_client=rc_client,
            plan_names=AsyncMock(side_effect=RuntimeError("catalog down")),
        )

        assert result["plan_name"] == "hidden-plan"

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_allocation_of_zero_with_a_limit_is_archived(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:flex-2::"
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(
                200,
                json={"plan_id": "p-flex", "instance_limit": 300, "usage_allocation_seconds": "0"},
            )
        )
        self._rc_route(crn).mock(
            return_value=httpx.Response(
                200,
                json={"extensions": {"instance_limit_ru": 5, "usage_allocation_ru": 0}},
            )
        )
        client, policy_client, rc_client = self._clients(http_client, token_provider)

        result = await get_instance(
            client,
            policy_client,
            token_provider,
            instance_crn=crn,
            resource_controller_client=rc_client,
        )

        assert result["instance_limit_ru"] == 5
        assert result["usage_allocation_ru"] == 0
        assert result["archived"] is True
        assert result["crn"] == crn

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_record_lookup_gives_null_ru_fields_and_never_the_seconds(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instance").mock(
            return_value=httpx.Response(
                200,
                json={
                    "plan_id": "p1",
                    "backends": None,
                    "instance_limit": 600,
                    "instance_limit_seconds": "600",
                    "usage_allocation_seconds": "600",
                },
            )
        )
        self._rc_route(self._CRN).mock(
            return_value=httpx.Response(403, json={"message": "no access"})
        )
        client, policy_client, rc_client = self._clients(http_client, token_provider)

        result = await get_instance(
            client,
            policy_client,
            token_provider,
            resource_controller_client=rc_client,
            plan_names=AsyncMock(return_value={"p1": "hidden-plan"}),
        )

        assert result["plan_id"] == "p1"
        assert result["plan_name"] == "hidden-plan"
        assert result["region"] == "us-east"
        assert result["name"] is None
        assert result["usage_allocation_ru"] is None
        assert result["instance_limit_ru"] is None
        assert result["archived"] is None
        assert result["functions"] is None
        assert result["extensions_error"]["status"] == 403
        assert not any("seconds" in key or key == "instance_limit" for key in result)


class TestGetUsage:
    @pytest.mark.asyncio
    @respx.mock
    async def test_reports_instance_usage_limit_from_ru_when_ru_fields_are_present(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        # Seconds say the cap is not reached, RU says it is: RU is the authoritative unit.
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={
                    "usage_limit_reached": True,
                    "usage_consumed_seconds": 10,
                    "usage_limit_seconds": 1000,
                    "usage_consumed_ru": 2.5,
                    "usage_limit_ru": 2.5,
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result["limit_reached_reason"] == "instance_usage_limit"

    @pytest.mark.asyncio
    @respx.mock
    async def test_reports_account_plan_exhausted_from_ru_when_instance_ru_cap_not_reached(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={
                    "usage_limit_reached": True,
                    "usage_consumed_seconds": 1000,
                    "usage_limit_seconds": 1000,
                    "usage_consumed_ru": 1.0,
                    "usage_limit_ru": 5.0,
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result["limit_reached_reason"] == "account_plan_exhausted"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_limit_of_zero_is_not_archived(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={
                    "usage_limit_reached": True,
                    "usage_consumed_seconds": 0,
                    "usage_limit_seconds": 0,
                    "usage_consumed_ru": 0,
                    "usage_limit_ru": 0,
                    "usage_allocation_ru": 10,
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result["archived"] is False
        assert result["limit_reached_reason"] == "instance_usage_limit"

    @pytest.mark.asyncio
    @respx.mock
    async def test_flags_archived_when_the_allocation_is_zero(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={"usage_limit_reached": False, "usage_limit_ru": 5, "usage_allocation_ru": 0},
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result["archived"] is True

    @pytest.mark.asyncio
    @respx.mock
    async def test_passes_through_when_usage_limit_not_reached(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={
                    "usage_limit_reached": False,
                    "usage_consumed_seconds": 10,
                    "usage_limit_seconds": 1000,
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result == {
            "usage_limit_reached": False,
            "usage_consumed_seconds": 10,
            "usage_limit_seconds": 1000,
            "archived": False,
        }
        assert "limit_reached_reason" not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_passes_through_when_usage_limit_reached_field_absent(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(200, json={"usage_consumed_seconds": 10})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result == {"usage_consumed_seconds": 10, "archived": False}

    @pytest.mark.asyncio
    @respx.mock
    async def test_reports_instance_usage_limit_when_instance_cap_actually_reached(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={
                    "usage_limit_reached": True,
                    "usage_consumed_seconds": 1000,
                    "usage_limit_seconds": 1000,
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result["limit_reached_reason"] == "instance_usage_limit"

    @pytest.mark.asyncio
    @respx.mock
    async def test_reports_account_plan_exhausted_when_instance_cap_not_yet_reached(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200,
                json={
                    "usage_limit_reached": True,
                    "usage_consumed_seconds": 10,
                    "usage_limit_seconds": 1000,
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result["limit_reached_reason"] == "account_plan_exhausted"

    @pytest.mark.asyncio
    @respx.mock
    async def test_reports_account_plan_exhausted_when_usage_limit_seconds_missing(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200, json={"usage_limit_reached": True, "usage_consumed_seconds": 10}
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage(client, policy_client, token_provider)

        assert result["limit_reached_reason"] == "account_plan_exhausted"

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "quantum-computing.instance-usage.read"}]}]}
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        with pytest.raises(ApiError) as exc_info:
            await get_usage(client, policy_client, token_provider)

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.instance-usage.read",
            "allowed": True,
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_auth_error_propagates_without_access_check(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(500, json={"message": "boom"})
        )
        policy_route = respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(200, json={"policies": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        with pytest.raises(ApiError) as exc_info:
            await get_usage(client, policy_client, token_provider)

        assert exc_info.value.status == 500
        assert not policy_route.called


class TestGetUsageArchivedFromTheRecord:
    """instance_get_usage reads archived from the Resource Controller record, like instance_get."""

    _CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::"
    _RC_BASE_URL = "https://resource-controller.example.com"

    def _clients(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> tuple[RuntimeClient, RuntimeClient, RuntimeClient]:
        return (
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS),
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS),
            RuntimeClient(http_client, token_provider, self._RC_BASE_URL, {}),
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_small_allocation_rounded_to_zero_by_the_usage_endpoint_is_not_archived(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(
                200, json={"usage_allocation_ru": 0, "usage_allocation_seconds": 0}
            )
        )
        respx.get(f"{self._RC_BASE_URL}/v2/resource_instances/{quote(self._CRN, safe='')}").mock(
            return_value=httpx.Response(200, json={"extensions": {"usage_allocation_ru": 0.01}})
        )
        client, policy_client, rc_client = self._clients(http_client, token_provider)

        result = await get_usage(
            client, policy_client, token_provider, resource_controller_client=rc_client
        )

        assert result["archived"] is False
        assert result["usage_allocation_ru"] == 0
        assert "extensions" not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_record_lookup_falls_back_to_the_usage_allocation(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/instances/usage").mock(
            return_value=httpx.Response(200, json={"usage_allocation_ru": 0})
        )
        respx.get(url__regex=rf"{self._RC_BASE_URL}/v2/resource_instances/.+").mock(
            return_value=httpx.Response(500, json={})
        )
        client, policy_client, rc_client = self._clients(http_client, token_provider)

        result = await get_usage(
            client, policy_client, token_provider, resource_controller_client=rc_client
        )

        assert result["archived"] is True


class TestWithArchived:
    """archived follows the IBM Quantum web UI: the RU allocation is 0."""

    def test_flags_an_allocation_of_zero_even_with_a_limit(self) -> None:
        # flex-support-test-us-2: a 5 RU limit and a 0 allocation.
        instance = {"extensions": {"usage_allocation_ru": 0, "instance_limit_ru": 5}}

        assert with_archived(instance)["archived"] is True

    def test_a_limit_of_zero_with_an_allocation_is_not_archived(self) -> None:
        instance = {"extensions": {"usage_allocation_ru": 10, "instance_limit_ru": 0}}

        assert with_archived(instance)["archived"] is False

    def test_a_missing_allocation_is_not_archived(self) -> None:
        assert with_archived({"extensions": {"instance_limit_ru": 5}})["archived"] is False
        assert with_archived({"usage_allocation_ru": None})["archived"] is False
        assert with_archived({})["archived"] is False

    def test_reads_a_top_level_allocation_as_in_the_usage_response(self) -> None:
        assert with_archived({"usage_allocation_ru": 0})["archived"] is True
        assert with_archived({"usage_allocation_ru": 0.01})["archived"] is False

    def test_the_extensions_allocation_wins_over_the_top_level_one(self) -> None:
        # The usage endpoint can round a 0.01 RU allocation down to 0.
        instance = {"usage_allocation_ru": 0, "extensions": {"usage_allocation_ru": 0.01}}

        assert with_archived(instance)["archived"] is False

    def test_an_allocation_of_zero_seconds_alone_is_not_archived(self) -> None:
        assert with_archived({"usage_allocation_seconds": "0"})["archived"] is False

    def test_keeps_the_other_fields_and_does_not_mutate_the_input(self) -> None:
        original = {"usage_allocation_ru": 0, "name": "x"}

        result = with_archived(original)

        assert result["name"] == "x"
        assert "archived" not in original

    def test_passes_through_a_non_dict_response(self) -> None:
        assert with_archived("not-a-dict") == "not-a-dict"


class TestSummarizeFunctions:
    def test_keeps_provider_name_and_business_model_and_drops_the_rest(self) -> None:
        functions = [
            {
                "provider": "ibm",
                "name": "circuit-function",
                "business_model": "subsidized",
                "permissions": ["function.read", "function.run"],
            },
            {"provider": None, "name": "custom", "extra": 1},
            "not-an-object",
        ]

        assert summarize_functions(functions) == [
            {"provider": "ibm", "name": "circuit-function", "business_model": "subsidized"},
            {"name": "custom"},
        ]

    def test_anything_but_a_list_gives_an_empty_list(self) -> None:
        assert summarize_functions(None) == []
        assert summarize_functions({"name": "f"}) == []
