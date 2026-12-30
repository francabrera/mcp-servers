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
"""Tests for domains/analytics.py: account-level usage analytics and filter discovery."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains import analytics
from qiskit_ibm_runtime_mcp_server.domains.analytics import (
    _merge_usage_stats,
    _reshape_usage_stats,
    get_analytics_filters,
    get_usage_analytics,
    get_usage_analytics_grouped,
    get_usage_analytics_grouped_by_date,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
}
_NO_SERVICE_CRN_HEADERS = {"Authorization": "apikey k", "IBM-API-Version": "2024-01-01"}
_PLACEHOLDER_HEADERS = {
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
}

_RAW_USAGE_STATS = {
    "usage": 1000,
    "jobs": 10,
    "sessions": 4,
    "sessions_usage": 800,
    "avg_sessions_usage": 200,
    "max_sessions_usage": 500,
    "batch_sessions": 3,
    "batch_sessions_usage": 600,
    "avg_batch_sessions_usage": 200,
    "max_batch_sessions_usage": 400,
    "dedicated_sessions": 1,
    "dedicated_sessions_usage": 200,
    "avg_dedicated_sessions_usage": 200,
    "max_dedicated_sessions_usage": 200,
    "individual_jobs": 6,
    "individual_jobs_usage": 200,
    "avg_individual_jobs_usage": 33,
    "max_individual_jobs_usage": 100,
    "queue_time": 50,
    "avg_queue_time": 5,
    "max_queue_time": 20,
    "some_other_field": "kept-as-is",
}

_EXPECTED_RESHAPED = {
    "some_other_field": "kept-as-is",
    "execution_modes": {
        "individual_jobs": {
            "count": 6,
            "usage_ms": 200,
            "avg_usage_ms": 33,
            "max_usage_ms": 100,
        },
        "batch_sessions": {
            "count": 3,
            "usage_ms": 600,
            "avg_usage_ms": 200,
            "max_usage_ms": 400,
        },
        "dedicated_sessions": {
            "count": 1,
            "usage_ms": 200,
            "avg_usage_ms": 200,
            "max_usage_ms": 200,
        },
    },
    "totals": {
        "jobs_across_all_modes": 10,
        "usage_ms": 1000,
        "queue_time_ms": 50,
        "avg_queue_time_ms": 5,
        "max_queue_time_ms": 20,
    },
}


# The fields every analytics result adds next to the API's own: the interval used, the regions
# asked, and why any of them are missing.
_META_KEYS = ("interval", "regions_queried", "failed_regions", "notes")


def _without_meta(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key not in _META_KEYS}


_RAW_USAGE_STATS_WITH_RU = {
    **_RAW_USAGE_STATS,
    "usage_ru": 1.5,
    "sessions_usage_ru": 1.2,
    "avg_sessions_usage_ru": 0.3,
    "max_sessions_usage_ru": 0.75,
    "batch_sessions_usage_ru": 0.9,
    "avg_batch_sessions_usage_ru": 0.3,
    "max_batch_sessions_usage_ru": 0.6,
    "dedicated_sessions_usage_ru": 0.3,
    "avg_dedicated_sessions_usage_ru": 0.3,
    "max_dedicated_sessions_usage_ru": 0.3,
    "individual_jobs_usage_ru": 0.3,
    "avg_individual_jobs_usage_ru": 0.05,
    "max_individual_jobs_usage_ru": 0.15,
    "functions": 2,
    "functions_usage_ru": 2.0,
    "avg_functions_usage_ru": 1.0,
    "max_functions_usage_ru": 1.5,
    "functions_quantum_usage_ms": 4000,
    "functions_quantum_usage_ru": 1.25,
    "functions_classical_usage_ru": 0.5,
    "functions_license_cost_ru": 0.25,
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


class TestReshapeUsageStats:
    def test_adds_ru_fields_next_to_ms_fields_when_the_api_returns_them(self) -> None:
        result = _reshape_usage_stats(_RAW_USAGE_STATS_WITH_RU)

        modes = result["execution_modes"]
        assert modes["individual_jobs"] == {
            "count": 6,
            "usage_ms": 200,
            "avg_usage_ms": 33,
            "max_usage_ms": 100,
            "usage_ru": 0.3,
            "avg_usage_ru": 0.05,
            "max_usage_ru": 0.15,
        }
        assert modes["batch_sessions"]["usage_ru"] == 0.9
        assert modes["dedicated_sessions"]["max_usage_ru"] == 0.3
        assert result["totals"]["usage_ru"] == 1.5
        # The redundant overall sessions fields are dropped, like their ms counterparts.
        assert "sessions_usage_ru" not in result
        assert "avg_sessions_usage_ru" not in result

    def test_groups_functions_fields_into_a_functions_mode(self) -> None:
        result = _reshape_usage_stats(_RAW_USAGE_STATS_WITH_RU)

        assert result["execution_modes"]["functions"] == {
            "count": 2,
            "usage_ru": 2.0,
            "avg_usage_ru": 1.0,
            "max_usage_ru": 1.5,
            "quantum_usage_ms": 4000,
            "quantum_usage_ru": 1.25,
            "classical_usage_ru": 0.5,
            "license_cost_ru": 0.25,
        }
        assert not [key for key in result if key.startswith(("functions", "avg_functions"))]

    def test_omits_ru_and_functions_keys_when_the_api_does_not_return_them(self) -> None:
        result = _reshape_usage_stats(_RAW_USAGE_STATS)

        assert _without_meta(result) == _EXPECTED_RESHAPED


class TestGetUsageAnalytics:
    @pytest.mark.asyncio
    @respx.mock
    async def test_reshapes_flat_usage_stats_into_execution_modes_and_totals(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_RAW_USAGE_STATS)
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage_analytics(client, _DEFAULT_HEADERS, policy_client, token_provider)

        assert _without_meta(result) == _EXPECTED_RESHAPED

    @pytest.mark.asyncio
    @respx.mock
    async def test_defaults_account_id_header_to_token_providers_account(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_RAW_USAGE_STATS)
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        await get_usage_analytics(client, _DEFAULT_HEADERS, policy_client, token_provider)

        assert route.calls.last.request.headers["Account-Id"] == "account-1"
        token_provider.get_account_id.assert_awaited()

    @pytest.mark.asyncio
    @respx.mock
    async def test_account_id_argument_overrides_token_providers_account(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_RAW_USAGE_STATS)
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        await get_usage_analytics(
            client, _DEFAULT_HEADERS, policy_client, token_provider, account_id="account-999"
        )

        assert route.calls.last.request.headers["Account-Id"] == "account-999"
        token_provider.get_account_id.assert_not_awaited()

    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_filter_params_when_set(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_RAW_USAGE_STATS)
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        await get_usage_analytics(
            client,
            _DEFAULT_HEADERS,
            policy_client,
            token_provider,
            instance=["crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"],
            interval_start="2024-01-01T00:00:00Z",
            interval_end="2024-02-01T00:00:00Z",
            backend=["ibm_test"],
            user_id=["IBMid-1"],
            simulators=False,
            plan=["open"],
            subscription_id=["sub-1"],
        )

        sent_params = route.calls.last.request.url.params
        assert sent_params.get_list("instance") == [
            "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
        ]
        assert sent_params["interval_start"] == "2024-01-01T00:00:00Z"
        assert sent_params["interval_end"] == "2024-02-01T00:00:00Z"
        assert sent_params.get_list("backend") == ["ibm_test"]
        assert sent_params.get_list("user_id") == ["IBMid-1"]
        assert sent_params["simulators"] == "false"
        assert sent_params.get_list("plan") == ["open"]
        assert sent_params.get_list("subscription_id") == ["sub-1"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_omits_unset_filter_params(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_RAW_USAGE_STATS)
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        await get_usage_analytics(client, _DEFAULT_HEADERS, policy_client, token_provider)

        sent_params = route.calls.last.request.url.params
        assert "instance" not in sent_params
        assert "interval_start" not in sent_params
        assert "backend" not in sent_params
        assert "user_id" not in sent_params
        assert "plan" not in sent_params
        assert "subscription_id" not in sent_params
        # simulators defaults to True and is therefore still sent (not None => not omitted).
        assert sent_params["simulators"] == "true"

    @pytest.mark.asyncio
    @respx.mock
    async def test_succeeds_with_no_service_crn_default_and_no_explicit_account_id(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """This tool is account-scoped (Account-Id), not instance-scoped, and has no
        instance/CRN concept of its own. It passes ``require_instance=False`` so
        ``RuntimeClient.request()``'s missing-instance guard never raises here even when no
        default ``Service-CRN`` header is configured, and ``Service-CRN`` is confirmed absent
        from the outgoing request.
        """
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_RAW_USAGE_STATS)
        )
        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _NO_SERVICE_CRN_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage_analytics(
            client, _NO_SERVICE_CRN_HEADERS, policy_client, token_provider
        )

        assert _without_meta(result) == _EXPECTED_RESHAPED
        assert route.calls.last.request.headers["Account-Id"] == "account-1"
        assert route.calls.last.request.headers.get("Service-CRN", "") == ""

    @pytest.mark.asyncio
    @respx.mock
    async def test_succeeds_with_no_service_crn_default_and_explicit_account_id(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """Same as above, but with an explicit ``account_id`` override - confirms
        ``require_instance=False`` and the Account-Id override compose correctly.
        """
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_RAW_USAGE_STATS)
        )
        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _NO_SERVICE_CRN_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            account_id="account-999",
        )

        assert _without_meta(result) == _EXPECTED_RESHAPED
        assert route.calls.last.request.headers["Account-Id"] == "account-999"
        assert route.calls.last.request.headers.get("Service-CRN", "") == ""
        token_provider.get_account_id.assert_not_awaited()

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {
                            "roles": [
                                {
                                    "actions": [
                                        {"id": "quantum-computing.account-analytics-usage.read"}
                                    ]
                                }
                            ]
                        }
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        with pytest.raises(ApiError) as exc_info:
            await get_usage_analytics(client, _DEFAULT_HEADERS, policy_client, token_provider)

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.account-analytics-usage.read",
            "allowed": True,
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_auth_error_propagates_without_access_check(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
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
            await get_usage_analytics(client, _DEFAULT_HEADERS, policy_client, token_provider)

        assert exc_info.value.status == 500
        assert not policy_route.called


class TestGetUsageAnalyticsGrouped:
    @pytest.mark.asyncio
    @respx.mock
    async def test_reshapes_every_entry_in_data_and_forwards_group_by(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": [_RAW_USAGE_STATS, _RAW_USAGE_STATS]})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage_analytics_grouped(
            client, _DEFAULT_HEADERS, policy_client, token_provider, group_by="backend"
        )

        assert _without_meta(result) == {"data": [_EXPECTED_RESHAPED, _EXPECTED_RESHAPED]}
        assert route.calls.last.request.url.params["group_by"] == "backend"

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {
                            "roles": [
                                {
                                    "actions": [
                                        {"id": "quantum-computing.account-analytics-usage.read"}
                                    ]
                                }
                            ]
                        }
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        with pytest.raises(ApiError) as exc_info:
            await get_usage_analytics_grouped(
                client, _DEFAULT_HEADERS, policy_client, token_provider, group_by="plan"
            )

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.account-analytics-usage.read",
            "allowed": True,
        }


class TestGetUsageAnalyticsGroupedByDate:
    @pytest.mark.asyncio
    @respx.mock
    async def test_reshapes_every_entry_in_data_and_forwards_group_by(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
            return_value=httpx.Response(200, json={"data": [_RAW_USAGE_STATS]})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage_analytics_grouped_by_date(
            client, _DEFAULT_HEADERS, policy_client, token_provider, group_by="instance"
        )

        assert _without_meta(result) == {
            "data": [_EXPECTED_RESHAPED],
            "totals_by_interval": [
                {"interval_start": None, "interval_end": None, "usage_ru": None, "usage_ms": 1000}
            ],
        }
        assert route.calls.last.request.url.params["group_by"] == "instance"

    @pytest.mark.asyncio
    @respx.mock
    async def test_totals_by_interval_add_up_the_instances_of_each_bucket(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        day1 = {"interval_start": "2026-12-01T00:00:00Z", "interval_end": "2026-12-02T00:00:00Z"}
        day2 = {"interval_start": "2026-12-02T00:00:00Z", "interval_end": "2026-12-03T00:00:00Z"}
        rows = [
            {**day1, "key": "crn-a", "usage": 100, "usage_ru": 0.5},
            {**day1, "key": "crn-b", "usage": 300, "usage_ru": 1.25},
            {**day2, "key": "crn-a", "usage": 50, "usage_ru": 0.25},
            {**day2, "key": "crn-b", "usage": 10},
        ]
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
            return_value=httpx.Response(200, json={"data": rows})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_usage_analytics_grouped_by_date(
            client, _DEFAULT_HEADERS, policy_client, token_provider, group_by="instance"
        )

        assert len(result["data"]) == 4
        assert result["totals_by_interval"] == [
            {**day1, "usage_ru": 1.75, "usage_ms": 400},
            # One row of the bucket has no usage_ru, so its RU total is unknown.
            {**day2, "usage_ru": None, "usage_ms": 60},
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_auth_error_propagates_without_access_check(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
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
            await get_usage_analytics_grouped_by_date(
                client, _DEFAULT_HEADERS, policy_client, token_provider, group_by="instance"
            )

        assert exc_info.value.status == 500
        assert not policy_route.called


class TestGetAnalyticsFilters:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_response_with_the_region_fields(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/filters").mock(
            return_value=httpx.Response(200, json={"backends": ["ibm_test"], "plans": ["open"]})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_analytics_filters(
            client, _DEFAULT_HEADERS, policy_client, token_provider
        )

        assert result == {
            "backends": ["ibm_test"],
            "plans": ["open"],
            "regions_queried": ["us-east"],
            "failed_regions": [],
            "notes": [],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_instance_filter_and_account_id_override(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/filters").mock(
            return_value=httpx.Response(200, json={})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        await get_analytics_filters(
            client,
            _DEFAULT_HEADERS,
            policy_client,
            token_provider,
            account_id="account-999",
            instance=["crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"],
        )

        assert route.calls.last.request.headers["Account-Id"] == "account-999"
        assert route.calls.last.request.url.params.get_list("instance") == [
            "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_succeeds_with_no_service_crn_default_and_no_explicit_account_id(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """See the equivalent test on TestGetUsageAnalytics for the full explanation of
        ``require_instance=False`` and why Service-CRN must be confirmed absent here.
        """
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/filters").mock(
            return_value=httpx.Response(200, json={})
        )
        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _NO_SERVICE_CRN_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_analytics_filters(
            client, _NO_SERVICE_CRN_HEADERS, policy_client, token_provider
        )

        assert _without_meta(result) == {}
        assert route.calls.last.request.headers["Account-Id"] == "account-1"
        assert route.calls.last.request.headers.get("Service-CRN", "") == ""

    @pytest.mark.asyncio
    @respx.mock
    async def test_succeeds_with_no_service_crn_default_and_explicit_account_id(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """Same as above, but with an explicit ``account_id`` override."""
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/filters").mock(
            return_value=httpx.Response(200, json={})
        )
        client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _NO_SERVICE_CRN_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_analytics_filters(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            account_id="account-999",
        )

        assert _without_meta(result) == {}
        assert route.calls.last.request.headers["Account-Id"] == "account-999"
        assert route.calls.last.request.headers.get("Service-CRN", "") == ""
        token_provider.get_account_id.assert_not_awaited()

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/filters").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {
                            "roles": [
                                {
                                    "actions": [
                                        {"id": "quantum-computing.account-analytics-filters.read"}
                                    ]
                                }
                            ]
                        }
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        with pytest.raises(ApiError) as exc_info:
            await get_analytics_filters(client, _DEFAULT_HEADERS, policy_client, token_provider)

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.account-analytics-filters.read",
            "allowed": True,
        }


# ---- Regional fan-out, merging, the default interval, and names ------------------------------

_EU_BASE_URL = "https://eu-de.quantum.cloud.ibm.com/api"
_US_CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:us-guid::"
_EU_CRN = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu-guid::"
_GONE_CRN = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:gone-guid::"


def _directory(names: dict[str, str]) -> AsyncMock:
    """An ``instance_directory`` callable: account id to ``{crn: name}``."""
    return AsyncMock(return_value=names)


def _clients(
    http_client: httpx.AsyncClient, token_provider: AsyncMock, **kwargs: Any
) -> tuple[RuntimeClient, RuntimeClient]:
    client = RuntimeClient(
        http_client, token_provider, _RUNTIME_BASE_URL, _NO_SERVICE_CRN_HEADERS, **kwargs
    )
    policy_client = RuntimeClient(
        http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
    )
    return client, policy_client


_US_STATS = {
    "usage": 1000,
    "usage_ru": 1.0,
    "jobs": 10,
    "individual_jobs": 4,
    "individual_jobs_usage": 400,
    "avg_individual_jobs_usage": 100,
    "max_individual_jobs_usage": 300,
    "queue_time": 100,
    "avg_queue_time": 10,
    "max_queue_time": 50,
}
_EU_STATS = {
    "usage": 3000,
    "usage_ru": 2.5,
    "jobs": 10,
    "individual_jobs": 1,
    "individual_jobs_usage": 600,
    "avg_individual_jobs_usage": 600,
    "max_individual_jobs_usage": 600,
    "queue_time": 300,
    "avg_queue_time": 30,
    "max_queue_time": 40,
}


class TestMergeUsageStats:
    def test_sums_sums_and_counts_takes_max_of_max_and_recomputes_averages(self) -> None:
        merged = _merge_usage_stats([_US_STATS, _EU_STATS])

        assert merged == {
            "usage": 4000,
            "usage_ru": 3.5,
            "jobs": 20,
            "individual_jobs": 5,
            "individual_jobs_usage": 1000,
            "avg_individual_jobs_usage": 200,
            "max_individual_jobs_usage": 600,
            "queue_time": 400,
            "avg_queue_time": 20,
            "max_queue_time": 50,
        }

    def test_recomputes_resource_unit_and_functions_averages(self) -> None:
        merged = _merge_usage_stats(
            [
                {"functions": 1, "functions_usage_ru": 1.0, "avg_functions_usage_ru": 1.0},
                {"functions": 3, "functions_usage_ru": 5.0, "avg_functions_usage_ru": 1.66},
                {"sessions": 2, "sessions_usage_ru": 4.0, "avg_sessions_usage_ru": 2.0},
            ]
        )

        assert merged["avg_functions_usage_ru"] == 1.5
        assert merged["avg_sessions_usage_ru"] == 2.0

    def test_an_average_over_no_items_is_zero(self) -> None:
        merged = _merge_usage_stats(
            [{"sessions": 0, "sessions_usage": 0, "avg_sessions_usage": 0}] * 2
        )

        assert merged["avg_sessions_usage"] == 0

    def test_a_single_record_is_returned_unchanged(self) -> None:
        assert _merge_usage_stats([_US_STATS]) == _US_STATS

    def test_keeps_the_first_value_of_non_numeric_fields(self) -> None:
        merged = _merge_usage_stats(
            [{"key": "premium", "usage": 1}, {"key": "premium", "usage": 2}]
        )

        assert merged == {"key": "premium", "usage": 3}


class TestRegionalFanOut:
    @pytest.mark.asyncio
    @respx.mock
    async def test_queries_every_region_with_instances_and_merges_the_totals(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        us = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        eu = respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_EU_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
        )

        assert us.called
        assert eu.called
        assert eu.calls.last.request.headers["Account-Id"] == "account-1"
        assert result["totals"]["usage_ru"] == 3.5
        assert result["totals"]["avg_queue_time_ms"] == 20
        assert result["execution_modes"]["individual_jobs"]["avg_usage_ms"] == 200
        assert result["regions_queried"] == ["eu-de", "us-east"]
        assert result["failed_regions"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_instance_filter_picks_the_regions(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        us = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        eu = respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_EU_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)
        directory = _directory({_US_CRN: "us", _EU_CRN: "eu"})

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance=[_EU_CRN],
            instance_directory=directory,
        )

        assert eu.called
        assert not us.called
        assert eu.calls.last.request.url.params.get_list("instance") == [_EU_CRN]
        assert result["regions_queried"] == ["eu-de"]
        assert result["totals"]["usage_ru"] == 2.5

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failing_region_is_reported_and_the_others_kept(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(500, json={"message": "down"})
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
        )

        assert result["totals"]["usage_ru"] == 1.0
        assert result["regions_queried"] == ["eu-de", "us-east"]
        assert result["failed_regions"] == [
            {
                "region": "eu-de",
                "error": {
                    "message": "500 Internal Server Error",
                    "status": 500,
                    "body": {"message": "down"},
                },
            }
        ]
        assert any("eu-de" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_skipped_region_is_a_failed_region(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        client, policy_client = _clients(
            http_client, token_provider, skip_regions=frozenset({"eu-de"})
        )

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
        )

        assert [failed["region"] for failed in result["failed_regions"]] == ["eu-de"]
        assert result["failed_regions"][0]["error"]["body"]["error"] == "region_skipped"

    @pytest.mark.asyncio
    @respx.mock
    async def test_raises_when_every_region_has_a_transport_error(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """Empty totals would read as no usage, so the call fails instead."""
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            side_effect=httpx.ConnectError("down")
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(side_effect=httpx.ConnectError("down"))
        client, policy_client = _clients(http_client, token_provider)

        with pytest.raises(ApiError) as error:
            await get_usage_analytics(
                client,
                _NO_SERVICE_CRN_HEADERS,
                policy_client,
                token_provider,
                instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
            )

        assert error.value.status == 502
        assert error.value.body["error"] == "all_regions_failed"
        assert {f["region"] for f in error.value.body["failed_regions"]} == {"us-east", "eu-de"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_raises_when_every_region_fails(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(500, json={"message": "down"})
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(500, json={"message": "down"})
        )
        client, policy_client = _clients(http_client, token_provider)

        with pytest.raises(ApiError) as exc_info:
            await get_usage_analytics(
                client,
                _NO_SERVICE_CRN_HEADERS,
                policy_client,
                token_provider,
                instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
            )

        assert exc_info.value.status == 500

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failing_directory_falls_back_to_the_default_region_with_a_note(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance_directory=AsyncMock(side_effect=RuntimeError("boom")),
        )

        assert result["regions_queried"] == ["us-east"]
        assert any("only us-east" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_directory_gets_the_account_override(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)
        directory = _directory({_US_CRN: "us"})

        await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            account_id="account-999",
            instance_directory=directory,
        )

        directory.assert_awaited_once_with("account-999")

    @pytest.mark.asyncio
    @respx.mock
    async def test_grouped_rows_are_merged_by_key(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"key": "premium", "usage_ru": 1.0, "jobs": 2},
                        {"key": "open", "usage_ru": 0.5, "jobs": 1},
                    ]
                },
            )
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(
                200, json={"data": [{"key": "premium", "usage_ru": 2.0, "jobs": 3}]}
            )
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="plan",
            instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
        )

        assert [(row["key"], row["totals"]["usage_ru"]) for row in result["data"]] == [
            ("premium", 3.0),
            ("open", 0.5),
        ]
        assert result["data"][0]["totals"]["jobs_across_all_modes"] == 5

    @pytest.mark.asyncio
    @respx.mock
    async def test_date_rows_are_merged_by_date_and_sorted(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        day1 = {"interval_start": "2026-12-01T00:00:00Z", "interval_end": "2026-12-02T00:00:00Z"}
        day2 = {"interval_start": "2026-12-02T00:00:00Z", "interval_end": "2026-12-03T00:00:00Z"}
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
            return_value=httpx.Response(200, json={"data": [{**day2, "usage_ru": 1.0}]})
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
            return_value=httpx.Response(
                200, json={"data": [{**day2, "usage_ru": 2.0}, {**day1, "usage_ru": 4.0}]}
            )
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics_grouped_by_date(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
        )

        assert [(row["interval_start"], row["totals"]["usage_ru"]) for row in result["data"]] == [
            ("2026-12-01T00:00:00Z", 4.0),
            ("2026-12-02T00:00:00Z", 3.0),
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_filters_are_merged_across_regions(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/filters").mock(
            return_value=httpx.Response(
                200,
                json={
                    "backends": [{"name": "ibm_a"}],
                    "instances": [{"id": _US_CRN, "deleted": False}],
                    "users": [{"id": "IBMid-1"}],
                    "plans": [{"name": "premium"}],
                    "subscriptions": [],
                },
            )
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/filters").mock(
            return_value=httpx.Response(
                200,
                json={
                    "backends": [{"name": "ibm_b"}],
                    "instances": [{"id": _EU_CRN, "deleted": False}],
                    "users": [{"id": "IBMid-1"}],
                    "plans": [{"name": "premium"}],
                    "subscriptions": [],
                },
            )
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_analytics_filters(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
        )

        assert result["backends"] == [{"name": "ibm_b"}, {"name": "ibm_a"}]
        assert [item["id"] for item in result["instances"]] == [_EU_CRN, _US_CRN]
        assert result["users"] == [{"id": "IBMid-1"}]
        assert result["plans"] == [{"name": "premium"}]
        assert result["regions_queried"] == ["eu-de", "us-east"]
        assert result["failed_regions"] == []


class TestRegionsFromTheCatalog:
    @pytest.mark.asyncio
    @respx.mock
    async def test_without_an_instance_filter_the_catalog_gives_the_regions(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        us = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        eu = respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_EU_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)
        account_regions = AsyncMock(return_value=["eu-de", "us-east"])

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            account_id="account-999",
            instance_directory=_directory({_US_CRN: "us"}),  # no eu-de instance left
            account_regions=account_regions,
        )

        account_regions.assert_awaited_once_with("account-999")
        assert us.called
        assert eu.called
        assert result["regions_queried"] == ["eu-de", "us-east"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_instance_filter_does_not_ask_the_catalog(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_EU_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)
        account_regions = AsyncMock(return_value=["eu-de", "us-east"])

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance=[_EU_CRN],
            account_regions=account_regions,
        )

        account_regions.assert_not_awaited()
        assert result["regions_queried"] == ["eu-de"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failing_catalog_falls_back_to_the_instance_regions_with_a_note(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_EU_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance_directory=_directory({_US_CRN: "us", _EU_CRN: "eu"}),
            account_regions=AsyncMock(side_effect=ApiError(500, "down", {})),
        )

        assert result["regions_queried"] == ["eu-de", "us-east"]
        assert any("Global Catalog" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_empty_catalog_answer_falls_back_too(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_EU_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            instance_directory=_directory({_EU_CRN: "eu"}),
            account_regions=AsyncMock(return_value=[]),
        )

        assert result["regions_queried"] == ["eu-de"]
        assert any("Global Catalog" in note for note in result["notes"])


class TestDefaultInterval:
    _NOW = datetime(2026, 12, 11, 10, 7, tzinfo=UTC)

    @pytest.fixture(autouse=True)
    def _fixed_now(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(analytics, "_utc_now", lambda: self._NOW)

    async def _call(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock, **kwargs: Any
    ) -> tuple[dict[str, Any], httpx.QueryParams]:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        client, policy_client = _clients(http_client, token_provider)
        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="plan",
            **kwargs,
        )
        return result, route.calls.last.request.url.params

    def test_the_rolling_window_plans_are_open_premium_and_internal(self) -> None:
        assert frozenset({"open", "premium", "internal"}) == analytics.ROLLING_WINDOW_PLANS

    @pytest.mark.asyncio
    @respx.mock
    async def test_internal_gets_the_rolling_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(http_client, token_provider, plan=["internal"])

        assert result["interval"]["source"] == "rolling_window_default"
        assert params["interval_start"] == "2026-11-13T00:00:00.000Z"

    @pytest.mark.asyncio
    @respx.mock
    async def test_no_plan_and_no_dates_sends_no_dates(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(http_client, token_provider)

        assert "interval_start" not in params
        assert "interval_end" not in params
        assert result["interval"] == {
            "interval_start": None,
            "interval_end": None,
            "source": "all_time",
        }
        assert any("all the usage" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_rolling_plan_defaults_to_today_plus_28_days_back(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(http_client, token_provider, plan=["Premium"])

        assert params["interval_start"] == "2026-11-13T00:00:00.000Z"
        assert params["interval_end"] == "2026-12-11T23:59:59.999Z"
        assert params.get_list("plan") == ["Premium"]
        assert result["interval"] == {
            "interval_start": "2026-11-13T00:00:00.000Z",
            "interval_end": "2026-12-11T23:59:59.999Z",
            "source": "rolling_window_default",
        }
        assert any(
            "the premium plan uses a 28-day rolling window" in note for note in result["notes"]
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_open_and_premium_together_get_the_rolling_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(http_client, token_provider, plan=["open", "premium"])

        assert result["interval"]["source"] == "rolling_window_default"
        assert params["interval_start"] == "2026-11-13T00:00:00.000Z"

    @pytest.mark.asyncio
    @respx.mock
    async def test_another_plan_defaults_to_all_time(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(http_client, token_provider, plan=["flex"])

        assert "interval_start" not in params
        assert result["interval"]["source"] == "all_time"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_mixed_plan_filter_asks_each_plan_over_its_own_interval(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            side_effect=lambda request: httpx.Response(
                200,
                json={"data": [{"key": request.url.params["plan"], "usage_ru": 1.0}]},
            )
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="plan",
            plan=["Premium", "flex"],
        )

        sent = {
            call.request.url.params["plan"]: call.request.url.params.get("interval_start")
            for call in route.calls
        }
        assert sent == {"Premium": "2026-11-13T00:00:00.000Z", "flex": None}
        assert [row["key"] for row in result["data"]] == ["Premium", "flex"]
        assert result["interval"]["source"] == "per_plan"
        assert [(entry["plan"], entry["source"]) for entry in result["interval"]["by_plan"]] == [
            ("premium", "rolling_window_default"),
            ("flex", "all_time"),
        ]
        assert "each plan was asked for its own" in result["notes"][0]
        assert not any("separate calls" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_by_date_keeps_one_interval_for_a_mixed_plan_filter(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """Buckets follow the interval's length, so plans over different intervals stay together."""
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics_grouped_by_date(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            plan=["premium", "flex"],
        )

        assert route.call_count == 1
        assert result["interval"]["source"] == "all_time"
        assert any("separate calls" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_caller_dates_are_sent_unchanged(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(
            http_client,
            token_provider,
            plan=["premium"],
            interval_start="2026-12-01",
            interval_end="2026-12-03",
        )

        assert params["interval_start"] == "2026-12-01"
        assert params["interval_end"] == "2026-12-03"
        assert result["interval"] == {
            "interval_start": "2026-12-01",
            "interval_end": "2026-12-03",
            "source": "caller",
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_start_alone_runs_to_the_end_of_today(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """The API rejects interval_start without interval_end."""
        result, params = await self._call(http_client, token_provider, interval_start="2026-12-01")

        assert params["interval_start"] == "2026-12-01"
        assert params["interval_end"] == "2026-12-11T23:59:59.999Z"
        assert result["interval"]["source"] == "caller"
        assert any("through the end of today" in note for note in result["notes"])


# The account config of the production example: Open in us-east has a year (a promotion), and
# Open in eu-de has the usual rolling window. Premium has no period anywhere.
_OPEN_PLAN_ID = "850b21a7-71de-4e53-9441-1abdd202f35d"
_PREMIUM_PLAN_ID = "7f666d17-7893-47d8-bf9d-2b2389fc4dfc"
_FLEX_PLAN_ID = "53bde9d3-cdbb-46f5-a98f-60ebcadf7260"


def _open_plan(**fields: Any) -> dict[str, Any]:
    return {
        "plan_id": _OPEN_PLAN_ID,
        "subscription_id": _OPEN_PLAN_ID,
        "subscription_name": "open",
        "plan_name": "open",
        **fields,
    }


_OPEN_YEAR = _open_plan(
    usage_allocation_ru=180,
    usage_limit_ru=180,
    start_time="2026-03-13T18:06:44.992Z",
    end_time="2027-03-13T18:06:44.992Z",
)
_OPEN_ROLLING = _open_plan(usage_limit_ru=10)
_PREMIUM = {
    "plan_id": _PREMIUM_PLAN_ID,
    "subscription_id": _PREMIUM_PLAN_ID,
    "subscription_name": "premium",
    "plan_name": "premium",
    "usage_allocation_ru": 12800,
}
_FLEX = {
    "plan_id": _FLEX_PLAN_ID,
    "subscription_id": "flex-sub-1",
    "subscription_name": "flex",
    "plan_name": "flex",
    "start_time": "2026-04-13T00:00:00Z",
    "end_time": "2027-04-13T00:00:00Z",
}


def _account_plans(by_region: dict[str, list[dict[str, Any]]]) -> AsyncMock:
    """An ``account_plans`` callable: account id to ``plans_by_region``."""
    return AsyncMock(
        return_value=[{"region": region, "plans": plans} for region, plans in by_region.items()]
    )


class TestDefaultIntervalFromTheAccountConfig:
    """With a plan filter and no dates, each region's default follows account_get's plans."""

    _NOW = datetime(2026, 12, 11, 10, 7, tzinfo=UTC)
    _ROLLING = ("2026-11-13T00:00:00.000Z", "2026-12-11T23:59:59.999Z")
    _OPEN_YEAR_SO_FAR = ("2026-03-13T00:00:00.000Z", "2026-12-11T23:59:59.999Z")

    @pytest.fixture(autouse=True)
    def _fixed_now(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(analytics, "_utc_now", lambda: self._NOW)

    async def _call(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        regions: list[str],
        **kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, httpx.QueryParams]]:
        routes = {
            "us-east": respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
                return_value=httpx.Response(200, json=_US_STATS)
            ),
            "eu-de": respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
                return_value=httpx.Response(200, json=_EU_STATS)
            ),
        }
        client, policy_client = _clients(http_client, token_provider)
        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            account_regions=AsyncMock(return_value=regions),
            **kwargs,
        )
        params = {
            region: route.calls.last.request.url.params
            for region, route in routes.items()
            if route.called
        }
        return result, params

    @staticmethod
    def _sent(params: httpx.QueryParams) -> tuple[str | None, str | None]:
        return params.get("interval_start"), params.get("interval_end")

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_open_region_with_a_period_uses_it_and_one_without_the_rolling_window(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        account_plans = _account_plans({"us-east": [_OPEN_YEAR], "eu-de": [_OPEN_ROLLING]})

        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east", "eu-de"],
            plan=["open"],
            account_id="account-1",
            account_plans=account_plans,
        )

        account_plans.assert_awaited_once_with("account-1")
        assert self._sent(params["us-east"]) == self._OPEN_YEAR_SO_FAR
        assert self._sent(params["eu-de"]) == self._ROLLING
        assert result["interval"] == {
            "interval_start": None,
            "interval_end": None,
            "source": "per_region",
            "by_region": [
                {
                    "region": "eu-de",
                    "interval_start": self._ROLLING[0],
                    "interval_end": self._ROLLING[1],
                    "source": "rolling_window_default",
                },
                {
                    "region": "us-east",
                    "interval_start": self._OPEN_YEAR_SO_FAR[0],
                    "interval_end": self._OPEN_YEAR_SO_FAR[1],
                    "source": "account_period",
                },
            ],
        }
        note = next(note for note in result["notes"] if "differs by region" in note)
        assert "2026-03-13T18:06:44.992Z" in note
        assert "eu-de" in note
        assert "us-east" in note
        assert result["totals"]["usage_ru"] == 3.5

    @pytest.mark.asyncio
    @respx.mock
    async def test_regions_that_agree_keep_the_single_interval_shape(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east", "eu-de"],
            plan=["open"],
            account_plans=_account_plans({"us-east": [_OPEN_YEAR], "eu-de": [_OPEN_YEAR]}),
        )

        assert self._sent(params["us-east"]) == self._sent(params["eu-de"])
        assert result["interval"] == {
            "interval_start": self._OPEN_YEAR_SO_FAR[0],
            "interval_end": self._OPEN_YEAR_SO_FAR[1],
            "source": "account_period",
        }
        assert any("fixed period that account_get gives" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_open_without_a_period_keeps_the_rolling_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east"],
            plan=["open"],
            account_plans=_account_plans({"us-east": [_OPEN_ROLLING]}),
        )

        assert self._sent(params["us-east"]) == self._ROLLING
        assert result["interval"]["source"] == "rolling_window_default"
        assert any("the open plan uses a 28-day rolling window" in n for n in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_ended_period_runs_to_its_last_day(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        ended = _open_plan(start_time="2025-06-01T08:00:00Z", end_time="2026-06-01T08:00:00Z")

        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east"],
            plan=["open"],
            account_plans=_account_plans({"us-east": [ended]}),
        )

        assert self._sent(params["us-east"]) == (
            "2025-06-01T00:00:00.000Z",
            "2026-06-01T23:59:59.999Z",
        )
        assert result["interval"]["source"] == "account_period"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_flex_contract_period_is_its_default(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        """A region without the plan takes the other regions' interval: it has no usage of it."""
        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east", "eu-de"],
            plan=["flex"],
            account_plans=_account_plans({"us-east": [_FLEX], "eu-de": [_PREMIUM]}),
        )

        assert self._sent(params["us-east"]) == (
            "2026-04-13T00:00:00.000Z",
            "2026-12-11T23:59:59.999Z",
        )
        assert self._sent(params["eu-de"]) == self._sent(params["us-east"])
        assert result["interval"]["source"] == "account_period"

    @pytest.mark.asyncio
    @respx.mock
    async def test_any_plan_without_a_period_gets_the_rolling_window(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        no_period = {k: v for k, v in _FLEX.items() if k not in ("start_time", "end_time")}

        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east"],
            plan=["flex"],
            account_plans=_account_plans({"us-east": [no_period]}),
        )

        assert self._sent(params["us-east"]) == self._ROLLING
        assert result["interval"]["source"] == "rolling_window_default"

    @pytest.mark.asyncio
    @respx.mock
    async def test_open_and_flex_with_different_periods_are_asked_one_plan_at_a_time(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        account_plans = _account_plans({"us-east": [_OPEN_YEAR, _FLEX]})
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json=_US_STATS)
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            account_regions=AsyncMock(return_value=["us-east"]),
            plan=["open", "flex"],
            account_plans=account_plans,
        )

        account_plans.assert_awaited_once()
        sent = {
            call.request.url.params["plan"]: self._sent(call.request.url.params)
            for call in route.calls
        }
        assert sent == {
            "open": self._OPEN_YEAR_SO_FAR,
            "flex": ("2026-04-13T00:00:00.000Z", "2026-12-11T23:59:59.999Z"),
        }
        assert result["totals"]["usage_ru"] == 2 * _US_STATS["usage_ru"]
        assert result["regions_queried"] == ["us-east"]
        assert [(entry["plan"], entry["source"]) for entry in result["interval"]["by_plan"]] == [
            ("open", "account_period"),
            ("flex", "account_period"),
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_plans_that_need_different_intervals_in_one_region_are_asked_apart(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        routes = {
            "us-east": respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage").mock(
                return_value=httpx.Response(200, json=_US_STATS)
            ),
            "eu-de": respx.get(f"{_EU_BASE_URL}/v1/analytics/usage").mock(
                return_value=httpx.Response(200, json=_EU_STATS)
            ),
        }
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            account_regions=AsyncMock(return_value=["us-east", "eu-de"]),
            plan=["open", "premium"],
            account_plans=_account_plans(
                {"us-east": [_OPEN_YEAR, _PREMIUM], "eu-de": [_OPEN_ROLLING, _PREMIUM]}
            ),
        )

        sent = {
            (region, call.request.url.params["plan"]): self._sent(call.request.url.params)
            for region, route in routes.items()
            for call in route.calls
        }
        assert sent == {
            ("us-east", "open"): self._OPEN_YEAR_SO_FAR,
            ("us-east", "premium"): self._ROLLING,
            ("eu-de", "open"): self._ROLLING,
            ("eu-de", "premium"): self._ROLLING,
        }
        by_plan = {entry["plan"]: entry for entry in result["interval"]["by_plan"]}
        assert by_plan["open"]["source"] == "per_region"
        assert by_plan["premium"]["source"] == "rolling_window_default"
        assert result["totals"]["usage_ru"] == 2 * (_US_STATS["usage_ru"] + _EU_STATS["usage_ru"])
        assert "open: " in result["notes"][0]
        assert "us-east 2026-03-13" in result["notes"][0]

    @pytest.mark.asyncio
    @respx.mock
    async def test_open_and_premium_without_periods_share_the_rolling_window(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east"],
            plan=["open", "premium"],
            account_plans=_account_plans({"us-east": [_OPEN_ROLLING, _PREMIUM]}),
        )

        assert self._sent(params["us-east"]) == self._ROLLING
        assert result["interval"]["source"] == "rolling_window_default"

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_subscription_filter_narrows_the_plans_considered(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        other_flex = {**_FLEX, "subscription_id": "flex-sub-2", "start_time": "2026-10-01T00:00Z"}

        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east"],
            plan=["flex"],
            subscription_id=["flex-sub-2"],
            account_plans=_account_plans({"us-east": [_FLEX, other_flex]}),
        )

        assert self._sent(params["us-east"])[0] == "2026-10-01T00:00:00.000Z"
        assert result["interval"]["source"] == "account_period"

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_unreadable_config_falls_back_to_the_plan_type_with_a_note(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east"],
            plan=["open"],
            account_plans=AsyncMock(side_effect=ApiError(500, "down", {})),
        )

        assert self._sent(params["us-east"]) == self._ROLLING
        assert result["interval"]["source"] == "rolling_window_default"
        assert any("could not be read" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_config_region_falls_back_with_a_note(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        account_plans = AsyncMock(
            return_value=[
                {"region": "us-east", "plans": [_OPEN_YEAR]},
                {"region": "eu-de", "error": {"message": "timed out"}},
            ]
        )

        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east", "eu-de"],
            plan=["open"],
            account_plans=account_plans,
        )

        assert self._sent(params["us-east"]) == self._OPEN_YEAR_SO_FAR
        assert self._sent(params["eu-de"]) == self._ROLLING
        assert result["interval"]["source"] == "per_region"
        assert any("could not read the plans in eu-de" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_config_is_not_read_without_a_plan_filter_or_with_dates(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        account_plans = _account_plans({"us-east": [_OPEN_YEAR]})

        await self._call(http_client, token_provider, ["us-east"], account_plans=account_plans)
        result, params = await self._call(
            http_client,
            token_provider,
            ["us-east"],
            plan=["open"],
            interval_start="2026-12-01",
            interval_end="2026-12-03",
            account_plans=account_plans,
        )

        account_plans.assert_not_awaited()
        assert self._sent(params["us-east"]) == ("2026-12-01", "2026-12-03")
        assert result["interval"]["source"] == "caller"

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_grouped_tools_follow_the_config_too(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        us = respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        eu = respx.get(f"{_EU_BASE_URL}/v1/analytics/usage_grouped_by_date").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics_grouped_by_date(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            plan=["open"],
            account_regions=AsyncMock(return_value=["us-east", "eu-de"]),
            account_plans=_account_plans({"us-east": [_OPEN_YEAR], "eu-de": [_OPEN_ROLLING]}),
        )

        assert us.calls.last.request.url.params["interval_start"] == self._OPEN_YEAR_SO_FAR[0]
        assert eu.calls.last.request.url.params["interval_start"] == self._ROLLING[0]
        assert result["interval"]["source"] == "per_region"


class TestNames:
    @pytest.mark.asyncio
    @respx.mock
    async def test_user_rows_get_names_from_one_batched_lookup(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(
                200,
                json={"data": [{"key": "IBMid-1", "usage_ru": 1.0}, {"key": "IBMid-2"}]},
            )
        )
        client, policy_client = _clients(http_client, token_provider)
        profiles = AsyncMock(
            return_value={"IBMid-1": {"firstname": "Ada", "lastname": "L", "email": "a@x.com"}}
        )

        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="user_id",
            user_profiles=profiles,
        )

        profiles.assert_awaited_once_with("account-1", ["IBMid-1", "IBMid-2"])
        assert [(row["user_name"], row["user_email"]) for row in result["data"]] == [
            ("Ada L", "a@x.com"),
            (None, None),
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_user_lookups_are_split_into_chunks(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        ids = [f"IBMid-{i:03d}" for i in range(120)]
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": [{"key": i} for i in ids]})
        )
        client, policy_client = _clients(http_client, token_provider)
        profiles = AsyncMock(return_value={})

        await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="user_id",
            user_profiles=profiles,
        )

        chunks = [call.args[1] for call in profiles.await_args_list]
        assert [len(chunk) for chunk in chunks] == [50, 50, 20]
        assert [user for chunk in chunks for user in chunk] == ids

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_rows_get_the_name_and_region_and_deleted_ones_a_flag(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": [{"key": _US_CRN}]})
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": [{"key": _EU_CRN}, {"key": _GONE_CRN}]})
        )
        client, policy_client = _clients(http_client, token_provider)
        directory = _directory({_US_CRN: "us-inst", _EU_CRN: "eu-inst"})

        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=directory,
        )

        rows = {row["key"]: row for row in result["data"]}
        assert rows[_US_CRN]["instance_name"] == "us-inst"
        assert rows[_US_CRN]["region"] == "us-east"
        assert rows[_US_CRN]["instance_in_directory"] is True
        assert rows[_EU_CRN]["instance_name"] == "eu-inst"
        assert rows[_EU_CRN]["region"] == "eu-de"
        assert rows[_GONE_CRN]["instance_name"] is None
        assert rows[_GONE_CRN]["instance_in_directory"] is False
        directory.assert_awaited_once()

    @pytest.mark.asyncio
    @respx.mock
    async def test_idle_instances_are_listed_with_zero_usage(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": [{"key": _US_CRN, "usage": 5}]})
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        client, policy_client = _clients(http_client, token_provider)
        directory = _directory({_US_CRN: "us-inst", _EU_CRN: "eu-inst"})

        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=directory,
        )

        rows = {row["key"]: row for row in result["data"]}
        assert rows[_US_CRN]["totals"]["usage_ms"] == 5
        assert rows[_EU_CRN]["instance_name"] == "eu-inst"
        assert rows[_EU_CRN]["totals"]["usage_ms"] == 0
        assert rows[_EU_CRN]["totals"]["usage_ru"] == 0
        assert rows[_EU_CRN]["execution_modes"]["individual_jobs"]["count"] == 0
        assert rows[_EU_CRN]["execution_modes"]["functions"]["usage_ru"] == 0
        assert rows[_EU_CRN]["execution_modes"]["functions"]["license_cost_ru"] == 0
        assert any("no usage" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_idle_instances_are_not_added_with_a_plan_filter_or_a_failed_region(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(500, json={"errors": []})
        )
        client, policy_client = _clients(http_client, token_provider)
        directory = _directory({_US_CRN: "us-inst", _EU_CRN: "eu-inst"})

        failed = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=directory,
        )
        filtered = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=directory,
            plan=["premium"],
            interval_start="2026-01-01",
        )

        assert [row["key"] for row in failed["data"]] == [_US_CRN]
        assert filtered["data"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_with_a_plan_filter_only_idle_instances_on_that_plan_are_added(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        respx.get(f"{_EU_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        client, policy_client = _clients(http_client, token_provider)
        directory = _directory({_US_CRN: "us-inst", _EU_CRN: "eu-inst"})
        plans = AsyncMock(return_value={_US_CRN: "Premium", _EU_CRN: "open"})

        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=directory,
            plan=["premium"],
            interval_start="2026-01-01",
            instance_plans=plans,
        )
        unknown = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=directory,
            plan=["premium"],
            interval_start="2026-01-01",
            instance_plans=AsyncMock(side_effect=RuntimeError("boom")),
        )

        assert [row["key"] for row in result["data"]] == [_US_CRN]
        assert result["data"][0]["totals"]["usage_ms"] == 0
        assert unknown["data"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_instance_rows_without_a_directory_have_unknown_names(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/analytics/usage_grouped").mock(
            return_value=httpx.Response(200, json={"data": [{"key": _US_CRN}]})
        )
        client, policy_client = _clients(http_client, token_provider)

        result = await get_usage_analytics_grouped(
            client,
            _NO_SERVICE_CRN_HEADERS,
            policy_client,
            token_provider,
            group_by="instance",
            instance_directory=AsyncMock(side_effect=RuntimeError("boom")),
        )

        row = result["data"][0]
        assert row["instance_name"] is None
        assert row["instance_in_directory"] is None
        assert row["region"] == "us-east"
