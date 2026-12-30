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
"""Tests for domains/workloads.py: the find_workloads tool."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.workloads import (
    STATUS_FILTER_NOTE,
    find_workloads,
    with_instance_crn,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, MissingInstanceError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_RESOURCE_CONTROLLER_BASE_URL = "https://resource-controller.example.com"
_USER_MGMT_BASE_URL = "https://user-management.example.com"
_RESOURCE_ID = "resource-id-1"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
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
def instance_directory_cache() -> TtlCache[str, list[str]]:
    return TtlCache(ttl_seconds=300)


@pytest.fixture
def user_profiles_cache() -> TtlCache[str, dict[str, dict[str, object]]]:
    return TtlCache(ttl_seconds=300)


_US_URL = f"{_RUNTIME_BASE_URL}/v1/workloads"
_EU_URL = "https://eu-de.quantum.cloud.ibm.com/api/v1/workloads"
_US_CRN_1 = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:us1::"
_US_CRN_2 = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:us2::"
_EU_CRN_1 = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu1::"
_PLACEHOLDER = {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"}


def _workload(id: str, created: str, crn: str) -> dict[str, object]:
    return {"id": id, "created": created, "instance": crn, "mode": "job", "status": "completed"}


def _page(
    workloads: list[dict[str, object]], *, total: int | None = None, next: str | None = None
) -> httpx.Response:
    body: dict[str, object] = {
        "workloads": workloads,
        "total_count": len(workloads) if total is None else total,
        "limit": 10,
    }
    if next is not None:
        body["next"] = {"href": f"https://quantum.cloud.ibm.com/api/v1/workloads?next={next}"}
    return httpx.Response(200, json=body)


async def _find(
    http_client: httpx.AsyncClient,
    token_provider: AsyncMock,
    instance_directory_cache: TtlCache[str, list[str]],
    user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    *,
    headers: dict[str, str] | None = None,
    skip_regions: frozenset[str] = frozenset(),
    **kwargs: Any,
) -> dict[str, Any]:
    """Call find_workloads with the test clients. ``headers`` are the server's default headers."""
    default_headers = _DEFAULT_HEADERS if headers is None else headers

    def _client(base_url: str, client_headers: dict[str, str]) -> RuntimeClient:
        return RuntimeClient(http_client, token_provider, base_url, client_headers)

    return await find_workloads(
        RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            default_headers,
            skip_regions=skip_regions,
        ),
        default_headers,
        _client(_RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER),
        _RESOURCE_ID,
        instance_directory_cache,
        token_provider,
        _client(_RUNTIME_BASE_URL, _PLACEHOLDER),
        _client(_USER_MGMT_BASE_URL, _PLACEHOLDER),
        user_profiles_cache,
        **kwargs,
    )


class TestFindWorkloadsFilters:
    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_filters_and_pagination_cursors_and_omits_unset_ones(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
            mode="session",
            status=["in_progress"],
            limit=25,
        )

        sent_params = route.calls.last.request.url.params
        assert sent_params["mode"] == "session"
        assert sent_params["status"] == "in_progress"
        assert sent_params["limit"] == "25"
        # The order defaults to newest first; everything else was left unset and must be omitted
        assert sent_params["sort"] == "-createdAt"
        for unset_key in (
            "user",
            "previous",
            "next",
            "backend",
            "search",
            "created_after",
            "created_before",
            "tags",
            "function_id",
        ):
            assert unset_key not in sent_params

    @pytest.mark.asyncio
    @respx.mock
    async def test_enriches_each_workload_with_user_name_and_email(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(
                200,
                json={
                    "workloads": [
                        {"id": "wl-1", "user_id": "IBMid-1"},
                        {"id": "wl-2", "user_id": "IBMid-2"},
                    ]
                },
            )
        )
        users_route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "iam_id": "IBMid-1",
                            "firstname": "Ada",
                            "lastname": "Lovelace",
                            "email": "ada@example.com",
                        },
                        {
                            "iam_id": "IBMid-2",
                            "firstname": "Grace",
                            "lastname": "Hopper",
                            "email": "grace@example.com",
                        },
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        result = await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
        )

        assert users_route.call_count == 1
        assert result["workloads"] == [
            {
                "id": "wl-1",
                "user_id": "IBMid-1",
                "user_name": "Ada Lovelace",
                "user_email": "ada@example.com",
                "instance_crn": _DEFAULT_HEADERS["Service-CRN"],
            },
            {
                "id": "wl-2",
                "user_id": "IBMid-2",
                "user_name": "Grace Hopper",
                "user_email": "grace@example.com",
                "instance_crn": _DEFAULT_HEADERS["Service-CRN"],
            },
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_degrades_to_null_user_name_and_email_when_lookup_fails(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(
                200, json={"workloads": [{"id": "wl-1", "user_id": "IBMid-1"}]}
            )
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        result = await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
        )

        assert result["workloads"] == [
            {
                "id": "wl-1",
                "user_id": "IBMid-1",
                "user_name": None,
                "user_email": None,
                "instance_crn": _DEFAULT_HEADERS["Service-CRN"],
            }
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_leaves_workloads_without_a_user_id_unenriched(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": [{"id": "wl-1"}]})
        )
        users_route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        result = await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
        )

        # No user_id on the workload at all (as opposed to a user_id that fails to resolve to a
        # profile): it is passed through unmodified, with no user_name/user_email added, and the
        # user-lookup batch call is skipped entirely since there are no ids to resolve.
        assert result["workloads"] == [
            {"id": "wl-1", "instance_crn": _DEFAULT_HEADERS["Service-CRN"]}
        ]
        assert not users_route.called


class TestFindWorkloadsInstanceCrns:
    @pytest.mark.asyncio
    @respx.mock
    async def test_joins_instance_crns_into_comma_separated_service_crn_header(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        instance_crns = [
            "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::",
            "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::",
        ]
        await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
            mode="job",
            instance_crns=instance_crns,
        )

        sent_headers = route.calls.last.request.headers
        assert sent_headers["Service-CRN"] == ",".join(instance_crns)

    @pytest.mark.asyncio
    @respx.mock
    async def test_resolves_region_to_instance_crns_and_targets_the_regional_host(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        eu_crns = [
            "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu1::",
            "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu2::",
        ]
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": crn} for crn in eu_crns]})
        )
        regional_route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        default_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
            mode="job",
            region="eu-de",
        )

        assert regional_route.called
        assert not default_route.called
        sent_headers = regional_route.calls.last.request.headers
        assert sent_headers["Service-CRN"] == ",".join(eu_crns)


class TestFindWorkloadsNoInstanceGiven:
    """Without instance_crns, region or a default Service-CRN, find_workloads searches every region.

    A request with no Service-CRN would get a 401, which looks like a credentials problem. So
    without any instance, the search covers every instance in the account, one call per region.
    With a default Service-CRN in default_headers, it uses that.
    """

    @pytest.mark.asyncio
    @respx.mock
    async def test_searches_every_region_with_no_crns_and_no_default(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"crn": _US_CRN_1}, {"crn": _EU_CRN_1}]}
            )
        )
        us_route = respx.get(_US_URL).mock(return_value=_page([]))
        eu_route = respx.get(_EU_URL).mock(return_value=_page([]))
        headers_without_instance = {k: v for k, v in _DEFAULT_HEADERS.items() if k != "Service-CRN"}

        await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            headers=headers_without_instance,
        )

        assert us_route.calls.last.request.headers["Service-CRN"] == _US_CRN_1
        assert eu_route.calls.last.request.headers["Service-CRN"] == _EU_CRN_1

    @pytest.mark.asyncio
    @respx.mock
    async def test_raises_missing_instance_error_if_the_account_has_no_instances(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )
        route = respx.get(_US_URL).mock(return_value=_page([]))
        headers_without_instance = {k: v for k, v in _DEFAULT_HEADERS.items() if k != "Service-CRN"}

        with pytest.raises(MissingInstanceError):
            await _find(
                http_client,
                token_provider,
                instance_directory_cache,
                user_profiles_cache,
                headers=headers_without_instance,
            )

        assert not route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_falls_back_to_default_service_crn_header_with_no_crns_given(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
        )

        sent_headers = route.calls.last.request.headers
        assert sent_headers["Service-CRN"] == _DEFAULT_HEADERS["Service-CRN"]


class TestFindWorkloadsExposesOneTool:
    @pytest.mark.asyncio
    @respx.mock
    async def test_default_sort_and_limit_applied(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client,
            token_provider,
            _RESOURCE_CONTROLLER_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        policy_client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )
        user_management_client = RuntimeClient(
            http_client,
            token_provider,
            _USER_MGMT_BASE_URL,
            {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"},
        )

        await find_workloads(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            policy_client,
            user_management_client,
            user_profiles_cache,
        )

        sent_params = route.calls.last.request.url.params
        assert sent_params["sort"] == "-createdAt"
        assert sent_params["limit"] == "10"


class TestFindWorkloadsFunctionFilter:
    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_function_id_and_function_mode(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(200, json={"workloads": []})
        )
        placeholder = {
            "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
        }

        def _client(base_url: str, headers: dict[str, str]) -> RuntimeClient:
            return RuntimeClient(http_client, token_provider, base_url, headers)

        await find_workloads(
            _client(_RUNTIME_BASE_URL, _DEFAULT_HEADERS),
            _DEFAULT_HEADERS,
            _client(_RESOURCE_CONTROLLER_BASE_URL, placeholder),
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            _client(_RUNTIME_BASE_URL, placeholder),
            _client(_USER_MGMT_BASE_URL, placeholder),
            user_profiles_cache,
            mode="function",
            function_id="fn-1",
        )

        sent_params = route.calls.last.request.url.params
        assert sent_params["mode"] == "function"
        assert sent_params["function_id"] == "fn-1"


class TestWithInstanceCrn:
    _CRN_A = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
    _CRN_B = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::"

    def test_copies_the_records_own_instance_crn(self) -> None:
        # On IBM Cloud, a workload's instance field is the crn of the instance it is in. It wins
        # over the fallback, so a search across several instances still names each one.
        result = with_instance_crn(
            [{"id": "wl-1", "instance": self._CRN_A}, {"id": "wl-2", "instance": self._CRN_B}],
            fallback_crn=None,
        )

        assert [w["instance_crn"] for w in result] == [self._CRN_A, self._CRN_B]

    def test_uses_the_fallback_if_the_instance_field_is_not_a_crn(self) -> None:
        result = with_instance_crn(
            [{"id": "wl-1", "instance": "ibmq/open/main"}, {"id": "wl-2"}],
            fallback_crn=self._CRN_A,
        )

        assert [w["instance_crn"] for w in result] == [self._CRN_A, self._CRN_A]

    def test_keeps_the_other_fields(self) -> None:
        result = with_instance_crn([{"id": "wl-1", "instance": self._CRN_A}], fallback_crn=None)

        assert result == [{"id": "wl-1", "instance": self._CRN_A, "instance_crn": self._CRN_A}]


class TestFindWorkloadsStampsInstanceCrn:
    @pytest.mark.asyncio
    @respx.mock
    async def test_a_search_across_instances_has_no_fallback_crn(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        # With several instances searched, a record without a crn in instance cannot be tied to
        # one of them, so its instance_crn is None rather than a guess.
        crn_a = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
        crn_b = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::"
        respx.get(f"{_RUNTIME_BASE_URL}/v1/workloads").mock(
            return_value=httpx.Response(
                200,
                json={"workloads": [{"id": "wl-1", "instance": crn_b}, {"id": "wl-2"}]},
            )
        )
        placeholder = {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:p::"}
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)

        result = await find_workloads(
            client,
            _DEFAULT_HEADERS,
            RuntimeClient(http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, placeholder),
            _RESOURCE_ID,
            instance_directory_cache,
            token_provider,
            RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, placeholder),
            RuntimeClient(http_client, token_provider, _USER_MGMT_BASE_URL, placeholder),
            user_profiles_cache,
            instance_crns=[crn_a, crn_b],
        )

        assert [w["instance_crn"] for w in result["workloads"]] == [crn_b, None]


class TestFindWorkloadsOrder:
    @pytest.mark.parametrize(
        ("kwargs", "sent_sort"),
        [
            ({}, "-createdAt"),
            ({"order": "desc"}, "-createdAt"),
            ({"order": "asc"}, "createdAt"),
            # The old sort values still work.
            ({"sort": "createdAt"}, "createdAt"),
            ({"sort": "-createdAt"}, "-createdAt"),
            ({"sort": "createdAt", "order": "asc"}, "createdAt"),
        ],
    )
    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_the_api_sort_for_the_order(
        self,
        *,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
        kwargs: dict[str, Any],
        sent_sort: str,
    ) -> None:
        route = respx.get(_US_URL).mock(return_value=_page([]))

        result = await _find(
            http_client, token_provider, instance_directory_cache, user_profiles_cache, **kwargs
        )

        assert route.calls.last.request.url.params["sort"] == sent_sort
        assert result["order"] == ("asc" if sent_sort == "createdAt" else "desc")

    @pytest.mark.parametrize(
        "kwargs",
        [{"sort": "createdAt", "order": "desc"}, {"sort": "name"}, {"order": "newest"}],
    )
    @pytest.mark.asyncio
    @respx.mock
    async def test_rejects_a_conflicting_or_unknown_order_before_any_request(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
        kwargs: dict[str, Any],
    ) -> None:
        route = respx.get(_US_URL).mock(return_value=_page([]))

        with pytest.raises(ValueError, match="order"):
            await _find(
                http_client, token_provider, instance_directory_cache, user_profiles_cache, **kwargs
            )

        assert not route.called


class TestFindWorkloadsStatus:
    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_lowercase_api_values_and_maps_british_cancelled(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(_US_URL).mock(return_value=_page([]))

        await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            status=["Failed", "Cancelled", " IN_PROGRESS ", "canceled"],
        )

        assert route.calls.last.request.url.params.get_list("status") == [
            "failed",
            "canceled",
            "in_progress",
        ]

    @pytest.mark.parametrize(("given", "sent"), [("Queued", "pending"), ("Running", "in_progress")])
    @pytest.mark.asyncio
    @respx.mock
    async def test_maps_the_job_statuses_to_workload_statuses(
        self,
        *,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
        given: str,
        sent: str,
    ) -> None:
        route = respx.get(_US_URL).mock(return_value=_page([]))

        await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            status=[given],
        )

        assert route.calls.last.request.url.params.get_list("status") == [sent]

    @pytest.mark.parametrize(
        ("filters", "noted"),
        [
            ({"status": ["failed"]}, True),
            ({"status": ["completed"], "mode": "batch"}, True),
            ({"status": ["failed"], "mode": "function"}, False),
            ({}, False),
        ],
    )
    @pytest.mark.asyncio
    @respx.mock
    async def test_a_status_filter_says_it_misses_the_jobs_inside_sessions(
        self,
        *,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
        filters: dict[str, Any],
        noted: bool,
    ) -> None:
        respx.get(_US_URL).mock(return_value=_page([]))

        result = await _find(
            http_client, token_provider, instance_directory_cache, user_profiles_cache, **filters
        )

        assert (STATUS_FILTER_NOTE in result["notes"]) is noted

    @pytest.mark.asyncio
    @respx.mock
    async def test_rejects_an_unknown_status_with_the_valid_values(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(_US_URL).mock(return_value=_page([]))

        with pytest.raises(ValueError, match="done") as exc_info:
            await _find(
                http_client,
                token_provider,
                instance_directory_cache,
                user_profiles_cache,
                status=["failed", "done"],
            )

        for valid in ("pending", "in_progress", "completed", "failed", "canceled"):
            assert valid in str(exc_info.value)
        assert not route.called


class TestFindWorkloadsUsageMetrics:
    @pytest.mark.asyncio
    @respx.mock
    async def test_names_the_qpu_metric_in_each_record(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        metric_id = "caffe3ca-729c-5750-8777-df63bbf8bfd9"
        batch = {
            **_workload("b1", "2026-11-06T02:32:01.114Z", _US_CRN_1),
            "mode": "batch",
            "status_reason": "session_closed_early",
            "usage": {
                "value": 0.216671,
                "unit": "resource_units",
                "details": [
                    {
                        "value": 0.216671,
                        "unit": "resource_units",
                        "metric": {"id": metric_id, "value": 13},
                    }
                ],
            },
        }
        respx.get(_US_URL).mock(return_value=_page([batch]))

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1],
        )

        metric = result["workloads"][0]["usage"]["details"][0]["metric"]
        assert metric == {"id": metric_id, "value": 13, "name": "quantum_200q"}


class TestFindWorkloadsAcrossRegions:
    @pytest.mark.asyncio
    @respx.mock
    async def test_region_all_sends_one_request_per_region_and_merges_newest_first(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(
                200,
                json={"resources": [{"crn": c} for c in (_US_CRN_1, _EU_CRN_1, _US_CRN_2)]},
            )
        )
        us_route = respx.get(_US_URL).mock(
            return_value=_page(
                [
                    _workload("u3", "2026-09-17T10:00:00.000Z", _US_CRN_1),
                    _workload("u2", "2025-07-01T00:00:00.000Z", _US_CRN_2),
                    _workload("u1", "2025-01-01T00:00:00.000Z", _US_CRN_1),
                ],
                total=40,
                next="us-cursor",
            )
        )
        eu_route = respx.get(_EU_URL).mock(
            return_value=_page([_workload("e1", "2025-06-30T12:00:00Z", _EU_CRN_1)])
        )

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            region="all",
            limit=3,
        )

        assert us_route.call_count == 1
        assert eu_route.call_count == 1
        assert us_route.calls.last.request.headers["Service-CRN"] == f"{_US_CRN_1},{_US_CRN_2}"
        assert eu_route.calls.last.request.headers["Service-CRN"] == _EU_CRN_1
        assert [w["id"] for w in result["workloads"]] == ["u3", "u2", "e1"]
        assert [w["instance_crn"] for w in result["workloads"]] == [_US_CRN_1, _US_CRN_2, _EU_CRN_1]
        assert result["total_count"] == 41
        assert result["limit"] == 3
        assert result["regions_queried"] == ["eu-de", "us-east"]
        assert result["failed_regions"] == []
        assert isinstance(result["next_cursor"], str)

    @pytest.mark.asyncio
    @respx.mock
    async def test_merges_oldest_first_for_order_asc(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(_US_URL).mock(
            return_value=_page([_workload("u1", "2025-01-01T00:00:00Z", _US_CRN_1)])
        )
        eu_route = respx.get(_EU_URL).mock(
            return_value=_page([_workload("e1", "2024-06-30T00:00:00Z", _EU_CRN_1)])
        )

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1, _EU_CRN_1],
            order="asc",
        )

        assert eu_route.calls.last.request.url.params["sort"] == "createdAt"
        assert [w["id"] for w in result["workloads"]] == ["e1", "u1"]
        assert result["next_cursor"] is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_groups_instance_crns_by_region(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        us_route = respx.get(_US_URL).mock(return_value=_page([]))
        eu_route = respx.get(_EU_URL).mock(return_value=_page([]))

        await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1, _EU_CRN_1, _US_CRN_2],
            status=["failed"],
        )

        assert us_route.calls.last.request.headers["Service-CRN"] == f"{_US_CRN_1},{_US_CRN_2}"
        assert eu_route.calls.last.request.headers["Service-CRN"] == _EU_CRN_1
        for route in (us_route, eu_route):
            assert route.calls.last.request.url.params["status"] == "failed"

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failing_region_is_reported_and_the_others_are_kept(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(_US_URL).mock(
            return_value=_page(
                [_workload("u1", "2025-01-01T00:00:00Z", _US_CRN_1)], total=5, next="us-cursor"
            )
        )
        eu_route = respx.get(_EU_URL).mock(return_value=httpx.Response(500, json={"error": "boom"}))

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1, _EU_CRN_1],
            limit=1,
        )

        assert [w["id"] for w in result["workloads"]] == ["u1"]
        assert result["total_count"] == 5
        assert result["regions_queried"] == ["eu-de", "us-east"]
        [failed] = result["failed_regions"]
        assert failed["region"] == "eu-de"
        assert failed["instance_crns"] == [_EU_CRN_1]
        assert failed["error"]["status"] == 500
        # The failed region is left out of the rest of the paging.
        us_route = respx.get(_US_URL).mock(return_value=_page([]))
        eu_route.mock(return_value=_page([]))
        eu_calls = eu_route.call_count
        await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1, _EU_CRN_1],
            limit=1,
            next=result["next_cursor"],
        )
        assert us_route.calls.last.request.url.params["next"] == "us-cursor"
        assert eu_route.call_count == eu_calls

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_single_region_failure_is_raised(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(_EU_URL).mock(return_value=httpx.Response(500, json={"error": "boom"}))

        with pytest.raises(ApiError) as exc_info:
            await _find(
                http_client,
                token_provider,
                instance_directory_cache,
                user_profiles_cache,
                instance_crns=[_EU_CRN_1],
            )

        assert exc_info.value.status == 500


class _FakeRegion:
    """One region's GET /v1/workloads: keyset-style cursors over a fixed list of workloads."""

    def __init__(self, workloads: list[dict[str, Any]]) -> None:
        self.workloads = workloads
        self.requests: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.requests.append(params)
        ordered = sorted(
            self.workloads, key=lambda w: w["created"], reverse=params["sort"] == "-createdAt"
        )
        start = int(params["next"].removeprefix("at-")) if "next" in params else 0
        end = start + int(params["limit"])
        return _page(
            ordered[start:end],
            total=len(ordered),
            next=f"at-{end}" if end < len(ordered) else None,
        )


class TestFindWorkloadsPaging:
    @staticmethod
    def _regions() -> tuple[_FakeRegion, _FakeRegion]:
        us = _FakeRegion(
            [
                _workload("u5", "2025-05-01T00:00:00Z", _US_CRN_1),
                _workload("u3", "2025-03-01T00:00:00Z", _US_CRN_1),
                _workload("u1", "2025-01-01T00:00:00Z", _US_CRN_1),
            ]
        )
        eu = _FakeRegion(
            [
                _workload("e4", "2025-04-01T00:00:00Z", _EU_CRN_1),
                _workload("e2", "2025-02-01T00:00:00Z", _EU_CRN_1),
            ]
        )
        return us, eu

    @pytest.mark.parametrize("order", ["desc", "asc"])
    @pytest.mark.asyncio
    @respx.mock
    async def test_pages_through_every_workload_once_in_the_global_order(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
        order: str,
    ) -> None:
        us, eu = self._regions()
        respx.get(_US_URL).mock(side_effect=us)
        respx.get(_EU_URL).mock(side_effect=eu)

        seen: list[str] = []
        cursor: str | None = None
        for _ in range(10):
            result = await _find(
                http_client,
                token_provider,
                instance_directory_cache,
                user_profiles_cache,
                instance_crns=[_US_CRN_1, _EU_CRN_1],
                limit=2,
                order=order,
                next=cursor,
            )
            seen.extend(w["id"] for w in result["workloads"])
            assert result["total_count"] == 5
            cursor = result["next_cursor"]
            if cursor is None:
                break

        expected = ["u5", "e4", "u3", "e2", "u1"]
        assert seen == (expected if order == "desc" else expected[::-1])

    @pytest.mark.asyncio
    @respx.mock
    async def test_an_exhausted_region_is_not_asked_again(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        us, eu = self._regions()
        respx.get(_US_URL).mock(side_effect=us)
        respx.get(_EU_URL).mock(side_effect=eu)
        kwargs: dict[str, Any] = {"instance_crns": [_US_CRN_1, _EU_CRN_1], "limit": 4}

        first = await _find(
            http_client, token_provider, instance_directory_cache, user_profiles_cache, **kwargs
        )
        second = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            next=first["next_cursor"],
            **kwargs,
        )

        assert [w["id"] for w in first["workloads"]] == ["u5", "e4", "u3", "e2"]
        assert [w["id"] for w in second["workloads"]] == ["u1"]
        assert len(eu.requests) == 1
        # The exhausted region still counts in total_count.
        assert second["total_count"] == 5
        assert second["next_cursor"] is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_short_region_page_stops_the_merge_where_order_is_unknown(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        # us-east answers one workload with more to come. Its next one may be newer than any
        # eu-de workload, so the page stops after it rather than guess.
        respx.get(_US_URL).mock(
            return_value=_page(
                [_workload("u9", "2025-09-01T00:00:00Z", _US_CRN_1)], total=9, next="at-1"
            )
        )
        respx.get(_EU_URL).mock(
            return_value=_page(
                [
                    _workload("e8", "2025-08-01T00:00:00Z", _EU_CRN_1),
                    _workload("e7", "2025-07-01T00:00:00Z", _EU_CRN_1),
                ]
            )
        )

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1, _EU_CRN_1],
            limit=3,
        )

        assert [w["id"] for w in result["workloads"]] == ["u9"]
        assert result["next_cursor"] is not None

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_workload_created_while_paging_is_not_returned_twice(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        us, eu = self._regions()
        respx.get(_US_URL).mock(side_effect=us)
        respx.get(_EU_URL).mock(side_effect=eu)
        kwargs: dict[str, Any] = {"instance_crns": [_US_CRN_1, _EU_CRN_1], "limit": 2}

        first = await _find(
            http_client, token_provider, instance_directory_cache, user_profiles_cache, **kwargs
        )
        us.workloads.append(_workload("u6", "2025-06-01T00:00:00Z", _US_CRN_1))
        second = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            next=first["next_cursor"],
            **kwargs,
        )

        assert [w["id"] for w in first["workloads"]] == ["u5", "e4"]
        assert [w["id"] for w in second["workloads"]] == ["u3", "e2"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_rejects_a_cursor_from_a_different_search(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        us, eu = self._regions()
        respx.get(_US_URL).mock(side_effect=us)
        respx.get(_EU_URL).mock(side_effect=eu)
        first = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1, _EU_CRN_1],
            limit=2,
        )

        with pytest.raises(ValueError, match="same filters"):
            await _find(
                http_client,
                token_provider,
                instance_directory_cache,
                user_profiles_cache,
                instance_crns=[_US_CRN_1, _EU_CRN_1],
                limit=2,
                status=["failed"],
                next=first["next_cursor"],
            )

    @pytest.mark.parametrize("cursor", ["cursor-123", "eyJ2IjogOX0", ""])
    @pytest.mark.asyncio
    @respx.mock
    async def test_rejects_a_cursor_it_did_not_make(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
        cursor: str,
    ) -> None:
        route = respx.get(_US_URL).mock(return_value=_page([]))

        with pytest.raises(ValueError, match="next_cursor"):
            await _find(
                http_client,
                token_provider,
                instance_directory_cache,
                user_profiles_cache,
                next=cursor,
            )

        assert not route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_page_that_was_all_returned_moves_on_to_the_next_api_page(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        # The first page returns 49 of us-east's first 50. A new workload then pushes the last one
        # returned to the end of us-east's (largest) page, so the next workload is on the API's
        # next page.
        us = _FakeRegion(
            [_workload(f"u{i:02}", f"2025-01-01T00:{i:02}:00Z", _US_CRN_1) for i in range(60)]
        )
        eu = _FakeRegion([_workload("e1", "2026-01-01T00:00:00Z", _EU_CRN_1)])
        respx.get(_US_URL).mock(side_effect=us)
        respx.get(_EU_URL).mock(side_effect=eu)
        kwargs: dict[str, Any] = {"instance_crns": [_US_CRN_1, _EU_CRN_1], "limit": 50}

        first = await _find(
            http_client, token_provider, instance_directory_cache, user_profiles_cache, **kwargs
        )
        us.workloads.append(_workload("u99", "2025-12-01T00:00:00Z", _US_CRN_1))
        second = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            next=first["next_cursor"],
            **kwargs,
        )

        first_ids = [w["id"] for w in first["workloads"]]
        second_ids = [w["id"] for w in second["workloads"]]
        assert first_ids[:2] == ["e1", "u59"]
        assert first_ids[-1] == "u11"
        assert second_ids == [f"u{i:02}" for i in range(10, -1, -1)]
        assert second["next_cursor"] is None


class _FakeCrnFilteringRegion:
    """GET /v1/workloads that returns only the workloads of the CRNs in Service-CRN, newest first."""

    def __init__(self, workloads: list[dict[str, Any]], fail_for: str | None = None) -> None:
        self.workloads = workloads
        self.fail_for = fail_for
        self.crn_counts: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        crns = set(request.headers["Service-CRN"].split(","))
        self.crn_counts.append(len(crns))
        if self.fail_for in crns:
            return httpx.Response(500, json={"errors": [{"message": "boom"}]})
        params = dict(request.url.params)
        ordered = sorted(
            (w for w in self.workloads if w["instance"] in crns),
            key=lambda w: w["created"],
            reverse=True,
        )
        start = int(params["next"].removeprefix("at-")) if "next" in params else 0
        end = start + int(params["limit"])
        return _page(
            ordered[start:end],
            total=len(ordered),
            next=f"at-{end}" if end < len(ordered) else None,
        )


class TestFindWorkloadsBatchesCrns:
    """A region with more than 100 instances is asked in batches of at most 100 CRNs."""

    @staticmethod
    def _crns(count: int) -> list[str]:
        return [
            f"crn:v1:bluemix:public:quantum-computing:us-east:a/1:i{n:03d}::" for n in range(count)
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_pages_through_every_batch_once_in_the_global_order(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        crns = self._crns(250)
        # One workload per batch-crossing instance, interleaved in time across the batches.
        picked = [crns[5], crns[150], crns[220], crns[60], crns[199]]
        workloads = [
            _workload(f"w{n}", f"2025-0{n + 1}-01T00:00:00Z", crn) for n, crn in enumerate(picked)
        ]
        fake = _FakeCrnFilteringRegion(workloads)
        respx.get(_US_URL).mock(side_effect=fake)

        seen: list[str] = []
        cursor: str | None = None
        for _ in range(10):
            result = await _find(
                http_client,
                token_provider,
                instance_directory_cache,
                user_profiles_cache,
                instance_crns=crns,
                limit=2,
                next=cursor,
            )
            seen.extend(w["id"] for w in result["workloads"])
            assert result["regions_queried"] == ["us-east"]
            assert result["total_count"] == 5
            cursor = result["next_cursor"]
            if cursor is None:
                break

        assert seen == ["w4", "w3", "w2", "w1", "w0"]
        assert max(fake.crn_counts) == 100
        assert sorted(fake.crn_counts[:3]) == [50, 100, 100]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_batch_is_reported_under_its_region(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        crns = self._crns(150)
        workloads = [_workload("w0", "2025-01-01T00:00:00Z", crns[5])]
        respx.get(_US_URL).mock(side_effect=_FakeCrnFilteringRegion(workloads, fail_for=crns[120]))

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=crns,
        )

        assert [w["id"] for w in result["workloads"]] == ["w0"]
        assert result["regions_queried"] == ["us-east"]
        assert len(result["failed_regions"]) == 1
        failure = result["failed_regions"][0]
        assert failure["region"] == "us-east"
        assert len(failure["instance_crns"]) == 50
        assert result["next_cursor"] is None


class _ShrinkingRegion(_FakeRegion):
    """A _FakeRegion whose workloads can leave it between pages, as jobs leave a status filter."""

    def drop(self, *ids: str) -> None:
        self.workloads = [w for w in self.workloads if w["id"] not in ids]


class TestFindWorkloadsCursorSafety:
    """A cursor never skips workloads, and is refused when its regions' instances changed."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_workloads_that_leave_the_filter_do_not_skip_the_next_ones(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        """The merge stops partway into us-east's page, so page 2 resumes inside that page."""
        us = _ShrinkingRegion(
            [_workload(f"w{n}", f"2025-0{n}-01T00:00:00Z", _US_CRN_1) for n in range(1, 6)]
        )
        eu = _FakeRegion([_workload("e6", "2025-06-01T00:00:00Z", _EU_CRN_1)])
        respx.get(_US_URL).mock(side_effect=us)
        respx.get(_EU_URL).mock(side_effect=eu)
        kwargs: dict[str, Any] = {
            "instance_crns": [_US_CRN_1, _EU_CRN_1],
            "status": ["pending"],
            "limit": 2,
        }

        first = await _find(
            http_client, token_provider, instance_directory_cache, user_profiles_cache, **kwargs
        )
        us.drop("w5", "w4")  # they started running, so they left status=pending
        second = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            next=first["next_cursor"],
            **kwargs,
        )

        assert [w["id"] for w in first["workloads"]] == ["e6", "w5"]
        assert [w["id"] for w in second["workloads"]] == ["w3", "w2"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_region_that_gained_an_instance_refuses_the_cursor(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            side_effect=[
                httpx.Response(200, json={"resources": [{"crn": _US_CRN_1}]}),
                httpx.Response(200, json={"resources": [{"crn": _US_CRN_1}, {"crn": _US_CRN_2}]}),
            ]
        )
        region = _FakeRegion(
            [_workload(f"w{n}", f"2025-0{n}-01T00:00:00Z", _US_CRN_1) for n in range(1, 4)]
        )
        respx.get(_US_URL).mock(side_effect=region)

        first = await _find(
            http_client,
            token_provider,
            TtlCache(ttl_seconds=300),
            user_profiles_cache,
            region="us-east",
            limit=1,
        )
        with pytest.raises(ValueError, match="instances in us-east changed since the first page"):
            await _find(
                http_client,
                token_provider,
                TtlCache(ttl_seconds=300),  # the 5-minute instance list was refreshed
                user_profiles_cache,
                region="us-east",
                limit=1,
                next=first["next_cursor"],
            )

    def test_a_region_whose_batches_were_renamed_refuses_the_cursor(self) -> None:
        from qiskit_ibm_runtime_mcp_server.domains.workloads import _check_streams, _crn_checksum

        states = {"us-east": {"c": "x", "s": 1, "l": "w1", "k": _crn_checksum([_US_CRN_1])}}
        streams = {"us-east#0": [_US_CRN_1], "us-east#1": [_US_CRN_2]}

        with pytest.raises(ValueError, match="us-east changed"):
            _check_streams(states, streams)
        _check_streams({"us-east": {"d": 1, "t": 3}}, streams)  # a finished stream is fine


class TestFindWorkloadsLimitAndRegions:
    @pytest.mark.asyncio
    async def test_a_limit_below_1_is_refused(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        with pytest.raises(ValueError, match="limit must be 1 to 50"):
            await _find(
                http_client, token_provider, instance_directory_cache, user_profiles_cache, limit=0
            )

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_limit_above_50_is_lowered_with_a_note(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(_US_URL).mock(return_value=_page([]))

        result = await _find(
            http_client, token_provider, instance_directory_cache, user_profiles_cache, limit=100
        )

        assert result["limit"] == 50
        assert route.calls.last.request.url.params["limit"] == "50"
        assert any("limit 100" in note for note in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_skipped_regions_are_left_out_with_a_note(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(_US_URL).mock(
            return_value=_page([_workload("u1", "2025-01-01T00:00:00Z", _US_CRN_1)])
        )
        eu_route = respx.get(_EU_URL).mock(return_value=_page([]))

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_US_CRN_1, _EU_CRN_1],
            skip_regions=frozenset({"eu-de"}),
        )

        assert not eu_route.called
        assert result["regions_queried"] == ["us-east"]
        assert result["failed_regions"] == []
        assert any("IBM_QUANTUM_MCP_SKIP_REGIONS" in n and "eu-de" in n for n in result["notes"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_only_skipped_regions_give_an_empty_result(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        eu_route = respx.get(_EU_URL).mock(return_value=_page([]))

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            instance_crns=[_EU_CRN_1],
            skip_regions=frozenset({"eu-de"}),
        )

        assert not eu_route.called
        assert result["workloads"] == []
        assert result["next_cursor"] is None
        assert len(result["notes"]) == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_region_with_no_instances_gives_an_empty_result_with_a_note(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": _US_CRN_1}]})
        )

        result = await _find(
            http_client,
            token_provider,
            instance_directory_cache,
            user_profiles_cache,
            region="eu_de",
        )

        assert result["workloads"] == []
        assert result["total_count"] == 0
        assert "'eu_de'" in result["notes"][0]
        assert "instance_list" in result["notes"][0]
