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
"""Tests for domains/backends.py: list_backends and the per-backend detail tools."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.backends import (
    _summarize_gate_calibrations,
    _without_instances_field,
    get_backend_configuration,
    get_backend_defaults,
    get_backend_properties,
    get_backend_status,
    list_backends,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, MissingInstanceError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_IBM_BOSTON_PROPERTIES_PATH = (
    Path(__file__).parent / "fixtures" / "ibm_boston_properties_trimmed.json"
)


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_RESOURCE_CONTROLLER_BASE_URL = "https://resource-controller.example.com"
_RESOURCE_ID = "resource-id-1"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
}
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
    provider.get_account_id.return_value = "account-1"
    provider.get_iam_id.return_value = "iam-id-1"
    return provider


@pytest.fixture
def instance_directory_cache() -> TtlCache[str, list[str]]:
    return TtlCache(ttl_seconds=300)


@pytest.fixture
def list_backends_cache() -> TtlCache[str, object]:
    return TtlCache(ttl_seconds=30)


class TestListBackendsResilience:
    """One slow, failing, or odd instance must not break the whole listing."""

    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
    _US2 = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::"
    _IN_CHE = "crn:v1:bluemix:public:quantum-computing:in-che:a/1:i3::"

    @staticmethod
    async def _list(
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
        crns: list[str],
    ) -> dict[str, object]:
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        other = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        return await list_backends(
            client,
            _DEFAULT_HEADERS,
            other,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            instance_crns=crns,
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_timeout_on_one_instance_is_reported_not_raised(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": [{"name": "ibm_a"}]})
        )
        respx.get("https://in-che.quantum.cloud.ibm.com/api/v1/backends").mock(
            side_effect=httpx.ReadTimeout("")
        )

        result = await self._list(
            http_client,
            token_provider,
            instance_directory_cache,
            list_backends_cache,
            [self._US, self._IN_CHE],
        )

        entries = {e["instance_crn"]: e for e in result["instances"]}  # type: ignore[attr-defined,index]
        assert entries[self._US]["devices"] == [{"name": "ibm_a"}]
        assert "devices" not in entries[self._IN_CHE]
        assert entries[self._IN_CHE]["region"] == "in-che"
        assert "ReadTimeout" in entries[self._IN_CHE]["error"]["message"]
        assert result["backends"] == {"ibm_a": [self._US]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_api_error_on_one_instance_is_reported_with_status(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )

        result = await self._list(
            http_client, token_provider, instance_directory_cache, list_backends_cache, [self._US]
        )

        (entry,) = result["instances"]  # type: ignore[misc]
        assert entry["error"]["status"] == 500
        assert entry["error"]["body"] == {"error": "boom"}
        assert result["backends"] == {}

    @pytest.mark.asyncio
    @respx.mock
    async def test_null_devices_become_an_empty_list(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": None})
        )

        result = await self._list(
            http_client, token_provider, instance_directory_cache, list_backends_cache, [self._US]
        )

        assert result["instances"] == [
            {"instance_crn": self._US, "region": "us-east", "devices": []}
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_drops_per_device_instances_and_builds_backend_index(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        def reply(request: httpx.Request) -> httpx.Response:
            crn = request.headers["Service-CRN"]
            devices = [{"name": "ibm_a", "instances": [crn]}]
            if crn == self._US2:
                devices.append({"name": "ibm_b", "instances": [crn]})
            return httpx.Response(200, json={"devices": devices})

        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(side_effect=reply)

        result = await self._list(
            http_client,
            token_provider,
            instance_directory_cache,
            list_backends_cache,
            [self._US, self._US2],
        )

        assert result["instances"] == [
            {"instance_crn": self._US, "region": "us-east", "devices": [{"name": "ibm_a"}]},
            {
                "instance_crn": self._US2,
                "region": "us-east",
                "devices": [{"name": "ibm_a"}, {"name": "ibm_b"}],
            },
        ]
        assert result["backends"] == {"ibm_a": [self._US, self._US2], "ibm_b": [self._US2]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_does_not_mutate_cached_response(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(
                200, json={"devices": [{"name": "ibm_a", "instances": [self._US]}]}
            )
        )
        args = (http_client, token_provider, instance_directory_cache, list_backends_cache)

        first = await self._list(*args, [self._US])
        second = await self._list(*args, [self._US])

        assert route.call_count == 1  # second call served from the 30 second cache
        assert first == second
        assert second["instances"][0]["devices"] == [{"name": "ibm_a"}]  # type: ignore[index]


class TestListBackendsSkipAndDeadline:
    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
    _IN_CHE = "crn:v1:bluemix:public:quantum-computing:in-che:a/1:i3::"

    @staticmethod
    async def _list(
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        crns: list[str],
        *,
        skip: frozenset[str] = frozenset(),
        timeout: float = 20.0,
    ) -> dict[str, object]:
        client = RuntimeClient(
            http_client,
            token_provider,
            _RUNTIME_BASE_URL,
            _DEFAULT_HEADERS,
            skip_regions=skip,
            timeout_seconds=timeout,
        )
        other = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        return await list_backends(
            client,
            _DEFAULT_HEADERS,
            other,
            _RESOURCE_ID,
            TtlCache(ttl_seconds=300),
            other,
            token_provider,
            TtlCache(ttl_seconds=30),
            view="instances",
            instance_crns=crns,
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_skipped_region_is_not_queried_and_says_so(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": [{"name": "ibm_a"}]})
        )
        in_che_route = respx.get("https://in-che.quantum.cloud.ibm.com/api/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )

        result = await self._list(
            http_client, token_provider, [self._US, self._IN_CHE], skip=frozenset({"in-che"})
        )

        assert not in_che_route.called
        entries = {e["instance_crn"]: e for e in result["instances"]}  # type: ignore[attr-defined,index]
        assert entries[self._IN_CHE]["error"]["body"]["error"] == "region_skipped"
        assert entries[self._US]["devices"] == [{"name": "ibm_a"}]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_hanging_instance_is_cut_off_at_the_deadline(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        async def hang(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(5)
            return httpx.Response(200, json={"devices": []})

        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(side_effect=hang)

        started = time.monotonic()
        result = await self._list(http_client, token_provider, [self._US], timeout=0.05)

        assert time.monotonic() - started < 2
        (entry,) = result["instances"]  # type: ignore[misc]
        assert "devices" not in entry
        assert "no response within" in entry["error"]["message"]


class TestListBackends:
    @pytest.mark.asyncio
    @respx.mock
    async def test_queries_each_explicit_instance_crn_and_tags_results(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        us_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": ["ibm_us"]})
        )
        eu_route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": ["ibm_eu"]})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        us_crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"
        eu_crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i2::"
        result = await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            instance_crns=[us_crn, eu_crn],
        )

        assert us_route.called
        assert eu_route.called
        assert result == {
            "instances": [
                {"instance_crn": us_crn, "region": "us-east", "devices": ["ibm_us"]},
                {"instance_crn": eu_crn, "region": "eu-de", "devices": ["ibm_eu"]},
            ],
            "backends": {"ibm_us": [us_crn], "ibm_eu": [eu_crn]},
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_no_fields_param(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"

        await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            instance_crns=[crn],
        )

        sent_params = route.calls.last.request.url.params
        assert "fields" not in sent_params

    @pytest.mark.asyncio
    @respx.mock
    async def test_resolves_region_to_instance_crns(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        eu_crns = [
            "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:eu1::",
            "crn:v1:bluemix:public:quantum-computing:us-east:a/1:us1::",
        ]
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": crn} for crn in eu_crns]})
        )
        regional_route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        default_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            region="eu-de",
        )

        assert regional_route.called
        assert not default_route.called
        assert len(result["instances"]) == 1
        assert result["instances"][0]["instance_crn"] == eu_crns[0]

    @pytest.mark.asyncio
    @respx.mock
    async def test_discovers_every_instance_in_the_account_when_region_and_crns_omitted(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        all_crns = [
            "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::",
            "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i2::",
        ]
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": crn} for crn in all_crns]})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
        )

        assert {entry["instance_crn"] for entry in result["instances"]} == set(all_crns)

    @pytest.mark.asyncio
    @respx.mock
    async def test_region_all_discovers_every_instance_in_the_account(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        all_crns = ["crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"]
        respx.get(f"{_RESOURCE_CONTROLLER_BASE_URL}/v2/resource_instances").mock(
            return_value=httpx.Response(200, json={"resources": [{"crn": crn} for crn in all_crns]})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            region="all",
        )

        assert {entry["instance_crn"] for entry in result["instances"]} == set(all_crns)

    @pytest.mark.asyncio
    @respx.mock
    async def test_caches_identical_crn_and_search_combination_instead_of_refetching(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"

        await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            instance_crns=[crn],
        )
        await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            instance_crns=[crn],
        )

        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_cache_hit_never_triggers_access_check_even_after_a_prior_403(
        self,
        http_client: httpx.AsyncClient,
        token_provider: AsyncMock,
        instance_directory_cache: TtlCache[str, list[str]],
        list_backends_cache: TtlCache[str, object],
    ) -> None:
        """A cache hit means the loader (the actual fetch) never runs, so there is no error
        for with_access_check_on_auth_error to react to - verified here by pre-seeding the
        cache directly (skipping any real HTTP call) and confirming the policy endpoint is
        never touched.
        """
        policy_route = respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(200, json={"policies": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        resource_controller_client = RuntimeClient(
            http_client, token_provider, _RESOURCE_CONTROLLER_BASE_URL, _PLACEHOLDER_HEADERS
        )
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i1::"

        cache_key = json.dumps([crn])

        async def _preloaded() -> dict[str, object]:
            return {"devices": ["cached"]}

        await list_backends_cache.get(cache_key, _preloaded)

        result = await list_backends(
            client,
            _DEFAULT_HEADERS,
            resource_controller_client,
            _RESOURCE_ID,
            instance_directory_cache,
            policy_client,
            token_provider,
            list_backends_cache,
            view="instances",
            instance_crns=[crn],
        )

        assert result["instances"] == [
            {"instance_crn": crn, "region": "us-east", "devices": ["cached"]}
        ]
        assert not policy_route.called


class TestGetBackendProperties:
    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_updated_before_and_calibration_id(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties").mock(
            return_value=httpx.Response(200, json={"backend_name": "ibm_test"})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_properties(
            client,
            policy_client,
            token_provider,
            id="ibm_test",
            updated_before="2024-01-01T00:00:00Z",
            calibration_id="cal-1",
            view="raw",
        )

        assert result == {
            "backend_name": "ibm_test",
            "calibration_summary": {"by_gate_type": {}},
        }
        sent_params = route.calls.last.request.url.params
        assert sent_params["updated_before"] == "2024-01-01T00:00:00Z"
        assert sent_params["calibration_id"] == "cal-1"

    @pytest.mark.asyncio
    @respx.mock
    async def test_omits_unset_search_params(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties").mock(
            return_value=httpx.Response(200, json={})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        await get_backend_properties(client, policy_client, token_provider, id="ibm_test")

        sent_params = route.calls.last.request.url.params
        assert "updated_before" not in sent_params
        assert "calibration_id" not in sent_params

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

        with pytest.raises(MissingInstanceError):
            await get_backend_properties(client, policy_client, token_provider, id="ibm_test")

    @pytest.mark.asyncio
    @respx.mock
    async def test_403_attaches_access_check_to_error_body(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties").mock(
            return_value=httpx.Response(403, json={"message": "not allowed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [
                        {"roles": [{"actions": [{"id": "quantum-computing.device.read"}]}]}
                    ]
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        with pytest.raises(ApiError) as exc_info:
            await get_backend_properties(client, policy_client, token_provider, id="ibm_test")

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.device.read",
            "allowed": True,
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_calibration_summary_groups_by_gate_type_with_avg_min_max(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties").mock(
            return_value=httpx.Response(
                200,
                json={
                    "backend_name": "ibm_test",
                    "gates": [
                        {
                            "gate": "cx",
                            "qubits": [0, 1],
                            "parameters": [
                                {"name": "gate_error", "value": 0.01, "unit": ""},
                                {"name": "gate_length", "value": 300.0, "unit": "ns"},
                            ],
                        },
                        {
                            "gate": "cx",
                            "qubits": [1, 2],
                            "parameters": [
                                {"name": "gate_error", "value": 0.03, "unit": ""},
                                {"name": "gate_length", "value": 500.0, "unit": "ns"},
                            ],
                        },
                        {
                            "gate": "sx",
                            "qubits": [0],
                            "parameters": [
                                {"name": "gate_error", "value": 0.002, "unit": ""},
                                {"name": "gate_length", "value": 50.0, "unit": "ns"},
                            ],
                        },
                        {
                            "gate": "rz",
                            "qubits": [0],
                            "parameters": [{"name": "gate_error", "value": 0.0, "unit": ""}],
                        },
                    ],
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_properties(client, policy_client, token_provider, id="ibm_test")

        by_gate_type = result["calibration_summary"]["by_gate_type"]
        assert by_gate_type["cx"] == {
            "count": 2,
            "pair_count": 2,
            "avg_gate_error": 0.02,
            "min_gate_error": 0.01,
            "max_gate_error": 0.03,
            "avg_gate_length_ns": 400.0,
            "min_gate_length_ns": 300.0,
            "max_gate_length_ns": 500.0,
        }
        assert by_gate_type["sx"] == {
            "count": 1,
            "avg_gate_error": 0.002,
            "min_gate_error": 0.002,
            "max_gate_error": 0.002,
            "avg_gate_length_ns": 50.0,
            "min_gate_length_ns": 50.0,
            "max_gate_length_ns": 50.0,
        }
        # rz has gate_error but no gate_length. The error stats are present, and the length stats
        # are absent, not zero.
        assert by_gate_type["rz"] == {
            "count": 1,
            "avg_gate_error": 0.0,
            "min_gate_error": 0.0,
            "max_gate_error": 0.0,
        }
        assert "avg_gate_length_ns" not in by_gate_type["rz"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_calibration_summary_preserves_raw_fields(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties").mock(
            return_value=httpx.Response(
                200,
                json={
                    "backend_name": "ibm_test",
                    "backend_version": "1.0.0",
                    "qubits": [[{"name": "T1", "value": 100.0, "unit": "us"}]],
                    "gates": [
                        {
                            "gate": "x",
                            "qubits": [0],
                            "parameters": [{"name": "gate_error", "value": 0.001, "unit": ""}],
                        }
                    ],
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_properties(
            client, policy_client, token_provider, id="ibm_test", view="raw"
        )

        assert result["backend_name"] == "ibm_test"
        assert result["backend_version"] == "1.0.0"
        assert result["qubits"] == [[{"name": "T1", "value": 100.0, "unit": "us"}]]
        assert result["gates"] == [
            {
                "gate": "x",
                "qubits": [0],
                "parameters": [{"name": "gate_error", "value": 0.001, "unit": ""}],
            }
        ]
        assert "x" in result["calibration_summary"]["by_gate_type"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_calibration_summary_is_empty_dict_when_no_gates(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties").mock(
            return_value=httpx.Response(200, json={"backend_name": "ibm_test", "gates": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_properties(client, policy_client, token_provider, id="ibm_test")

        assert result["calibration_summary"] == {"by_gate_type": {}}


class TestSummarizeGateCalibrations:
    def test_skips_entries_missing_a_gate_type(self) -> None:
        gates = [
            {"qubits": [0], "parameters": [{"name": "gate_error", "value": 0.01}]},
            {
                "gate": "x",
                "qubits": [0],
                "parameters": [{"name": "gate_error", "value": 0.02}],
            },
        ]

        summary = _summarize_gate_calibrations(gates)

        assert list(summary.keys()) == ["x"]
        assert summary["x"]["count"] == 1

    def test_skips_parameters_with_a_null_value(self) -> None:
        gates = [
            {
                "gate": "cx",
                "qubits": [0, 1],
                "parameters": [
                    {"name": "gate_error", "value": None},
                    {"name": "gate_length", "value": 200.0, "unit": "ns"},
                ],
            }
        ]

        summary = _summarize_gate_calibrations(gates)

        assert "avg_gate_error" not in summary["cx"]
        assert summary["cx"]["avg_gate_length_ns"] == 200.0

    def test_converts_gate_length_to_ns_from_its_unit(self) -> None:
        gates = [
            {"gate": "cx", "parameters": [{"name": "gate_length", "value": 0.5, "unit": "us"}]},
            {"gate": "cx", "parameters": [{"name": "gate_length", "value": 0.3, "unit": "µs"}]},
            {"gate": "sx", "parameters": [{"name": "gate_length", "value": 3.6e-8, "unit": "s"}]},
            {"gate": "x", "parameters": [{"name": "gate_length", "value": 36.0, "unit": "ns"}]},
        ]

        summary = _summarize_gate_calibrations(gates)

        assert summary["cx"]["min_gate_length_ns"] == pytest.approx(300.0)
        assert summary["cx"]["max_gate_length_ns"] == pytest.approx(500.0)
        assert summary["sx"]["avg_gate_length_ns"] == pytest.approx(36.0)
        assert summary["x"]["avg_gate_length_ns"] == 36.0

    def test_skips_gate_length_with_a_missing_or_unknown_unit(self) -> None:
        gates = [
            {
                "gate": "cx",
                "parameters": [
                    {"name": "gate_error", "value": 0.01, "unit": ""},
                    {"name": "gate_length", "value": 300.0},
                ],
            },
            {"gate": "cx", "parameters": [{"name": "gate_length", "value": 1.0, "unit": "dt"}]},
            {"gate": "cx", "parameters": [{"name": "gate_length", "value": 400.0, "unit": "ns"}]},
        ]

        summary = _summarize_gate_calibrations(gates)

        assert summary["cx"]["count"] == 3
        assert summary["cx"]["avg_gate_error"] == 0.01
        assert summary["cx"]["min_gate_length_ns"] == 400.0
        assert summary["cx"]["max_gate_length_ns"] == 400.0

    def test_omits_length_stats_when_no_gate_length_has_a_known_unit(self) -> None:
        gates = [{"gate": "rz", "parameters": [{"name": "gate_length", "value": 0.0, "unit": ""}]}]

        summary = _summarize_gate_calibrations(gates)

        assert summary["rz"] == {"count": 1}

    def test_leaves_broken_gates_out_of_error_stats_and_counts_them(self) -> None:
        gates = [
            {
                "gate": "sx",
                "parameters": [
                    {"name": "gate_error", "value": 0.001, "unit": ""},
                    {"name": "gate_length", "value": 32.0, "unit": "ns"},
                ],
            },
            {
                "gate": "sx",
                "parameters": [
                    {"name": "gate_error", "value": 1, "unit": ""},
                    {"name": "gate_length", "value": 40.0, "unit": "ns"},
                ],
            },
            {"gate": "sx", "parameters": [{"name": "gate_error", "value": 1.5, "unit": ""}]},
        ]

        summary = _summarize_gate_calibrations(gates)

        assert summary["sx"] == {
            "count": 3,
            "broken_count": 2,
            "avg_gate_error": 0.001,
            "min_gate_error": 0.001,
            "max_gate_error": 0.001,
            "avg_gate_length_ns": 36.0,
            "min_gate_length_ns": 32.0,
            "max_gate_length_ns": 40.0,
        }

    def test_omits_error_stats_when_every_gate_of_a_type_is_broken(self) -> None:
        gates = [{"gate": "cz", "parameters": [{"name": "gate_error", "value": 1, "unit": ""}]}]

        summary = _summarize_gate_calibrations(gates)

        assert summary["cz"] == {"count": 1, "broken_count": 1}

    def test_summarizes_a_real_backend_properties_response(self) -> None:
        # Trimmed from a production ibm_boston response on 2026-10-01. Qubits 104 and 146, and
        # the pair (84, 85), have gate_error 1 on some gates.
        properties = json.loads(_IBM_BOSTON_PROPERTIES_PATH.read_text())

        summary = _summarize_gate_calibrations(properties["gates"])

        assert set(summary) == {"rz", "sx", "cz", "rzz", "measure", "reset"}
        assert summary["sx"]["count"] == 6
        assert summary["sx"]["broken_count"] == 2
        assert summary["sx"]["avg_gate_error"] == pytest.approx(0.002571175129129963)
        assert summary["sx"]["max_gate_error"] == pytest.approx(0.009857513974093455)
        assert summary["sx"]["avg_gate_length_ns"] == 32.0
        assert summary["rzz"]["broken_count"] == 2
        assert summary["rzz"]["max_gate_error"] == pytest.approx(0.0009068944044248461)
        assert "broken_count" not in summary["cz"]
        assert summary["cz"]["max_gate_error"] == pytest.approx(0.10857843909444709)
        # rz is a virtual gate. Its error and length are real zeros, not missing values.
        assert summary["rz"]["avg_gate_error"] == 0.0
        assert summary["rz"]["avg_gate_length_ns"] == 0.0
        # reset has no gate_error, so the error stats are absent.
        assert summary["reset"] == {
            "count": 6,
            "avg_gate_length_ns": 2212.0,
            "min_gate_length_ns": 2212.0,
            "max_gate_length_ns": 2212.0,
        }
        assert summary["measure"]["avg_gate_error"] == pytest.approx(0.083984375)

    def test_empty_gates_list_returns_empty_summary(self) -> None:
        assert _summarize_gate_calibrations([]) == {}


class TestGetBackendConfiguration:
    @pytest.mark.asyncio
    @respx.mock
    async def test_forwards_calibration_id_but_never_updated_before(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/configuration").mock(
            return_value=httpx.Response(200, json={"n_qubits": 27})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_configuration(
            client, policy_client, token_provider, id="ibm_test", calibration_id="cal-1"
        )

        assert result == {"n_qubits": 27}
        sent_params = route.calls.last.request.url.params
        assert sent_params["calibration_id"] == "cal-1"
        assert "updated_before" not in sent_params

    @pytest.mark.asyncio
    @respx.mock
    async def test_omits_calibration_id_when_unset(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/configuration").mock(
            return_value=httpx.Response(200, json={})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        await get_backend_configuration(client, policy_client, token_provider, id="ibm_test")

        sent_params = route.calls.last.request.url.params
        assert "calibration_id" not in sent_params


class TestGetBackendStatus:
    @pytest.mark.asyncio
    @respx.mock
    async def test_renames_length_queue_to_queue_length_as_in_backend_list(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/status").mock(
            return_value=httpx.Response(
                200,
                json={
                    "state": True,
                    "status": "active",
                    "message": "available",
                    "length_queue": 7,
                    "backend_version": "",
                },
            )
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_status(client, policy_client, token_provider, id="ibm_test")

        assert result == {
            "state": True,
            "status": "active",
            "message": "available",
            "queue_length": 7,
            "backend_version": "",
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_status_response(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/status").mock(
            return_value=httpx.Response(200, json={"state": "online"})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_status(client, policy_client, token_provider, id="ibm_test")

        assert result == {"state": "online"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_uses_instance_crn_override(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(
            "https://eu-de.quantum.cloud.ibm.com/api/v1/backends/ibm_test/status"
        ).mock(return_value=httpx.Response(200, json={"state": "online"}))
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )
        crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i1::"

        await get_backend_status(
            client, policy_client, token_provider, id="ibm_test", instance_crn=crn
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

        with pytest.raises(MissingInstanceError):
            await get_backend_status(client, policy_client, token_provider, id="ibm_test")


class TestGetBackendDefaults:
    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_defaults_response(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/defaults").mock(
            return_value=httpx.Response(200, json={"qubit_freq_est": [1.0, 2.0]})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        result = await get_backend_defaults(client, policy_client, token_provider, id="ibm_test")

        assert result == {"qubit_freq_est": [1.0, 2.0]}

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

        with pytest.raises(MissingInstanceError):
            await get_backend_defaults(client, policy_client, token_provider, id="ibm_test")

    @pytest.mark.asyncio
    @respx.mock
    async def test_non_auth_error_propagates_without_access_check(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/defaults").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )
        policy_route = respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(200, json={"policies": []})
        )
        client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
        policy_client = RuntimeClient(
            http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
        )

        with pytest.raises(ApiError) as exc_info:
            await get_backend_defaults(client, policy_client, token_provider, id="ibm_test")

        assert exc_info.value.status == 500
        assert not policy_route.called


def _metrics(readout: float, best: float, median: float) -> dict[str, object]:
    return {
        "two_q_error_best": {"gate": "cz", "qubits": [0, 1], "unit": "", "value": best},
        "two_q_error_median": {"unit": "", "value": median},
        "readout_error_median": {"unit": "", "value": readout},
    }


class TestPlaceholderMetrics:
    def test_measured_metrics_are_not_flagged(self) -> None:
        device = {"name": "ibm_a", "performance_metrics": _metrics(0.0134, 0.0015, 0.0048)}

        assert _without_instances_field(device) == device

    def test_a_zero_readout_median_is_flagged(self) -> None:
        device = {"name": "dev", "performance_metrics": _metrics(0, 0.0015, 0.0048)}

        copied = _without_instances_field(device)

        assert copied["placeholder_metrics"] is True
        assert "placeholders" in copied["metrics_note"]
        assert "placeholder_metrics" not in device

    def test_a_best_error_equal_to_the_median_is_flagged(self) -> None:
        device = {"name": "dev", "performance_metrics": _metrics(0.02, 0.006666667, 0.006666667)}

        assert _without_instances_field(device)["placeholder_metrics"] is True

    def test_missing_metrics_are_not_flagged(self) -> None:
        assert "placeholder_metrics" not in _without_instances_field({"name": "dev"})
        partial = {"name": "dev", "performance_metrics": {"two_q_error_median": {"value": 0.01}}}
        assert "placeholder_metrics" not in _without_instances_field(partial)
