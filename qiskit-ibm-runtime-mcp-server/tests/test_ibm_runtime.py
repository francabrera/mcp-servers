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
"""Tests for ibm_runtime.py: region routing, header building, and the Runtime HTTP client."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    ApiError,
    MissingInstanceError,
    RequestTimeoutError,
    RuntimeClient,
    SkippedRegionError,
    build_default_headers,
    region_base_url,
    region_from_crn,
    with_instance_override,
)
from qiskit_ibm_runtime_mcp_server.utils import package_version


_DEFAULT_BASE_URL = "https://quantum.cloud.ibm.com/api"


class TestRegionFromCrn:
    def test_extracts_region_segment(self) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/acct:instance::"
        assert region_from_crn(crn) == "eu-de"

    def test_default_region(self) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/acct:instance::"
        assert region_from_crn(crn) == "us-east"

    def test_malformed_crn_returns_none(self) -> None:
        assert region_from_crn("not-a-crn") is None


class TestRegionBaseUrl:
    def test_default_region_returns_unchanged_url(self) -> None:
        assert region_base_url("us-east", _DEFAULT_BASE_URL) == _DEFAULT_BASE_URL

    def test_other_region_prefixes_hostname(self) -> None:
        assert (
            region_base_url("eu-de", _DEFAULT_BASE_URL) == "https://eu-de.quantum.cloud.ibm.com/api"
        )

    def test_strips_trailing_slash(self) -> None:
        assert region_base_url("eu-de", "https://quantum.cloud.ibm.com/") == (
            "https://eu-de.quantum.cloud.ibm.com"
        )


class TestBuildDefaultHeaders:
    def test_no_crn_omits_service_crn_header(self) -> None:
        headers = build_default_headers(None, None)
        assert "Service-CRN" not in headers
        assert headers["IBM-API-Version"] == "2026-04-15"

    def test_crn_included_when_set(self) -> None:
        headers = build_default_headers("crn:v1:...", "2025-01-01")
        assert headers["Service-CRN"] == "crn:v1:..."
        assert headers["IBM-API-Version"] == "2025-01-01"

    def test_includes_client_application_header(self) -> None:
        headers = build_default_headers(None, None)
        assert (
            headers["X-Qx-Client-Application"]
            == f"qiskit-version-2/qiskit-ibm-runtime-mcp-server-{package_version()}/qiskit"
        )

    def test_usage_data_opt_out_omits_the_client_application_header(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("USAGE_DATA_OPT_OUT", "True")
        assert "X-Qx-Client-Application" not in build_default_headers(None, None)


class TestWithInstanceOverride:
    def test_no_override_no_default_raises_missing_instance(self) -> None:
        with pytest.raises(MissingInstanceError):
            with_instance_override({}, None, _DEFAULT_BASE_URL)

    def test_no_override_uses_default_headers(self) -> None:
        defaults = {"Service-CRN": "crn:v1:...", "IBM-API-Version": "2026-04-15"}
        headers, base_url = with_instance_override(defaults, None, _DEFAULT_BASE_URL)
        assert headers == defaults
        assert base_url == _DEFAULT_BASE_URL

    def test_override_replaces_service_crn_and_routes_region(self) -> None:
        defaults = {
            "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/x::",
            "IBM-API-Version": "2026-04-15",
        }
        override_crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/y::"

        headers, base_url = with_instance_override(defaults, override_crn, _DEFAULT_BASE_URL)

        assert headers["Service-CRN"] == override_crn
        assert headers["IBM-API-Version"] == "2026-04-15"
        assert base_url == "https://eu-de.quantum.cloud.ibm.com/api"

    def test_override_with_unresolvable_region_keeps_default_base_url(self) -> None:
        headers, base_url = with_instance_override({}, "not-a-crn", _DEFAULT_BASE_URL)
        assert headers["Service-CRN"] == "not-a-crn"
        assert base_url == _DEFAULT_BASE_URL


class TestMissingInstanceError:
    def test_is_an_api_error_with_400_status(self) -> None:
        error = MissingInstanceError()
        assert isinstance(error, ApiError)
        assert error.status == 400
        assert error.status_text == "Missing instance"
        assert error.body["error"] == "missing_instance"
        assert "not an authentication failure" in error.body["message"]


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_token.return_value = "tok-123"
    return provider


class TestRuntimeClient:
    @pytest.mark.asyncio
    @respx.mock
    async def test_request_injects_bearer_token_and_default_headers(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_DEFAULT_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"backends": []})
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _DEFAULT_BASE_URL,
            {"Service-CRN": "crn:v1:...", "IBM-API-Version": "2026-04-15"},
        )

        result = await client.request("GET", "/v1/backends")

        assert result == {"backends": []}
        sent_headers = route.calls.last.request.headers
        assert sent_headers["Authorization"] == "Bearer tok-123"
        assert sent_headers["Service-CRN"] == "crn:v1:..."
        assert sent_headers["IBM-API-Version"] == "2026-04-15"

    @pytest.mark.asyncio
    @respx.mock
    async def test_request_without_instance_raises_missing_instance(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {})

        with pytest.raises(MissingInstanceError):
            await client.request("GET", "/v1/backends")

    @pytest.mark.asyncio
    @respx.mock
    async def test_request_routes_to_instance_region(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/backends").mock(
            return_value=httpx.Response(200, json={"backends": []})
        )
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {})

        await client.request(
            "GET",
            "/v1/backends",
            instance_crn="crn:v1:bluemix:public:quantum-computing:eu-de:a/x::",
        )

        assert route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_request_retries_once_with_fresh_token_on_401(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        token_provider.get_token.side_effect = ["tok-old", "tok-new"]
        route = respx.get(f"{_DEFAULT_BASE_URL}/v1/backends").mock(
            side_effect=[
                httpx.Response(401, json={"error": "expired"}),
                httpx.Response(200, json={"backends": []}),
            ]
        )
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": "x"})

        result = await client.request("GET", "/v1/backends")

        assert result == {"backends": []}
        assert route.call_count == 2
        assert route.calls[0].request.headers["Authorization"] == "Bearer tok-old"
        assert route.calls[1].request.headers["Authorization"] == "Bearer tok-new"
        assert token_provider.get_token.call_args_list[1].kwargs == {"rejected_token": "tok-old"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_request_raises_if_401_persists_after_retry(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_DEFAULT_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(401, json={"error": "unauthorized"})
        )
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": "x"})

        with pytest.raises(ApiError) as exc_info:
            await client.request("GET", "/v1/backends")

        assert exc_info.value.status == 401
        assert route.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_request_does_not_retry_on_403(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_DEFAULT_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(403, json={"error": "forbidden"})
        )
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": "x"})

        with pytest.raises(ApiError):
            await client.request("GET", "/v1/backends")

        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_request_raises_api_error_on_failure_status(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_DEFAULT_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(403, json={"error": "forbidden"})
        )
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": "x"})

        with pytest.raises(ApiError) as exc_info:
            await client.request("GET", "/v1/backends")

        assert exc_info.value.status == 403
        assert exc_info.value.body == {"error": "forbidden"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_request_returns_raw_text_for_non_json_response(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_DEFAULT_BASE_URL}/v1/plain").mock(
            return_value=httpx.Response(
                200, text="plain text", headers={"content-type": "text/plain"}
            )
        )
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": "x"})

        result = await client.request("GET", "/v1/plain")

        assert result == "plain text"


class TestSkipRegions:
    _IN_CHE = "crn:v1:bluemix:public:quantum-computing:in-che:a/1:i1::"
    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::"

    def test_exposes_the_skipped_regions(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        client = RuntimeClient(
            http_client, token_provider, _DEFAULT_BASE_URL, {}, skip_regions=frozenset({"in-che"})
        )

        assert client.skip_regions == frozenset({"in-che"})

    @pytest.mark.asyncio
    @respx.mock
    async def test_skipped_region_sends_no_request_and_fetches_no_token(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.route().mock(return_value=httpx.Response(200, json={}))
        client = RuntimeClient(
            http_client, token_provider, _DEFAULT_BASE_URL, {}, skip_regions=frozenset({"in-che"})
        )

        with pytest.raises(SkippedRegionError) as exc_info:
            await client.request("GET", "/v1/backends", instance_crn=self._IN_CHE)

        assert exc_info.value.body["error"] == "region_skipped"
        assert "IBM_QUANTUM_MCP_SKIP_REGIONS" in exc_info.value.body["message"]
        assert not route.called
        token_provider.get_token.assert_not_called()

    @pytest.mark.asyncio
    @respx.mock
    async def test_other_regions_and_default_crn_are_unaffected(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get(f"{_DEFAULT_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        client = RuntimeClient(
            http_client,
            token_provider,
            _DEFAULT_BASE_URL,
            {"Service-CRN": self._US},
            skip_regions=frozenset({"in-che"}),
        )

        assert await client.request("GET", "/v1/backends") == {"ok": True}
        assert await client.request("GET", "/v1/backends", instance_crn=self._US) == {"ok": True}
        assert route.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_default_service_crn_in_a_skipped_region_is_skipped_too(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        client = RuntimeClient(
            http_client,
            token_provider,
            _DEFAULT_BASE_URL,
            {"Service-CRN": self._IN_CHE},
            skip_regions=frozenset({"in-che"}),
        )

        with pytest.raises(SkippedRegionError):
            await client.request("GET", "/v1/backends")


class TestRegionRouting:
    """``region=`` sends an account-scoped call to one region's host, without an instance."""

    _US = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:i2::"
    _EU = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:i3::"

    @pytest.mark.asyncio
    @respx.mock
    async def test_region_selects_the_regional_host(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/analytics/usage").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {})

        result = await client.request(
            "GET", "/v1/analytics/usage", require_instance=False, region="eu-de"
        )

        assert result == {"ok": True}
        assert route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_drops_a_default_service_crn_from_another_region(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        eu = respx.get("https://eu-de.quantum.cloud.ibm.com/api/v1/x").mock(
            return_value=httpx.Response(200, json={})
        )
        us = respx.get(f"{_DEFAULT_BASE_URL}/v1/x").mock(return_value=httpx.Response(200, json={}))
        client = RuntimeClient(
            http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": self._US}
        )

        await client.request("GET", "/v1/x", require_instance=False, region="eu-de")
        await client.request("GET", "/v1/x", require_instance=False, region="us-east")

        assert "Service-CRN" not in eu.calls.last.request.headers
        assert us.calls.last.request.headers["Service-CRN"] == self._US

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_skipped_region_sends_no_request(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        route = respx.route().mock(return_value=httpx.Response(200, json={}))
        client = RuntimeClient(
            http_client, token_provider, _DEFAULT_BASE_URL, {}, skip_regions=frozenset({"eu-de"})
        )

        with pytest.raises(SkippedRegionError):
            await client.request("GET", "/v1/x", require_instance=False, region="eu-de")

        assert not route.called


class TestRequestTimeout:
    @pytest.mark.asyncio
    @respx.mock
    async def test_each_request_uses_the_configured_timeout(
        self, token_provider: AsyncMock
    ) -> None:
        seen: list[httpx.Timeout] = []

        class _Spy(httpx.AsyncClient):
            async def request(self, *args: object, **kwargs: object) -> httpx.Response:  # type: ignore[override]
                seen.append(httpx.Timeout(kwargs["timeout"]))  # type: ignore[arg-type]
                return await super().request(*args, **kwargs)  # type: ignore[arg-type]

        respx.get(f"{_DEFAULT_BASE_URL}/v1/backends").mock(
            return_value=httpx.Response(200, json={})
        )
        async with _Spy() as http_client:
            client = RuntimeClient(
                http_client,
                token_provider,
                _DEFAULT_BASE_URL,
                {"Service-CRN": "crn"},
                timeout_seconds=37.0,
            )
            await client.request("GET", "/v1/backends")

        assert client.timeout_seconds == 37.0
        assert seen == [httpx.Timeout(37.0)]

    def test_default_timeout_is_60_seconds(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        client = RuntimeClient(http_client, token_provider, _DEFAULT_BASE_URL, {})
        assert client.timeout_seconds == 60.0

    def test_timeout_message_names_the_limit_that_was_applied(self) -> None:
        from qiskit_ibm_runtime_mcp_server.ibm_runtime import region_failure

        assert region_failure(TimeoutError(), 60.0) == {
            "message": "TimeoutError: no response within 60s"
        }
        assert region_failure(TimeoutError(), 0.5) == {
            "message": "TimeoutError: no response within 0.5s"
        }


class TestRequestTimeoutError:
    @pytest.mark.asyncio
    @respx.mock
    async def test_a_timeout_is_raised_as_an_api_error_naming_the_limit(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        # As an ApiError, every tool returns it as content instead of FastMCP's bare
        # "Upstream request timed out, please retry".
        respx.get(f"{_DEFAULT_BASE_URL}/v1/jobs").mock(side_effect=httpx.ReadTimeout("slow"))
        client = RuntimeClient(
            http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": "crn"}
        )

        with pytest.raises(RequestTimeoutError) as raised:
            await client.request("GET", "/v1/jobs")

        error = raised.value
        assert isinstance(error, ApiError)
        assert error.status == 504
        assert error.body["error"] == "timeout"
        assert error.body["timeout_seconds"] == 60.0
        assert "IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS" in error.body["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_large_response_gets_the_longer_limit(self, token_provider: AsyncMock) -> None:
        seen: list[httpx.Timeout] = []

        class _Spy(httpx.AsyncClient):
            async def request(self, *args: object, **kwargs: object) -> httpx.Response:  # type: ignore[override]
                seen.append(httpx.Timeout(kwargs["timeout"]))  # type: ignore[arg-type]
                return await super().request(*args, **kwargs)  # type: ignore[arg-type]

        respx.get(f"{_DEFAULT_BASE_URL}/v1/jobs/j/results").mock(
            return_value=httpx.Response(200, json={})
        )
        async with _Spy() as http_client:
            client = RuntimeClient(
                http_client,
                token_provider,
                _DEFAULT_BASE_URL,
                {"Service-CRN": "crn"},
                timeout_seconds=20.0,
                large_response_timeout_seconds=90.0,
            )
            await client.request("GET", "/v1/jobs/j/results", large_response=True)
            await client.request("GET", "/v1/jobs/j/results")

        assert seen == [httpx.Timeout(90.0), httpx.Timeout(20.0)]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_large_response_timeout_names_its_own_setting(
        self, http_client: httpx.AsyncClient, token_provider: AsyncMock
    ) -> None:
        respx.get(f"{_DEFAULT_BASE_URL}/v1/jobs/j/results").mock(
            side_effect=httpx.ReadTimeout("slow")
        )
        client = RuntimeClient(
            http_client, token_provider, _DEFAULT_BASE_URL, {"Service-CRN": "crn"}
        )

        with pytest.raises(RequestTimeoutError) as raised:
            await client.request("GET", "/v1/jobs/j/results", large_response=True)

        assert raised.value.body["timeout_seconds"] == 120.0
        assert "IBM_QUANTUM_MCP_LARGE_RESPONSE_TIMEOUT_SECONDS" in raised.value.body["message"]

    def test_region_failure_names_the_httpx_timeout_behind_it(self) -> None:
        from qiskit_ibm_runtime_mcp_server.ibm_runtime import region_failure

        error = RequestTimeoutError(20.0, "IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS")
        error.__cause__ = httpx.ReadTimeout("slow")

        assert region_failure(error, 20.0) == {"message": "ReadTimeout: no response within 20s"}
