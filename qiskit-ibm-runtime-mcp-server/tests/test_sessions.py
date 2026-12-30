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
"""Tests for domains/sessions.py: all 3 session tools."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.sessions import (
    close_session,
    get_session,
    update_session,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_USER_MGMT_BASE_URL = "https://user-management.example.com"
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
def client(http_client: httpx.AsyncClient, token_provider: AsyncMock) -> RuntimeClient:
    return RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)


@pytest.fixture
def policy_client(http_client: httpx.AsyncClient, token_provider: AsyncMock) -> RuntimeClient:
    return RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS)


@pytest.fixture
def user_management_client(
    http_client: httpx.AsyncClient, token_provider: AsyncMock
) -> RuntimeClient:
    return RuntimeClient(http_client, token_provider, _USER_MGMT_BASE_URL, _PLACEHOLDER_HEADERS)


@pytest.fixture
def user_profiles_cache() -> TtlCache[str, dict[str, dict[str, object]]]:
    return TtlCache(ttl_seconds=300)


class TestGetSession:
    @pytest.mark.asyncio
    @respx.mock
    async def test_enriches_the_session_with_user_name_and_email(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(200, json={"id": "sess-1", "user_id": "IBMid-1"})
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "iam_id": "IBMid-1",
                            "firstname": "Ada",
                            "lastname": "Lovelace",
                            "email": "ada@example.com",
                        }
                    ]
                },
            )
        )

        result = await get_session(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            id="sess-1",
            include_jobs=False,
        )

        assert result == {
            "id": "sess-1",
            "user_id": "IBMid-1",
            "user_name": "Ada Lovelace",
            "user_email": "ada@example.com",
            "instance_crn": _DEFAULT_HEADERS["Service-CRN"],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_session_without_user_id_is_returned_unchanged(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(200, json={"id": "sess-1"})
        )
        users_route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )

        result = await get_session(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            id="sess-1",
            include_jobs=False,
        )

        assert result == {"id": "sess-1", "instance_crn": _DEFAULT_HEADERS["Service-CRN"]}
        assert not users_route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_degrades_to_none_valued_keys_when_lookup_fails(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(200, json={"id": "sess-1", "user_id": "IBMid-1"})
        )
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )

        result = await get_session(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            id="sess-1",
            include_jobs=False,
        )

        assert result == {
            "id": "sess-1",
            "user_id": "IBMid-1",
            "user_name": None,
            "user_email": None,
            "instance_crn": _DEFAULT_HEADERS["Service-CRN"],
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_includes_a_page_of_the_sessions_jobs_by_default(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(200, json={"id": "sess-1"})
        )
        jobs_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs").mock(
            return_value=httpx.Response(
                200, json={"jobs": [{"id": "j1"}, {"id": "j2"}], "count": 5}
            )
        )

        result = await get_session(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            id="sess-1",
            jobs_limit=2,
            jobs_offset=1,
        )

        sent = jobs_route.calls.last.request.url.params
        assert sent["session_id"] == "sess-1"
        assert sent["limit"] == "2"
        assert sent["offset"] == "1"
        crn = _DEFAULT_HEADERS["Service-CRN"]
        assert result["jobs"] == {
            "jobs": [{"id": "j1", "instance_crn": crn}, {"id": "j2", "instance_crn": crn}],
            "count": 5,
            "limit": 2,
            "offset": 1,
            "next_offset": 3,
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_failed_job_listing_keeps_the_session(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(200, json={"id": "sess-1", "state": "closed"})
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs").mock(
            return_value=httpx.Response(500, json={"errors": [{"message": "boom"}]})
        )

        result = await get_session(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            id="sess-1",
        )

        assert result["id"] == "sess-1"
        assert result["state"] == "closed"
        assert result["jobs"] is None
        assert result["jobs_error"]["status"] == 500

    @pytest.mark.asyncio
    @respx.mock
    async def test_include_jobs_false_skips_the_jobs_call(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(200, json={"id": "sess-1"})
        )
        jobs_route = respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs").mock(
            return_value=httpx.Response(200, json={"jobs": []})
        )

        result = await get_session(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            id="sess-1",
            include_jobs=False,
        )

        assert "jobs" not in result
        assert not jobs_route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_names_the_qpu_metric_on_the_session_and_its_jobs(
        self,
        client: RuntimeClient,
        policy_client: RuntimeClient,
        token_provider: AsyncMock,
        user_management_client: RuntimeClient,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        metric_id = "caffe3ca-729c-5750-8777-df63bbf8bfd9"

        def usage(value: float, seconds: int) -> dict[str, object]:
            detail = {"value": value, "unit": "resource_units"}
            return {
                **detail,
                "details": [{**detail, "metric": {"id": metric_id, "value": seconds}}],
            }

        respx.get(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "sess-1",
                    "state_reason": "session_closed_early",
                    "usage": usage(0.2, 13),
                },
            )
        )
        respx.get(f"{_RUNTIME_BASE_URL}/v1/jobs").mock(
            return_value=httpx.Response(
                200, json={"jobs": [{"id": "job-1", "usage": usage(0.1, 7)}], "count": 1}
            )
        )

        result = await get_session(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            id="sess-1",
        )

        assert result["usage"]["details"][0]["metric"]["name"] == "quantum_200q"
        job_usage = result["jobs"]["jobs"][0]["usage"]
        assert job_usage["details"][0]["metric"] == {
            "id": metric_id,
            "value": 7,
            "name": "quantum_200q",
        }


class TestUpdateSession:
    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_accepting_jobs_in_body(
        self, client: RuntimeClient, policy_client: RuntimeClient, token_provider: AsyncMock
    ) -> None:
        route = respx.patch(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1").mock(
            return_value=httpx.Response(200, json={"id": "sess-1", "accepting_jobs": False})
        )

        result = await update_session(
            client, policy_client, token_provider, id="sess-1", accepting_jobs=False
        )

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body == {"accepting_jobs": False}
        assert result == {"id": "sess-1", "accepting_jobs": False}


class TestCloseSession:
    @pytest.mark.asyncio
    @respx.mock
    async def test_sends_delete_to_close_path(
        self, client: RuntimeClient, policy_client: RuntimeClient, token_provider: AsyncMock
    ) -> None:
        route = respx.delete(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1/close").mock(
            return_value=httpx.Response(200, json={"status": "closed"})
        )

        result = await close_session(client, policy_client, token_provider, id="sess-1")

        assert route.called
        assert result == {"status": "closed"}

    @pytest.mark.asyncio
    @respx.mock
    async def test_authorizes_on_session_update_action_not_close_or_delete(
        self, client: RuntimeClient, policy_client: RuntimeClient, token_provider: AsyncMock
    ) -> None:
        """close_session authorizes on quantum-computing.session.update - this is
        intentional (matches the TS source exactly) and not a typo. The access-check
        annotation only fires on a 401/403 (see with_access_check_on_auth_error), at which
        point it queries the Policy Management API's granted actions and attaches
        {"checked_action": ..., "allowed": ...} to the re-raised error's body.
        """
        respx.delete(f"{_RUNTIME_BASE_URL}/v1/sessions/sess-1/close").mock(
            return_value=httpx.Response(403, json={"message": "not authorized"})
        )
        policy_route = respx.get(f"{_RUNTIME_BASE_URL}/v2/policies").mock(
            return_value=httpx.Response(
                200,
                json={
                    "policies": [{"roles": [{"actions": [{"id": "quantum-computing.job.read"}]}]}]
                },
            )
        )

        with pytest.raises(ApiError) as exc_info:
            await close_session(client, policy_client, token_provider, id="sess-1")

        assert policy_route.called
        sent_params = policy_route.calls.last.request.url.params
        assert sent_params["account_id"] == "account-1"
        assert sent_params["iam_id"] == "iam-id-1"
        assert exc_info.value.body["access_check"] == {
            "checked_action": "quantum-computing.session.update",
            "allowed": False,
        }
