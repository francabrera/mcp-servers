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
"""Tests for auth/access_check.py: IAM policy checks and the auth-error wrapper."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from qiskit_ibm_runtime_mcp_server.auth.access_check import (
    check_access,
    with_access_check_on_auth_error,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_account_id.return_value = "acct-123"
    provider.get_iam_id.return_value = "IBMid-abc"
    return provider


@pytest.fixture
def policy_client() -> AsyncMock:
    return AsyncMock()


class TestCheckAccess:
    @pytest.mark.asyncio
    async def test_allowed_when_action_in_granted_actions(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.return_value = {
            "policies": [
                {"roles": [{"role_id": "role1", "actions": [{"id": "quantum-computing.job.read"}]}]}
            ]
        }

        result = await check_access(policy_client, token_provider, "quantum-computing.job.read")

        assert result == {"checked_action": "quantum-computing.job.read", "allowed": True}
        policy_client.request.assert_awaited_once_with(
            "GET",
            "/v2/policies",
            require_instance=False,
            params={
                "account_id": "acct-123",
                "iam_id": "IBMid-abc",
                "service_type": "service",
                "format": "display",
            },
        )

    @pytest.mark.asyncio
    async def test_not_allowed_when_action_absent(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.return_value = {
            "policies": [{"roles": [{"role_id": "role1", "actions": [{"id": "other.action"}]}]}]
        }

        result = await check_access(policy_client, token_provider, "quantum-computing.job.read")

        assert result == {"checked_action": "quantum-computing.job.read", "allowed": False}

    @pytest.mark.asyncio
    async def test_handles_policies_with_no_roles(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.return_value = {"policies": [{}]}

        result = await check_access(policy_client, token_provider, "some.action")

        assert result == {"checked_action": "some.action", "allowed": False}

    @pytest.mark.asyncio
    async def test_handles_empty_collection(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.return_value = {}

        result = await check_access(policy_client, token_provider, "some.action")

        assert result == {"checked_action": "some.action", "allowed": False}

    @pytest.mark.asyncio
    async def test_any_failure_returns_unknown(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.side_effect = RuntimeError("network down")

        result = await check_access(policy_client, token_provider, "some.action")

        assert result["checked_action"] == "some.action"
        assert result["allowed"] == "unknown"
        assert "network down" in result["reason"]


class TestWithAccessCheckOnAuthError:
    @pytest.mark.asyncio
    async def test_passes_through_on_success(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        async def fn() -> str:
            return "ok"

        result = await with_access_check_on_auth_error(fn, policy_client, token_provider, "action")

        assert result == "ok"
        policy_client.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_auth_error_propagates_untouched(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        original = ApiError(500, "Internal Server Error", {"error": "boom"}, "")

        async def fn() -> str:
            raise original

        with pytest.raises(ApiError) as exc_info:
            await with_access_check_on_auth_error(fn, policy_client, token_provider, "action")

        assert exc_info.value is original
        policy_client.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_401_attaches_access_check_to_error_body(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.return_value = {
            "policies": [{"roles": [{"actions": [{"id": "action"}]}]}]
        }

        async def fn() -> str:
            raise ApiError(401, "Unauthorized", {"error": "unauthorized"}, "")

        with pytest.raises(ApiError) as exc_info:
            await with_access_check_on_auth_error(fn, policy_client, token_provider, "action")

        assert exc_info.value.status == 401
        assert exc_info.value.body["error"] == "unauthorized"
        assert exc_info.value.body["access_check"] == {"checked_action": "action", "allowed": True}

    @pytest.mark.asyncio
    async def test_403_attaches_access_check_to_error_body(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.return_value = {}

        async def fn() -> str:
            raise ApiError(403, "Forbidden", {"error": "forbidden"}, "")

        with pytest.raises(ApiError) as exc_info:
            await with_access_check_on_auth_error(fn, policy_client, token_provider, "action")

        assert exc_info.value.status == 403
        assert exc_info.value.body["access_check"]["allowed"] is False

    @pytest.mark.asyncio
    async def test_non_dict_body_is_wrapped(
        self, policy_client: AsyncMock, token_provider: AsyncMock
    ) -> None:
        policy_client.request.return_value = {}

        async def fn() -> str:
            raise ApiError(401, "Unauthorized", "plain text body", "")

        with pytest.raises(ApiError) as exc_info:
            await with_access_check_on_auth_error(fn, policy_client, token_provider, "action")

        assert exc_info.value.body["body"] == "plain text body"
        assert "access_check" in exc_info.value.body
