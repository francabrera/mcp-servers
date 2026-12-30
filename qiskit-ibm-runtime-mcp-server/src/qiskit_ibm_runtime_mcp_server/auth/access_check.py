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
"""IAM policy access checks, attached for information to auth-error responses."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient


T = TypeVar("T")


async def check_access(
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    action_id: str,
) -> dict[str, Any]:
    """Check whether the caller's IAM policies grant ``action_id``.

    The result is for information only. Callers must never let it block the API call, because the
    API decides authorization.

    ``format=display`` makes the Policy Management API list the actions of each granted role. Custom
    roles need this, because their actions are whatever the account admin chose and a static role
    table cannot predict them.

    Returns:
        ``{"checked_action": ..., "allowed": True | False}``. On any failure, ``{"checked_action":
        ..., "allowed": "unknown", "reason": ...}``.
    """
    try:
        account_id = await token_provider.get_account_id()
        iam_id = await token_provider.get_iam_id()

        collection = await policy_client.request(
            "GET",
            "/v2/policies",
            require_instance=False,
            params={
                "account_id": account_id,
                "iam_id": iam_id,
                "service_type": "service",
                "format": "display",
            },
        )

        granted_action_ids = {
            action["id"]
            for policy in (collection.get("policies") or [])
            for role in (policy.get("roles") or [])
            for action in (role.get("actions") or [])
        }

        return {"checked_action": action_id, "allowed": action_id in granted_action_ids}
    except Exception as exc:
        return {
            "checked_action": action_id,
            "allowed": "unknown",
            "reason": f"Access check failed: {exc}",
        }


async def with_access_check_on_auth_error(
    fn: Callable[[], Awaitable[T]],
    policy_client: RuntimeClient | None,
    token_provider: IamTokenProvider | None,
    action_id: str,
) -> T:
    """Call ``fn``. If it fails with a 401 or 403, run an access check and re-raise.

    The access-check result goes into the re-raised error's body, so the caller sees why the request
    may have failed. Other failures propagate unchanged. Without a ``policy_client`` or a
    ``token_provider`` (public mode, which has no credentials), there is no check to run, and every
    failure propagates unchanged.
    """
    try:
        return await fn()
    except ApiError as error:
        if error.status in (401, 403) and policy_client is not None and token_provider is not None:
            access_check = await check_access(policy_client, token_provider, action_id)
            body = error.body if isinstance(error.body, dict) else {"body": error.body}
            raise ApiError(
                error.status,
                error.status_text,
                {**body, "access_check": access_check},
                error.url,
            ) from error
        raise


async def request_checked(
    client: RuntimeClient,
    method: str,
    path: str,
    policy_client: RuntimeClient | None,
    token_provider: IamTokenProvider | None,
    action_id: str,
    *,
    instance_crn: str | None = None,
    require_instance: bool = True,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    large_response: bool = False,
    region: str | None = None,
) -> Any:
    """Call ``client.request`` wrapped in :func:`with_access_check_on_auth_error`."""

    async def _call() -> Any:
        return await client.request(
            method,
            path,
            instance_crn=instance_crn,
            require_instance=require_instance,
            headers=headers,
            params=params,
            json_body=json_body,
            large_response=large_response,
            **({"region": region} if region is not None else {}),
        )

    return await with_access_check_on_auth_error(_call, policy_client, token_provider, action_id)
