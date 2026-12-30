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
"""IBM Cloud Resource Manager resource group listing.

The Resource Manager resource-group endpoints use the Resource Controller host
(``https://resource-controller.cloud.ibm.com``). IBM's Resource Manager OpenAPI spec confirms this.
There is no ``resource-manager.cloud.ibm.com`` host.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.auth.access_check import with_access_check_on_auth_error
from qiskit_ibm_runtime_mcp_server.utils import drop_none


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


async def list_resource_groups(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    policy_client: RuntimeClient,
    cache: TtlCache[str, Any],
    *,
    account_id: str | None = None,
    name: str | None = None,
    include_deleted: bool = False,
) -> dict[str, Any]:
    """List resource groups in an IBM Cloud account.

    Uses the IBM Cloud Resource Manager API. Defaults to the caller's own account. Responses are
    cached for 1 hour per account, name, and include_deleted, because resource groups rarely change.

    Args:
        client: The Resource Manager API client.
        token_provider: Resolves the caller's default account id.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        cache: A TTL cache for the listing, keyed by the request parameters.
        account_id: List resource groups of this account instead of the caller's default account.
        name: Filter by resource group name.
        include_deleted: Also return deleted resource groups.

    Returns:
        A dict with ``resource_groups``, a list of ``{id, name, crn, state, default}``.
    """
    resolved_account_id = account_id or await token_provider.get_account_id()
    cache_key = json.dumps([resolved_account_id, name, include_deleted])

    # Omit unset params. Do not send them as empty-string query values.
    params = drop_none(
        {
            "account_id": resolved_account_id,
            "name": name,
            "include_deleted": include_deleted or None,
        }
    )

    async def _load() -> Any:
        return await client.request(
            "GET", "/v2/resource_groups", require_instance=False, params=params
        )

    async def _call() -> Any:
        return await cache.get(cache_key, _load)

    page = await with_access_check_on_auth_error(
        _call, policy_client, token_provider, "resource-controller.resource-group.retrieve"
    )

    return {
        "resource_groups": [
            {
                "id": group["id"],
                "name": group["name"],
                "crn": group["crn"],
                "state": group.get("state"),
                "default": group.get("default"),
            }
            for group in page["resources"]
        ]
    }


async def fetch_resource_group_names(
    client: RuntimeClient,
    account_id: str,
    cache: TtlCache[str, Any],
) -> dict[str, str] | None:
    """Return a map of resource group id to name for ``account_id``, or ``None`` on failure.

    The result is cached for 1 hour per account. On any failure, this returns ``None`` instead of
    raising. Callers must treat ``None`` as "could not check", not as an empty result, and use the
    names only to enrich their output.

    Args:
        client: The Resource Manager API client.
        account_id: The account whose resource group names to fetch.
        cache: A TTL cache for the listing, keyed by account id.

    Returns:
        A dict of resource group id to name, or ``None`` if the lookup failed.
    """

    async def _load() -> dict[str, str] | None:
        try:
            page = await client.request(
                "GET",
                "/v2/resource_groups",
                require_instance=False,
                params={"account_id": account_id},
            )
            return {group["id"]: group["name"] for group in page["resources"]}
        except Exception:  # a resource-group lookup failure must never break instance_list
            return None

    return await cache.get(account_id, _load)  # type: ignore[no-any-return]
