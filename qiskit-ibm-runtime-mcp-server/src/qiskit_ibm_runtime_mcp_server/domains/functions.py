# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""IBM Quantum Function workloads: the function itself and the jobs and sessions it ran."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked
from qiskit_ibm_runtime_mcp_server.domains.enrichment import enrich_with_user_profile
from qiskit_ibm_runtime_mcp_server.domains.usage_metrics import name_usage_metrics
from qiskit_ibm_runtime_mcp_server.domains.workloads import find_workloads
from qiskit_ibm_runtime_mcp_server.ibm_runtime import path_segment


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


# The order of the function's jobs and sessions: newest first, the default of workload_find.
_CHILDREN_ORDER = "desc"


async def get_function(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    user_management_client: RuntimeClient,
    user_profiles_cache: TtlCache[str, dict[str, dict[str, Any]]],
    *,
    default_headers: dict[str, str],
    resource_controller_client: RuntimeClient,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
    id: str,
    instance_crn: str | None = None,
    include_workloads: bool = True,
    workloads_limit: int | None = 50,
) -> dict[str, Any]:
    """Get one IBM Quantum Function workload, with the jobs and sessions it ran.

    ``GET /v1/functions/{id}`` returns the function only: its status, timeline ``events``, ``usage``,
    and compute (``compute_profile`` and ``size``). Its child jobs and sessions are not included.
    Unless ``include_workloads`` is false, they come from :func:`find_workloads` with
    ``function_id`` set to the function's id and ``instance_crns`` set to the function's instance,
    newest first. So the page has workload_find's shape, and its ``next_cursor`` is accepted by
    workload_find with the same ``function_id`` and ``instance_crns``. ``next_page`` gives those
    arguments, or is ``None`` on the last page.

    A function that belongs to another instance is reported as not found.

    The function and each child workload include ``user_id`` with ``user_name`` and ``user_email``.
    If the user cannot be resolved, both are ``None``.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check, and the account
            id for user-profile lookups.
        user_management_client: The IBM Cloud User Management API client. Resolves user_id to a name
            and email.
        user_profiles_cache: A TTL cache for batched user-profile lookups.
        default_headers: The server's default per-request headers (see :func:`find_workloads`).
        resource_controller_client: The Resource Controller API client (see
            :func:`find_workloads`).
        resource_id: The IBM Quantum service's resource id (see :func:`find_workloads`).
        instance_directory_cache: A TTL cache for the instance CRN listing (see
            :func:`find_workloads`).
        id: The function's id.
        instance_crn: Target this instance instead of the default one.
        include_workloads: Also fetch the first page of the function's jobs and sessions.
        workloads_limit: Maximum number of child workloads in that page (1-50).

    Returns:
        The parsed JSON response from ``GET /v1/functions/{id}``, with ``user_name`` and
        ``user_email``. Unless ``include_workloads`` is false, it also has ``workloads``: the
        :func:`find_workloads` result for the function, plus ``next_page``.
    """
    function = await request_checked(
        client,
        "GET",
        f"/v1/functions/{path_segment(id, 'function id')}",
        policy_client,
        token_provider,
        "quantum-computing.function.read",
        instance_crn=instance_crn,
    )

    account_id = await token_provider.get_account_id()
    function = await enrich_with_user_profile(
        function, user_management_client, token_provider, account_id, user_profiles_cache
    )
    if not include_workloads:
        return name_usage_metrics(function)  # type: ignore[no-any-return]

    # The function request above succeeded, so an instance was resolved.
    crn = client.resolve_instance_crn(instance_crn)
    instance_crns = [crn] if crn else None
    children = await find_workloads(
        client,
        default_headers,
        resource_controller_client,
        resource_id,
        instance_directory_cache,
        token_provider,
        policy_client,
        user_management_client,
        user_profiles_cache,
        order=_CHILDREN_ORDER,
        limit=workloads_limit,
        function_id=id,
        instance_crns=instance_crns,
    )
    next_cursor = children.get("next_cursor")
    children["next_page"] = (
        {
            "function_id": id,
            "instance_crns": instance_crns,
            "order": _CHILDREN_ORDER,
            "next": next_cursor,
        }
        if next_cursor
        else None
    )
    return {**name_usage_metrics(function), "workloads": children}
