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
"""Session retrieval and lifecycle management."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked
from qiskit_ibm_runtime_mcp_server.domains.enrichment import enrich_with_user_profile
from qiskit_ibm_runtime_mcp_server.domains.jobs import list_session_jobs
from qiskit_ibm_runtime_mcp_server.domains.usage_metrics import name_usage_metrics
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    REGION_CALL_ERRORS,
    path_segment,
    region_failure,
)


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


async def get_session(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    user_management_client: RuntimeClient,
    user_profiles_cache: TtlCache[str, dict[str, dict[str, Any]]],
    *,
    id: str,
    instance_crn: str | None = None,
    include_jobs: bool = True,
    jobs_limit: int = 50,
    jobs_offset: int = 0,
) -> dict[str, Any]:
    """Get one session or batch by id, with the jobs that ran in it.

    Each session includes ``user_id``, the IAM id of the user who created it. It also includes
    ``user_name`` and ``user_email``. If the user cannot be resolved, both are ``None``.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check, and the account
            id for user-profile lookups.
        user_management_client: The IBM Cloud User Management API client. Resolves user_id to a name
            and email.
        user_profiles_cache: A TTL cache for batched user-profile lookups.
        id: The session's id.
        instance_crn: Target this instance instead of the default one.
        include_jobs: Also fetch a page of the session's jobs (see :func:`list_session_jobs`).
        jobs_limit: Maximum number of jobs to return (1-200).
        jobs_offset: Number of jobs to skip, for the next page.

    Returns:
        The parsed JSON response from ``GET /v1/sessions/{id}``, with ``user_name``,
        ``user_email``, and ``instance_crn``, the instance the session is in. Unless
        ``include_jobs`` is false, it also has ``jobs``, the :func:`list_session_jobs` response.
        If listing the jobs fails, ``jobs`` is ``None`` and ``jobs_error`` says why; the session
        is still returned.
    """

    session = await request_checked(
        client,
        "GET",
        f"/v1/sessions/{path_segment(id, 'session id')}",
        policy_client,
        token_provider,
        "quantum-computing.session.read",
        instance_crn=instance_crn,
    )

    account_id = await token_provider.get_account_id()
    enriched = await enrich_with_user_profile(
        session, user_management_client, token_provider, account_id, user_profiles_cache
    )
    # GET /v1/sessions/{id} does not say which instance the session is in. It is the instance the
    # call targeted, so the record carries that crn: the other session tools need it with the id.
    result = {**enriched, "instance_crn": client.resolve_instance_crn(instance_crn)}
    if not include_jobs:
        return name_usage_metrics(result)  # type: ignore[no-any-return]
    try:
        session_jobs = await list_session_jobs(
            client,
            policy_client,
            token_provider,
            user_management_client,
            user_profiles_cache,
            session_id=id,
            limit=jobs_limit,
            offset=jobs_offset,
            instance_crn=instance_crn,
        )
    except REGION_CALL_ERRORS as error:
        # The session itself was read. A failed job listing (no job read access, a timeout, a 5xx)
        # must not lose it, so the session comes back with the error in place of the jobs.
        return name_usage_metrics(  # type: ignore[no-any-return]
            {**result, "jobs": None, "jobs_error": region_failure(error, client.timeout_seconds)}
        )
    return name_usage_metrics({**result, "jobs": session_jobs})  # type: ignore[no-any-return]


async def update_session(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    accepting_jobs: bool,
    instance_crn: str | None = None,
) -> Any:
    """Set whether a session accepts new jobs.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The session's id.
        accepting_jobs: Whether the session accepts new jobs.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``PATCH /v1/sessions/{id}``.
    """

    return await request_checked(
        client,
        "PATCH",
        f"/v1/sessions/{path_segment(id, 'session id')}",
        policy_client,
        token_provider,
        "quantum-computing.session.update",
        instance_crn=instance_crn,
        json_body={"accepting_jobs": accepting_jobs},
    )


async def close_session(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    instance_crn: str | None = None,
) -> Any:
    """Close a session. Destructive and idempotent.

    The access check uses ``quantum-computing.session.update``, because IAM has no separate close or
    delete action for sessions.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The session's id.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``DELETE /v1/sessions/{id}/close``.
    """

    return await request_checked(
        client,
        "DELETE",
        f"/v1/sessions/{path_segment(id, 'session id')}/close",
        policy_client,
        token_provider,
        "quantum-computing.session.update",
        instance_crn=instance_crn,
    )
