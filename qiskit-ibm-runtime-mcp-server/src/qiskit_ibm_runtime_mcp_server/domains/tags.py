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
"""Job tag search in one instance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient


async def list_tags(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    tag_type: str,
    search: str,
    instance_crn: str | None = None,
) -> Any:
    """Search the job tags of one instance.

    The API requires both ``tag_type`` and ``search``. On a 401 or 403, the raised error's body gets
    an IAM access check (see :func:`with_access_check_on_auth_error`).

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        tag_type: The resource type whose tags to search. The API supports only ``"job"``.
        search: The tag substring to search for (3-100 characters).
        instance_crn: The instance whose tags to search, instead of the default one. The request
            goes to that instance's region.

    Returns:
        The parsed JSON response from ``GET /v1/tags``.
    """

    return await request_checked(
        client,
        "GET",
        "/v1/tags",
        policy_client,
        token_provider,
        "quantum-computing.job.read",
        instance_crn=instance_crn,
        params={"type": tag_type, "search": search},
    )
