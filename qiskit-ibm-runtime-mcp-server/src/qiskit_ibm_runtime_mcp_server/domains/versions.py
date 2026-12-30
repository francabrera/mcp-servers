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
"""Quantum Compute API and platform version information."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient


async def get_versions(client: RuntimeClient) -> Any:
    """Get API and runtime version information.

    This is the only operation that does not need an ``IBM-API-Version`` header.

    Args:
        client: The Quantum Compute API client.

    Returns:
        The parsed JSON response from ``GET /v1/versions``.
    """
    return await client.request("GET", "/v1/versions", require_instance=False)
