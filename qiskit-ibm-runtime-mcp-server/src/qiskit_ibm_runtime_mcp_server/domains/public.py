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
"""Public mode: the backend list and status from public data, and how to add an API key.

The other backend reads (configuration, calibration, layouts, charts) use the authenticated
domain functions unchanged, with a
:class:`~qiskit_ibm_runtime_mcp_server.public_client.PublicBackendClient` as their client.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.domains.backends import (
    mark_placeholder_metrics,
    validate_backend_id,
)
from qiskit_ibm_runtime_mcp_server.public_client import BackendNotPublicError


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.public_client import PublicBackendClient


_LIST_NOTE = (
    "These are the public backends. This server runs without an API key, so it lists only "
    "these; an IBM Cloud API key may give access to more (call account_connect to see how)."
)

_STATUS_NOTE = (
    "From the public backend list (status and queue_length). It is refreshed every 30 seconds."
)


async def list_public_backends(client: PublicBackendClient) -> dict[str, Any]:
    """List the public backends, with their status, queue length, and performance metrics.

    A device whose ``performance_metrics`` are placeholders gets ``placeholder_metrics`` and a
    ``metrics_note``, as in the authenticated listing.

    Returns:
        ``devices`` (one entry per backend, sorted by name) and a ``note``.
    """
    listing = await client.request("GET", "/v1/backends")
    devices = listing.get("devices") if isinstance(listing, dict) else None
    entries = [
        mark_placeholder_metrics(device)
        for device in devices or []
        if isinstance(device, dict) and isinstance(device.get("name"), str)
    ]
    return {"devices": sorted(entries, key=lambda device: device["name"]), "note": _LIST_NOTE}


async def get_public_backend_status(client: PublicBackendClient, *, id: str) -> dict[str, Any]:
    """Return the public list's entry for backend ``id``, with a note on where it comes from.

    The public data has no status endpoint, so this reads the list.

    Raises:
        InvalidBackendIdError: If ``id`` is not a backend name. No request is sent.
        BackendNotPublicError: If ``id`` is not in the public list.
    """
    validate_backend_id(id)
    listing = await list_public_backends(client)
    for device in listing["devices"]:
        if device["name"] == id:
            return {**device, "note": _STATUS_NOTE}
    raise BackendNotPublicError(id, [device["name"] for device in listing["devices"]])


_SERVER_NAME = "qiskit-ibm-runtime"
_PACKAGE = "qiskit-ibm-runtime-mcp-server"


def account_connect() -> dict[str, Any]:
    """Say that the server runs without an API key, what a key adds, and how to add one.

    It sends no request.
    """
    return {
        "mode": "public",
        "message": (
            "This server is running without an IBM Cloud API key, so it reads only public data: "
            "the IBM Quantum documentation and the public backends (their status, "
            "configuration, and calibration, qubit layouts, and charts). Add an API key for "
            "everything else."
        ),
        "with_an_api_key": [
            "Your accounts, users, and instances, with their plans, allocations, and limits.",
            "Usage in resource units, by instance, backend, user, plan, or day.",
            "Your jobs, sessions, and batches: status, results, circuits, logs, and metrics.",
            "IBM Quantum Function runs, with the jobs and sessions they ran.",
            "Running circuits on IBM Quantum hardware, with a cost estimate and your "
            "confirmation first.",
            "Every backend your instances can use, which can include more than the public ones.",
        ],
        "get_an_api_key": [
            "Sign in to IBM Quantum Platform at https://quantum.cloud.ibm.com, or create an "
            "account there. A free Open plan is available.",
            "Create an API key on the IBM Quantum Platform dashboard, or in IBM Cloud under "
            "Manage > Access (IAM) > API keys. Copy it when it is shown: it is shown only once.",
        ],
        "set_the_api_key": [
            "In your MCP client's configuration, add IBM_CLOUD_API_KEY with your key to the env "
            f"of this server's entry ({_SERVER_NAME!r} in the example below).",
            "Restart the MCP client, or reconnect the server, so that it starts again with the "
            "key.",
            "Keep the key secret: put it in the configuration, never in the chat.",
        ],
        "config_example": {
            "mcpServers": {
                _SERVER_NAME: {
                    "command": "uvx",
                    "args": [_PACKAGE],
                    "env": {"IBM_CLOUD_API_KEY": "<your-api-key>"},
                }
            }
        },
        "config_note": (
            "The exact file and format depend on the MCP client. The server's README has the "
            "setup for each client. To read the key from a variable with another name, set "
            "IBM_CLOUD_API_KEY_ENV_VAR to that variable's name, and set the variable itself to "
            "the key."
        ),
    }
