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
"""Unauthenticated client for the public backend data of the Quantum Compute service.

The service serves the backend list, and each backend's configuration and calibration
properties, under ``/v1/public/backends`` without credentials. :class:`PublicBackendClient` takes
the same ``request`` calls as :class:`~qiskit_ibm_runtime_mcp_server.ibm_runtime.RuntimeClient`
for ``/v1/backends...`` paths and sends them to the public paths, so the backend domain functions
(views, layout search, charts) work unchanged on public data.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.domains.backends import validate_backend_id
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    DEFAULT_LARGE_RESPONSE_TIMEOUT_SECONDS,
    DEFAULT_REGION_CALL_TIMEOUT_SECONDS,
    REGION_CALL_ERRORS,
    ApiError,
    RuntimeClient,
)
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


if TYPE_CHECKING:
    import httpx


_BACKENDS_PATH = "/v1/backends"
_PUBLIC_BACKENDS_PATH = "/v1/public/backends"
_VERSIONS_PATH = "/v1/versions"
# The backend reads the public endpoints serve. The id must be a backend name (see
# backends.validate_backend_id), so the rewritten path cannot leave /v1/public/backends/{id}/.
_BACKEND_SUBPATH = re.compile(r"^/v1/backends/([^/?#]+)/(configuration|properties)$")

# The public backend list is small and changes slowly (status and queue length), like the
# authenticated listing, which is cached for 30 seconds too.
_LISTING_CACHE_TTL_SECONDS = 30

# The service's error code for a calibration_id it does not serve to this caller. Without a key
# it means the id is unknown or not available, not that a plan upgrade would help.
_CUSTOM_CALIBRATION_ERROR_CODE = 1366


class NeedsApiKeyError(ApiError):
    """Raised, before any request is sent, for a call that has no public equivalent."""

    def __init__(self, method: str, path: str) -> None:
        super().__init__(
            400,
            "Needs an API key",
            {
                "error": "needs_api_key",
                "message": (
                    f"{method} {path} needs an IBM Cloud API key. This server runs without one, "
                    "on public data only. Call account_connect to see how to add a key."
                ),
            },
            "",
        )


class CalibrationNotAvailableError(ApiError):
    """The public data has no calibration with the requested ``calibration_id``."""

    def __init__(self, backend: str, calibration_id: str | None, url: str = "") -> None:
        super().__init__(
            404,
            "Calibration not found",
            {
                "error": "calibration_not_found",
                "message": (
                    f"The calibration {calibration_id!r} of {backend} was not found or is not "
                    "available. Leave out calibration_id for the latest calibration, or pass "
                    "updated_before for an earlier one."
                ),
                "backend": backend,
                "calibration_id": calibration_id,
            },
            url,
        )


class BackendNotPublicError(ApiError):
    """The backend is not in the public backend list."""

    def __init__(self, backend: str, public_backends: list[str] | None, url: str = "") -> None:
        if public_backends is None:
            listed = "The public backend list could not be read; call backend_list to see it."
        else:
            listed = f"The public backends are: {', '.join(public_backends) or 'none'}."
        super().__init__(
            404,
            "Backend not found",
            {
                "error": "backend_not_found",
                "message": (
                    f"{backend} is not a public backend. {listed} Without an API key this server "
                    "reads only the public backends; an IBM Cloud API key may give access to "
                    "more (call account_connect to see how to add one)."
                ),
                "backend": backend,
                "public_backends": public_backends,
            },
            url,
        )


def _has_error_code(body: Any, code: int) -> bool:
    errors = body.get("errors") if isinstance(body, dict) else None
    return isinstance(errors, list) and any(
        isinstance(entry, dict) and str(entry.get("code")) == str(code) for entry in errors
    )


class PublicBackendClient(RuntimeClient):
    """Reads the public backend data of the Quantum Compute service, with no credentials.

    It takes ``GET /v1/backends`` and ``GET /v1/backends/{id}/configuration`` or ``/properties``
    calls, the paths the backend domain functions use, and sends them to ``/v1/public/backends...``
    on the same base URL. It also sends ``GET /v1/versions`` unchanged. Every request goes with
    the same default headers as the authenticated client (``IBM-API-Version`` and
    ``X-Qx-Client-Application``) and no ``Authorization`` or ``Service-CRN`` header. Any other call
    raises :class:`NeedsApiKeyError` without sending a request.

    The listing is cached for 30 seconds. Errors are translated so an agent can act on them: the
    service's 403 (code 1366) for a ``calibration_id`` becomes :class:`CalibrationNotAvailableError`,
    and a 404 for a backend that is not in the public list becomes :class:`BackendNotPublicError`,
    which names the public backends.
    """

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        base_url: str,
        default_headers: dict[str, str],
        *,
        timeout_seconds: float = DEFAULT_REGION_CALL_TIMEOUT_SECONDS,
    ) -> None:
        # No token provider: this client never authenticates, so RuntimeClient.__init__ (which
        # needs one) is not called. Only the attributes the inherited helpers read are set.
        self._http_client = http_client
        self._base_url = base_url
        self._default_headers = {
            key: value for key, value in default_headers.items() if key != "Service-CRN"
        }
        self._skip_regions = frozenset()
        self._timeout_seconds = timeout_seconds
        self._large_response_timeout_seconds = DEFAULT_LARGE_RESPONSE_TIMEOUT_SECONDS
        self._listing_cache: TtlCache[str, Any] = TtlCache(ttl_seconds=_LISTING_CACHE_TTL_SECONDS)

    async def request(
        self,
        method: str,
        path: str,
        *,
        instance_crn: str | None = None,
        require_instance: bool = True,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        large_response: bool = False,
        region: str | None = None,
    ) -> Any:
        """Send a backend read to its public path. The instance and region arguments are ignored.

        Raises:
            NeedsApiKeyError: For anything but a ``GET`` of the backend list, a backend's
                configuration or properties, or ``/v1/versions``.
            InvalidBackendIdError: If the backend id in the path is not a backend name.
            CalibrationNotAvailableError: If the service does not serve the ``calibration_id``.
            BackendNotPublicError: If the backend is not in the public list.
            ApiError: For any other error response.
        """
        del instance_crn, require_instance, json_body, region  # no public meaning
        if method != "GET":
            raise NeedsApiKeyError(method, path)
        if path == _BACKENDS_PATH:
            return await self._listing_cache.get("listing", self._read_listing)
        if path == _VERSIONS_PATH:
            return await self._get(_VERSIONS_PATH, headers, params, large_response=False)
        match = _BACKEND_SUBPATH.match(path)
        if match is None:
            raise NeedsApiKeyError(method, path)
        backend, resource = match.groups()
        validate_backend_id(backend)
        public_path = f"{_PUBLIC_BACKENDS_PATH}/{backend}/{resource}"
        try:
            return await self._get(public_path, headers, params, large_response=large_response)
        except ApiError as error:
            calibration_id = (params or {}).get("calibration_id")
            if (
                error.status == 403
                and calibration_id is not None
                and _has_error_code(error.body, _CUSTOM_CALIBRATION_ERROR_CODE)
            ):
                raise CalibrationNotAvailableError(backend, calibration_id, error.url) from error
            if error.status == 404:
                names = await self.public_backend_names()
                if names is None or backend not in names:
                    raise BackendNotPublicError(backend, names, error.url) from error
            raise

    async def _get(
        self,
        path: str,
        headers: dict[str, str] | None,
        params: dict[str, Any] | None,
        *,
        large_response: bool,
    ) -> Any:
        request_headers = {**self._default_headers, **(headers or {})}
        request_headers.setdefault("Accept", "application/json")
        timeout = (
            (self._large_response_timeout_seconds, "IBM_QUANTUM_MCP_LARGE_RESPONSE_TIMEOUT_SECONDS")
            if large_response
            else (self._timeout_seconds, "IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS")
        )
        return await self._send(
            "GET",
            f"{self._base_url}{path}",
            headers=request_headers,
            params=params,
            json_body=None,
            timeout=timeout,
        )

    async def public_backend_names(self) -> list[str] | None:
        """The names in the public backend list, sorted, or ``None`` if it can't be read."""
        try:
            listing = await self.request("GET", _BACKENDS_PATH)
        except REGION_CALL_ERRORS:
            return None
        devices = listing.get("devices") if isinstance(listing, dict) else None
        return sorted(
            device["name"]
            for device in devices or []
            if isinstance(device, dict) and isinstance(device.get("name"), str)
        )

    async def _read_listing(self) -> Any:
        headers = {**self._default_headers, "Accept": "application/json"}
        return await self._send(
            "GET",
            f"{self._base_url}{_PUBLIC_BACKENDS_PATH}",
            headers=headers,
            params=None,
            json_body=None,
            timeout=(self._timeout_seconds, "IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS"),
        )
