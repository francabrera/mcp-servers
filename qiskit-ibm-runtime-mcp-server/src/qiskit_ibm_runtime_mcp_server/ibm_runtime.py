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
"""HTTP client for the Quantum Compute API, with region and instance helpers."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlparse, urlunparse

import httpx

from qiskit_ibm_runtime_mcp_server.utils import package_version


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider


def _client_application_header() -> str:
    """Build this server's ``X-Qx-Client-Application`` value.

    IBM Quantum uses this header to attribute API calls to a package in usage stats.
    ``qiskit-ibm-runtime`` sends ``qiskit-version-2/qiskit_ibm_runtime-<ver>,.../qiskit`` (see its
    ``api/session.py``). This server calls the REST APIs directly, but it uses the same
    ``qiskit-version-2/...`` prefix and ``/qiskit`` suffix. In place of the SDK's package list, it
    sends ``qiskit-ibm-runtime-mcp-server-<version>``.
    """
    return f"qiskit-version-2/qiskit-ibm-runtime-mcp-server-{package_version()}/qiskit"


_CLIENT_APPLICATION_HEADER = _client_application_header()

# The variable qiskit-ibm-runtime reads to stop sending usage data (``USAGE_DATA_OPT_OUT=True``).
# With it set, the SDK sends no package list, and this server sends no X-Qx-Client-Application.
USAGE_DATA_OPT_OUT_ENV_VAR = "USAGE_DATA_OPT_OUT"


def _usage_data_opted_out() -> bool:
    return os.getenv(USAGE_DATA_OPT_OUT_ENV_VAR, "False") == "True"


DEFAULT_REGION = "us-east"

# The default for the longest a tool waits for one region or instance in a fan-out, and for the
# timeout of each request the Runtime client sends. httpx's own timeout applies to each phase of a
# request (connect, write, read), not to the whole call, so a slow server can exceed it. The
# fan-out functions bound the whole call with this value as well.
DEFAULT_REGION_CALL_TIMEOUT_SECONDS = 60.0

# The default timeout of a request whose response can be large: a job with its params, a job's
# results, or its logs. A big result can take longer than the default limit to download.
DEFAULT_LARGE_RESPONSE_TIMEOUT_SECONDS = 120.0


class ApiError(Exception):
    """An HTTP error response from the Quantum Compute API."""

    def __init__(
        self,
        status: int,
        status_text: str,
        body: Any,
        url: str = "",
    ) -> None:
        super().__init__(status_text)
        self.status = status
        self.status_text = status_text
        self.body = body
        self.url = url


class MissingInstanceError(ApiError):
    """Raised if a call needs an instance but none was resolved.

    Without this check, the request goes out with no ``Service-CRN`` header. The API then returns a
    plain 401 or 403, which looks like a credentials problem. This error is not an authentication
    failure: it means no instance was given.
    """

    def __init__(self) -> None:
        super().__init__(
            400,
            "Missing instance",
            {
                "error": "missing_instance",
                "message": (
                    "This tool requires an IBM Cloud Quantum instance, and none was resolved: "
                    "no instance_crn was passed to this call, and no default instance is "
                    "configured (IBM_QUANTUM_SERVICE_CRN). Call instance_list to discover available "
                    "instances, then retry with instance_crn set to one of their crn values. "
                    "This is not an authentication failure. It means no instance was given."
                ),
            },
            "",
        )


class RequestTimeoutError(ApiError):
    """Raised if a request gets no response within its timeout.

    It is an :class:`ApiError`, so every tool returns it as content, like an error response. Raised,
    FastMCP reports it as a bare "Upstream request timed out, please retry", which does not say
    which limit applied or how to change it.
    """

    def __init__(self, timeout_seconds: float, setting: str) -> None:
        super().__init__(
            504,
            "Request timeout",
            {
                "error": "timeout",
                "message": (
                    f"No response from the IBM Quantum API within {timeout_seconds:g}s. The "
                    f"limit is set by {setting}. A retry may work if the API was slow; a large "
                    "response or a search over many instances will time out again."
                ),
                "timeout_seconds": timeout_seconds,
            },
            "",
        )
        self.timeout_seconds = timeout_seconds


class SkippedRegionError(ApiError):
    """Raised, before any request is sent, for a call that targets a region in ``skip_regions``."""

    def __init__(self, region: str) -> None:
        super().__init__(
            400,
            "Region skipped",
            {
                "error": "region_skipped",
                "message": (
                    f"The region '{region}' is skipped because it is listed in "
                    "IBM_QUANTUM_MCP_SKIP_REGIONS. No request was sent."
                ),
            },
            "",
        )


# Errors that mean one region or instance failed, as opposed to a bug in this server.
REGION_CALL_ERRORS = (ApiError, httpx.HTTPError, TimeoutError, asyncio.TimeoutError)


def region_failure(error: Exception, timeout_seconds: float) -> dict[str, Any]:
    """Describe a failed per-region or per-instance call, for the ``error`` field of its entry.

    An API error has ``message``, ``status``, and ``body``. A transport error or a timeout has only
    ``message``, for example ``ReadTimeout`` or ``TimeoutError: no response within 60s``.

    Args:
        error: The error that the call raised.
        timeout_seconds: The whole-call limit that was applied, named in the timeout message.
    """
    if isinstance(error, RequestTimeoutError):
        # Named after the httpx timeout behind it (ReadTimeout, ConnectTimeout), like any timeout.
        cause = type(error.__cause__).__name__ if error.__cause__ else "TimeoutError"
        return {"message": f"{cause}: no response within {error.timeout_seconds:g}s"}
    if isinstance(error, ApiError):
        return {
            "message": f"{error.status} {error.status_text}",
            "status": error.status,
            "body": error.body,
        }
    if isinstance(error, TimeoutError | asyncio.TimeoutError) and not str(error):
        return {"message": f"TimeoutError: no response within {timeout_seconds:g}s"}
    return {"message": f"{type(error).__name__}: {error}".rstrip(": ")}


class InvalidPathValueError(ApiError):
    """Raised for a caller-supplied value that cannot be one URL path segment or host label.

    No request is sent. The body has the same ``invalid_arguments`` shape as the tools' own
    argument errors.
    """

    def __init__(self, kind: str, value: str, expected: str) -> None:
        super().__init__(
            400,
            "Bad Request",
            {
                "error": "invalid_arguments",
                "message": f"{value!r} is not a valid {kind}: {expected}",
            },
        )


# Characters that would end a path segment, start a query or fragment, or hide one behind
# percent-encoding, if a value were put in a path unquoted.
_UNSAFE_IN_SEGMENT = frozenset("/?#%\\")
_UNSAFE_IN_CRN = frozenset("?#%\\")


def path_segment(value: str, kind: str, *, allow_slash: bool = False) -> str:
    """Check a caller-supplied value and percent-encode it as one URL path segment.

    The value is refused if it is empty, ``.`` or ``..`` (which an HTTP client resolves as a
    dot segment), or has ``/``, ``?``, ``#``, ``%``, ``\\``, or a control character. With
    ``allow_slash`` (for a CRN, which has ``/`` in its scope), ``/`` is allowed and encoded as
    ``%2F``. Everything else is passed through :func:`urllib.parse.quote` with ``safe=""``.

    Raises:
        InvalidPathValueError: If the value is refused. Nothing is sent.
    """
    unsafe = _UNSAFE_IN_CRN if allow_slash else _UNSAFE_IN_SEGMENT
    if (
        not value
        or value in (".", "..")
        or any(char in unsafe or ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        refused = "'?', '#', '%', '\\'" if allow_slash else "'/', '?', '#', '%', '\\'"
        raise InvalidPathValueError(
            kind,
            value,
            f"it must not be empty, '.' or '..', or contain {refused} or control characters. "
            "Get it from the tool that lists it.",
        )
    return quote(value, safe="")


# A region is one DNS label, such as us-east or eu-de. It becomes part of the API host.
_REGION = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def check_region(region: str) -> None:
    """Refuse a region that is not one DNS label, such as us-east or eu-de.

    A region becomes part of an API host (see :func:`region_base_url`), so anything else could
    send a request, and its token, to another host.

    Raises:
        InvalidPathValueError: If ``region`` is not letters, digits and inner ``-``.
    """
    if not _REGION.fullmatch(region):
        raise InvalidPathValueError(
            "region", region, "a region is letters, digits and '-', such as us-east or eu-de."
        )


def validate_instance_crn(crn: str) -> None:
    """Refuse an instance CRN that cannot be one path segment, or whose region is not a region.

    For code that hands a caller's CRN to something that derives a host or a path from it, such
    as ``QiskitRuntimeService(instance=...)``, which builds its API host from the CRN region.

    Raises:
        InvalidPathValueError: If the CRN is refused. Nothing is sent.
    """
    path_segment(crn, "instance crn", allow_slash=True)
    region = region_from_crn(crn)
    if region is not None:
        check_region(region)


def region_from_crn(crn: str) -> str | None:
    """Return the region segment of a CRN, or ``None`` if the CRN is malformed.

    CRN segment 6 (0-indexed 5): ``crn:v1:bluemix:public:quantum-computing:<region>:a/...``.
    """
    parts = crn.split(":")
    return parts[5] if len(parts) > 5 else None


def region_base_url(region: str, default_base_url: str) -> str:
    """Return the API base URL for ``region``.

    Other regions use the default host with the region name as a prefix, for example
    ``eu-de.quantum.cloud.ibm.com``. So a non-default base URL also works.

    Raises:
        InvalidPathValueError: If ``region`` is not one DNS label (letters, digits and inner
            ``-``), for example the region of a malformed ``instance_crn``. The region becomes
            part of the host, so anything else could send the request (and its token) elsewhere.
    """
    check_region(region)
    if region == DEFAULT_REGION:
        return default_base_url
    parsed = urlparse(default_base_url)
    prefixed = parsed._replace(netloc=f"{region}.{parsed.netloc}")
    return urlunparse(prefixed).rstrip("/")


def build_default_headers(
    ibm_quantum_service_crn: str | None, ibm_quantum_api_version: str | None
) -> dict[str, str]:
    """Build the default per-request headers.

    ``IBM_QUANTUM_SERVICE_CRN`` is optional. If no default instance is set and a call has no
    ``instance_crn`` (see ``with_instance_override``), the request has no ``Service-CRN`` header and
    the API returns an error. The client must then call ``instance_list`` and pass ``instance_crn``.

    Every request sends ``X-Qx-Client-Application``, so this server's calls are attributed to
    ``qiskit-ibm-runtime-mcp-server`` (see :func:`_client_application_header`), unless
    ``USAGE_DATA_OPT_OUT=True`` is set, as in qiskit-ibm-runtime. Other IBM Cloud services ignore
    the header.
    """
    headers: dict[str, str] = {}
    if not _usage_data_opted_out():
        headers["X-Qx-Client-Application"] = _CLIENT_APPLICATION_HEADER
    if ibm_quantum_service_crn:
        headers["Service-CRN"] = ibm_quantum_service_crn
    headers["IBM-API-Version"] = ibm_quantum_api_version or "2026-04-15"
    return headers


def with_instance_override(
    default_headers: dict[str, str],
    instance_crn: str | None,
    runtime_api_base_url: str,
    *,
    require_instance: bool = True,
) -> tuple[dict[str, str], str]:
    """Return the headers and base URL for a call, with any per-call instance override applied.

    Headers are replaced per request, not merged. This function always returns the full header dict,
    including ``default_headers``, because the client keeps no defaults between calls.

    Args:
        require_instance: Whether the call needs an instance. Calls that are not instance-scoped
            (for example, ``get_versions`` or the instance directory listing) pass ``False``. A
            missing default ``Service-CRN`` is then not an error, and the request goes out without
            one.

    Raises:
        MissingInstanceError: If ``require_instance`` is true and there is no per-call
            ``instance_crn`` and no default ``Service-CRN`` header. The API's own 401 or 403 for
            this case looks like a real auth failure.
    """
    if not instance_crn:
        if require_instance and not default_headers.get("Service-CRN"):
            raise MissingInstanceError()
        return dict(default_headers), runtime_api_base_url

    headers = {**default_headers, "Service-CRN": instance_crn}
    region = region_from_crn(instance_crn)
    base_url = region_base_url(region, runtime_api_base_url) if region else runtime_api_base_url
    return headers, base_url


class RuntimeClient:
    """Bearer-token-authenticated HTTP client for the Quantum Compute API."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        token_provider: IamTokenProvider,
        base_url: str,
        default_headers: dict[str, str],
        *,
        skip_regions: frozenset[str] = frozenset(),
        timeout_seconds: float = DEFAULT_REGION_CALL_TIMEOUT_SECONDS,
        large_response_timeout_seconds: float = DEFAULT_LARGE_RESPONSE_TIMEOUT_SECONDS,
    ) -> None:
        self._http_client = http_client
        self._token_provider = token_provider
        self._base_url = base_url
        self._default_headers = default_headers
        self._skip_regions = skip_regions
        self._timeout_seconds = timeout_seconds
        self._large_response_timeout_seconds = large_response_timeout_seconds

    @property
    def default_service_crn(self) -> str | None:
        """The default instance's CRN (the ``Service-CRN`` header), or ``None`` if there is none."""
        return self._default_headers.get("Service-CRN")

    def resolve_instance_crn(self, instance_crn: str | None) -> str | None:
        """The instance a call targets: ``instance_crn`` if given, else the default instance.

        Returns ``None`` if neither is set. Such a call fails with ``MissingInstanceError``.
        """
        return instance_crn or self.default_service_crn

    @property
    def skip_regions(self) -> frozenset[str]:
        """The regions this client never calls (``IBM_QUANTUM_MCP_SKIP_REGIONS``), in lower case."""
        return self._skip_regions

    @property
    def timeout_seconds(self) -> float:
        """The timeout of each request this client sends, and the whole-call limit for fan-outs."""
        return self._timeout_seconds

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
        """Send a request with a fresh bearer token and the instance-scoped headers.

        Args:
            require_instance: Whether the call needs an instance (see
                :func:`with_instance_override`). Defaults to ``True``. Pass ``False`` for calls that
                are not instance-scoped, for example ``get_versions`` or the instance directory
                listing.
            large_response: Whether the response can be large (a job with its params, its
                results, or its logs). It then gets ``large_response_timeout_seconds`` instead of
                ``timeout_seconds``.
            region: Send the call to this region's host (see :func:`region_base_url`) instead of
                the instance's. For an account-scoped call with no instance, such as analytics,
                which each regional host answers for its own region only. A ``Service-CRN`` from
                another region is not sent, since that host does not know it.

        On a 401, the request is retried once with a new bearer token.

        Returns:
            The parsed JSON response body, or the raw text if the response is not JSON.

        Raises:
            ApiError: If the response status is not 2xx.
            MissingInstanceError: If ``require_instance`` is true and no instance could be resolved
                for this call.
            SkippedRegionError: If the call targets a region in ``skip_regions``. No request is
                sent, and no token is fetched.
            RequestTimeoutError: If there is no response within the timeout.
        """
        timeout = (
            (self._large_response_timeout_seconds, "IBM_QUANTUM_MCP_LARGE_RESPONSE_TIMEOUT_SECONDS")
            if large_response
            else (self._timeout_seconds, "IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS")
        )
        request_headers, base_url = with_instance_override(
            self._default_headers,
            instance_crn,
            self._base_url,
            require_instance=require_instance,
        )
        request_headers.update(headers or {})
        request_headers.setdefault("Accept", "application/json")

        target_region = region_from_crn(request_headers.get("Service-CRN", ""))
        if region is not None:
            base_url = region_base_url(region, self._base_url)
            if target_region and target_region != region:
                request_headers.pop("Service-CRN")
            target_region = region
        if target_region and target_region.lower() in self._skip_regions:
            raise SkippedRegionError(target_region)

        token = await self._token_provider.get_token()
        try:
            return await self._send(
                method,
                f"{base_url}{path}",
                headers={**request_headers, "Authorization": f"Bearer {token}"},
                params=params,
                json_body=json_body,
                timeout=timeout,
            )
        except ApiError as error:
            if error.status != 401:
                raise
        # A 401 can mean IAM invalidated the token before its expiry time. Get a new token and
        # retry once. If the retry also fails, its error is raised.
        token = await self._token_provider.get_token(rejected_token=token)
        return await self._send(
            method,
            f"{base_url}{path}",
            headers={**request_headers, "Authorization": f"Bearer {token}"},
            params=params,
            json_body=json_body,
            timeout=timeout,
        )

    async def _send(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        params: dict[str, Any] | None,
        json_body: Any,
        timeout: tuple[float, str],
    ) -> Any:
        """Send one request. ``timeout`` is the limit in seconds and the setting that sets it."""
        seconds, setting = timeout
        try:
            response = await self._http_client.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
                timeout=seconds,
            )
        except httpx.TimeoutException as error:
            raise RequestTimeoutError(seconds, setting) from error
        return _response_data_or_raise(response)


def _response_data_or_raise(response: httpx.Response) -> Any:
    content_type = response.headers.get("content-type", "")
    body: Any = response.text
    if "application/json" in content_type:
        with contextlib.suppress(ValueError):
            body = response.json()

    if response.is_success:
        return body
    raise ApiError(response.status_code, response.reason_phrase, body, str(response.url))
