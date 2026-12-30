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
"""Configuration, API key resolution, and a simple TTL cache."""

from __future__ import annotations

import asyncio
import importlib.metadata
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar
from urllib.parse import urlparse, urlunparse

import psutil
from pydantic import AliasChoices, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


_CLI_API_KEY_PREFIX = "--api-key="  # pragma: allowlist secret

_MIB = 2**20
# The decode worker alone uses about 140 MB after its imports, and it is replaced once a decode
# leaves it above half the cap, so the cap must be well above twice that.
_MIN_DECODE_MEMORY_MB = 512
_DEFAULT_DECODE_MEMORY_MIN_BYTES = 1024 * _MIB
_CGROUP_V2_MEMORY_MAX = Path("/sys/fs/cgroup/memory.max")
_CGROUP_V1_MEMORY_LIMIT = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
# cgroup v1 reports "no limit" as a huge number (2^63 rounded down to the page size).
_CGROUP_V1_NO_LIMIT = 2**60


def _read_memory_limit(path: Path) -> int | None:
    """A cgroup memory limit file's value, or ``None`` if it is missing, ``max`` or not a number."""
    try:
        value = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    return value if value > 0 else None


def total_memory_bytes(cgroup_v2: Path | None = None, cgroup_v1: Path | None = None) -> int:
    """Physical memory, or the cgroup (container) memory limit if that is lower.

    The cgroup v2 ``memory.max`` is used if it is a number; otherwise the cgroup v1
    ``memory.limit_in_bytes``, if it is below 2^60. The paths default to the standard locations.
    """
    total = int(psutil.virtual_memory().total)
    limit = _read_memory_limit(_CGROUP_V2_MEMORY_MAX if cgroup_v2 is None else cgroup_v2)
    if limit is None:
        limit = _read_memory_limit(_CGROUP_V1_MEMORY_LIMIT if cgroup_v1 is None else cgroup_v1)
        if limit is not None and limit >= _CGROUP_V1_NO_LIMIT:
            limit = None
    return total if limit is None else min(total, limit)


def default_decode_memory_bytes(total: int) -> int:
    """The default decode memory cap for ``total`` bytes of memory.

    A quarter of it, at least 1 GiB but at most half of it, and never below the 512 MiB minimum:
    1 GiB of memory gives 512 MiB, 16 GiB gives 4 GiB.
    """
    cap = min(max(_DEFAULT_DECODE_MEMORY_MIN_BYTES, total // 4), total // 2)
    return max(_MIN_DECODE_MEMORY_MB * _MIB, cap)


def package_version() -> str:
    """Return this package's installed version, or ``"unknown"`` if it is not installed.

    Reads the version from package metadata, so ``pyproject.toml`` is the only place to change it.
    In an uninstalled source checkout there is no metadata, so this returns ``"unknown"``.
    """
    try:
        return importlib.metadata.version("qiskit-ibm-runtime-mcp-server")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


_DEFAULT_QUANTUM_API_BASE_URL = "https://quantum.cloud.ibm.com/api"
_DEFAULT_IAM_BASE_URL = "https://iam.cloud.ibm.com"
_DEFAULT_RESOURCE_CONTROLLER_BASE_URL = "https://resource-controller.cloud.ibm.com"
_DEFAULT_ACCOUNTS_BASE_URL = "https://accounts.cloud.ibm.com"
_DEFAULT_USER_MANAGEMENT_BASE_URL = "https://user-management.cloud.ibm.com"
_DEFAULT_GLOBAL_CATALOG_BASE_URL = "https://globalcatalog.cloud.ibm.com/api/v1"
_DEFAULT_DOCS_BASE_URL = "https://quantum.cloud.ibm.com"
_DEFAULT_QUANTUM_RESOURCE_ID = "b6049020-80f4-11eb-a0f7-e35ec9b4054f"

_DEFAULT_CLOUD_DOMAIN = "cloud.ibm.com"

# Every per-service *_BASE_URL alias that IBM_CLOUD_API_BASE_URL can fill in, alongside the
# default it derives from when unset - see _apply_global_base_url_override below.
_OVERRIDABLE_BASE_URL_DEFAULTS = {
    "IBM_QUANTUM_API_BASE_URL": _DEFAULT_QUANTUM_API_BASE_URL,
    "IBM_CLOUD_IAM_API_BASE_URL": _DEFAULT_IAM_BASE_URL,
    "IBM_CLOUD_RESOURCE_CONTROLLER_API_BASE_URL": _DEFAULT_RESOURCE_CONTROLLER_BASE_URL,
    "IBM_CLOUD_ACCOUNTS_API_BASE_URL": _DEFAULT_ACCOUNTS_BASE_URL,
    "IBM_CLOUD_USER_MANAGEMENT_API_BASE_URL": _DEFAULT_USER_MANAGEMENT_BASE_URL,
    "IBM_CLOUD_GLOBAL_CATALOG_API_BASE_URL": _DEFAULT_GLOBAL_CATALOG_BASE_URL,
    "IBM_QUANTUM_DOCS_BASE_URL": _DEFAULT_DOCS_BASE_URL,
}


def _with_domain_replaced(url: str, new_domain: str) -> str:
    """Return ``url`` with its ``cloud.ibm.com`` domain replaced by ``new_domain``.

    The subdomain and path stay the same. For example, ``https://quantum.cloud.ibm.com/api`` with
    ``new_domain="example.cloud.ibm.com"`` becomes ``https://quantum.example.cloud.ibm.com/api``.
    """
    parsed = urlparse(url)
    new_netloc = parsed.netloc[: -len(_DEFAULT_CLOUD_DOMAIN)] + new_domain
    return urlunparse(parsed._replace(netloc=new_netloc))


def resolve_api_key(argv: list[str], env: dict[str, str | None]) -> str | None:
    """Resolve the IBM Cloud API key from CLI args or environment variables.

    The most explicit source wins: CLI arg, then the custom-named env var, then the standard env
    var, then ``QISKIT_IBM_TOKEN``, the variable that earlier versions of this server (and
    qiskit-ibm-runtime) read, so existing configurations keep working. The function takes its inputs as arguments, so tests do not need to change ``sys.argv`` or
    ``os.environ``.

    Args:
        argv: Command-line arguments without the program name, for example ``sys.argv[1:]``.
        env: Environment variables, for example a copy of ``os.environ``.

    Returns:
        The resolved API key, or ``None`` if no source has one.
    """
    cli_arg = next((arg for arg in argv if arg.startswith(_CLI_API_KEY_PREFIX)), None)
    if cli_arg is not None:
        return cli_arg[len(_CLI_API_KEY_PREFIX) :]

    custom_var_name = env.get("IBM_CLOUD_API_KEY_ENV_VAR")
    if custom_var_name:
        return env.get(custom_var_name)

    api_key = env.get("IBM_CLOUD_API_KEY")
    if api_key is not None:
        return api_key
    return env.get("QISKIT_IBM_TOKEN")


def drop_none(values: dict[str, Any]) -> dict[str, Any]:
    """Return ``values`` without the keys whose value is ``None``.

    This keeps unset query params out of the request, instead of sending them as empty strings.
    """
    return {key: value for key, value in values.items() if value is not None}


class EnvironmentVariables(BaseSettings):
    """Validated environment configuration.

    ``IBM_CLOUD_API_KEY_ENV_VAR`` is not a field. :func:`resolve_api_key` reads it before this
    schema is validated.
    """

    model_config = SettingsConfigDict(extra="ignore")

    # No key (unset or empty) selects public mode: the server offers only the tools that read
    # public data. See :attr:`public_mode`.
    ibm_cloud_api_key: str | None = Field(default=None, alias="IBM_CLOUD_API_KEY")
    # QISKIT_IBM_RUNTIME_MCP_INSTANCE is the name earlier versions of this server read.
    ibm_quantum_service_crn: str | None = Field(
        default=None,
        validation_alias=AliasChoices("IBM_QUANTUM_SERVICE_CRN", "QISKIT_IBM_RUNTIME_MCP_INSTANCE"),
    )
    ibm_cloud_api_base_url: str | None = Field(default=None, alias="IBM_CLOUD_API_BASE_URL")
    read_only_mode: bool = Field(default=False, alias="READ_ONLY_MODE")
    ibm_quantum_api_base_url: str = Field(
        default=_DEFAULT_QUANTUM_API_BASE_URL, min_length=1, alias="IBM_QUANTUM_API_BASE_URL"
    )
    ibm_quantum_api_version: str | None = Field(default=None, alias="IBM_QUANTUM_API_VERSION")
    ibm_quantum_mcp_skip_regions: str = Field(default="", alias="IBM_QUANTUM_MCP_SKIP_REGIONS")
    ibm_quantum_mcp_region_timeout_seconds: float = Field(
        default=60.0, gt=0, alias="IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS"
    )
    ibm_quantum_mcp_executor_max_shots: int = Field(
        default=10_000_000, gt=0, alias="IBM_QUANTUM_MCP_EXECUTOR_MAX_SHOTS"
    )
    ibm_quantum_mcp_dry_run_timeout: float = Field(
        default=120.0, gt=0, alias="IBM_QUANTUM_MCP_DRY_RUN_TIMEOUT"
    )
    ibm_quantum_mcp_large_response_timeout_seconds: float = Field(
        default=120.0, gt=0, alias="IBM_QUANTUM_MCP_LARGE_RESPONSE_TIMEOUT_SECONDS"
    )
    # The job_get_results answer budget. The minimum leaves room for its keys and notes.
    ibm_quantum_mcp_results_answer_max_chars: int = Field(
        default=200_000, ge=10_000, alias="IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS"
    )
    ibm_quantum_mcp_decode_memory_mb: int | None = Field(
        default=None, alias="IBM_QUANTUM_MCP_DECODE_MEMORY_MB"
    )
    ibm_quantum_mcp_decode_cpu_seconds: float = Field(
        default=20.0, gt=0, alias="IBM_QUANTUM_MCP_DECODE_CPU_SECONDS"
    )
    ibm_quantum_mcp_decode_timeout_seconds: float = Field(
        default=30.0, gt=0, alias="IBM_QUANTUM_MCP_DECODE_TIMEOUT_SECONDS"
    )
    ibm_cloud_iam_api_base_url: str = Field(
        default=_DEFAULT_IAM_BASE_URL, min_length=1, alias="IBM_CLOUD_IAM_API_BASE_URL"
    )
    ibm_cloud_resource_controller_api_base_url: str = Field(
        default=_DEFAULT_RESOURCE_CONTROLLER_BASE_URL,
        min_length=1,
        alias="IBM_CLOUD_RESOURCE_CONTROLLER_API_BASE_URL",
    )
    ibm_cloud_accounts_api_base_url: str = Field(
        default=_DEFAULT_ACCOUNTS_BASE_URL, min_length=1, alias="IBM_CLOUD_ACCOUNTS_API_BASE_URL"
    )
    ibm_cloud_user_management_api_base_url: str = Field(
        default=_DEFAULT_USER_MANAGEMENT_BASE_URL,
        min_length=1,
        alias="IBM_CLOUD_USER_MANAGEMENT_API_BASE_URL",
    )
    ibm_cloud_global_catalog_api_base_url: str = Field(
        default=_DEFAULT_GLOBAL_CATALOG_BASE_URL,
        min_length=1,
        alias="IBM_CLOUD_GLOBAL_CATALOG_API_BASE_URL",
    )
    ibm_quantum_docs_base_url: str = Field(
        default=_DEFAULT_DOCS_BASE_URL, min_length=1, alias="IBM_QUANTUM_DOCS_BASE_URL"
    )
    ibm_quantum_resource_id: str = Field(
        default=_DEFAULT_QUANTUM_RESOURCE_ID, min_length=1, alias="IBM_QUANTUM_RESOURCE_ID"
    )

    @field_validator("ibm_cloud_api_key")
    @classmethod
    def _empty_key_is_no_key(cls, value: str | None) -> str | None:
        return value or None

    @property
    def public_mode(self) -> bool:
        """Whether the server runs without an API key, on public data only."""
        return self.ibm_cloud_api_key is None

    @property
    def skip_regions(self) -> frozenset[str]:
        """The regions to skip, from the comma-separated ``IBM_QUANTUM_MCP_SKIP_REGIONS``, lower case."""
        return frozenset(
            part.strip().lower()
            for part in self.ibm_quantum_mcp_skip_regions.split(",")
            if part.strip()
        )

    @field_validator("ibm_quantum_mcp_decode_memory_mb")
    @classmethod
    def _check_decode_memory_mb(cls, value: int | None) -> int | None:
        if value is not None and value != 0 and value < _MIN_DECODE_MEMORY_MB:
            raise ValueError(
                f"must be 0 (no memory cap) or at least {_MIN_DECODE_MEMORY_MB} MB "
                f"(1-{_MIN_DECODE_MEMORY_MB - 1} is rejected): the decode worker alone uses about "
                "140 MB, and it is replaced above half the cap"
            )
        return value

    @property
    def decode_memory_limit_bytes(self) -> int | None:
        """The decode worker's memory cap in bytes, or ``None`` if the cap is off.

        Unset means :func:`default_decode_memory_bytes` of the physical memory, or of the cgroup
        memory limit on Linux if that is lower.
        """
        mb = self.ibm_quantum_mcp_decode_memory_mb
        if mb == 0:
            return None
        if mb is not None:
            return mb * _MIB
        return default_decode_memory_bytes(total_memory_bytes())

    @model_validator(mode="before")
    @classmethod
    def _apply_global_base_url_override(cls, data: Any) -> Any:
        """Fill in each unset per-service ``*_BASE_URL`` from ``IBM_CLOUD_API_BASE_URL``.

        A per-service variable that is set always wins. This only fills in a key that is absent or
        empty. The override is a bare domain, for example ``example.cloud.ibm.com``. If it starts with
        ``http://`` or ``https://``, the prefix is removed.
        """
        if not isinstance(data, dict):
            return data

        override = data.get("IBM_CLOUD_API_BASE_URL")
        if not override:
            return data

        new_domain = override.split("://", 1)[-1]
        for alias, default_url in _OVERRIDABLE_BASE_URL_DEFAULTS.items():
            if not data.get(alias):
                data[alias] = _with_domain_replaced(default_url, new_domain)
        return data


def validate_environment(config: dict[str, object]) -> EnvironmentVariables:
    """Validate raw configuration. On failure, exit the process.

    If validation fails, this prints ``Invalid environment configuration:`` to stderr, followed by
    one ``  - <field>: <message>`` line per error. Then it exits with status 1. stdout is the MCP
    stdio transport and never carries diagnostics.

    Args:
        config: Raw configuration values, usually from ``os.environ`` with the resolved API key
            added as ``IBM_CLOUD_API_KEY``.

    Returns:
        The validated environment configuration.
    """
    try:
        return EnvironmentVariables.model_validate(config)
    except ValidationError as exc:
        messages = [
            f"  - {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        ]
        print(f"Invalid environment configuration:\n{chr(10).join(messages)}", file=sys.stderr)
        sys.exit(1)


K = TypeVar("K")
V = TypeVar("V")


class TtlCache(Generic[K, V]):
    """A get-or-load cache with a time-to-live, a size limit, and one shared load per key.

    Callers that ask for a key while it is loading wait for that one load, instead of each starting
    their own. The load runs as its own task, so a caller that gives up (for example on a timeout)
    does not cancel it for the others, and its result is still cached. A failed ``load`` is not
    cached, and every caller waiting for it gets the error.

    ``max_entries`` is a limit on the number of entries. When it is reached, expired entries go
    first, then the oldest ones. It is ``None`` (no limit) by default.
    """

    def __init__(self, ttl_seconds: float, max_entries: int | None = None) -> None:
        if max_entries is not None and max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries!r}")
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        # Value, expiry time, and the time it was loaded, on the monotonic clock.
        self._entries: dict[K, tuple[V, float, float]] = {}
        self._loading: dict[K, asyncio.Future[V]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    async def get(self, key: K, load: Callable[[], Awaitable[V]]) -> V:
        """Return the cached value for ``key``, loading it if absent or expired."""
        value, _ = await self.get_with_age(key, load)
        return value

    async def get_with_age(self, key: K, load: Callable[[], Awaitable[V]]) -> tuple[V, float]:
        """Like :meth:`get`, and also return how many seconds ago the value was loaded.

        A value that this call loaded, or that it waited for, has an age of 0.
        """
        cached = self._entries.get(key)
        if cached is not None:
            value, expires_at, loaded_at = cached
            now = time.monotonic()
            if now < expires_at:
                return value, now - loaded_at

        pending = self._loading.get(key)
        if pending is None:
            pending = asyncio.ensure_future(self._load_and_store(key, load))
            self._loading[key] = pending
        # ``shield`` keeps a caller's cancellation or timeout from cancelling the shared load.
        return await asyncio.shield(pending), 0.0

    async def _load_and_store(self, key: K, load: Callable[[], Awaitable[V]]) -> V:
        try:
            value = await load()
            now = time.monotonic()
            self._make_room(now)
            self._entries[key] = (value, now + self._ttl_seconds, now)
            return value
        finally:
            self._loading.pop(key, None)

    def _make_room(self, now: float) -> None:
        if self._max_entries is None:
            return
        for key in [k for k, (_, expires_at, _) in self._entries.items() if expires_at <= now]:
            del self._entries[key]
        while len(self._entries) >= self._max_entries:
            del self._entries[next(iter(self._entries))]
