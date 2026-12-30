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
"""Tests for utils.py: config validation, api-key resolution, and TtlCache."""

from __future__ import annotations

import asyncio
import importlib.metadata
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from qiskit_ibm_runtime_mcp_server.utils import (
    EnvironmentVariables,
    TtlCache,
    default_decode_memory_bytes,
    package_version,
    resolve_api_key,
    total_memory_bytes,
)


if TYPE_CHECKING:
    from pathlib import Path


class TestResolveApiKey:
    def test_prefers_cli_arg(self) -> None:
        assert (
            resolve_api_key(["--api-key=from-cli"], {"IBM_CLOUD_API_KEY": "from-env"}) == "from-cli"
        )

    def test_falls_back_to_custom_env_var(self) -> None:
        env = {"IBM_CLOUD_API_KEY_ENV_VAR": "MY_KEY", "MY_KEY": "from-custom-var"}
        assert resolve_api_key([], env) == "from-custom-var"

    def test_custom_env_var_set_but_empty_does_not_fall_through(self) -> None:
        env = {
            "IBM_CLOUD_API_KEY_ENV_VAR": "MY_KEY",
            "MY_KEY": "",
            "IBM_CLOUD_API_KEY": "from-default-var",
        }
        assert resolve_api_key([], env) == ""

    def test_falls_back_to_default_env_var(self) -> None:
        assert resolve_api_key([], {"IBM_CLOUD_API_KEY": "from-env"}) == "from-env"

    def test_returns_none_when_nothing_resolves(self) -> None:
        assert resolve_api_key([], {}) is None

    def test_falls_back_to_qiskit_ibm_token(self) -> None:
        assert resolve_api_key([], {"QISKIT_IBM_TOKEN": "from-qiskit"}) == "from-qiskit"

    def test_prefers_ibm_cloud_api_key_over_qiskit_ibm_token(self) -> None:
        env = {"IBM_CLOUD_API_KEY": "from-env", "QISKIT_IBM_TOKEN": "from-qiskit"}
        assert resolve_api_key([], env) == "from-env"


class TestEnvironmentVariables:
    def test_defaults(self) -> None:
        config = EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "k"})
        assert config.ibm_quantum_api_base_url == "https://quantum.cloud.ibm.com/api"
        assert config.ibm_quantum_service_crn is None
        assert config.ibm_quantum_resource_id == "b6049020-80f4-11eb-a0f7-e35ec9b4054f"
        assert config.ibm_cloud_api_base_url is None
        assert config.read_only_mode is False

    def test_default_instance_falls_back_to_the_earlier_variable(self) -> None:
        config = EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "k", "QISKIT_IBM_RUNTIME_MCP_INSTANCE": "crn:old"}
        )
        assert config.ibm_quantum_service_crn == "crn:old"

    def test_default_instance_prefers_ibm_quantum_service_crn(self) -> None:
        config = EnvironmentVariables.model_validate(
            {
                "IBM_CLOUD_API_KEY": "k",
                "IBM_QUANTUM_SERVICE_CRN": "crn:new",
                "QISKIT_IBM_RUNTIME_MCP_INSTANCE": "crn:old",
            }
        )
        assert config.ibm_quantum_service_crn == "crn:new"

    def test_read_only_mode_parses_truthy_strings(self) -> None:
        for value in ("true", "True", "1", "yes"):
            config = EnvironmentVariables.model_validate(
                {"IBM_CLOUD_API_KEY": "k", "READ_ONLY_MODE": value}
            )
            assert config.read_only_mode is True, f"expected True for {value!r}"

    def test_read_only_mode_parses_falsy_strings(self) -> None:
        for value in ("false", "False", "0"):
            config = EnvironmentVariables.model_validate(
                {"IBM_CLOUD_API_KEY": "k", "READ_ONLY_MODE": value}
            )
            assert config.read_only_mode is False, f"expected False for {value!r}"

    def test_missing_api_key_selects_public_mode(self) -> None:
        config = EnvironmentVariables.model_validate({})
        assert config.ibm_cloud_api_key is None
        assert config.public_mode is True

    def test_unknown_keys_ignored(self) -> None:
        config = EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "k", "SOME_UNRELATED_VAR": "x"}
        )
        assert config.ibm_cloud_api_key == "k"


class TestGlobalBaseUrlOverride:
    def test_applies_to_all_services_when_none_set(self) -> None:
        config = EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "k", "IBM_CLOUD_API_BASE_URL": "stage.cloud.ibm.com"}
        )
        assert config.ibm_quantum_api_base_url == "https://quantum.stage.cloud.ibm.com/api"
        assert config.ibm_cloud_iam_api_base_url == "https://iam.stage.cloud.ibm.com"
        assert (
            config.ibm_cloud_resource_controller_api_base_url
            == "https://resource-controller.stage.cloud.ibm.com"
        )
        assert config.ibm_cloud_accounts_api_base_url == "https://accounts.stage.cloud.ibm.com"
        assert (
            config.ibm_cloud_user_management_api_base_url
            == "https://user-management.stage.cloud.ibm.com"
        )
        assert (
            config.ibm_cloud_global_catalog_api_base_url
            == "https://globalcatalog.stage.cloud.ibm.com/api/v1"
        )
        assert config.ibm_quantum_docs_base_url == "https://quantum.stage.cloud.ibm.com"

    def test_explicit_service_url_wins_over_global_override(self) -> None:
        config = EnvironmentVariables.model_validate(
            {
                "IBM_CLOUD_API_KEY": "k",
                "IBM_CLOUD_API_BASE_URL": "stage.cloud.ibm.com",
                "IBM_QUANTUM_API_BASE_URL": "https://custom.example.com/api",
            }
        )
        assert config.ibm_quantum_api_base_url == "https://custom.example.com/api"
        assert config.ibm_cloud_iam_api_base_url == "https://iam.stage.cloud.ibm.com"

    def test_strips_leading_scheme(self) -> None:
        config = EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "k", "IBM_CLOUD_API_BASE_URL": "https://stage.cloud.ibm.com"}
        )
        assert config.ibm_quantum_api_base_url == "https://quantum.stage.cloud.ibm.com/api"

    def test_empty_override_is_a_no_op(self) -> None:
        config = EnvironmentVariables.model_validate(
            {"IBM_CLOUD_API_KEY": "k", "IBM_CLOUD_API_BASE_URL": ""}
        )
        assert config.ibm_quantum_api_base_url == "https://quantum.cloud.ibm.com/api"
        assert config.ibm_quantum_docs_base_url == "https://quantum.cloud.ibm.com"

    def test_docs_base_url_can_be_set_on_its_own(self) -> None:
        config = EnvironmentVariables.model_validate(
            {
                "IBM_CLOUD_API_KEY": "k",
                "IBM_CLOUD_API_BASE_URL": "stage.cloud.ibm.com",
                "IBM_QUANTUM_DOCS_BASE_URL": "https://docs.example.com",
            }
        )
        assert config.ibm_quantum_docs_base_url == "https://docs.example.com"


class TestPackageVersion:
    def test_returns_the_installed_version(self) -> None:
        assert package_version() == importlib.metadata.version("qiskit-ibm-runtime-mcp-server")

    def test_falls_back_to_unknown_when_package_not_found(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _raise(name: str) -> str:
            raise importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(importlib.metadata, "version", _raise)

        assert package_version() == "unknown"


class TestTtlCache:
    @pytest.mark.asyncio
    async def test_loads_once_then_serves_from_cache(self) -> None:
        cache: TtlCache[str, int] = TtlCache(ttl_seconds=60)
        calls = 0

        async def load() -> int:
            nonlocal calls
            calls += 1
            return 42

        assert await cache.get("k", load) == 42
        assert await cache.get("k", load) == 42
        assert calls == 1

    @pytest.mark.asyncio
    async def test_reloads_after_ttl_expiry(self) -> None:
        cache: TtlCache[str, int] = TtlCache(ttl_seconds=0.01)
        calls = 0

        async def load() -> int:
            nonlocal calls
            calls += 1
            return calls

        assert await cache.get("k", load) == 1
        await asyncio.sleep(0.02)
        assert await cache.get("k", load) == 2

    @pytest.mark.asyncio
    async def test_keys_are_independent(self) -> None:
        cache: TtlCache[str, str] = TtlCache(ttl_seconds=60)
        assert await cache.get("a", lambda: _async_return("A")) == "A"
        assert await cache.get("b", lambda: _async_return("B")) == "B"


async def _async_return(value: str) -> str:
    return value


class TestTtlCacheSharedLoads:
    @pytest.mark.asyncio
    async def test_concurrent_callers_share_one_load(self) -> None:
        cache: TtlCache[str, int] = TtlCache(ttl_seconds=60)
        calls = 0

        async def load() -> int:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.02)
            return calls

        results = await asyncio.gather(*(cache.get("k", load) for _ in range(5)))

        assert results == [1] * 5
        assert calls == 1

    @pytest.mark.asyncio
    async def test_concurrent_callers_for_different_keys_load_separately(self) -> None:
        cache: TtlCache[str, str] = TtlCache(ttl_seconds=60)

        async def load(value: str) -> str:
            await asyncio.sleep(0.01)
            return value

        a, b = await asyncio.gather(
            cache.get("a", lambda: load("A")), cache.get("b", lambda: load("B"))
        )

        assert (a, b) == ("A", "B")

    @pytest.mark.asyncio
    async def test_a_failed_shared_load_fails_every_waiter_and_is_not_cached(self) -> None:
        cache: TtlCache[str, int] = TtlCache(ttl_seconds=60)
        calls = 0

        async def load() -> int:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            if calls == 1:
                raise RuntimeError("boom")
            return calls

        results = await asyncio.gather(
            *(cache.get("k", load) for _ in range(3)), return_exceptions=True
        )

        assert [type(r) for r in results] == [RuntimeError] * 3
        assert calls == 1
        assert await cache.get("k", load) == 2

    @pytest.mark.asyncio
    async def test_a_caller_that_gives_up_does_not_cancel_the_load_for_the_others(self) -> None:
        cache: TtlCache[str, int] = TtlCache(ttl_seconds=60)
        calls = 0

        async def load() -> int:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return 7

        impatient = asyncio.ensure_future(asyncio.wait_for(cache.get("k", load), 0.01))
        patient = asyncio.ensure_future(cache.get("k", load))

        with pytest.raises(asyncio.TimeoutError):
            await impatient
        assert await patient == 7
        assert calls == 1

    @pytest.mark.asyncio
    async def test_the_result_of_a_load_nobody_waits_for_is_still_cached(self) -> None:
        cache: TtlCache[str, int] = TtlCache(ttl_seconds=60)
        calls = 0

        async def load() -> int:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.03)
            return 9

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(cache.get("k", load), 0.01)
        await asyncio.sleep(0.05)

        assert await cache.get("k", load) == 9
        assert calls == 1


class TestTtlCacheSize:
    @pytest.mark.asyncio
    async def test_keeps_at_most_max_entries_and_drops_the_oldest(self) -> None:
        cache: TtlCache[str, str] = TtlCache(ttl_seconds=60, max_entries=2)
        loads: list[str] = []

        def loader(key: str) -> Any:
            async def load() -> str:
                loads.append(key)
                return key.upper()

            return load

        for key in ("a", "b", "c"):
            await cache.get(key, loader(key))
        loads.clear()

        await cache.get("b", loader("b"))
        await cache.get("c", loader("c"))
        assert loads == []
        await cache.get("a", loader("a"))
        assert loads == ["a"]

    @pytest.mark.asyncio
    async def test_expired_entries_are_dropped_before_live_ones(self) -> None:
        cache: TtlCache[str, str] = TtlCache(ttl_seconds=0.02, max_entries=2)
        await cache.get("old", lambda: _async_return("O"))
        await asyncio.sleep(0.03)
        cache._ttl_seconds = 60  # later entries live long
        await cache.get("new1", lambda: _async_return("1"))
        await cache.get("new2", lambda: _async_return("2"))

        assert len(cache) == 2
        assert "old" not in cache

    @pytest.mark.asyncio
    async def test_has_no_limit_by_default(self) -> None:
        cache: TtlCache[int, int] = TtlCache(ttl_seconds=60)
        for n in range(200):
            await cache.get(n, lambda n=n: _async_return(n))  # type: ignore[misc]

        assert len(cache) == 200

    def test_a_limit_below_one_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_entries"):
            TtlCache(ttl_seconds=60, max_entries=0)


class TestTtlCacheAge:
    @pytest.mark.asyncio
    async def test_a_fresh_load_has_age_zero_and_a_hit_reports_how_old_it_is(self) -> None:
        cache: TtlCache[str, int] = TtlCache(ttl_seconds=60)

        value, age = await cache.get_with_age("k", lambda: _async_return_int(5))
        assert (value, age) == (5, 0.0)

        await asyncio.sleep(0.03)
        value, age = await cache.get_with_age("k", lambda: _async_return_int(6))

        assert value == 5
        assert 0.02 <= age < 1.0


async def _async_return_int(value: int) -> int:
    return value


class TestSkipRegions:
    @staticmethod
    def _config(**overrides: object) -> EnvironmentVariables:
        return EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "k", **overrides})

    def test_default_skips_nothing(self) -> None:
        assert self._config().skip_regions == frozenset()

    def test_parses_comma_separated_list_trimmed_and_lower_case(self) -> None:
        config = self._config(IBM_QUANTUM_MCP_SKIP_REGIONS=" IN-Che, eu-de ,,")
        assert config.skip_regions == frozenset({"in-che", "eu-de"})


class TestRegionTimeout:
    @staticmethod
    def _config(**overrides: object) -> EnvironmentVariables:
        return EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "k", **overrides})

    def test_default_is_60_seconds(self) -> None:
        assert self._config().ibm_quantum_mcp_region_timeout_seconds == 60.0

    def test_reads_the_setting(self) -> None:
        config = self._config(IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS="60")
        assert config.ibm_quantum_mcp_region_timeout_seconds == 60.0

    @pytest.mark.parametrize("value", ["0", "-5", "abc"])
    def test_rejects_zero_negative_and_non_numbers(self, value: str) -> None:
        with pytest.raises(ValidationError):
            self._config(IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS=value)


class TestResultsAnswerBudget:
    @staticmethod
    def _config(**overrides: object) -> EnvironmentVariables:
        return EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "k", **overrides})

    def test_default_is_200000_characters(self) -> None:
        assert self._config().ibm_quantum_mcp_results_answer_max_chars == 200_000

    def test_reads_the_setting(self) -> None:
        config = self._config(IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS="50000")
        assert config.ibm_quantum_mcp_results_answer_max_chars == 50_000

    @pytest.mark.parametrize("value", ["9999", "0", "-1", "abc", "1.5"])
    def test_rejects_values_below_10000_and_non_integers(self, value: str) -> None:
        with pytest.raises(ValidationError):
            self._config(IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS=value)


class TestDecodeSettings:
    def _config(self, **env: str) -> EnvironmentVariables:
        return EnvironmentVariables.model_validate({"IBM_CLOUD_API_KEY": "key", **env})

    def test_defaults(self) -> None:
        config = self._config()
        assert config.ibm_quantum_mcp_decode_memory_mb is None
        assert config.ibm_quantum_mcp_decode_cpu_seconds == 20.0
        assert config.ibm_quantum_mcp_decode_timeout_seconds == 30.0

    def test_the_default_memory_cap_is_a_quarter_of_physical_memory_and_at_least_1_gib(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        total = SimpleNamespace(total=32 * 2**30)
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.utils.psutil.virtual_memory", lambda: total
        )
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.utils._CGROUP_V2_MEMORY_MAX", tmp_path / "none"
        )
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.utils._CGROUP_V1_MEMORY_LIMIT", tmp_path / "none"
        )
        assert self._config().decode_memory_limit_bytes == 8 * 2**30

        total.total = 2 * 2**30
        assert self._config().decode_memory_limit_bytes == 2**30

    def test_an_explicit_memory_cap_is_in_mib(self) -> None:
        assert self._config(IBM_QUANTUM_MCP_DECODE_MEMORY_MB="600").decode_memory_limit_bytes == (
            600 * 2**20
        )

    def test_zero_turns_the_memory_cap_off(self) -> None:
        assert self._config(IBM_QUANTUM_MCP_DECODE_MEMORY_MB="0").decode_memory_limit_bytes is None

    @pytest.mark.parametrize("value", ["1", "255", "511", "-1"])
    def test_a_memory_cap_below_the_minimum_is_rejected(self, value: str) -> None:
        with pytest.raises(ValidationError, match="1-511 is rejected"):
            self._config(IBM_QUANTUM_MCP_DECODE_MEMORY_MB=value)

    def test_the_minimum_memory_cap_is_accepted(self) -> None:
        config = self._config(IBM_QUANTUM_MCP_DECODE_MEMORY_MB="512")
        assert config.decode_memory_limit_bytes == 512 * 2**20

    @pytest.mark.parametrize(
        ("total_gib", "cap_mib"),
        [(0.5, 512), (1, 512), (2, 1024), (3, 1024), (4, 1024), (16, 4096), (32, 8192)],
    )
    def test_the_default_cap_for_a_memory_size(self, total_gib: float, cap_mib: int) -> None:
        assert default_decode_memory_bytes(int(total_gib * 2**30)) == cap_mib * 2**20

    def test_the_default_cap_follows_the_cgroup_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.utils.psutil.virtual_memory",
            lambda: SimpleNamespace(total=2**36),
        )
        limit = tmp_path / "memory.max"
        limit.write_text(f"{2**30}\n")
        monkeypatch.setattr("qiskit_ibm_runtime_mcp_server.utils._CGROUP_V2_MEMORY_MAX", limit)
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.utils._CGROUP_V1_MEMORY_LIMIT", tmp_path / "none"
        )

        assert self._config().decode_memory_limit_bytes == 512 * 2**20

    @pytest.mark.parametrize(
        "name", ["IBM_QUANTUM_MCP_DECODE_CPU_SECONDS", "IBM_QUANTUM_MCP_DECODE_TIMEOUT_SECONDS"]
    )
    def test_cpu_and_timeout_must_be_positive(self, name: str) -> None:
        with pytest.raises(ValidationError):
            self._config(**{name: "0"})


class TestTotalMemory:
    _PHYSICAL = 64 * 2**30

    @pytest.fixture(autouse=True)
    def _physical(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "qiskit_ibm_runtime_mcp_server.utils.psutil.virtual_memory",
            lambda: SimpleNamespace(total=self._PHYSICAL),
        )

    def _files(self, tmp_path: Path, v2: str | None, v1: str | None) -> tuple[Path, Path]:
        v2_path, v1_path = tmp_path / "memory.max", tmp_path / "memory.limit_in_bytes"
        if v2 is not None:
            v2_path.write_text(v2)
        if v1 is not None:
            v1_path.write_text(v1)
        return v2_path, v1_path

    def test_no_cgroup_files_means_physical_memory(self, tmp_path: Path) -> None:
        assert total_memory_bytes(*self._files(tmp_path, None, None)) == self._PHYSICAL

    def test_a_numeric_v2_limit_is_used(self, tmp_path: Path) -> None:
        assert total_memory_bytes(*self._files(tmp_path, "1073741824\n", None)) == 2**30

    def test_v2_max_falls_back_to_v1(self, tmp_path: Path) -> None:
        assert total_memory_bytes(*self._files(tmp_path, "max\n", str(2**31))) == 2**31

    def test_a_v1_no_limit_value_is_ignored(self, tmp_path: Path) -> None:
        no_limit = str(9223372036854771712)  # 2^63 rounded down to the page size
        assert total_memory_bytes(*self._files(tmp_path, None, no_limit)) == self._PHYSICAL

    def test_a_limit_above_physical_memory_is_capped(self, tmp_path: Path) -> None:
        assert total_memory_bytes(*self._files(tmp_path, str(2**40), None)) == self._PHYSICAL

    def test_unreadable_or_non_numeric_files_are_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "memory.max").mkdir()  # reading a directory raises OSError
        v1 = tmp_path / "memory.limit_in_bytes"
        v1.write_text("garbage")
        assert total_memory_bytes(tmp_path / "memory.max", v1) == self._PHYSICAL

    def test_a_zero_limit_is_ignored(self, tmp_path: Path) -> None:
        assert total_memory_bytes(*self._files(tmp_path, "0", None)) == self._PHYSICAL
