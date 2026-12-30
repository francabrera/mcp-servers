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
"""Tests for domains/enrichment.py: shared batched user-profile enrichment."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains.enrichment import (
    enrich_all_with_user_profiles,
    enrich_with_user_profile,
    lookup_user_profiles,
    user_summary,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_USER_MGMT_BASE_URL = "https://user-management.example.com"
_HEADERS = {"Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"}


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_token.return_value = "tok-123"
    provider.get_account_id.return_value = "account-1"
    return provider


@pytest.fixture
def user_profiles_cache() -> TtlCache[str, dict[str, dict[str, object]]]:
    return TtlCache(ttl_seconds=300)


@pytest.fixture
def user_management_client(
    http_client: httpx.AsyncClient, token_provider: AsyncMock
) -> RuntimeClient:
    return RuntimeClient(http_client, token_provider, _USER_MGMT_BASE_URL, _HEADERS)


class TestUserSummary:
    def test_joins_firstname_and_lastname(self) -> None:
        assert user_summary({"firstname": "Ada", "lastname": "Lovelace", "email": "a@x.com"}) == {
            "user_name": "Ada Lovelace",
            "user_email": "a@x.com",
        }

    def test_firstname_only(self) -> None:
        assert user_summary({"firstname": "Ada", "email": "a@x.com"}) == {
            "user_name": "Ada",
            "user_email": "a@x.com",
        }

    def test_lastname_only(self) -> None:
        assert user_summary({"lastname": "Lovelace"}) == {
            "user_name": "Lovelace",
            "user_email": None,
        }

    def test_neither_name_present_is_none(self) -> None:
        assert user_summary({"email": "a@x.com"}) == {"user_name": None, "user_email": "a@x.com"}

    def test_none_profile_is_all_none(self) -> None:
        assert user_summary(None) == {"user_name": None, "user_email": None}


class TestLookupUserProfiles:
    @pytest.mark.asyncio
    @respx.mock
    async def test_batches_ids_into_one_comma_separated_search_call(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"iam_id": "IBMid-1", "firstname": "Ada", "lastname": "Lovelace"},
                        {"iam_id": "IBMid-2", "firstname": "Grace", "lastname": "Hopper"},
                    ]
                },
            )
        )

        profiles = await lookup_user_profiles(
            user_management_client,
            token_provider,
            "account-1",
            user_profiles_cache,
            ["IBMid-1", "IBMid-2"],
        )

        assert route.call_count == 1
        sent_params = route.calls.last.request.url.params
        assert sent_params["search"] == "iam_id:IBMid-1,iam_id:IBMid-2"
        assert sent_params["limit"] == "100"
        assert profiles["IBMid-1"]["firstname"] == "Ada"
        assert profiles["IBMid-2"]["firstname"] == "Grace"

    @pytest.mark.asyncio
    @respx.mock
    async def test_dedupes_and_sorts_ids_before_building_cache_key(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )

        # Same set of ids, different input order and with a duplicate - must hit the API
        # exactly once (shared cache key) with ids deduped and sorted.
        await lookup_user_profiles(
            user_management_client,
            token_provider,
            "account-1",
            user_profiles_cache,
            ["IBMid-2", "IBMid-1"],
        )
        await lookup_user_profiles(
            user_management_client,
            token_provider,
            "account-1",
            user_profiles_cache,
            ["IBMid-1", "IBMid-2", "IBMid-1"],
        )

        assert route.call_count == 1
        sent_params = route.calls.last.request.url.params
        assert sent_params["search"] == "iam_id:IBMid-1,iam_id:IBMid-2"

    @pytest.mark.asyncio
    async def test_empty_ids_returns_empty_map_without_a_call(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        with respx.mock:
            route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
                return_value=httpx.Response(200, json={"resources": []})
            )
            profiles = await lookup_user_profiles(
                user_management_client, token_provider, "account-1", user_profiles_cache, []
            )
            assert profiles == {}
            assert not route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_degrades_to_empty_map_on_any_failure(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )

        profiles = await lookup_user_profiles(
            user_management_client, token_provider, "account-1", user_profiles_cache, ["IBMid-1"]
        )

        assert profiles == {}

    @pytest.mark.asyncio
    @respx.mock
    async def test_caches_result_across_calls_with_the_same_id_set(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"iam_id": "IBMid-1", "firstname": "Ada"}]}
            )
        )

        await lookup_user_profiles(
            user_management_client, token_provider, "account-1", user_profiles_cache, ["IBMid-1"]
        )
        await lookup_user_profiles(
            user_management_client, token_provider, "account-1", user_profiles_cache, ["IBMid-1"]
        )

        assert route.call_count == 1


class TestEnrichWithUserProfile:
    @pytest.mark.asyncio
    @respx.mock
    async def test_resolves_user_name_and_email(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "iam_id": "IBMid-1",
                            "firstname": "Ada",
                            "lastname": "Lovelace",
                            "email": "ada@example.com",
                        }
                    ]
                },
            )
        )

        result = await enrich_with_user_profile(
            {"id": "job-1", "user_id": "IBMid-1"},
            user_management_client,
            token_provider,
            "account-1",
            user_profiles_cache,
        )

        assert result == {
            "id": "job-1",
            "user_id": "IBMid-1",
            "user_name": "Ada Lovelace",
            "user_email": "ada@example.com",
        }

    @pytest.mark.asyncio
    @respx.mock
    async def test_item_with_no_user_id_is_returned_completely_unchanged(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )

        item = {"id": "job-1"}
        result = await enrich_with_user_profile(
            item, user_management_client, token_provider, "account-1", user_profiles_cache
        )

        # No user_name/user_email keys added at all - not even set to None - and no lookup call.
        assert result == {"id": "job-1"}
        assert "user_name" not in result
        assert "user_email" not in result
        assert not route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_unresolvable_user_id_still_gets_none_valued_keys(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(200, json={"resources": []})
        )

        result = await enrich_with_user_profile(
            {"id": "job-1", "user_id": "IBMid-missing"},
            user_management_client,
            token_provider,
            "account-1",
            user_profiles_cache,
        )

        assert result == {
            "id": "job-1",
            "user_id": "IBMid-missing",
            "user_name": None,
            "user_email": None,
        }


class TestEnrichAllWithUserProfiles:
    @pytest.mark.asyncio
    @respx.mock
    async def test_enriches_every_item_in_one_batched_call(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {"iam_id": "IBMid-1", "firstname": "Ada", "lastname": "Lovelace"},
                        {"iam_id": "IBMid-2", "firstname": "Grace", "lastname": "Hopper"},
                    ]
                },
            )
        )

        items = [
            {"id": "job-1", "user_id": "IBMid-1"},
            {"id": "job-2", "user_id": "IBMid-2"},
        ]
        result = await enrich_all_with_user_profiles(
            items, user_management_client, token_provider, "account-1", user_profiles_cache
        )

        assert route.call_count == 1
        assert result == [
            {"id": "job-1", "user_id": "IBMid-1", "user_name": "Ada Lovelace", "user_email": None},
            {"id": "job-2", "user_id": "IBMid-2", "user_name": "Grace Hopper", "user_email": None},
        ]

    @pytest.mark.asyncio
    @respx.mock
    async def test_items_without_user_id_pass_through_unchanged_and_are_excluded_from_the_batch(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(
                200, json={"resources": [{"iam_id": "IBMid-1", "firstname": "Ada"}]}
            )
        )

        items = [{"id": "job-1", "user_id": "IBMid-1"}, {"id": "job-2"}]
        result = await enrich_all_with_user_profiles(
            items, user_management_client, token_provider, "account-1", user_profiles_cache
        )

        assert result == [
            {"id": "job-1", "user_id": "IBMid-1", "user_name": "Ada", "user_email": None},
            {"id": "job-2"},
        ]
        sent_params = route.calls.last.request.url.params
        assert sent_params["search"] == "iam_id:IBMid-1"

    @pytest.mark.asyncio
    async def test_empty_items_list_returns_empty_without_a_call(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        with respx.mock:
            route = respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
                return_value=httpx.Response(200, json={"resources": []})
            )
            result = await enrich_all_with_user_profiles(
                [], user_management_client, token_provider, "account-1", user_profiles_cache
            )
            assert result == []
            assert not route.called

    @pytest.mark.asyncio
    @respx.mock
    async def test_degrades_to_none_valued_keys_when_lookup_fails(
        self,
        user_management_client: RuntimeClient,
        token_provider: AsyncMock,
        user_profiles_cache: TtlCache[str, dict[str, dict[str, object]]],
    ) -> None:
        respx.get(f"{_USER_MGMT_BASE_URL}/v2/accounts/account-1/users").mock(
            return_value=httpx.Response(500, json={"error": "boom"})
        )

        result = await enrich_all_with_user_profiles(
            [{"id": "job-1", "user_id": "IBMid-1"}],
            user_management_client,
            token_provider,
            "account-1",
            user_profiles_cache,
        )

        assert result == [
            {"id": "job-1", "user_id": "IBMid-1", "user_name": None, "user_email": None}
        ]
