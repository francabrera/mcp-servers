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
"""Tests for auth/iam.py: IAM token exchange and JWT payload decoding."""

from __future__ import annotations

import asyncio
import base64
import json
import time

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider, decode_jwt_payload


_IAM_BASE_URL = "https://iam.cloud.ibm.com"


def _make_jwt(payload: dict[str, object]) -> str:
    def segment(data: dict[str, object]) -> str:
        raw = json.dumps(data).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{segment({'alg': 'none'})}.{segment(payload)}.sig"


class TestDecodeJwtPayload:
    def test_decodes_payload_without_padding(self) -> None:
        token = _make_jwt({"account": {"bss": "acct-123"}, "iam_id": "IBMid-abc"})
        payload = decode_jwt_payload(token)
        assert payload["iam_id"] == "IBMid-abc"
        assert payload["account"] == {"bss": "acct-123"}

    def test_malformed_token_raises(self) -> None:
        with pytest.raises(ValueError, match="Malformed"):
            decode_jwt_payload("not-a-jwt")

    def test_empty_payload_segment_raises(self) -> None:
        with pytest.raises(ValueError, match="Malformed"):
            decode_jwt_payload("header..sig")

    def test_invalid_base64_raises(self) -> None:
        with pytest.raises(ValueError, match="Malformed"):
            decode_jwt_payload("header.not-valid-base64!!!.sig")


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


class TestIamTokenProvider:
    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_exchanges_api_key(self, http_client: httpx.AsyncClient) -> None:
        route = respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200,
                json={"access_token": "tok-1", "expiration": time.time() + 3600},
            )
        )
        provider = IamTokenProvider("my-api-key", _IAM_BASE_URL, http_client)

        token = await provider.get_token()

        assert token == "tok-1"
        sent_body = route.calls.last.request.content.decode()
        assert "grant_type=urn:ibm:params:oauth:grant-type:apikey" in sent_body
        assert "apikey=my-api-key" in sent_body

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_url_encodes_special_characters(
        self, http_client: httpx.AsyncClient
    ) -> None:
        respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": "tok", "expiration": time.time() + 3600}
            )
        )
        provider = IamTokenProvider("key/with+special=chars", _IAM_BASE_URL, http_client)

        await provider.get_token()

        route = respx.routes[0]
        sent_body = route.calls.last.request.content.decode()
        assert "apikey=key%2Fwith%2Bspecial%3Dchars" in sent_body

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_caches_until_near_expiry(self, http_client: httpx.AsyncClient) -> None:
        route = respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": "tok-1", "expiration": time.time() + 3600}
            )
        )
        provider = IamTokenProvider("k", _IAM_BASE_URL, http_client)

        await provider.get_token()
        await provider.get_token()

        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_refreshes_within_margin_of_expiry(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            side_effect=[
                httpx.Response(200, json={"access_token": "tok-1", "expiration": time.time() + 60}),
                httpx.Response(
                    200, json={"access_token": "tok-2", "expiration": time.time() + 3600}
                ),
            ]
        )
        provider = IamTokenProvider("k", _IAM_BASE_URL, http_client)

        first = await provider.get_token()
        second = await provider.get_token()

        assert first == "tok-1"
        assert second == "tok-2"
        assert route.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_raises_on_error_response(self, http_client: httpx.AsyncClient) -> None:
        respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(400, json={"errorMessage": "bad key"})
        )
        provider = IamTokenProvider("bad-key", _IAM_BASE_URL, http_client)

        with pytest.raises(RuntimeError, match="IAM token exchange failed"):
            await provider.get_token()

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_error_includes_iam_error_details(
        self, http_client: httpx.AsyncClient
    ) -> None:
        respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                400,
                json={
                    "errorCode": "BXNIM0415E",
                    "errorMessage": "Provided API key could not be found",
                },
            )
        )
        provider = IamTokenProvider("secret-key", _IAM_BASE_URL, http_client)

        with pytest.raises(RuntimeError, match="BXNIM0415E") as exc_info:
            await provider.get_token()

        assert "Provided API key could not be found" in str(exc_info.value)
        assert "secret-key" not in str(exc_info.value)

    @pytest.mark.asyncio
    @respx.mock
    async def test_concurrent_get_token_makes_one_exchange(
        self, http_client: httpx.AsyncClient
    ) -> None:
        async def slow_response(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.05)
            return httpx.Response(
                200, json={"access_token": "tok-1", "expiration": time.time() + 3600}
            )

        route = respx.post(f"{_IAM_BASE_URL}/identity/token").mock(side_effect=slow_response)
        provider = IamTokenProvider("my-api-key", _IAM_BASE_URL, http_client)

        tokens = await asyncio.gather(*(provider.get_token() for _ in range(5)))

        assert tokens == ["tok-1"] * 5
        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_refreshes_when_cached_token_was_rejected(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            side_effect=[
                httpx.Response(
                    200, json={"access_token": "tok-1", "expiration": time.time() + 3600}
                ),
                httpx.Response(
                    200, json={"access_token": "tok-2", "expiration": time.time() + 3600}
                ),
            ]
        )
        provider = IamTokenProvider("my-api-key", _IAM_BASE_URL, http_client)

        assert await provider.get_token() == "tok-1"
        assert await provider.get_token(rejected_token="tok-1") == "tok-2"
        assert route.call_count == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_token_keeps_cache_if_rejected_token_is_already_replaced(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": "tok-2", "expiration": time.time() + 3600}
            )
        )
        provider = IamTokenProvider("my-api-key", _IAM_BASE_URL, http_client)
        await provider.get_token()

        # Another caller already replaced the rejected token, so this one reuses the new one.
        assert await provider.get_token(rejected_token="tok-1") == "tok-2"
        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_account_id(self, http_client: httpx.AsyncClient) -> None:
        token = _make_jwt({"account": {"bss": "acct-123"}, "iam_id": "IBMid-abc"})
        respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": token, "expiration": time.time() + 3600}
            )
        )
        provider = IamTokenProvider("k", _IAM_BASE_URL, http_client)

        assert await provider.get_account_id() == "acct-123"

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_account_id_missing_claim_raises(
        self, http_client: httpx.AsyncClient
    ) -> None:
        token = _make_jwt({"iam_id": "IBMid-abc"})
        respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": token, "expiration": time.time() + 3600}
            )
        )
        provider = IamTokenProvider("k", _IAM_BASE_URL, http_client)

        with pytest.raises(ValueError, match="account\\.bss"):
            await provider.get_account_id()

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_iam_id(self, http_client: httpx.AsyncClient) -> None:
        token = _make_jwt({"account": {"bss": "acct-123"}, "iam_id": "IBMid-abc"})
        respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": token, "expiration": time.time() + 3600}
            )
        )
        provider = IamTokenProvider("k", _IAM_BASE_URL, http_client)

        assert await provider.get_iam_id() == "IBMid-abc"

    @pytest.mark.asyncio
    @respx.mock
    async def test_get_iam_id_missing_claim_raises(self, http_client: httpx.AsyncClient) -> None:
        token = _make_jwt({"account": {"bss": "acct-123"}})
        respx.post(f"{_IAM_BASE_URL}/identity/token").mock(
            return_value=httpx.Response(
                200, json={"access_token": token, "expiration": time.time() + 3600}
            )
        )
        provider = IamTokenProvider("k", _IAM_BASE_URL, http_client)

        with pytest.raises(ValueError, match="iam_id"):
            await provider.get_iam_id()
