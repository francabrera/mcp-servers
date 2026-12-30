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
"""IBM Cloud IAM exchange of an API key for a bearer token."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import quote


if TYPE_CHECKING:
    import httpx


_TOKEN_REFRESH_MARGIN_SECONDS = 5 * 60


@dataclass
class _CachedToken:
    token: str
    expires_at: float  # wall-clock epoch seconds


def decode_jwt_payload(token: str) -> dict[str, object]:
    """Decode a JWT's payload segment without verifying its signature.

    IAM access tokens are JWTs. The ``account.bss`` claim in the payload is the account id bound to
    the token. The IBM Quantum web UI reads the same claim to find the current account.

    The signature is not verified. The server already trusts this token as its own credential,
    fetched from IAM over TLS. Never log the decoded payload or the raw token.

    Args:
        token: The raw JWT access token.

    Returns:
        The decoded JSON payload.

    Raises:
        ValueError: If the token is malformed (no payload segment, or invalid base64url or JSON).
    """
    parts = token.split(".")
    if len(parts) < 2 or not parts[1]:
        raise ValueError("Malformed IAM access token: missing JWT payload segment")

    payload_segment = parts[1]
    # Python's base64.urlsafe_b64decode requires explicit '=' padding, unlike
    # JavaScript's Buffer.from(..., 'base64'). Pad to a multiple of 4.
    padded = payload_segment + "=" * (-len(payload_segment) % 4)
    try:
        json_bytes = base64.urlsafe_b64decode(padded)
        result: dict[str, object] = json.loads(json_bytes)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed IAM access token: invalid payload encoding") from exc
    return result


def _iam_error_detail(response: httpx.Response) -> str:
    """Return IAM's ``errorCode`` and ``errorMessage`` as a suffix, or ``""`` if there are none.

    These say why the exchange failed, for example an expired or revoked API key. They never
    contain the key itself.
    """
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    parts = [str(body[key]) for key in ("errorCode", "errorMessage") if body.get(key)]
    return f" ({': '.join(parts)})" if parts else ""


class IamTokenProvider:
    """Exchanges an IBM Cloud API key for bearer tokens, with 5-minute-margin caching."""

    def __init__(self, api_key: str, api_base_url: str, client: httpx.AsyncClient) -> None:
        self._api_key = api_key
        self._api_base_url = api_base_url
        self._client = client
        self._cached: _CachedToken | None = None
        self._refresh_lock = asyncio.Lock()

    def _fresh_token(self, rejected_token: str | None) -> str | None:
        """Return the cached token if it is usable, else ``None``."""
        cached = self._cached
        if cached is None or cached.token == rejected_token:
            return None
        if time.time() < (cached.expires_at - _TOKEN_REFRESH_MARGIN_SECONDS):
            return cached.token
        return None

    async def get_token(self, *, rejected_token: str | None = None) -> str:
        """Return a valid bearer token, refreshing it if expired or near-expiry.

        Concurrent callers share one refresh: the first takes the lock and exchanges the key, and
        the others reuse the new token.

        Args:
            rejected_token: A token the API rejected, for example with a 401 before its expiry
                time. If the cache still holds this token, it is replaced. If another caller has
                already replaced it, the new token is returned and no second exchange is made.

        Returns:
            A bearer access token.

        Raises:
            RuntimeError: If the IAM token exchange request fails.
        """
        token = self._fresh_token(rejected_token)
        if token is not None:
            return token

        async with self._refresh_lock:
            token = self._fresh_token(rejected_token)
            if token is not None:
                return token
            return await self._exchange_api_key()

    async def _exchange_api_key(self) -> str:
        response = await self._client.post(
            f"{self._api_base_url}/identity/token",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            content=(
                "grant_type=urn:ibm:params:oauth:grant-type:apikey"
                f"&apikey={quote(self._api_key, safe='')}"
            ),
        )

        if response.status_code >= 400:
            raise RuntimeError(
                f"IAM token exchange failed: {response.status_code} {response.reason_phrase}"
                f"{_iam_error_detail(response)}"
            )

        data = response.json()
        access_token: str = data["access_token"]
        # `expiration` is an absolute epoch-seconds timestamp from IAM, not a
        # duration - do not add it to the current time.
        expires_at = float(data["expiration"])
        self._cached = _CachedToken(token=access_token, expires_at=expires_at)
        return access_token

    async def get_account_id(self) -> str:
        """Return the account id (``account.bss`` claim) bound to the current token.

        Returns:
            The IBM Cloud account id.

        Raises:
            ValueError: If the token has no resolvable ``account.bss`` claim.
        """
        token = await self.get_token()
        payload = decode_jwt_payload(token)
        account = payload.get("account")
        account_id = account.get("bss") if isinstance(account, dict) else None
        if not account_id:
            raise ValueError(
                "IAM access token has no account.bss claim: identity has no bound account"
            )
        return str(account_id)

    async def get_iam_id(self) -> str:
        """Return the IAM identity id (``iam_id`` claim) of the current token.

        Returns:
            The IAM identity id.

        Raises:
            ValueError: If the token has no resolvable ``iam_id`` claim.
        """
        token = await self.get_token()
        payload = decode_jwt_payload(token)
        iam_id = payload.get("iam_id")
        if not isinstance(iam_id, str) or not iam_id:
            raise ValueError(
                "IAM access token has no iam_id claim: identity has no resolvable IAM id"
            )
        return iam_id
