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
"""Shared, cached, batched lookup of user profiles (IAM id to name and email).

``domains/workloads.py``, ``domains/jobs.py``, and ``domains/sessions.py`` use it to add
``user_name`` and ``user_email`` for each item's ``user_id``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.ibm_runtime import path_segment


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


async def lookup_user_profiles(
    user_management_client: RuntimeClient,
    token_provider: IamTokenProvider,
    account_id: str,
    cache: TtlCache[str, dict[str, dict[str, Any]]],
    user_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Look up user profiles for a batch of IAM ids. On any failure, return an empty map.

    The User Management search filter matches one ``iam_id`` per term. So one request looks up the
    whole batch as ``iam_id:id1,iam_id:id2,...``. If the lookup fails (for example, no access to the
    account, or the user left), the result is an empty map and the calling tool does not fail.

    Args:
        user_management_client: The IBM Cloud User Management API client.
        token_provider: Unused. Kept so all callers pass the same arguments.
        account_id: The IBM Cloud account whose users are searched.
        cache: A TTL cache shared across calls. The key is the account id plus the sorted,
            deduplicated ids.
        user_ids: The IAM ids to resolve. They are deduplicated and sorted before the cache lookup
            and the request.

    Returns:
        A map of IAM id to profile record. Ids that could not be resolved are absent. On failure,
        the map is empty.
    """
    unique_ids = sorted(set(user_ids))
    if not unique_ids:
        return {}

    cache_key = f"{account_id}:{','.join(unique_ids)}"

    async def _load() -> dict[str, dict[str, Any]]:
        response = await user_management_client.request(
            "GET",
            f"/v2/accounts/{path_segment(account_id, 'account id')}/users",
            require_instance=False,
            params={
                "search": ",".join(f"iam_id:{user_id}" for user_id in unique_ids),
                "limit": 100,
            },
        )
        return {profile["iam_id"]: profile for profile in response["resources"]}

    try:
        return await cache.get(cache_key, _load)
    except Exception:  # any failure degrades to an empty map
        return {}


def user_summary(profile: dict[str, Any] | None) -> dict[str, Any]:
    """Return the ``user_name`` and ``user_email`` summary of a user profile.

    Args:
        profile: The user's profile record, or ``None`` if it could not be resolved.

    Returns:
        A dict with ``user_name`` (first and last name, or ``None`` if neither exists) and
        ``user_email`` (``None`` if there is no profile).
    """
    if profile is None:
        name = None
    else:
        name = (
            " ".join(part for part in (profile.get("firstname"), profile.get("lastname")) if part)
            or None
        )
    return {
        "user_name": name,
        "user_email": (profile or {}).get("email"),
    }


async def enrich_with_user_profile(
    item: dict[str, Any],
    user_management_client: RuntimeClient,
    token_provider: IamTokenProvider,
    account_id: str,
    cache: TtlCache[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Add ``user_name`` and ``user_email`` to one item, from its ``user_id``.

    If the item has no ``user_id`` field, it is returned unchanged. Otherwise, both fields are
    added, even if the id does not resolve.

    Args:
        item: The item to enrich, for example a job or session payload.
        user_management_client: The IBM Cloud User Management API client.
        token_provider: Passed to :func:`lookup_user_profiles`.
        account_id: The IBM Cloud account whose users are searched.
        cache: A TTL cache shared across calls.

    Returns:
        ``item`` unchanged if it has no ``user_id``. Otherwise, ``item`` with ``user_name`` and
        ``user_email`` added.
    """
    user_id = item.get("user_id")
    if not user_id:
        return item

    profiles = await lookup_user_profiles(
        user_management_client, token_provider, account_id, cache, [user_id]
    )
    return {**item, **user_summary(profiles.get(user_id))}


async def enrich_all_with_user_profiles(
    items: list[dict[str, Any]],
    user_management_client: RuntimeClient,
    token_provider: IamTokenProvider,
    account_id: str,
    cache: TtlCache[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Add ``user_name`` and ``user_email`` to a list of items, with one batched lookup.

    Items with no ``user_id`` field are returned unchanged. The other items get both fields, even if
    the id does not resolve.

    Args:
        items: The items to enrich, for example a page of jobs, sessions, or workloads.
        user_management_client: The IBM Cloud User Management API client.
        token_provider: Passed to :func:`lookup_user_profiles`.
        account_id: The IBM Cloud account whose users are searched.
        cache: A TTL cache shared across calls.

    Returns:
        A new list. Each item with a ``user_id`` has ``user_name`` and ``user_email``. Other items
        are unchanged.
    """
    user_ids = [item["user_id"] for item in items if item.get("user_id")]
    profiles = await lookup_user_profiles(
        user_management_client, token_provider, account_id, cache, user_ids
    )

    enriched: list[dict[str, Any]] = []
    for item in items:
        user_id = item.get("user_id")
        if not user_id:
            enriched.append(item)
            continue
        enriched.append({**item, **user_summary(profiles.get(user_id))})
    return enriched
