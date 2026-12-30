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
"""IBM Cloud account details, cross-account listing, and account user listing."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.auth.access_check import (
    request_checked,
    with_access_check_on_auth_error,
)
from qiskit_ibm_runtime_mcp_server.domains.instances import summarize_functions
from qiskit_ibm_runtime_mcp_server.domains.resource_controller import (
    list_all_crns,
    next_cursor_from_url,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    REGION_CALL_ERRORS,
    path_segment,
    region_failure,
    region_from_crn,
)
from qiskit_ibm_runtime_mcp_server.utils import drop_none


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


async def _fetch_plan_catalog_entries(
    global_catalog_client: RuntimeClient,
    resource_id: str,
    account_id: str,
    cache: TtlCache[str, list[dict[str, Any]] | None],
) -> list[dict[str, Any]] | None:
    """Return the IBM Quantum plan entries from the IBM Cloud Global Catalog.

    The result is cached for 1 hour per account. On any failure, this returns ``None`` instead of
    raising. Callers must treat ``None`` as "could not check". An empty list means the call
    succeeded and found no entries.

    Args:
        global_catalog_client: The IBM Cloud Global Catalog API client.
        resource_id: The IBM Quantum service's Global Catalog entry id. Its child ``plan`` entries
            are listed.
        account_id: The account whose view of the catalog to use.
        cache: A TTL cache for the catalog listing, keyed by account id.

    Returns:
        The raw ``resources`` list from the Global Catalog API, or ``None`` on failure.
    """

    async def _load() -> list[dict[str, Any]] | None:
        try:
            page = await global_catalog_client.request(
                "GET",
                f"/{resource_id}/plan",
                require_instance=False,
                params={"account": account_id},
            )
            return list(page.get("resources") or [])
        except Exception:  # a catalog failure must never break account_get itself
            return None

    return await cache.get(account_id, _load)


def _catalog_overview(entry: dict[str, Any]) -> dict[str, Any]:
    overview_ui = entry.get("overview_ui") or {}
    return overview_ui.get("en") or next(iter(overview_ui.values()), {})


def _enrich_plan_with_catalog(
    plan: dict[str, Any], catalog_entries_by_id: dict[str, dict[str, Any]] | None
) -> dict[str, Any]:
    """Merge the Global Catalog name, display name, description, and visibility into a plan dict.

    ``plan_name`` is the catalog's short ``name`` (for example ``premium``), the naming
    ``instance_list`` uses. A plan the catalog does not name, such as a hidden plan, falls back to
    its ``subscription_name``. ``plan_display_name`` is the catalog's display name.

    If the catalog call failed, ``catalog_entries_by_id`` is ``None``, and ``visible`` is ``None``.
    This differs from an empty lookup: "could not check visibility" and "not visible" mean
    different things to a caller who wants to create an instance.
    """
    fallback_name = plan.get("subscription_name")
    if catalog_entries_by_id is None:
        return {
            **plan,
            "plan_name": fallback_name,
            "plan_display_name": None,
            "plan_description": None,
            "visible": None,
        }

    plan_id = plan.get("plan_id")
    entry = catalog_entries_by_id.get(plan_id) if plan_id else None
    if entry is None:
        return {
            **plan,
            "plan_name": fallback_name,
            "plan_display_name": None,
            "plan_description": None,
            "visible": False,
        }

    overview = _catalog_overview(entry)
    return {
        **plan,
        "plan_name": entry.get("name") or fallback_name,
        "plan_display_name": overview.get("display_name"),
        "plan_description": overview.get("description"),
        "visible": True,
    }


async def catalog_plan_names(
    global_catalog_client: RuntimeClient,
    resource_id: str,
    account_id: str,
    cache: TtlCache[str, list[dict[str, Any]] | None],
) -> dict[str, str]:
    """Map each IBM Quantum plan id in the Global Catalog to its catalog ``name``.

    ``name`` is the short identifier (for example ``premium`` or ``flex``), the same style as a
    plan's ``subscription_name``. Hidden plans are not in the catalog listing, so they are missing
    here. Shares the 1-hour cache of :func:`get_account`. A failed call gives an empty dict.
    """
    entries = await _fetch_plan_catalog_entries(
        global_catalog_client, resource_id, account_id, cache
    )
    return {
        entry["id"]: entry["name"]
        for entry in entries or []
        if entry.get("id") and entry.get("name")
    }


def subscription_names_by_plan(account: dict[str, Any]) -> dict[str, str]:
    """Map each plan id in an :func:`get_account` result to its ``subscription_name``.

    Reads every region's plans. A plan id seen with more than one subscription name (for example,
    several Flex subscriptions under one plan) is left out, since no single name fits it.
    """
    names: dict[str, set[str]] = {}
    for region_entry in account.get("plans_by_region") or []:
        for plan in region_entry.get("plans") or []:
            plan_id, name = plan.get("plan_id"), plan.get("subscription_name")
            if plan_id and name:
                names.setdefault(plan_id, set()).add(name)
    return {plan_id: next(iter(found)) for plan_id, found in names.items() if len(found) == 1}


# In the compact account_get view, these plan fields always sit under each region, because they
# usually differ between regions. Other fields sit on the plan if every region has the same value.
_PER_REGION_PLAN_FIELDS = (
    "usage_allocation_ru",
    "usage_limit_ru",
    "unallocated_usage_ru",
    "start_time",
    "end_time",
)
# Left out of the compact view: the full function list (replaced by its short form and
# function_count), the catalog's marketing text, and the deprecated seconds fields.
_COMPACT_DROPPED_PLAN_FIELDS = (
    "functions",
    "plan_description",
    "usage_allocation_seconds",
    "usage_limit_seconds",
    "unallocated_usage_seconds",
)


# Summed into each plan's totals (across its regions) and the account's totals (across plans).
_TOTAL_FIELDS = ("usage_allocation_ru", "usage_limit_ru", "unallocated_usage_ru")


def _sum_fields(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Sum each of ``_TOTAL_FIELDS`` over the rows that have a number for it."""
    totals: dict[str, float] = {}
    for field in _TOTAL_FIELDS:
        values = [
            row[field]
            for row in rows
            if isinstance(row.get(field), int | float) and not isinstance(row.get(field), bool)
        ]
        if values:
            totals[field] = round(sum(values), 6)
    return totals


def _without_nulls(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def compact_account(account: dict[str, Any]) -> dict[str, Any]:
    """Return a smaller view of a :func:`get_account` result.

    ``plans_by_region`` becomes ``plans``: one entry per plan and subscription (``plan_id`` and
    ``subscription_id``), with ``regions``, a list of ``{region, ...}``. Each region entry holds
    the values in ``_PER_REGION_PLAN_FIELDS`` and any other field whose value differs between
    regions. A field that every region has the same is on the plan itself.

    Each plan's ``functions`` list keeps only ``{provider, name, business_model}`` per function
    (see :func:`~qiskit_ibm_runtime_mcp_server.domains.instances.summarize_functions`), and
    ``function_count`` counts it. The permissions are in the full view. ``plan_description`` and the
    ``*_seconds`` fields are left out, and so is every null field. Regions that failed are in
    ``failed_regions`` (absent if none failed). The input is not changed.

    Each plan has ``totals``, the sum of ``_TOTAL_FIELDS`` over its regions, and the account has
    ``totals``, the sum over every plan listed (hidden ones included), with ``plans_counted``.
    Both are absent when there is nothing to sum.
    """
    groups: dict[tuple[Any, Any], list[tuple[str, dict[str, Any]]]] = {}
    failed_regions: list[dict[str, Any]] = []
    for region_entry in account.get("plans_by_region") or []:
        plans = region_entry.get("plans")
        if not isinstance(plans, list):
            failed_regions.append(_without_nulls(region_entry))
            continue
        for plan in plans:
            reduced = _without_nulls(
                {k: v for k, v in plan.items() if k not in _COMPACT_DROPPED_PLAN_FIELDS}
            )
            if isinstance(plan.get("functions"), list):
                reduced["functions"] = summarize_functions(plan["functions"])
                reduced["function_count"] = len(plan["functions"])
            key = (plan.get("plan_id"), plan.get("subscription_id"))
            groups.setdefault(key, []).append((region_entry.get("region"), reduced))

    compact_plans = []
    for entries in groups.values():
        field_order = list(dict.fromkeys(key for _, plan in entries for key in plan))
        missing = object()
        shared = [
            key
            for key in field_order
            if key not in _PER_REGION_PLAN_FIELDS
            and len({repr(plan.get(key, missing)) for _, plan in entries}) == 1
        ]
        merged = {key: entries[0][1][key] for key in shared}
        merged["regions"] = [
            {"region": region, **{k: v for k, v in plan.items() if k not in shared}}
            for region, plan in entries
        ]
        plan_totals = _sum_fields(merged["regions"])
        if plan_totals:
            merged["totals"] = plan_totals
        compact_plans.append(merged)

    compact = _without_nulls(
        {key: value for key, value in account.items() if key != "plans_by_region"}
    )
    compact["plans"] = compact_plans
    counted = [plan["totals"] for plan in compact_plans if "totals" in plan]
    account_totals = _sum_fields(counted)
    if account_totals:
        compact["totals"] = {**account_totals, "plans_counted": len(counted)}
    if failed_regions:
        compact["failed_regions"] = failed_regions
    return compact


async def get_account(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    bss_client: RuntimeClient,
    policy_client: RuntimeClient,
    resource_controller_client: RuntimeClient,
    global_catalog_client: RuntimeClient,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
    plan_catalog_cache: TtlCache[str, list[dict[str, Any]] | None],
    runtime_api_base_url: str,
    *,
    plan_id: str | None = None,
    account_id: str | None = None,
) -> dict[str, Any]:
    """Get details of an IBM Cloud account.

    Returns the account id, name, status, and type from the IBM Cloud BSS Account Management API.
    Also returns the IBM Quantum plan configuration in each region where the account has instances.
    Defaults to the caller's own account, from the IAM credentials.

    If ``account_id`` names another account, ``plans_by_region`` is always empty, because this
    function cannot find another account's regions. To find that account's instances, use
    :func:`list_instances <qiskit_ibm_runtime_mcp_server.domains.resource_controller.list_instances>` with the
    same ``account_id``.

    Each region's plan lookup needs ``quantum-computing.account-configuration.read`` on at least one
    instance in that region. If the caller can access only some instances, regions can be missing
    from ``plans_by_region`` without an error.

    A plan's ``unallocated_usage_seconds`` is the part of ``usage_allocation_seconds`` not yet
    assigned to an instance. It is not the time left before the plan hits its limit.

    The Quantum Compute API returns only each plan's ``plan_id``. The Global Catalog supplies ``plan_name``
    (its short name, such as ``premium``), ``plan_display_name``, ``plan_description``, and
    ``visible`` (whether the caller can create instances of the plan). A plan the catalog does not
    name keeps ``plan_name`` from its ``subscription_name``, and the other three are ``None``, or
    ``visible`` is ``False`` if the lookup worked. Only ``visible=False`` means the plan is not
    visible to the caller.

    Args:
        client: The Quantum Compute API client. Fetches the per-region plan configuration.
        token_provider: Resolves the caller's default account id.
        bss_client: The IBM Cloud BSS Account Management API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        resource_controller_client: The Resource Controller API client. Finds the default account's
            instances and regions.
        global_catalog_client: The IBM Cloud Global Catalog API client. Supplies each plan's name,
            description, and visibility.
        resource_id: The IBM Quantum service's resource id. Filters instances, and is the Global
            Catalog parent id for the plan listing.
        instance_directory_cache: A TTL cache for the instance CRN listing.
        plan_catalog_cache: A TTL cache for the Global Catalog plan listing, keyed by account id.
        runtime_api_base_url: The default Quantum Compute API base URL. Each per-region plan lookup goes to
            that region's host.
        plan_id: Filter the per-region plan lookup to this plan id.
        account_id: Inspect this IBM Cloud account instead of the caller's default account.

    Returns:
        A dict with ``id``, ``name``, ``account_status``, ``account_type``, and ``plans_by_region``
        (a list of ``{region, ...plan fields, plan_name, plan_display_name, plan_description,
        visible}``). A region
        that fails or times out has ``{region, error}`` instead, where ``error`` has ``message`` and,
        for an API error, ``status`` and ``body``. The other regions are still returned.
    """
    default_account_id = await token_provider.get_account_id()
    resolved_account_id = account_id or default_account_id

    bss_account = await bss_client.request(
        "GET",
        f"/v4/accounts/{path_segment(resolved_account_id, 'account id')}",
        require_instance=False,
    )

    name = (
        bss_account.get("name") or bss_account.get("account_name") or bss_account.get("entity_name")
    )
    account_status = bss_account.get("state") or bss_account.get("status")
    account_type = bss_account.get("type") or bss_account.get("account_type")

    if account_id and account_id != default_account_id:
        return {
            "id": resolved_account_id,
            "name": name,
            "account_status": account_status,
            "account_type": account_type,
            "plans_by_region": [],
        }

    crns = await list_all_crns(
        resource_controller_client, token_provider, resource_id, instance_directory_cache
    )
    representative_crn_by_region: dict[str, str] = {}
    for crn in crns:
        region = region_from_crn(crn)
        if region and region not in representative_crn_by_region:
            representative_crn_by_region[region] = crn

    search = {"plan_id": plan_id} if plan_id else None

    async def _fetch_plan(region: str, representative_crn: str) -> dict[str, Any]:
        # A region that fails or times out must not fail the whole lookup. Its entry has an
        # ``error`` and no ``plans``.
        try:
            account = await asyncio.wait_for(
                request_checked(
                    client,
                    "GET",
                    f"/v1/accounts/{path_segment(resolved_account_id, 'account id')}",
                    policy_client,
                    token_provider,
                    "quantum-computing.account-configuration.read",
                    instance_crn=representative_crn,
                    params=search,
                ),
                client.timeout_seconds,
            )
        except REGION_CALL_ERRORS as error:
            return {"region": region, "error": region_failure(error, client.timeout_seconds)}
        return {"region": region, **account}

    plans_by_region, catalog_entries = await asyncio.gather(
        asyncio.gather(
            *(
                _fetch_plan(region, representative_crn)
                for region, representative_crn in representative_crn_by_region.items()
            )
        ),
        _fetch_plan_catalog_entries(
            global_catalog_client, resource_id, resolved_account_id, plan_catalog_cache
        ),
    )

    catalog_entries_by_id: dict[str, dict[str, Any]] | None = (
        None
        if catalog_entries is None
        else {entry["id"]: entry for entry in catalog_entries if entry.get("id")}
    )

    enriched_plans_by_region = [
        {
            **region_entry,
            "plans": [
                _enrich_plan_with_catalog(plan, catalog_entries_by_id)
                for plan in region_entry.get("plans", [])
            ],
        }
        if "plans" in region_entry
        else region_entry
        for region_entry in plans_by_region
    ]

    return {
        "id": resolved_account_id,
        "name": name,
        "account_status": account_status,
        "account_type": account_type,
        "plans_by_region": enriched_plans_by_region,
    }


async def list_accounts(
    token_provider: IamTokenProvider,
    bss_client: RuntimeClient,
) -> dict[str, Any]:
    """List every IBM Cloud account the caller's identity can access.

    This includes accounts the caller was invited into, not only the API key's own account.

    Args:
        token_provider: Resolves the caller's default account id and IAM identity id.
        bss_client: The IBM Cloud BSS Account Management API client.

    Returns:
        A dict with ``accounts``, a list of ``{id, name, type, state, is_default, is_owner}``. If
        the BSS listing call fails, the list holds only the default account.
    """
    default_account_id = await token_provider.get_account_id()
    iam_id = await token_provider.get_iam_id()

    entries: list[dict[str, Any]] = []
    try:
        page = await bss_client.request("GET", "/coe/v2/accounts", require_instance=False)
        entries = page["resources"]
    except Exception:  # any failure degrades to the default account only
        entries = []

    accounts: list[dict[str, Any]] = []
    for entry in entries:
        metadata = entry.get("metadata") or {}
        entity = entry.get("entity") or {}
        account_id = metadata.get("guid") or entry.get("id")
        accounts.append(
            {
                "id": account_id,
                "name": entity.get("name")
                or entity.get("account_name")
                or entity.get("entity_name"),
                "type": entity.get("type") or entity.get("account_type"),
                "state": entity.get("state") or entity.get("status"),
                "is_default": account_id == default_account_id,
                "is_owner": entity.get("owner_iam_id") == iam_id,
            }
        )

    if not any(account["id"] == default_account_id for account in accounts):
        accounts.append(
            {
                "id": default_account_id,
                "name": None,
                "type": None,
                "state": None,
                "is_default": True,
                "is_owner": False,
            }
        )

    return {"accounts": accounts}


async def list_account_users(
    token_provider: IamTokenProvider,
    user_management_client: RuntimeClient,
    policy_client: RuntimeClient,
    cache: TtlCache[str, dict[str, Any]],
    *,
    account_id: str | None = None,
    search: str | None = None,
    limit: int | None = 100,
    next_cursor: str | None = None,
) -> dict[str, Any]:
    """List users in an IBM Cloud account.

    Uses the IBM Cloud User Management API and needs the ``user-management.cloud-user.list`` IAM
    action on the account. Defaults to the caller's own account. Responses are cached for 5 minutes
    per account, search, and page.

    Args:
        token_provider: Resolves the caller's default account id.
        user_management_client: The IBM Cloud User Management API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        cache: A TTL cache for the page response, keyed by the request parameters.
        account_id: List users of this account instead of the caller's default account.
        search: Substring to match against firstname, lastname, email, state, iam_id, realm, or
            userId.
        limit: Maximum number of users per page (1-100).
        next_cursor: The paging cursor from a previous page's ``next_cursor``.

    Returns:
        A dict with ``users`` (a list of ``{iam_id, name, email, state}``), ``total_results``, and
        ``next_cursor``.
    """
    resolved_account_id = account_id or await token_provider.get_account_id()
    cache_key = json.dumps([resolved_account_id, search, limit, next_cursor])

    # Omit unset params. Do not send them as empty-string query values.
    params = {"search": search, "limit": limit, "_start": next_cursor}

    async def _load() -> Any:
        return await user_management_client.request(
            "GET",
            f"/v2/accounts/{path_segment(resolved_account_id, 'account id')}/users",
            require_instance=False,
            params=drop_none(params),
        )

    async def _call() -> dict[str, Any]:
        return await cache.get(cache_key, _load)

    page = await with_access_check_on_auth_error(
        _call, policy_client, token_provider, "user-management.cloud-user.list"
    )

    users = []
    for user in page["resources"]:
        name = " ".join(part for part in (user.get("firstname"), user.get("lastname")) if part)
        users.append(
            {
                "iam_id": user["iam_id"],
                "name": name or None,
                "email": user.get("email"),
                "state": user.get("state"),
            }
        )

    return {
        "users": users,
        "total_results": page.get("total_results"),
        "next_cursor": next_cursor_from_url(page.get("next_url"), "_start"),
    }
