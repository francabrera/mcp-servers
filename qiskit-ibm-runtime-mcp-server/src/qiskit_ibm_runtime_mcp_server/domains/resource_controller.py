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
"""IBM Cloud Resource Controller: instance listing, creation, update, and deletion."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urljoin, urlparse

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked
from qiskit_ibm_runtime_mcp_server.domains.instances import (
    capacity_from_record,
    functions_from_record,
    summarize_functions,
    with_archived,
)
from qiskit_ibm_runtime_mcp_server.domains.resource_manager import fetch_resource_group_names
from qiskit_ibm_runtime_mcp_server.ibm_runtime import ApiError, path_segment, region_from_crn
from qiskit_ibm_runtime_mcp_server.utils import drop_none


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_PLACEHOLDER_BASE_URL = "https://placeholder"

# IBM Cloud Resource Controller's GET /v2/resource_instances caps limit at 100 - sending a
# higher value makes the API reject the whole request.
_DEFAULT_LIST_INSTANCES_LIMIT = 100

_INSTANCE_DIRECTORY_CACHE_KEY = "all_crns"


async def _load_plan_names(
    loader: Callable[[], Awaitable[Mapping[str, str]]] | None,
) -> Mapping[str, str]:
    """Run a plan-name lookup, returning an empty mapping if there is none or it fails."""
    if loader is None:
        return {}
    try:
        return await loader()
    except Exception:  # a plan-name lookup must never break instance_list itself
        return {}


def next_cursor_from_url(next_url: str | None, param_name: str) -> str | None:
    """Get the paging cursor query param from a ``next_url``.

    These APIs return ``next_url`` as a relative path, so it is parsed against a placeholder base.
    """
    if not next_url:
        return None
    resolved = urljoin(_PLACEHOLDER_BASE_URL, next_url)
    query = parse_qs(urlparse(resolved).query)
    values = query.get(param_name)
    return values[0] if values else None


async def list_instances(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    resource_id: str,
    policy_client: RuntimeClient,
    *,
    resource_manager_client: RuntimeClient,
    resource_group_cache: TtlCache[str, Any],
    limit: int | None = 100,
    next_cursor: str | None = None,
    account_id: str | None = None,
    catalog_plan_names: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
    account_plan_names: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
) -> dict[str, Any]:
    """List the IBM Quantum instances (IBM Cloud resources) in an account.

    Uses the IBM Cloud Resource Controller. Returns each instance's CRN, name, and plan. To target
    an instance in other tools, pass its ``crn`` as ``instance_crn``. To list another account's
    instances, pass ``account_id``.

    ``resource_group_name`` comes from a cached lookup against the IBM Cloud Resource Manager API
    (see :func:`~qiskit_ibm_runtime_mcp_server.domains.resource_manager.fetch_resource_group_names`). If that
    lookup fails, it is ``None``. ``resource_group_id`` comes from the Resource Controller and is
    always present.

    ``region`` comes from the CRN. ``plan_name`` is resolved from ``resource_plan_id``, first with
    ``catalog_plan_names`` (the Global Catalog, which omits hidden plans), then with the instance's
    own ``extensions.subscription_name``, then with ``account_plan_names`` (the account's plan
    configuration), which is only called if an instance is still unnamed. A lookup that fails
    counts as empty, so ``plan_name`` is ``None`` instead of the list failing.

    ``instance_limit_ru``, ``usage_allocation_ru``, and ``archived`` come from each record's
    ``extensions``, the same values as :func:`~qiskit_ibm_runtime_mcp_server.domains.instances.get_instance`,
    with no extra request (see :func:`~qiskit_ibm_runtime_mcp_server.domains.instances.capacity_from_record`).
    ``functions`` lists the IBM Quantum Functions enabled on the instance, from the same record, in the
    short form of :func:`~qiskit_ibm_runtime_mcp_server.domains.instances.summarize_functions`.

    Args:
        client: The Resource Controller API client.
        token_provider: Supplies the account and IAM identity for the access check.
        resource_id: The IBM Quantum service's resource id, used to filter instances.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        resource_manager_client: The Resource Manager API client. Resolves each instance's resource
            group name.
        resource_group_cache: A TTL cache for the resource group name lookup.
        limit: Maximum number of instances per page (1-100).
        next_cursor: The paging cursor from a previous page's ``next_cursor``.
        account_id: List instances in this IBM Cloud account instead of the caller's default
            account.
        catalog_plan_names: Returns ``{plan_id: plan name}`` from the Global Catalog. The caller
            caches it.
        account_plan_names: Returns ``{plan_id: subscription_name}`` from the account's plan
            configuration. The caller caches it.

    Returns:
        A dict with ``instances`` (a list of ``{name, crn, guid, state, resource_plan_id,
        resource_group_id, resource_group_name, region, plan_name, instance_limit_ru,
        usage_allocation_ru, archived, functions}``), ``count`` (the number of instances on this page),
        ``count_by_plan`` (that count per ``plan_name``, with ``"unknown"`` for a null name), and
        ``next_cursor`` (``None`` on the last page).
    """
    resolved_account_id = account_id or await token_provider.get_account_id()

    # Omit unset params. Do not send them as empty-string query values.
    params = drop_none(
        {
            "resource_id": resource_id,
            "limit": limit,
            "start": next_cursor,
            "account_id": account_id,
        }
    )

    page = await request_checked(
        client,
        "GET",
        "/v2/resource_instances",
        policy_client,
        token_provider,
        "resource-controller.instance.retrieve",
        require_instance=False,
        params=params,
    )

    names = await fetch_resource_group_names(
        resource_manager_client, resolved_account_id, resource_group_cache
    )

    instances = [
        {
            "name": resource["name"],
            "crn": resource["crn"],
            "guid": resource["guid"],
            "state": resource["state"],
            "resource_plan_id": resource["resource_plan_id"],
            "resource_group_id": resource.get("resource_group_id"),
            "resource_group_name": (names or {}).get(resource.get("resource_group_id")),
            "region": region_from_crn(resource["crn"]),
            "plan_name": None,
            **capacity_from_record(resource),
            "functions": summarize_functions(functions_from_record(resource)),
        }
        for resource in page["resources"]
    ]

    if instances:
        catalog_names = await _load_plan_names(catalog_plan_names)
        for instance, resource in zip(instances, page["resources"], strict=True):
            extensions = resource.get("extensions")
            instance["plan_name"] = catalog_names.get(instance["resource_plan_id"]) or (
                extensions.get("subscription_name") if isinstance(extensions, dict) else None
            )
        if any(instance["plan_name"] is None for instance in instances):
            account_names = await _load_plan_names(account_plan_names)
            for instance in instances:
                if instance["plan_name"] is None:
                    instance["plan_name"] = account_names.get(instance["resource_plan_id"])

    by_plan: dict[str, int] = {}
    for instance in instances:
        plan = instance["plan_name"] or "unknown"
        by_plan[plan] = by_plan.get(plan, 0) + 1
    return {
        "instances": instances,
        "count": len(instances),
        "count_by_plan": dict(sorted(by_plan.items())),
        "next_cursor": next_cursor_from_url(page.get("next_url"), "start"),
    }


_MAX_NAME_PAGES = 50


async def _every_instance(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    resource_id: str,
    policy_client: RuntimeClient,
    *,
    resource_manager_client: RuntimeClient,
    resource_group_cache: TtlCache[str, Any],
    account_id: str | None,
    catalog_plan_names: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
    account_plan_names: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    """Read every page of :func:`list_instances`, stopping at a repeated cursor or after 50 pages."""
    instances: list[dict[str, Any]] = []
    seen: set[str] = set()
    cursor: str | None = None
    for _ in range(_MAX_NAME_PAGES):
        page = await list_instances(
            client,
            token_provider,
            resource_id,
            policy_client,
            resource_manager_client=resource_manager_client,
            resource_group_cache=resource_group_cache,
            next_cursor=cursor,
            account_id=account_id,
            catalog_plan_names=catalog_plan_names,
            account_plan_names=account_plan_names,
        )
        instances.extend(page["instances"])
        cursor = page["next_cursor"]
        if not cursor or cursor in seen:
            break
        seen.add(cursor)
    return instances


async def list_instance_names(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    resource_id: str,
    policy_client: RuntimeClient,
    *,
    resource_manager_client: RuntimeClient,
    resource_group_cache: TtlCache[str, Any],
    account_id: str | None = None,
) -> dict[str, str]:
    """Map the CRN of every instance in an account to its name (see :func:`_every_instance`)."""
    instances = await _every_instance(
        client,
        token_provider,
        resource_id,
        policy_client,
        resource_manager_client=resource_manager_client,
        resource_group_cache=resource_group_cache,
        account_id=account_id,
    )
    return {item["crn"]: item["name"] for item in instances}


async def list_instance_plans(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    resource_id: str,
    policy_client: RuntimeClient,
    *,
    resource_manager_client: RuntimeClient,
    resource_group_cache: TtlCache[str, Any],
    account_id: str | None = None,
    catalog_plan_names: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
    account_plan_names: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
) -> dict[str, str | None]:
    """Map the CRN of every instance in an account to its ``plan_name``, as :func:`list_instances`
    resolves it (``None`` if no source names the plan)."""
    instances = await _every_instance(
        client,
        token_provider,
        resource_id,
        policy_client,
        resource_manager_client=resource_manager_client,
        resource_group_cache=resource_group_cache,
        account_id=account_id,
        catalog_plan_names=catalog_plan_names,
        account_plan_names=account_plan_names,
    )
    return {item["crn"]: item.get("plan_name") for item in instances}


async def list_all_crns(
    client: RuntimeClient,
    token_provider: IamTokenProvider,  # unused; kept so all callers pass the same arguments
    resource_id: str,
    cache: TtlCache[str, list[str]],
) -> list[str]:
    """Return the CRNs of every instance visible to this account, cached for 5 minutes.

    Reads every page of ``GET /v2/resource_instances``. :func:`list_instances` returns one page at a
    time.

    Args:
        client: The Resource Controller API client.
        token_provider: Unused. Kept so all callers pass the same arguments.
        resource_id: The IBM Quantum service's resource id, used to filter instances.
        cache: A TTL cache shared across calls. This function sets the key.

    Returns:
        The CRNs of every instance visible to this account.
    """

    async def _load() -> list[str]:
        crns: list[str] = []
        cursor: str | None = None
        while True:
            params = drop_none(
                {
                    "resource_id": resource_id,
                    "limit": _DEFAULT_LIST_INSTANCES_LIMIT,
                    "start": cursor,
                }
            )
            page = await client.request(
                "GET", "/v2/resource_instances", require_instance=False, params=params
            )
            crns.extend(resource["crn"] for resource in page["resources"])
            cursor = next_cursor_from_url(page.get("next_url"), "start")
            if not cursor:
                break
        return crns

    return await cache.get(_INSTANCE_DIRECTORY_CACHE_KEY, _load)


async def list_crns_in_region(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    resource_id: str,
    cache: TtlCache[str, list[str]],
    region: str,
) -> list[str]:
    """Return the CRNs of every instance visible to this account in ``region``.

    Args:
        client: The Resource Controller API client.
        token_provider: Passed to :func:`list_all_crns`.
        resource_id: The IBM Quantum service's resource id, used to filter instances.
        cache: A TTL cache shared across calls.
        region: The region to filter by, for example ``"eu-de"``.

    Returns:
        The CRNs of every instance in ``region``.
    """
    crns = await list_all_crns(client, token_provider, resource_id, cache)
    return [crn for crn in crns if region_from_crn(crn) == region]


def check_one_unit(values: dict[str, Any]) -> None:
    """Raise ``ValueError`` if a limit or allocation is given in both seconds and resource units.

    The platform rejects such a request, so this fails early, before any call, with a clearer
    message. A limit in seconds with an allocation in RUs is fine. ``values`` holds the four
    ``instance_limit_*`` and ``usage_allocation_*`` arguments.
    """
    for field in ("instance_limit", "usage_allocation"):
        if values.get(f"{field}_seconds") is not None and values.get(f"{field}_ru") is not None:
            raise ValueError(
                f"Give {field} in seconds ({field}_seconds) or in resource units ({field}_ru), "
                "not both."
            )


def _instance_path(instance_id: str) -> str:
    """Build a ``/v2/resource_instances/{id}`` path with the id percent-encoded.

    ``instance_id`` can be a full CRN (with ``/`` and ``:``) or a bare GUID.
    ``RuntimeClient.request`` does not encode path segments, so this function does.
    """
    return f"/v2/resource_instances/{path_segment(instance_id, 'instance crn', allow_slash=True)}"


async def create_instance(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    policy_client: RuntimeClient,
    *,
    name: str,
    target: str,
    resource_plan_id: str,
    resource_group_id: str,
    instance_limit_seconds: int | None = None,
    usage_allocation_seconds: int | None = None,
    instance_limit_ru: float | None = None,
    usage_allocation_ru: float | None = None,
    backends: list[str] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Create an IBM Quantum instance with the Resource Controller.

    The limit (``instance_limit_ru`` or ``instance_limit_seconds``) and the allocation
    (``usage_allocation_ru`` or ``usage_allocation_seconds``) are independent. A limit can be above or below the allocation. This allows overbooking: an account's
    allocation is split across instances, and each gets a higher limit. This function does not check
    one against the other.

    Give each of the two in seconds or in resource units (RU, the preferred unit), not both. The
    platform computes the other unit and returns both in ``extensions``. An allocation of 0 RU
    means the instance is archived, and the response is flagged ``archived`` (see
    :func:`~qiskit_ibm_runtime_mcp_server.domains.instances.with_archived`). A limit of 0 means the instance
    can't consume, but it is not archived.

    Args:
        client: The Resource Controller API client.
        token_provider: Supplies the account and IAM identity for the access check.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        name: The new instance's display name.
        target: The IBM Cloud region to create the instance in.
        resource_plan_id: The plan to create the instance under.
        resource_group_id: The resource group for the instance.
        instance_limit_seconds: Usage-time limit, or ``None`` for no limit.
        usage_allocation_seconds: Usage-time allocation, or ``None`` for no allocation.
        instance_limit_ru: Limit in resource units, or ``None``.
        usage_allocation_ru: Allocation in resource units, or ``None``. 0 archives the instance.
        backends: Backends the instance can use, or ``None`` for no restriction.
        tags: Tags to attach to the new instance.

    Returns:
        The created instance's raw parsed JSON, including its ``extensions``, plus ``archived``.

    Raises:
        ValueError: If the limit or the allocation is given in both seconds and resource units.
    """
    check_one_unit(
        {
            "instance_limit_seconds": instance_limit_seconds,
            "instance_limit_ru": instance_limit_ru,
            "usage_allocation_seconds": usage_allocation_seconds,
            "usage_allocation_ru": usage_allocation_ru,
        }
    )
    parameters = drop_none(
        {
            "instance_limit_seconds": instance_limit_seconds,
            "usage_allocation_seconds": usage_allocation_seconds,
            "instance_limit_ru": instance_limit_ru,
            "usage_allocation_ru": usage_allocation_ru,
            "backends": backends,
        }
    )
    body = drop_none(
        {
            "name": name,
            "target": target,
            "resource_plan_id": resource_plan_id,
            "resource_group": resource_group_id,
            "tags": tags,
            "parameters": parameters or None,
        }
    )

    created = await request_checked(
        client,
        "POST",
        "/v2/resource_instances",
        policy_client,
        token_provider,
        "resource-controller.instance.create",
        require_instance=False,
        json_body=body,
    )
    return with_archived(created)  # type: ignore[no-any-return]


async def update_instance(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    policy_client: RuntimeClient,
    *,
    instance_id: str,
    instance_limit_seconds: int | None = None,
    usage_allocation_seconds: int | None = None,
    instance_limit_ru: float | None = None,
    usage_allocation_ru: float | None = None,
    backends: list[str] | None = None,
) -> dict[str, Any]:
    """Update an IBM Quantum instance's Resource Controller parameters.

    This is a merge. Only fields you pass are sent. A field left as ``None`` stays unchanged on the
    server. This function cannot clear a field.

    Each call adds a new, unique ``timestamp`` to ``parameters``. The Resource Controller ignores a
    PATCH whose ``parameters`` match the previous request, so without the timestamp a repeated call
    would have no effect.

    The limit and the allocation are independent (see :func:`create_instance`). Give each in seconds
    or in resource units, not both. Setting the allocation to 0 RU archives the instance, and
    setting it above 0 unarchives it. Setting the limit to 0 stops it consuming, but does not
    archive it.

    Args:
        client: The Resource Controller API client.
        token_provider: Supplies the account and IAM identity for the access check.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        instance_id: The instance's CRN or GUID.
        instance_limit_seconds: New usage-time limit, or ``None`` to keep it.
        usage_allocation_seconds: New usage-time allocation, or ``None`` to keep it.
        instance_limit_ru: New limit in resource units, or ``None`` to keep it.
        usage_allocation_ru: New allocation in resource units, or ``None`` to keep it. 0
            archives.
        backends: New list of allowed backends, or ``None`` to keep it.

    Returns:
        The updated instance's raw parsed JSON, including its ``extensions``, plus ``archived``.

    Raises:
        ValueError: If the limit or the allocation is given in both seconds and resource units.
    """
    check_one_unit(
        {
            "instance_limit_seconds": instance_limit_seconds,
            "instance_limit_ru": instance_limit_ru,
            "usage_allocation_seconds": usage_allocation_seconds,
            "usage_allocation_ru": usage_allocation_ru,
        }
    )
    parameters = drop_none(
        {
            "instance_limit_seconds": instance_limit_seconds,
            "usage_allocation_seconds": usage_allocation_seconds,
            "instance_limit_ru": instance_limit_ru,
            "usage_allocation_ru": usage_allocation_ru,
            "backends": backends,
        }
    )
    parameters["timestamp"] = datetime.now(UTC).isoformat()

    updated = await request_checked(
        client,
        "PATCH",
        _instance_path(instance_id),
        policy_client,
        token_provider,
        "resource-controller.instance.update",
        require_instance=False,
        json_body={"parameters": parameters},
    )
    return with_archived(updated)  # type: ignore[no-any-return]


async def delete_instance(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    policy_client: RuntimeClient,
    *,
    instance_id: str,
    recursive: bool = False,
) -> Any:
    """Delete an IBM Quantum instance with the Resource Controller.

    Args:
        client: The Resource Controller API client.
        token_provider: Supplies the account and IAM identity for the access check.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        instance_id: The instance's CRN or GUID.
        recursive: Also delete resources bound to this instance.

    Returns:
        The Resource Controller's raw parsed delete response.
    """
    params = {"recursive": "true"} if recursive else None

    return await request_checked(
        client,
        "DELETE",
        _instance_path(instance_id),
        policy_client,
        token_provider,
        "resource-controller.instance.delete",
        require_instance=False,
        params=params,
    )


async def bulk_update_instances(
    client: RuntimeClient,
    token_provider: IamTokenProvider,
    policy_client: RuntimeClient,
    *,
    updates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply several instance updates, with allocation decreases before increases.

    The Resource Controller has no bulk or transactional update. The sum of the instances'
    allocations must stay within the plan's total allocation. If an increase ran before a decrease,
    the running total could go above the plan's total during the batch, even if the final total is
    within it.

    Each entry in ``updates`` needs ``instance_id`` and the allocation before the batch:
    ``current_usage_allocation_ru`` or ``current_usage_allocation_seconds``. It sets the order and
    is not sent to the API. An entry can also have ``usage_allocation_ru`` or
    ``usage_allocation_seconds``, ``instance_limit_ru`` or ``instance_limit_seconds``, and
    ``backends``. A decrease is found by comparing the target with the current allocation in the
    same unit, RU if the target is in RU. Entries that are not a strict decrease, including those
    with no common unit, run after all strict decreases.

    Every entry is checked first (see :func:`create_instance` for the one-unit rule), so a bad
    entry raises ``ValueError`` before anything is applied.

    The API has no rollback. If a call fails, this function stops and returns what succeeded,
    instead of raising.

    Args:
        client: The Resource Controller API client.
        token_provider: Supplies the account and IAM identity for the access check.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        updates: The updates to apply, as described above.

    Returns:
        ``{"succeeded": [...]}`` if every update applied. Otherwise, ``{"succeeded": [...],
        "failed_at": instance_id, "error": <ApiError body>}``, where ``succeeded`` holds the
        instances updated before the failure.
    """

    for update in updates:
        check_one_unit(update)

    def _is_decrease(update: dict[str, Any]) -> bool:
        for unit in ("ru", "seconds"):
            target = update.get(f"usage_allocation_{unit}")
            if target is None:
                continue
            current = update.get(f"current_usage_allocation_{unit}")
            return current is not None and target < current
        return False

    decreases = [update for update in updates if _is_decrease(update)]
    increases = [update for update in updates if not _is_decrease(update)]

    succeeded: list[dict[str, Any]] = []
    for update in (*decreases, *increases):
        try:
            result = await update_instance(
                client,
                token_provider,
                policy_client,
                instance_id=update["instance_id"],
                instance_limit_seconds=update.get("instance_limit_seconds"),
                usage_allocation_seconds=update.get("usage_allocation_seconds"),
                instance_limit_ru=update.get("instance_limit_ru"),
                usage_allocation_ru=update.get("usage_allocation_ru"),
                backends=update.get("backends"),
            )
        except ApiError as error:
            return {
                "succeeded": succeeded,
                "failed_at": update["instance_id"],
                "error": error.body,
            }
        succeeded.append(result)

    return {"succeeded": succeeded}
