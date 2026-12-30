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
"""Instance details and usage."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    REGION_CALL_ERRORS,
    MissingInstanceError,
    path_segment,
    region_failure,
    region_from_crn,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient


def _is_zero(value: Any) -> bool:
    """Whether ``value`` is a numeric zero. Numeric strings count too."""
    if value is None or isinstance(value, bool):
        return False
    try:
        return float(value) == 0
    except (TypeError, ValueError):
        return False


def with_archived(instance: Any) -> Any:
    """Add the derived ``archived`` flag to an instance or instance-usage response.

    This follows the IBM Quantum web UI: an instance is archived when its allocation in resource
    units (``usage_allocation_ru``) is 0. Archiving sets the allocation to 0, and unarchiving sets
    it above 0. The limit plays no part: a limit of 0 means the instance can't consume, but it is
    not archived. The API has no such field, so this server derives it.

    The allocation is read from ``extensions`` (the Resource Controller record) first, and then
    from the top level (the ``GET /v1/instances/usage`` response). The Resource Controller value
    wins because the usage endpoint can round a small allocation, such as 0.01 RU, down to 0. A
    missing allocation is not archived. An allocation in seconds alone is not read.

    Args:
        instance: A response dict. Anything else is returned as it is.

    Returns:
        A copy of ``instance`` with ``archived`` set to a bool.
    """
    if not isinstance(instance, dict):
        return instance

    extensions = instance.get("extensions")
    allocation = extensions.get("usage_allocation_ru") if isinstance(extensions, dict) else None
    if allocation is None:
        allocation = instance.get("usage_allocation_ru")

    return {**instance, "archived": _is_zero(allocation)}


async def _fetch_instance_record(
    resource_controller_client: RuntimeClient, instance_crn: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Read an instance's Resource Controller record.

    Returns ``(record, None)``, or ``(None, error)`` if the lookup fails, where ``error`` has
    ``message`` and, for an API error, ``status`` and ``body``. A failure must not fail the caller.
    """
    try:
        record = await resource_controller_client.request(
            "GET",
            f"/v2/resource_instances/{path_segment(instance_crn, 'instance crn', allow_slash=True)}",
            require_instance=False,
        )
    except REGION_CALL_ERRORS as error:
        return None, region_failure(error, resource_controller_client.timeout_seconds)
    return (record if isinstance(record, dict) else {}), None


def _record_extensions(record: dict[str, Any] | None) -> dict[str, Any]:
    extensions = (record or {}).get("extensions")
    return extensions if isinstance(extensions, dict) else {}


# The fields of an IBM Quantum Function entry that the short form keeps. Permissions are left out:
# each function has several, and they make up most of the size of a long list.
_FUNCTION_SUMMARY_FIELDS = ("provider", "name", "business_model")


def summarize_functions(functions: Any) -> list[dict[str, Any]]:
    """Return the short form of an IBM Quantum Functions list: ``{provider, name, business_model}``.

    Used by the compact ``account_get`` view and by ``instance_list``. Fields that are missing or
    null are left out of an entry, and entries that are not objects are skipped. Anything other
    than a list gives an empty list.
    """
    if not isinstance(functions, list):
        return []
    return [
        {key: entry[key] for key in _FUNCTION_SUMMARY_FIELDS if entry.get(key) is not None}
        for entry in functions
        if isinstance(entry, dict)
    ]


def functions_from_record(record: dict[str, Any] | None) -> list[Any]:
    """Return the IBM Quantum Functions enabled on an instance, from its Resource Controller record.

    This is the record's ``extensions.functions`` as is: each entry names the function (and its
    provider), with its business model and permissions. A record without the list gives an empty
    list.
    """
    functions = _record_extensions(record).get("functions")
    return functions if isinstance(functions, list) else []


def capacity_from_record(record: dict[str, Any] | None) -> dict[str, Any]:
    """Read an instance's exact RU limit and allocation from its Resource Controller record.

    These are the record's ``extensions`` values, unrounded, the ones the IBM Quantum web UI shows.
    ``archived`` follows :func:`with_archived`: true if the allocation is 0. A missing value is
    ``None``, and a missing allocation is not archived.

    Returns:
        ``{instance_limit_ru, usage_allocation_ru, archived}``.
    """
    extensions = _record_extensions(record)
    allocation = extensions.get("usage_allocation_ru")
    return {
        "instance_limit_ru": extensions.get("instance_limit_ru"),
        "usage_allocation_ru": allocation,
        "archived": _is_zero(allocation),
    }


async def get_instance(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    resource_controller_client: RuntimeClient,
    instance_crn: str | None = None,
    plan_names: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
) -> dict[str, Any]:
    """Get details of an instance.

    The capacity, subscription, and name come from the instance's Resource Controller record
    (``GET /v2/resource_instances/{crn}``, its ``extensions``), the source the IBM Quantum web UI
    uses. Only ``backends`` and ``plan_id`` come from the Quantum Compute API's ``GET /v1/instance``. Its
    seconds fields (``instance_limit``, ``instance_limit_seconds``, ``usage_allocation_seconds``)
    are left out: they are rounded strings, and the Quantum Compute API has no RU fields.

    ``functions`` is the IBM Quantum Functions enabled on the instance, from the same record (see
    :func:`functions_from_record`), with each function's business model and permissions.

    If the record lookup fails, ``name``, the subscription, and the RU fields are ``None``,
    ``archived`` and ``functions`` are ``None`` (unknown), and ``extensions_error`` says why. The seconds fields are
    never used instead.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        resource_controller_client: The Resource Controller API client.
        instance_crn: Target this instance instead of the default one.
        plan_names: Returns ``{plan_id: plan short name}`` (the Global Catalog, cached by the
            caller). A plan it does not name, or a failed lookup, falls back to the record's
            ``subscription_name``.

    Returns:
        ``{name, crn, region, plan_id, plan_name, backends, subscription_id, subscription_name,
        instance_limit_ru, usage_allocation_ru, archived, functions}``, plus ``extensions_error``
        if the record lookup failed.

    Raises:
        MissingInstanceError: If there is no ``instance_crn`` and no default instance.
    """
    target_crn = client.resolve_instance_crn(instance_crn)

    async def _runtime() -> Any:
        return await request_checked(
            client,
            "GET",
            "/v1/instance",
            policy_client,
            token_provider,
            "quantum-computing.instance.read",
            instance_crn=instance_crn,
        )

    async def _names() -> Mapping[str, str]:
        if plan_names is None:
            return {}
        try:
            return await plan_names()
        except Exception:  # a plan-name lookup must never break instance_get itself
            return {}

    if target_crn is None:
        await _runtime()  # raises MissingInstanceError, before any other call
        raise MissingInstanceError()

    runtime, (record, error), names = await asyncio.gather(
        _runtime(), _fetch_instance_record(resource_controller_client, target_crn), _names()
    )
    runtime = runtime if isinstance(runtime, dict) else {}
    extensions = _record_extensions(record)
    plan_id = runtime.get("plan_id") or (record or {}).get("resource_plan_id")
    allocation = extensions.get("usage_allocation_ru")

    instance: dict[str, Any] = {
        "name": (record or {}).get("name"),
        "crn": target_crn,
        "region": region_from_crn(target_crn),
        "plan_id": plan_id,
        "plan_name": (names.get(plan_id) if plan_id else None)
        or extensions.get("subscription_name"),
        "backends": runtime.get("backends"),
        "subscription_id": extensions.get("subscription_id"),
        "subscription_name": extensions.get("subscription_name"),
        "instance_limit_ru": extensions.get("instance_limit_ru"),
        "usage_allocation_ru": allocation,
        "archived": None if error else _is_zero(allocation),
        "functions": None if error else functions_from_record(record),
    }
    if error:
        instance["extensions_error"] = error
    return instance


async def get_usage(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    instance_crn: str | None = None,
    resource_controller_client: RuntimeClient | None = None,
) -> dict[str, Any]:
    """Get current-period usage for an instance.

    If ``usage_limit_reached`` is true, the response gets a ``limit_reached_reason`` field. It is
    ``"instance_usage_limit"`` if consumed usage is at or above the instance limit, and
    ``"account_plan_exhausted"`` otherwise, which means the account's plan has run out of
    capacity. Resource units decide this when the response has them (``usage_consumed_ru`` and
    ``usage_limit_ru``). Otherwise seconds do.

    The response also gets the derived ``archived`` flag (see :func:`with_archived`). With
    ``resource_controller_client``, it is read from the instance's Resource Controller record, as
    in :func:`get_instance`, because this endpoint can round a small allocation (such as 0.01 RU)
    down to 0. If that lookup fails, or without the client, the usage response's
    ``usage_allocation_ru`` decides it. The record itself is not added to the response.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        instance_crn: Target this instance instead of the default one.
        resource_controller_client: The Resource Controller API client, for ``archived``.

    Returns:
        The parsed JSON response from ``GET /v1/instances/usage``, plus ``archived``. If
        ``usage_limit_reached`` is true, it also has ``limit_reached_reason``.
    """

    async def _usage() -> Any:
        return await request_checked(
            client,
            "GET",
            "/v1/instances/usage",
            policy_client,
            token_provider,
            "quantum-computing.instance-usage.read",
            instance_crn=instance_crn,
        )

    target_crn = client.resolve_instance_crn(instance_crn)
    if resource_controller_client is None or target_crn is None:
        usage: dict[str, Any] = with_archived(await _usage())
    else:
        raw, (record, _error) = await asyncio.gather(
            _usage(), _fetch_instance_record(resource_controller_client, target_crn)
        )
        archived = with_archived(
            {**raw, "extensions": _record_extensions(record)} if record is not None else raw
        )["archived"]
        usage = {**raw, "archived": archived}

    if usage.get("usage_limit_reached") is not True:
        return usage

    if usage.get("usage_limit_ru") is not None:
        limit, consumed = usage["usage_limit_ru"], usage.get("usage_consumed_ru", 0)
    else:
        limit, consumed = usage.get("usage_limit_seconds"), usage.get("usage_consumed_seconds", 0)
    instance_limit_reached = limit is not None and consumed >= limit

    return {
        **usage,
        "limit_reached_reason": (
            "instance_usage_limit" if instance_limit_reached else "account_plan_exhausted"
        ),
    }
