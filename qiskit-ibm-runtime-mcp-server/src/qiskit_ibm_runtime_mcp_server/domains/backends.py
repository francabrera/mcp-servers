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
"""Backend discovery, calibration, configuration, status, and defaults."""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from qiskit_ibm_runtime_mcp_server.auth.access_check import (
    request_checked,
    with_access_check_on_auth_error,
)
from qiskit_ibm_runtime_mcp_server.domains.resource_controller import (
    list_all_crns,
    list_crns_in_region,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    REGION_CALL_ERRORS,
    ApiError,
    RequestTimeoutError,
    region_failure,
    region_from_crn,
)
from qiskit_ibm_runtime_mcp_server.utils import drop_none


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


# At most this many requests are in flight at once, to avoid flooding one region.
_LIST_BACKENDS_CONCURRENCY = 8

# At most this many CRNs go in one Service-CRN header. The API gateway refuses more than 200, and
# the header must stay under the 32 KB limit in front of it.
_MAX_CRNS_PER_REQUEST = 100

_LIST_BACKENDS_VIEWS = ("backends", "instances")


def _without_instances_field(device: Any) -> Any:
    """Return ``device`` without its ``instances`` list.

    The entries are split by instance, so ``instances`` would only repeat the enclosing entry's
    ``instance_crn``, and the ``backends`` index carries the same information. The function
    returns a copy, because the cached response must stay unchanged.
    """
    if not isinstance(device, dict):
        return device
    return mark_placeholder_metrics(
        {key: value for key, value in device.items() if key != "instances"}
    )


def mark_placeholder_metrics(device: dict[str, Any]) -> dict[str, Any]:
    """Return ``device``, with ``placeholder_metrics`` and a ``metrics_note`` if they apply.

    See :func:`_has_placeholder_metrics`. A device with measured metrics is returned as it is;
    otherwise the result is a copy.
    """
    if not _has_placeholder_metrics(device):
        return device
    return {**device, "placeholder_metrics": True, "metrics_note": _PLACEHOLDER_METRICS_NOTE}


_PLACEHOLDER_METRICS_NOTE = (
    "These performance_metrics look like placeholders, not a measured calibration: the median "
    "readout error is exactly 0, or the best two-qubit error equals the median. Do not rank or "
    "pick this backend by them."
)


def _metric_value(metrics: dict[str, Any], name: str) -> float | None:
    """Return ``metrics[name]["value"]`` as a number, or None if it is missing."""
    metric = metrics.get(name)
    value = metric.get("value") if isinstance(metric, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _has_placeholder_metrics(device: dict[str, Any]) -> bool:
    """Say whether a device's ``performance_metrics`` are placeholders rather than measured.

    A measured device never has a median readout error of exactly 0, and its best two-qubit error
    is below the median. A device that reports either has placeholder numbers.
    """
    metrics = device.get("performance_metrics")
    if not isinstance(metrics, dict):
        return False
    readout = _metric_value(metrics, "readout_error_median")
    best = _metric_value(metrics, "two_q_error_best")
    median = _metric_value(metrics, "two_q_error_median")
    return readout == 0 or (best is not None and best == median)


def _brief_error(error: dict[str, Any]) -> dict[str, Any]:
    """Shorten the ``error`` of a failed instance for the compact outputs.

    The API's error body can be several hundred characters of advice, repeated for every failed
    instance. This keeps ``message`` and ``status``, a one-line ``detail`` (the first message in
    the body), and the ``access_check`` that a 401 or 403 carries. The ``instances`` view of
    :func:`list_backends` keeps the full error.
    """
    brief: dict[str, Any] = {key: error[key] for key in ("message", "status") if key in error}
    body = error.get("body")
    if isinstance(body, dict):
        first = body["errors"][0] if isinstance(body.get("errors"), list) and body["errors"] else {}
        detail = first.get("message") if isinstance(first, dict) else None
        detail = detail or body.get("message")
        if isinstance(detail, str) and detail:
            brief["detail"] = detail
        if "access_check" in body:
            brief["access_check"] = body["access_check"]
    return brief


def _failed_instance(entry: dict[str, Any]) -> dict[str, Any]:
    """Describe an instance that failed, for ``failed_instances``."""
    failed: dict[str, Any] = {key: entry[key] for key in ("instance_crn", "region") if key in entry}
    return {**failed, "error": _brief_error(entry["error"])}


def _merge_devices_by_name(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the ``backends`` view: one entry per backend, however many instances list it.

    Each device keeps the fields of the first instance that lists it, plus ``instance_count``. The
    CRNs are not included, because on an account with many instances they are most of the
    response. :func:`get_backend_instances` returns them for one backend. If the instances
    disagree on a field, such as ``queue_length``, ``differs_by_instance`` names it.
    Use the ``instances`` view to see each instance's own value. A failed instance goes to
    ``failed_instances`` with its error.
    """
    merged: dict[str, dict[str, Any]] = {}
    differing: dict[str, set[str]] = {}
    failed: list[dict[str, Any]] = []
    for entry in entries:
        if "error" in entry:
            failed.append(_failed_instance(entry))
            continue
        for device in entry.get("devices", []):
            name = device.get("name") if isinstance(device, dict) else None
            if not isinstance(name, str):
                continue
            if name not in merged:
                merged[name] = {**device, "instance_count": 1}
                continue
            merged[name]["instance_count"] += 1
            for field in {*device, *merged[name]} - {"instance_count"}:
                if device.get(field) != merged[name].get(field):
                    differing.setdefault(name, set()).add(field)
    for name, fields in differing.items():
        merged[name]["differs_by_instance"] = sorted(fields)
    return {
        "view": "backends",
        "devices": [merged[name] for name in sorted(merged)],
        "instances_queried": len(entries),
        "failed_instances": failed,
    }


def _batches(crns: list[str]) -> list[list[str]]:
    """Group ``crns`` by region, in order, into batches of at most ``_MAX_CRNS_PER_REQUEST``.

    ``GET /v1/backends`` takes several CRNs only within one region's host. A CRN without a region
    is put in a batch of its own, so it gets the single-CRN request and its own error.
    """
    by_region: dict[str, list[str]] = {}
    batches: list[list[str]] = []
    for crn in dict.fromkeys(crns):
        crn_region = region_from_crn(crn)
        if crn_region is None:
            batches.append([crn])
            continue
        by_region.setdefault(crn_region, []).append(crn)
    for in_region in by_region.values():
        batches.extend(
            in_region[start : start + _MAX_CRNS_PER_REQUEST]
            for start in range(0, len(in_region), _MAX_CRNS_PER_REQUEST)
        )
    return batches


def _split_batch_response(response: Any, batch: list[str]) -> dict[str, dict[str, Any]] | None:
    """Turn one multi-CRN ``GET /v1/backends`` response into one entry per instance.

    Each device lists, in ``instances``, the CRNs in the batch that can use it. Returns ``None``
    if the response cannot be split that way: it is not a dict, or a device is not a dict with an
    ``instances`` list. That happens when the API answered with the single-instance format. An
    instance that no device lists is left out of the result, because the API answers the same
    for an instance with no backends and for an instance it could not find. The caller asks
    that instance on its own.
    """
    if not isinstance(response, dict):
        return None
    devices = response.get("devices") or []
    if not isinstance(devices, list):
        return None
    if not all(isinstance(d, dict) and isinstance(d.get("instances"), list) for d in devices):
        return None

    extra = {k: v for k, v in response.items() if k != "devices"}
    by_crn: dict[str, list[Any]] = {}
    for device in devices:
        for crn in device["instances"]:
            if crn in batch:
                by_crn.setdefault(crn, []).append(_without_instances_field(device))
    return {
        crn: {"instance_crn": crn, "region": region_from_crn(crn), **extra, "devices": listed}
        for crn, listed in by_crn.items()
    }


async def _list_instance_devices(
    client: RuntimeClient,
    resource_controller_client: RuntimeClient,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    list_backends_cache: TtlCache[str, Any],
    *,
    instance_crns: list[str] | None,
    region: str | None,
) -> list[dict[str, Any]]:
    """Ask the instances for their backends, with one ``GET /v1/backends`` per region.

    Finds the instances from ``instance_crns``, ``region``, or the whole account. The API takes
    several comma-separated CRNs in ``Service-CRN`` within one region, and then lists, for each
    device, the CRNs that can use it (``instances``). So the instances of a region are asked
    together, in batches of up to ``_MAX_CRNS_PER_REQUEST``.

    A batch falls back to one request per instance when:

    - the API refuses it. One instance that the caller cannot read fails the whole batch, and a
      region where the API does not support several CRNs answers with an error too. Each instance
      then gets its own answer or its own error, with the access check of a 401 or 403;
    - the answer has no ``instances`` per device, so it cannot be split by instance.

    An instance that no device in a batch lists is also asked on its own. The API answers the
    same for an instance with no backends and for one it could not find, and only the
    single-instance request tells them apart.

    A batch that times out or fails in transport is not retried per instance, because that would
    likely fail the same way and double the wait. Each of its instances gets the error.

    An instance that fails or times out does not fail the call: its entry has an ``error`` and no
    ``devices``. Returns one entry per instance, in the order of the instances.
    """
    crns = instance_crns
    if crns is None:
        if region is not None and region != "all":
            crns = await list_crns_in_region(
                resource_controller_client,
                token_provider,
                resource_id,
                instance_directory_cache,
                region,
            )
        else:
            crns = await list_all_crns(
                resource_controller_client, token_provider, resource_id, instance_directory_cache
            )

    semaphore = asyncio.Semaphore(_LIST_BACKENDS_CONCURRENCY)
    entries: dict[str, dict[str, Any]] = {}

    async def _fetch(crn: str) -> None:
        cache_key = json.dumps([crn])
        entry: dict[str, Any] = {"instance_crn": crn, "region": region_from_crn(crn)}

        async def _call() -> Any:
            async def _load() -> Any:
                return await client.request("GET", "/v1/backends", instance_crn=crn)

            return await list_backends_cache.get(cache_key, _load)

        try:
            async with semaphore:
                backends = await asyncio.wait_for(
                    with_access_check_on_auth_error(
                        _call, policy_client, token_provider, "quantum-computing.device.read"
                    ),
                    client.timeout_seconds,
                )
        except REGION_CALL_ERRORS as error:
            entries[crn] = {**entry, "error": region_failure(error, client.timeout_seconds)}
            return

        # The API can return ``"devices": null``. Treat it as no devices.
        devices = [_without_instances_field(d) for d in backends.get("devices") or []]
        entries[crn] = {
            **entry,
            **{k: v for k, v in backends.items() if k != "devices"},
            "devices": devices,
        }

    async def _fetch_batch(batch: list[str]) -> None:
        if len(batch) == 1:
            await asyncio.gather(*(_fetch(crn) for crn in batch))
            return

        cache_key = json.dumps([batch])

        async def _load() -> Any:
            # instance_crn routes the request to the batch's region. The Service-CRN header
            # then replaces that one CRN with the whole batch. There is no access check here:
            # a refused batch falls back to the single-instance requests, which run it.
            return await client.request(
                "GET",
                "/v1/backends",
                instance_crn=batch[0],
                headers={"Service-CRN": ",".join(batch)},
            )

        failure: Exception | None = None
        try:
            async with semaphore:
                response = await asyncio.wait_for(
                    list_backends_cache.get(cache_key, _load), client.timeout_seconds
                )
        except RequestTimeoutError as error:
            # Not retried per instance below: each instance would wait out the limit again.
            failure = error
        except ApiError:
            response = None
        except REGION_CALL_ERRORS as error:
            failure = error
        if failure is not None:
            for crn in batch:
                entries[crn] = {
                    "instance_crn": crn,
                    "region": region_from_crn(crn),
                    "error": region_failure(failure, client.timeout_seconds),
                }
            return

        split = _split_batch_response(response, batch) if response is not None else None
        if split is not None:
            entries.update(split)
        await asyncio.gather(*(_fetch(crn) for crn in batch if crn not in entries))

    await asyncio.gather(*(_fetch_batch(batch) for batch in _batches(crns)))
    return [entries[crn] for crn in crns]


async def get_backend_instances(
    client: RuntimeClient,
    default_headers: dict[str, str],
    resource_controller_client: RuntimeClient,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    list_backends_cache: TtlCache[str, Any],
    *,
    id: str,
    instance_crns: list[str] | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """Find the instances that can use one backend.

    There is no API call for this. Each instance lists its own backends, so this asks every
    instance (or those in ``instance_crns`` or ``region``) and keeps the ones that list ``id``. It
    sends the same requests as :func:`list_backends`, usually one per region, with the same cache
    and limits.

    Args:
        client: The Quantum Compute API client.
        default_headers: The server's default per-request headers.
        resource_controller_client: The Resource Controller API client.
        resource_id: The IBM Quantum service's resource id, used to filter instances.
        instance_directory_cache: A TTL cache for the instance CRN listing (5 minutes).
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        list_backends_cache: A TTL cache (30 seconds) for each listing, per request.
        id: The backend's name, matched exactly.
        instance_crns: Ask these instances.
        region: Ask every instance in this region. If omitted or ``"all"``, ask every instance in
            the account.

    Returns:
        ``backend``, ``instances`` (``{instance_crn, region}`` for each instance that lists it),
        ``instance_count``, ``instances_queried``, and ``failed_instances``. An instance that failed
        could not be checked, so an empty ``instances`` is only final if ``failed_instances`` is
        empty.
    """
    results = await _list_instance_devices(
        client,
        resource_controller_client,
        resource_id,
        instance_directory_cache,
        policy_client,
        token_provider,
        list_backends_cache,
        instance_crns=instance_crns,
        region=region,
    )
    instances = [
        {"instance_crn": entry["instance_crn"], "region": entry["region"]}
        for entry in results
        if any(isinstance(d, dict) and d.get("name") == id for d in entry.get("devices", []))
    ]
    return {
        "backend": id,
        "instances": instances,
        "instance_count": len(instances),
        "instances_queried": len(results),
        "failed_instances": [_failed_instance(entry) for entry in results if "error" in entry],
    }


class NoInstanceForBackendError(ApiError):
    """Raised if no instance was given or configured, and no instance in the account lists a backend.

    It is not a :class:`~qiskit_ibm_runtime_mcp_server.ibm_runtime.MissingInstanceError`: the server looked for
    an instance itself and found none that can use the backend.
    """

    def __init__(self, id: str, lookup: dict[str, Any]) -> None:
        failed = lookup["failed_instances"]
        message = (
            f"No instance in the account can use backend {id!r}. No instance_crn was passed and no "
            f"default instance is configured, so the server asked the account's "
            f"{lookup['instances_queried']} instance(s), and none lists this backend. Check the "
            "name with backend_list."
        )
        if failed:
            message += (
                f" {len(failed)} instance(s) could not be checked (see failed_instances), so one "
                "of them may still be able to use it. Pass its crn as instance_crn to try it."
            )
        super().__init__(
            404,
            "No instance for backend",
            {
                "error": "no_instance_for_backend",
                "message": message,
                "backend": id,
                "instances_queried": lookup["instances_queried"],
                "failed_instances": failed,
            },
            "",
        )


def _picked_instance_note(id: str, instance_count: int) -> str:
    return (
        f"No instance_crn was passed and no default instance is configured, so this call used the "
        f"first of the {instance_count} instance(s) that can use {id}. Backend data is the same "
        "from any instance that can use the backend: the instance only gives access. Pass this "
        "instance_crn on later calls to skip the lookup."
    )


# A backend id is one URL path segment, such as ibm_boston. Anything else (a slash, "..", a query or
# a fragment) could reach another path, so it is refused before any request is sent.
_BACKEND_ID = re.compile(r"[A-Za-z0-9_.-]+")


class InvalidBackendIdError(ApiError):
    """Raised for a backend id that is not a backend name, before any request is sent."""

    def __init__(self, id: str) -> None:
        super().__init__(
            400,
            "Bad Request",
            {
                "error": "invalid_arguments",
                "message": (
                    f"{id!r} is not a backend id. A backend id has only letters, digits, "
                    "'_', '.' and '-', such as ibm_boston. Get one from backend_list."
                ),
            },
        )


def validate_backend_id(id: str) -> None:
    """Raise :class:`InvalidBackendIdError` unless ``id`` looks like a backend name."""
    if not _BACKEND_ID.fullmatch(id) or id in (".", ".."):
        raise InvalidBackendIdError(id)


def backend_path(id: str, resource: str) -> str:
    """Build ``/v1/backends/{id}/{resource}`` with the id checked and percent-encoded."""
    validate_backend_id(id)
    return f"/v1/backends/{quote(id, safe='')}/{resource}"


async def resolve_backend_instance(
    client: RuntimeClient,
    default_headers: dict[str, str],
    resource_controller_client: RuntimeClient,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    list_backends_cache: TtlCache[str, Any],
    *,
    id: str,
    instance_crn: str | None,
) -> dict[str, Any] | None:
    """Pick an instance for a single-backend call, if the caller gave none and none is configured.

    An explicit ``instance_crn`` wins, then the default instance. For both this returns ``None``
    and the call goes out as before, so a default instance that cannot see the backend still
    gives the API's 404. Otherwise this runs the lookup behind :func:`get_backend_instances` over
    the whole account and picks the first instance that lists ``id``.

    Returns:
        ``None``, or ``{"instance_crn", "instance_note"}`` for the picked instance. The caller
        adds both to its result, so the agent can reuse the instance.

    Raises:
        InvalidBackendIdError: If ``id`` is not a backend name.
        NoInstanceForBackendError: If no instance in the account lists ``id``.
    """
    validate_backend_id(id)
    if instance_crn or client.default_service_crn:
        return None
    lookup = await get_backend_instances(
        client,
        default_headers,
        resource_controller_client,
        resource_id,
        instance_directory_cache,
        policy_client,
        token_provider,
        list_backends_cache,
        id=id,
    )
    if not lookup["instances"]:
        raise NoInstanceForBackendError(id, lookup)
    return {
        "instance_crn": lookup["instances"][0]["instance_crn"],
        "instance_note": _picked_instance_note(id, lookup["instance_count"]),
    }


async def list_backends(
    client: RuntimeClient,
    default_headers: dict[str, str],
    resource_controller_client: RuntimeClient,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    list_backends_cache: TtlCache[str, Any],
    *,
    view: str = "backends",
    instance_crns: list[str] | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """List the backends that the instances can use.

    The default ``"backends"`` view has one entry per backend, with the number of instances that
    can use it (see :func:`_merge_devices_by_name`). To see which instances, use
    :func:`get_backend_instances`. The ``"instances"`` view has the listing of
    every instance, which repeats each backend once for each instance that lists it. For an
    account with many instances it is much larger.

    To query specific instances, pass ``instance_crns``. To query every instance in a region, pass
    ``region`` (for example, ``"eu-de"``). If you omit both, or pass ``region="all"``, every
    instance in the account is queried. Each request's answer is cached for 30 seconds.

    ``GET /v1/backends`` accepts several comma-separated CRNs in ``Service-CRN`` within one region,
    and then names, for each device, the instances that can use it. So this function usually sends
    one request per region and splits the answer by instance. It falls back to one request per
    instance where the API refuses the batch, for example because one instance is not authorized
    (see :func:`_list_instance_devices`).

    Args:
        client: The Quantum Compute API client.
        default_headers: The server's default per-request headers.
        resource_controller_client: The Resource Controller API client. Finds the CRNs for
            ``region`` or the whole account.
        resource_id: The IBM Quantum service's resource id, used to filter instances.
        instance_directory_cache: A TTL cache for the instance CRN listing (5 minutes).
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        list_backends_cache: A TTL cache (30 seconds) for each request's answer, per CRN or batch
            of CRNs. It is separate from ``instance_directory_cache``.
        view: ``"backends"`` (the default) or ``"instances"``.
        instance_crns: Query these instances.
        region: Query every instance in this region. If omitted or ``"all"``, query every instance
            in the account.

    One instance that fails or times out does not fail the call. Its entry has an ``error`` and no
    ``devices``, and the other instances are still returned. At most 8 requests are in flight at
    once, and each gets at most ``client.timeout_seconds``. An instance in a region listed in
    ``IBM_QUANTUM_MCP_SKIP_REGIONS`` is not queried, and its entry says so.

    Returns:
        For ``"backends"``: ``devices`` (one entry per backend, with ``instance_count`` and, if the
        instances disagree, ``differs_by_instance``), ``instances_queried`` and
        ``failed_instances``.

        For ``"instances"``, a dict with two keys:

        - ``instances``: a list of ``{instance_crn, region, devices}``. A failed instance has
          ``{instance_crn, region, error}`` instead, where ``error`` has ``message`` and, for an
          API error, ``status`` and ``body``. The per-device ``instances`` field is left out,
          because the entry's ``instance_crn`` and ``backends`` already say the same.
        - ``backends``: a dict from backend name to the list of instance CRNs that can use it.
    """
    if view not in _LIST_BACKENDS_VIEWS:
        raise ValueError(f"view must be one of {list(_LIST_BACKENDS_VIEWS)}, got {view!r}")
    results = await _list_instance_devices(
        client,
        resource_controller_client,
        resource_id,
        instance_directory_cache,
        policy_client,
        token_provider,
        list_backends_cache,
        instance_crns=instance_crns,
        region=region,
    )
    if view == "backends":
        return _merge_devices_by_name(list(results))

    backend_index: dict[str, list[str]] = {}
    for entry in results:
        for device in entry.get("devices", []):
            name = device.get("name") if isinstance(device, dict) else device
            if isinstance(name, str):
                backend_index.setdefault(name, []).append(entry["instance_crn"])

    return {"instances": list(results), "backends": backend_index}


# Nanoseconds per unit of a gate_length parameter. Both "µ" (micro sign) and "μ" (Greek mu) are
# in use for microseconds.
_NS_PER_TIME_UNIT: dict[str, float] = {
    "ns": 1.0,
    "us": 1e3,
    "µs": 1e3,
    "μs": 1e3,
    "ms": 1e6,
    "s": 1e9,
}

# A gate_error at or above this value marks a gate or qubit that is unusable in that calibration,
# not a measured error rate.
_BROKEN_GATE_ERROR = 1.0


def _avg_min_max(field: str, values: list[float] | None) -> dict[str, float]:
    """Return ``avg_<field>``, ``min_<field>``, and ``max_<field>``, or ``{}`` if no values."""
    if not values:
        return {}
    return {
        f"avg_{field}": sum(values) / len(values),
        f"min_{field}": min(values),
        f"max_{field}": max(values),
    }


def _two_qubit_pair_counts(gates: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Count the qubit pairs of each two-qubit gate type, and the unusable ones.

    A pair is unusable if an entry for it has a ``gate_error`` of 1 or more, the rule of the
    ``couplers`` view. ``broken_pair_count`` is present only if it is more than 0.
    """
    pairs: dict[str, set[frozenset[int]]] = {}
    broken: dict[str, set[frozenset[int]]] = {}
    for entry in gates:
        entry_qubits = entry.get("qubits") or []
        gate_type = entry.get("gate")
        if not gate_type or len(entry_qubits) != 2:
            continue
        pair = frozenset(entry_qubits)
        pairs.setdefault(gate_type, set()).add(pair)
        error = _find_param(entry.get("parameters", []), "gate_error")
        if error is not None and (error.get("value") or 0) >= _BROKEN_GATE_ERROR:
            broken.setdefault(gate_type, set()).add(pair)
    counts: dict[str, dict[str, int]] = {}
    for gate_type, gate_pairs in pairs.items():
        counts[gate_type] = {"pair_count": len(gate_pairs)}
        if gate_type in broken:
            counts[gate_type]["broken_pair_count"] = len(broken[gate_type])
    return counts


def _summarize_gate_calibrations(gates: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize the gate error and the gate length (ns) for each gate type.

    ``gates`` has one entry for each gate type on each qubit or qubit pair. Each entry has a
    ``parameters`` list of ``{name, value, unit, date}`` dicts. The function converts each
    ``gate_length`` to nanoseconds from its ``unit``. If the unit is missing or unknown, the
    function skips that value, because it cannot convert it.

    A ``gate_error`` of 1 or more marks a gate or qubit that is unusable in this calibration. The
    error statistics leave these
    entries out, because they would hide the real error rates. ``broken_count`` counts them
    instead. Their ``gate_length`` still counts.

    The function collects ``gate_error`` and ``gate_length`` separately. If an entry has only one
    of them, the entry still counts for that one. If no entry of a gate type has a value for a
    field, the summary omits the field. A zero would understate the real error.

    Args:
        gates: The raw ``gates`` array from a backend properties response.

    Returns:
        A dict keyed by gate type, for example ``"cx"`` or ``"sx"``. Each value has ``count``,
        the number of entries of that gate type. A two-qubit gate usually has one entry per
        direction of each pair, so it also has ``pair_count``, the number of qubit pairs (the
        rows of the ``couplers`` view), and ``broken_pair_count`` when some pairs are unusable
        (its ``unusable_count``). It can also have ``broken_count``,
        ``avg_gate_error``, ``min_gate_error``, ``max_gate_error``, ``avg_gate_length_ns``,
        ``min_gate_length_ns``, and ``max_gate_length_ns``. ``broken_count`` is present only if
        it is more than 0. Each other field is present only if at least one entry of that gate
        type has a value for it.
    """
    errors_by_type: dict[str, list[float]] = {}
    lengths_by_type: dict[str, list[float]] = {}
    counts_by_type: dict[str, int] = {}
    broken_counts_by_type: dict[str, int] = {}

    for entry in gates:
        gate_type = entry.get("gate")
        if not gate_type:
            continue
        counts_by_type[gate_type] = counts_by_type.get(gate_type, 0) + 1

        for param in entry.get("parameters", []):
            name, value = param.get("name"), param.get("value")
            if value is None:
                continue
            if name == "gate_error":
                if value >= _BROKEN_GATE_ERROR:
                    broken_counts_by_type[gate_type] = broken_counts_by_type.get(gate_type, 0) + 1
                else:
                    errors_by_type.setdefault(gate_type, []).append(value)
            elif name == "gate_length":
                ns_per_unit = _NS_PER_TIME_UNIT.get(param.get("unit") or "")
                if ns_per_unit is not None:
                    lengths_by_type.setdefault(gate_type, []).append(value * ns_per_unit)

    pair_counts = _two_qubit_pair_counts(gates)
    summary: dict[str, dict[str, Any]] = {}
    for gate_type, count in counts_by_type.items():
        stats: dict[str, Any] = {"count": count}
        if broken_count := broken_counts_by_type.get(gate_type):
            stats["broken_count"] = broken_count
        stats.update(pair_counts.get(gate_type, {}))
        stats.update(_avg_min_max("gate_error", errors_by_type.get(gate_type)))
        stats.update(_avg_min_max("gate_length_ns", lengths_by_type.get(gate_type)))
        summary[gate_type] = stats

    return summary


_PROPERTIES_VIEWS = ("summary", "qubits", "couplers", "raw")

# Qubit properties in the ``qubits`` view: output field -> (payload name, True if it is a time).
_QUBIT_FIELDS: dict[str, tuple[str, bool]] = {
    "t1_us": ("T1", True),
    "t2_us": ("T2", True),
    "readout_error": ("readout_error", False),
    "init_error": ("init_error", False),
}
# Metrics where a higher value is better. ``sort_by`` ranks these lowest first.
_HIGHER_IS_BETTER = frozenset({"t1_us", "t2_us"})


def _find_param(parameters: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """Return the first parameter called ``name`` that has a value, or ``None``."""
    for param in parameters:
        if param.get("name") == name and param.get("value") is not None:
            return param
    return None


def _gate_stats(parameters: list[dict[str, Any]]) -> dict[str, float]:
    """Return ``gate_error`` and ``gate_length_ns`` from a gate's parameters, if present."""
    stats: dict[str, float] = {}
    if error := _find_param(parameters, "gate_error"):
        stats["gate_error"] = error["value"]
    if length := _find_param(parameters, "gate_length"):
        ns_per_unit = _NS_PER_TIME_UNIT.get(length.get("unit") or "")
        if ns_per_unit is not None:
            stats["gate_length_ns"] = length["value"] * ns_per_unit
    return stats


def _single_qubit_gates(gates: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, float]]]:
    """Index the single-qubit gates as ``{qubit: {gate_type: {gate_error, gate_length_ns}}}``."""
    index: dict[int, dict[str, dict[str, float]]] = {}
    for entry in gates:
        entry_qubits = entry.get("qubits") or []
        if len(entry_qubits) == 1 and entry.get("gate"):
            stats = _gate_stats(entry.get("parameters", []))
            index.setdefault(entry_qubits[0], {})[entry["gate"]] = stats
    return index


def _check_limit(limit: int | None) -> None:
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")


def _qubit_rows(
    raw: dict[str, Any],
    *,
    qubits: list[int] | None,
    include_gates: list[str] | None,
    sort_by: str | None,
    limit: int | None,
) -> dict[str, Any]:
    """Build the ``qubits`` view: one compact row per qubit.

    A qubit is unusable in this calibration if one of its single-qubit gates has a ``gate_error``
    of 1 or more, or its ``readout_error`` is 1 or more. It is listed in ``unusable``. With
    ``sort_by`` it is left out of the rows, so it cannot rank as the worst. Without ``sort_by``
    every qubit has a row.

    Raises:
        ValueError: If ``sort_by``, ``include_gates``, or ``limit`` is invalid.
    """
    gates_by_qubit = _single_qubit_gates(raw.get("gates", []))
    gate_types = sorted({gate for per_qubit in gates_by_qubit.values() for gate in per_qubit})
    include = include_gates or []
    for gate in include:
        if gate not in gate_types:
            raise ValueError(f"include_gates must be among {gate_types}, got {gate!r}")
    sortable = [*_QUBIT_FIELDS, *include]
    if sort_by is not None and sort_by not in sortable:
        raise ValueError(f"sort_by must be one of {sortable}, got {sort_by!r}")
    _check_limit(limit)

    rows: list[dict[str, Any]] = []
    unusable: list[dict[str, Any]] = []
    for index, parameters in enumerate(raw.get("qubits", [])):
        if qubits is not None and index not in qubits:
            continue
        row: dict[str, Any] = {"qubit": index}
        for field, (name, is_time) in _QUBIT_FIELDS.items():
            if (param := _find_param(parameters, name)) is not None:
                ns_per_unit = _NS_PER_TIME_UNIT.get(param.get("unit") or "us", 1e3)
                row[field] = param["value"] * ns_per_unit / 1e3 if is_time else param["value"]
        per_gate = gates_by_qubit.get(index, {})
        for gate in include:
            if gate in per_gate:
                row[gate] = per_gate[gate]
        unusable_gates = [
            gate
            for gate, stats in per_gate.items()
            if stats.get("gate_error", 0.0) >= _BROKEN_GATE_ERROR
        ]
        readout_error = row.get("readout_error")
        readout_unusable = readout_error is not None and readout_error >= _BROKEN_GATE_ERROR
        if unusable_gates or readout_unusable:
            entry: dict[str, Any] = {"qubit": index, "gates": sorted(unusable_gates)}
            if readout_unusable:
                entry["readout_error"] = readout_error
            unusable.append(entry)
        rows.append(row)

    if sort_by is not None:
        # An unusable qubit has no meaningful error or coherence time to rank by. It is in
        # ``unusable`` instead, so a "worst N" list shows the worst usable qubits.
        unusable_qubits = {entry["qubit"] for entry in unusable}
        rows = _rank([row for row in rows if row["qubit"] not in unusable_qubits], sort_by)
    return _page(rows, limit, unusable)


_UNMEASURED_READOUT_NOTE = (
    "unmeasured_readout_count qubits report a readout_error of exactly 0. No measured readout "
    "error is exactly 0, so the calibration did not measure them (placeholder data, as "
    "placeholder_metrics in backend_list flags). Do not rank qubits by these values; "
    "backend_find_layout leaves them out unless readout_weight is 0."
)
_GATE_COUNT_NOTE = (
    "count and broken_count count calibration entries. A two-qubit gate has an entry for each "
    "direction of a qubit pair, so pair_count and broken_pair_count count the pairs, as the "
    "couplers view does (its rows and unusable_count)."
)


def _unmeasured_readout_qubits(raw: dict[str, Any], qubits: list[int] | None) -> int:
    """Count the qubits (of ``qubits``, if given) whose ``readout_error`` is exactly 0."""
    count = 0
    for index, parameters in enumerate(raw.get("qubits", [])):
        if qubits is not None and index not in qubits:
            continue
        param = _find_param(parameters, "readout_error")
        if param is not None and param.get("value") == 0:
            count += 1
    return count


def _sort_value(row: dict[str, Any], metric: str) -> float | None:
    value = row.get(metric)
    if isinstance(value, dict):
        value = value.get("gate_error")
    return value


def _rank(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Order rows worst first. Rows without the metric go last."""
    ranked = [row for row in rows if _sort_value(row, metric) is not None]
    unranked = [row for row in rows if _sort_value(row, metric) is None]
    ranked.sort(
        key=lambda row: _sort_value(row, metric),  # type: ignore[arg-type,return-value]
        reverse=metric not in _HIGHER_IS_BETTER,
    )
    return ranked + unranked


def _page(
    rows: list[dict[str, Any]], limit: int | None, unusable: list[dict[str, Any]]
) -> dict[str, Any]:
    """Apply ``limit`` and add the row counts and the ``unusable`` list."""
    return {
        "rows": rows if limit is None else rows[:limit],
        "total_rows": len(rows),
        "truncated": limit is not None and len(rows) > limit,
        "unusable": unusable,
        "unusable_count": len(unusable),
    }


def _calibration_context(
    raw: dict[str, Any],
    *,
    updated_before: str | None,
    calibration_id: str | None,
    data_age_seconds: float = 0.0,
) -> dict[str, Any]:
    """Say which calibration the rows of a view come from, and whether it is the latest.

    Calibrations run throughout the day, between user jobs, on the qubits and gates that
    monitoring flagged and on the qubits that must run with them. So an entry that is unusable in
    one calibration can be usable after a later one. ``is_latest`` is ``False`` whenever the caller
    asked for a calibration by id or by time, even if that request happens to resolve to the
    latest one.
    ``data_age_seconds`` is how long ago this server downloaded the payload. It is more than 0 when
    a recent copy was reused.
    """
    calibrated_at = raw.get("last_update_date")
    is_latest = updated_before is None and calibration_id is None
    when = f" at {calibrated_at}" if calibrated_at else ""
    if is_latest:
        note = (
            f"Latest calibration{when}. Calibrations run throughout the day on the qubits and "
            "gates that monitoring flagged, so an entry in 'unusable' may be usable after a "
            "later one."
        )
    else:
        note = (
            f"Historical calibration{when}. Entries in 'unusable' may be usable in the latest "
            "calibration."
        )
    context: dict[str, Any] = {
        "is_latest": is_latest,
        "calibration_note": note,
        "data_age_seconds": int(data_age_seconds),
    }
    if calibrated_at:
        context["calibrated_at"] = calibrated_at
    return context


def _two_qubit_gate_row_counts(gates: list[dict[str, Any]]) -> dict[str, int]:
    """Count the couplers (undirected pairs) of each two-qubit gate type."""
    pairs_by_gate: dict[str, set[frozenset[int]]] = {}
    for entry in gates:
        entry_qubits = entry.get("qubits") or []
        if len(entry_qubits) == 2 and entry.get("gate"):
            pairs_by_gate.setdefault(entry["gate"], set()).add(frozenset(entry_qubits))
    return {gate: len(pairs) for gate, pairs in pairs_by_gate.items()}


def _available_views(raw: dict[str, Any]) -> dict[str, Any]:
    """Describe the views other than ``summary``, with the row counts for this backend."""
    how = "Call backend_get_properties again with view='{}'."
    return {
        "qubits": {
            "description": "One row per qubit: t1_us, t2_us, readout_error and init_error.",
            "rows": len(raw.get("qubits", [])),
            "how_to_request": how.format("qubits"),
        },
        "couplers": {
            "description": "One row per qubit pair for one two-qubit gate: gate_error and "
            "gate_length_ns.",
            "rows_per_gate": _two_qubit_gate_row_counts(raw.get("gates", [])),
            "how_to_request": how.format("couplers"),
        },
        "raw": {
            "description": "The full calibration payload. It can have hundreds of thousands "
            "of characters.",
            "how_to_request": how.format("raw"),
        },
    }


# Used to break a tie between fixed two-qubit gates when picking the default coupler gate.
_PREFERRED_TWO_QUBIT_GATES = ("cz", "ecr", "cx")
_COUPLER_METRICS = ("gate_error", "gate_length_ns")


def _config_two_qubit_gates(configuration: Any) -> dict[str, list[str]]:
    """Return ``{gate name: parameter names}`` for the two-qubit gates in a configuration."""
    gates: dict[str, list[str]] = {}
    for entry in configuration.get("gates", []) if isinstance(configuration, dict) else []:
        coupling_map = entry.get("coupling_map") or []
        if coupling_map and len(coupling_map[0]) == 2 and entry.get("name"):
            gates[entry["name"]] = list(entry.get("parameters") or [])
    return gates


def _pick_default_gate(gates: dict[str, list[str]]) -> str | None:
    """Pick the entangling gate: a gate without parameters, then the preference order."""
    if not gates:
        return None
    pool = [name for name, parameters in gates.items() if not parameters] or list(gates)

    def rank(name: str) -> tuple[int, str]:
        preferred = _PREFERRED_TWO_QUBIT_GATES
        return (preferred.index(name) if name in preferred else len(preferred), name)

    return min(pool, key=rank)


async def _resolve_coupler_gate(
    client: RuntimeClient,
    policy_client: RuntimeClient | None,
    token_provider: IamTokenProvider | None,
    raw: dict[str, Any],
    *,
    id: str,
    gate: str | None,
    calibration_id: str | None,
    instance_crn: str | None,
    calibration_cache: TtlCache[str, Any] | None = None,
) -> tuple[str, str, list[str]]:
    """Return ``(gate, source, available_gates)`` for the ``couplers`` view.

    An explicit ``gate`` is checked against the two-qubit gates in the properties. Otherwise the
    device configuration says which two-qubit gates exist, and which of them take no parameters.
    If the configuration cannot be read, the properties and the preference order decide.
    """
    in_properties = sorted(_two_qubit_gate_row_counts(raw.get("gates", [])))
    if gate is not None:
        if gate not in in_properties:
            raise ValueError(f"gate must be one of {in_properties}, got {gate!r}")
        return gate, "requested", in_properties

    try:
        configuration = await get_backend_configuration(
            client,
            policy_client,
            token_provider,
            id=id,
            calibration_id=calibration_id,
            instance_crn=instance_crn,
            calibration_cache=calibration_cache,
        )
    except ApiError:
        configuration = None
    from_configuration = _config_two_qubit_gates(configuration)
    if (default := _pick_default_gate(from_configuration)) is not None:
        return default, "configuration", sorted(from_configuration)
    if (default := _pick_default_gate({name: [] for name in in_properties})) is not None:
        return default, "properties", in_properties
    raise ValueError("this backend has no two-qubit gates in its calibration data")


def _coupler_rows(
    raw: dict[str, Any],
    *,
    gate: str,
    qubits: list[int] | None,
    sort_by: str | None,
    limit: int | None,
) -> dict[str, Any]:
    """Build the ``couplers`` view: one row per undirected qubit pair for ``gate``.

    The two directions of a pair carry the same values, so the first one seen is used. A pair
    with a ``gate_error`` of 1 or more is unusable in this calibration. It is listed in
    ``unusable`` and has no row.

    Raises:
        ValueError: If ``sort_by`` or ``limit`` is invalid.
    """
    if sort_by is not None and sort_by not in _COUPLER_METRICS:
        raise ValueError(f"sort_by must be one of {list(_COUPLER_METRICS)}, got {sort_by!r}")
    _check_limit(limit)

    seen: set[tuple[int, int]] = set()
    rows: list[dict[str, Any]] = []
    unusable: list[dict[str, Any]] = []
    for entry in raw.get("gates", []):
        pair = entry.get("qubits") or []
        if entry.get("gate") != gate or len(pair) != 2:
            continue
        key = (min(pair), max(pair))
        if key in seen or (qubits is not None and not set(key) & set(qubits)):
            continue
        seen.add(key)
        stats = _gate_stats(entry.get("parameters", []))
        if stats.get("gate_error", 0.0) >= _BROKEN_GATE_ERROR:
            unusable.append({"qubits": list(key)})
        else:
            rows.append({"qubits": list(key), **stats})

    rows.sort(key=lambda row: row["qubits"])
    if sort_by is not None:
        rows = _rank(rows, sort_by)
    return _page(rows, limit, unusable)


async def _cached_backend_read(
    cache: TtlCache[str, Any] | None,
    client: RuntimeClient,
    policy_client: RuntimeClient | None,
    token_provider: IamTokenProvider | None,
    *,
    path: str,
    params: dict[str, Any],
    instance_crn: str | None,
) -> tuple[Any, float]:
    """Read ``path`` and return ``(payload, age_in_seconds)``, reusing a recent copy if there is one.

    The key has the path, the query and the instance, so a copy is only reused for the same
    calibration and the same instance. A call that fails with a 401 or 403 is not cached, so one
    instance's cached payload never answers for an instance that has no access. With no ``cache``,
    every call downloads and the age is 0.

    The payload is shared between callers and must not be changed by them.
    """

    async def _load() -> Any:
        return await request_checked(
            client,
            "GET",
            path,
            policy_client,
            token_provider,
            "quantum-computing.device.read",
            instance_crn=instance_crn,
            params=params,
        )

    if cache is None:
        return await _load(), 0.0
    key = json.dumps([path, params, instance_crn or client.default_service_crn], sort_keys=True)
    return await cache.get_with_age(key, _load)


async def get_backend_properties(
    client: RuntimeClient,
    policy_client: RuntimeClient | None,
    token_provider: IamTokenProvider | None,
    *,
    id: str,
    view: str = "summary",
    qubits: list[int] | None = None,
    gate: str | None = None,
    include_gates: list[str] | None = None,
    sort_by: str | None = None,
    limit: int | None = None,
    updated_before: str | None = None,
    calibration_id: str | None = None,
    instance_crn: str | None = None,
    calibration_cache: TtlCache[str, Any] | None = None,
) -> Any:
    """Get calibration properties for a backend.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check. Both are
            ``None`` in public mode, which skips the check.
        id: The backend's id.
        view: ``"summary"`` (the default), ``"qubits"``, ``"couplers"``, or ``"raw"``.
        qubits: In the ``qubits`` and ``couplers`` views, only these qubits.
        gate: In the ``couplers`` view, the two-qubit gate type.
        include_gates: In the ``qubits`` view, single-qubit gates to add to each row.
        sort_by: In the ``qubits`` and ``couplers`` views, rank rows worst first by this metric.
        limit: In the ``qubits`` and ``couplers`` views, return at most this many rows.
        updated_before: Only return calibration data recorded before this ISO 8601 timestamp.
        calibration_id: Get a specific historical calibration by id.
        instance_crn: Target this instance instead of the default one.
        calibration_cache: If given, a payload that was downloaded recently for the same backend,
            calibration and instance is reused. The views say how old it is in
            ``data_age_seconds``.

    Returns:
        For ``"summary"``, the backend name, version, and last update date, plus
        ``calibration_summary.by_gate_type`` (see :func:`_summarize_gate_calibrations`) and
        ``available_views``. For ``"raw"``, the parsed JSON response from
        ``GET /v1/backends/{id}/properties`` plus ``calibration_summary``.

    Raises:
        ValueError: If ``view`` is not one of the valid views.
    """
    if view not in _PROPERTIES_VIEWS:
        raise ValueError(f"view must be one of {list(_PROPERTIES_VIEWS)}, got {view!r}")
    search_params = drop_none({"updated_before": updated_before, "calibration_id": calibration_id})

    raw, age = await _cached_backend_read(
        calibration_cache,
        client,
        policy_client,
        token_provider,
        path=backend_path(id, "properties"),
        params=search_params,
        instance_crn=instance_crn,
    )

    calibration_summary: dict[str, Any] = {
        "by_gate_type": _summarize_gate_calibrations(raw.get("gates", [])),
    }
    if any("pair_count" in stats for stats in calibration_summary["by_gate_type"].values()):
        calibration_summary["count_note"] = _GATE_COUNT_NOTE
    if view == "raw":
        return {**raw, "calibration_summary": calibration_summary}
    if view == "qubits":
        qubits_view = {
            "view": "qubits",
            **_calibration_context(
                raw,
                updated_before=updated_before,
                calibration_id=calibration_id,
                data_age_seconds=age,
            ),
            **_qubit_rows(
                raw, qubits=qubits, include_gates=include_gates, sort_by=sort_by, limit=limit
            ),
        }
        unmeasured = _unmeasured_readout_qubits(raw, qubits)
        if unmeasured:
            qubits_view["unmeasured_readout_count"] = unmeasured
            qubits_view["readout_note"] = _UNMEASURED_READOUT_NOTE
        return qubits_view
    if view == "couplers":
        chosen, source, available = await _resolve_coupler_gate(
            client,
            policy_client,
            token_provider,
            raw,
            id=id,
            gate=gate,
            calibration_id=calibration_id,
            instance_crn=instance_crn,
            calibration_cache=calibration_cache,
        )
        return {
            "view": "couplers",
            "gate": chosen,
            "default_gate_source": source,
            "available_gates": available,
            **_calibration_context(
                raw,
                updated_before=updated_before,
                calibration_id=calibration_id,
                data_age_seconds=age,
            ),
            **_coupler_rows(raw, gate=chosen, qubits=qubits, sort_by=sort_by, limit=limit),
        }
    return {
        **{
            key: raw[key]
            for key in ("backend_name", "backend_version", "last_update_date")
            if key in raw
        },
        "calibration_summary": calibration_summary,
        "available_views": _available_views(raw),
    }


_CONFIGURATION_VIEWS = ("full", "topology")

_TOPOLOGY_NOTE = (
    "This is the layout of the device: which qubits are coupled. It is not a health check, and "
    "it leaves nothing out because of a calibration. A coupler or qubit listed here can be "
    "unusable in a given calibration, and usable in the next one. For that, call "
    "backend_get_properties with view='couplers' or view='qubits' and read 'unusable'. "
    "physical_qubits is the platform's figure for the device, from the backend list. It is not a "
    "count of anything in the calibration, and it can include elements that are not qubits. "
    "For the number of qubits a circuit can use, read n_qubits."
)


def topology_of(configuration: Any) -> dict[str, Any]:
    """Reduce a backend configuration to its topology.

    This is the ``view="topology"`` shape, without ``physical_qubits``.

    The API lists every coupler in both directions. Here each one appears once, with the smaller
    qubit first.
    """
    config = configuration if isinstance(configuration, dict) else {}
    pairs = {tuple(sorted(pair)) for pair in config.get("coupling_map") or [] if len(pair) == 2}
    topology: dict[str, Any] = {
        "view": "topology",
        "n_qubits": config.get("n_qubits"),
        "couplers": [list(pair) for pair in sorted(pairs)],
        "two_qubit_gates": sorted(_config_two_qubit_gates(config)),
    }
    if config.get("coords") is not None:
        topology["coords"] = config["coords"]
    topology["coupler_count"] = len(topology["couplers"])
    topology["note"] = _TOPOLOGY_NOTE
    return topology


async def _listed_physical_qubits(
    client: RuntimeClient, *, id: str, instance_crn: str | None
) -> int | None:
    """Return ``physical_qubits`` for ``id`` from ``GET /v1/backends``, or ``None``.

    The platform computes this figure, so it is read, not recomputed here. Any failure of the list
    call gives ``None``: the figure is an extra, and the topology does not depend on it.
    """
    try:
        listing = await client.request("GET", "/v1/backends", instance_crn=instance_crn)
    except REGION_CALL_ERRORS:
        return None
    devices = listing.get("devices") if isinstance(listing, dict) else None
    for device in devices or []:
        if isinstance(device, dict) and device.get("name") == id:
            value = device.get("physical_qubits")
            return value if isinstance(value, int) and not isinstance(value, bool) else None
    return None


async def get_backend_configuration(
    client: RuntimeClient,
    policy_client: RuntimeClient | None,
    token_provider: IamTokenProvider | None,
    *,
    id: str,
    view: str = "full",
    calibration_id: str | None = None,
    instance_crn: str | None = None,
    calibration_cache: TtlCache[str, Any] | None = None,
) -> Any:
    """Get the static configuration of a backend.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check. Both are
            ``None`` in public mode, which skips the check.
        id: The backend's id.
        view: ``"full"`` (the default) or ``"topology"``.
        calibration_id: Get the configuration as of this historical calibration id.
        instance_crn: Target this instance instead of the default one.
        calibration_cache: If given, a configuration that was downloaded recently for the same
            backend, calibration and instance is reused.

    Returns:
        For ``"full"``, the parsed JSON response from ``GET /v1/backends/{id}/configuration``.
        For ``"topology"``, ``n_qubits``, ``couplers`` (each pair once), ``coupler_count``,
        ``two_qubit_gates``, ``coords`` if the backend has them, the platform's
        ``physical_qubits`` from ``GET /v1/backends`` when it lists the backend (with
        ``physical_qubits_source``), and a ``note``.

    Raises:
        ValueError: If ``view`` is not one of the valid views.
    """
    if view not in _CONFIGURATION_VIEWS:
        raise ValueError(f"view must be one of {list(_CONFIGURATION_VIEWS)}, got {view!r}")
    search_params = drop_none({"calibration_id": calibration_id})

    configuration, _ = await _cached_backend_read(
        calibration_cache,
        client,
        policy_client,
        token_provider,
        path=backend_path(id, "configuration"),
        params=search_params,
        instance_crn=instance_crn,
    )
    if view != "topology":
        return configuration
    topology = topology_of(configuration)
    physical_qubits = await _listed_physical_qubits(client, id=id, instance_crn=instance_crn)
    if physical_qubits is not None:
        topology["physical_qubits"] = physical_qubits
    topology["physical_qubits_source"] = (
        "backend_list" if physical_qubits is not None else "unavailable"
    )
    return topology


async def get_backend_status(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    instance_crn: str | None = None,
) -> Any:
    """Get the operational status of a backend.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The backend's id.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``GET /v1/backends/{id}/status``, with the API's
        ``length_queue`` renamed to ``queue_length``, the name ``backend_list`` uses.
    """

    status = await request_checked(
        client,
        "GET",
        backend_path(id, "status"),
        policy_client,
        token_provider,
        "quantum-computing.device.read",
        instance_crn=instance_crn,
    )
    if isinstance(status, dict) and "length_queue" in status:
        status = {
            ("queue_length" if key == "length_queue" else key): value
            for key, value in status.items()
        }
    return status


async def get_backend_defaults(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    instance_crn: str | None = None,
) -> Any:
    """Get the default pulse-level settings of a backend.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The backend's id.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``GET /v1/backends/{id}/defaults``.
    """

    return await request_checked(
        client,
        "GET",
        backend_path(id, "defaults"),
        policy_client,
        token_provider,
        "quantum-computing.device.read",
        instance_crn=instance_crn,
    )
