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
"""Workload (job, session, batch, and function) search across instances and regions."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import zlib
from typing import TYPE_CHECKING, Any, Literal

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked
from qiskit_ibm_runtime_mcp_server.domains.enrichment import enrich_all_with_user_profiles
from qiskit_ibm_runtime_mcp_server.domains.resource_controller import (
    list_all_crns,
    list_crns_in_region,
    next_cursor_from_url,
)
from qiskit_ibm_runtime_mcp_server.domains.usage_metrics import name_usage_metrics
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    DEFAULT_REGION,
    REGION_CALL_ERRORS,
    MissingInstanceError,
    region_failure,
    region_from_crn,
)
from qiskit_ibm_runtime_mcp_server.utils import drop_none


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


# The statuses GET /v1/workloads accepts (the status enum of GET /v1/workloads in the API
# reference). Any other value, even in another case, is refused: the API has answered "Failed"
# with a 500.
WORKLOAD_STATUSES = ("pending", "in_progress", "completed", "failed", "canceled")

# Other spellings that mean one of WORKLOAD_STATUSES: the British spelling, and the job statuses
# that job_get and session_get return (Queued and Running), which agents carry over to this tool.
_STATUS_ALIASES = {
    "cancelled": "canceled",
    "queued": "pending",
    "running": "in_progress",
    "in progress": "in_progress",
    "in-progress": "in_progress",
}

# The API's sort value for each order. "createdAt" is oldest first.
_API_SORT = {"desc": "-createdAt", "asc": "createdAt"}

_DEFAULT_LIMIT = 10

# The API's largest page. A region that is asked again, to skip what it already returned, is asked
# for skip + limit workloads, capped at this.
_MAX_API_LIMIT = 50

# The most CRNs one request sends in Service-CRN, as in backend_list. The gateway limit is 200. A
# region with more instances is searched in several batches, each its own stream in the cursor.
_MAX_CRNS_PER_REQUEST = 100

# A version tag inside every next_cursor, so that a cursor in any other format is refused clearly.
_CURSOR_VERSION = 1


# Sessions and batches have their own status, which says nothing about how their jobs ended,
# and the jobs inside them are not workload records. So a status filter cannot find those jobs.
STATUS_FILTER_NOTE = (
    "The status filter matches each record's own status. A session's or batch's status is "
    "about the session, not its jobs: it can be completed although every job in it failed. "
    "Jobs that ran inside a session or batch are not records of their own, so no status filter "
    "finds them. To see how those jobs ended, call session_get on the sessions and batches "
    '(search with mode="session" or mode="batch" and no status filter) and read the '
    "status of each job."
)


def _status_filter_notes(statuses: list[str] | None, mode: str | None) -> list[str]:
    """The note that a status filter cannot find the jobs inside sessions and batches."""
    return [STATUS_FILTER_NOTE] if statuses and mode != "function" else []


def with_instance_crn(
    workloads: list[dict[str, Any]], fallback_crn: str | None
) -> list[dict[str, Any]]:
    """Add ``instance_crn``, the instance each workload is in, to every workload record.

    The job, session, and function tools need the instance with the id, and ``instance_crn`` is
    the name of their argument. On IBM Cloud, the record's own ``instance`` field is that CRN. If
    it is not a CRN, ``fallback_crn`` is used: the one instance the search covered, or ``None`` if
    it covered several.
    """
    result = []
    for workload in workloads:
        instance = workload.get("instance")
        crn = (
            instance if isinstance(instance, str) and instance.startswith("crn:") else fallback_crn
        )
        result.append({**workload, "instance_crn": crn})
    return result


def normalize_statuses(status: list[str] | None) -> list[str] | None:
    """Map ``status`` to the API's lowercase values, in order and without repeats.

    Case and surrounding spaces are ignored. ``cancelled`` becomes ``canceled``, and the job
    statuses ``queued`` and ``running`` become ``pending`` and ``in_progress``.

    Raises:
        ValueError: If a value is not a workload status. The message lists the valid values.
    """
    if status is None:
        return None
    result: list[str] = []
    for value in status:
        key = value.strip().lower()
        key = _STATUS_ALIASES.get(key, key)
        if key not in WORKLOAD_STATUSES:
            raise ValueError(
                f"Unknown workload status {value!r}. Valid values: {', '.join(WORKLOAD_STATUSES)}. "
                "Case is ignored, and 'cancelled' is accepted for 'canceled'."
            )
        if key not in result:
            result.append(key)
    return result


def resolve_order(order: str | None, sort: str | None) -> Literal["desc", "asc"]:
    """Return the search order: ``order`` if given, else the order that the legacy ``sort`` names.

    The default is ``"desc"``, newest first. ``sort`` takes the API's own values, ``"createdAt"``
    (oldest first) and ``"-createdAt"`` (newest first).

    Raises:
        ValueError: If ``order`` or ``sort`` is unknown, or if they disagree.
    """
    if order is not None and order not in _API_SORT:
        raise ValueError(f"Unknown order {order!r}. Pass order='desc' (newest first) or 'asc'.")
    from_sort: Literal["desc", "asc"] | None = None
    if sort == "createdAt":
        from_sort = "asc"
    elif sort == "-createdAt":
        from_sort = "desc"
    elif sort is not None:
        raise ValueError(
            f"Unknown sort {sort!r}. Pass order='desc' (newest first) or order='asc' instead."
        )
    if order is not None and from_sort is not None and order != from_sort:
        raise ValueError(
            f"sort={sort!r} and order={order!r} disagree. Pass only order: 'desc' (newest first) "
            "or 'asc' (oldest first)."
        )
    return "asc" if "asc" in (order, from_sort) else "desc"


def _fingerprint(search: dict[str, Any]) -> str:
    """Return a checksum of the search that a cursor belongs to.

    It only catches a cursor passed back with other filters, so a CRC-32 checksum is enough. It
    protects no secret: the cursor is plain base64 that the caller can read.
    """
    canonical = json.dumps(search, sort_keys=True, separators=(",", ":"))
    return f"{zlib.crc32(canonical.encode()):08x}"


def _encode_cursor(fingerprint: str, regions: dict[str, dict[str, Any]]) -> str:
    payload = {"v": _CURSOR_VERSION, "h": fingerprint, "r": regions}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str, fingerprint: str) -> dict[str, dict[str, Any]]:
    """Return the per-region state that ``cursor`` holds.

    Raises:
        ValueError: If this tool did not make the cursor, or made it for a different search.
    """
    invalid = ValueError(
        "next must be the next_cursor of a previous workload_find result, passed unchanged."
    )
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()))
    except (ValueError, binascii.Error) as error:
        raise invalid from error
    if (
        not isinstance(payload, dict)
        or payload.get("v") != _CURSOR_VERSION
        or not isinstance(payload.get("r"), dict)
    ):
        raise invalid
    if payload.get("h") != fingerprint:
        raise ValueError(
            "This next_cursor belongs to a different search. Pass next with the same filters, "
            "instance_crns, region, and order as the call that returned it, or start again "
            "without next."
        )
    regions: dict[str, dict[str, Any]] = payload["r"]
    return regions


def _sort_key(workload: dict[str, Any]) -> tuple[str, str]:
    """Order workloads by creation time, then by id. ISO 8601 UTC timestamps sort as text."""
    created = workload.get("created")
    return (created if isinstance(created, str) else "", str(workload.get("id", "")))


def _api_next(response: dict[str, Any]) -> str | None:
    """Return the API's cursor for the page after ``response``, or ``None`` at the end."""
    link = response.get("next")
    href = link.get("href") if isinstance(link, dict) else None
    return next_cursor_from_url(href, "next") if isinstance(href, str) else None


async def _group_crns_by_region(
    instance_crns: list[str] | None,
    region: str | None,
    default_crn: str | None,
    resource_controller_client: RuntimeClient,
    token_provider: IamTokenProvider,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
) -> dict[str, list[str]]:
    """Resolve the instances to search, grouped by region, in order and without repeats.

    ``instance_crns`` wins. Then ``region``, where ``"all"`` means every region. With neither, the
    default instance, or, if there is no default either, every instance in the account.
    """
    if instance_crns is not None:
        crns = instance_crns
    elif region is not None and region != "all":
        crns = await list_crns_in_region(
            resource_controller_client,
            token_provider,
            resource_id,
            instance_directory_cache,
            region,
        )
    elif region is None and default_crn:
        crns = [default_crn]
    else:
        crns = await list_all_crns(
            resource_controller_client, token_provider, resource_id, instance_directory_cache
        )
    grouped: dict[str, list[str]] = {}
    for crn in dict.fromkeys(crns):
        # A CRN without a region goes to the default host, as in with_instance_override.
        grouped.setdefault(region_from_crn(crn) or DEFAULT_REGION, []).append(crn)
    return grouped


def _streams(grouped: dict[str, list[str]]) -> dict[str, list[str]]:
    """Split each region's CRNs into batches of at most ``_MAX_CRNS_PER_REQUEST``.

    Each batch is one stream: one ``GET /v1/workloads`` per page, with its own position in the
    cursor. A region that fits in one batch is the stream named after the region. Otherwise its
    sorted CRNs are cut into ``region#0``, ``region#1``, and so on, so the same instances give the
    same batches on every page.
    """
    streams: dict[str, list[str]] = {}
    for region, crns in grouped.items():
        if len(crns) <= _MAX_CRNS_PER_REQUEST:
            streams[region] = crns
            continue
        ordered = sorted(crns)
        for index in range(0, len(ordered), _MAX_CRNS_PER_REQUEST):
            batch = ordered[index : index + _MAX_CRNS_PER_REQUEST]
            streams[f"{region}#{index // _MAX_CRNS_PER_REQUEST}"] = batch
    return streams


def _stream_region(name: str) -> str:
    """Return the region of a stream name from :func:`_streams`."""
    return name.split("#", 1)[0]


def _crn_checksum(crns: list[str]) -> str:
    """Return a checksum of a stream's instances, kept in its cursor state as ``k``."""
    return f"{zlib.crc32(','.join(sorted(crns)).encode()):08x}"


def _check_streams(states: dict[str, dict[str, Any]], streams: dict[str, list[str]]) -> None:
    """Refuse a cursor whose streams no longer have the instances they had on the first page.

    The API's cursor for a stream belongs to its ``Service-CRN`` set. If an instance was created or
    deleted since (the instance list is cached for 5 minutes), or a region grew past
    ``_MAX_CRNS_PER_REQUEST`` and its batches were renamed, the stream cannot be paged correctly
    any more. A stream with nothing left (``d``) is not asked again, so it does not matter.

    Raises:
        ValueError: If a stream that has more pages is gone or has other instances.
    """
    for name, state in states.items():
        if "d" in state:
            continue
        crns = streams.get(name)
        if crns is None or ("k" in state and state["k"] != _crn_checksum(crns)):
            raise ValueError(
                f"The instances in {_stream_region(name)} changed since the first page (an "
                "instance was created or deleted), so this next_cursor can no longer page them "
                "correctly. Start again without next."
            )


def _page_limit(limit: int | None) -> tuple[int, list[str]]:
    """Return the merged page's size and a note if ``limit`` was lowered.

    Raises:
        ValueError: If ``limit`` is below 1.
    """
    if limit is None:
        return _DEFAULT_LIMIT, []
    if limit < 1:
        raise ValueError(f"limit must be 1 to {_MAX_API_LIMIT}, got {limit}.")
    if limit <= _MAX_API_LIMIT:
        return limit, []
    return _MAX_API_LIMIT, [
        f"limit {limit} is above the {_MAX_API_LIMIT} workloads a page can hold, so this page "
        f"holds at most {_MAX_API_LIMIT}."
    ]


def _nothing_to_search(instance_crns: list[str] | None, region: str | None) -> str:
    """Say why no instance is left to search, for ``notes``.

    Raises:
        MissingInstanceError: If no instance, region, or default instance was given, and the
            account has no instances.
    """
    if instance_crns is not None:
        return "instance_crns is empty, so there was nothing to search."
    if region is None:
        raise MissingInstanceError()
    if region == "all":
        return "The account has no instances, so there was nothing to search."
    return (
        f"The account has no instances in region {region!r}. Region names look like us-east or "
        "eu-de; instance_list gives each instance's region."
    )


def _next_state(answer: dict[str, Any], taken: int, checksum: str) -> dict[str, Any]:
    """Return a stream's cursor state after a page took ``taken`` workloads from ``answer``.

    Part of its page left: the same API cursor, the count used, and the last workload returned
    (id and creation time, see :func:`_resume_at`). Page used up: the API's next cursor. No next
    cursor: done (``d``), with the stream's ``total_count`` (``t``).
    """
    used = answer["base"] + taken
    if used < len(answer["page"]):
        if used > 0:
            last_returned = answer["page"][used - 1]
            last = last_returned.get("id")
            created = last_returned.get("created")
            last_created = created if isinstance(created, str) else None
        else:
            last, last_created = answer["last_id"], answer["last_created"]
        state = {"c": answer["cursor"], "s": used, "l": last, "k": checksum}
        if last_created is not None:
            state["lc"] = last_created
        return state
    if answer["api_next"]:
        return {"c": answer["api_next"], "s": 0, "l": None, "k": checksum}
    return {"d": 1, "t": answer["total"]}


def _resume_at(
    page: list[dict[str, Any]],
    last_id: str | None,
    last_created: str | None,
    skip: int,
    order: str,
) -> int:
    """Return the index in ``page`` of the first workload not returned yet.

    That is the one after the last workload returned (``last_id``). If that one is no longer in
    the page (deleted, or out of a status filter it no longer matches), it is the first workload
    that sorts after the last one returned, by creation time and then id. Only a cursor without
    that time falls back to skipping the same count.
    """
    ids = [workload.get("id") for workload in page]
    if last_id in ids:
        return ids.index(last_id) + 1
    if last_id is None or last_created is None:
        return min(skip, len(page))
    last_key = (last_created, last_id)
    for index, workload in enumerate(page):
        key = _sort_key(workload)
        if (key < last_key) if order == "desc" else (key > last_key):
            return index
    return len(page)


async def find_workloads(  # noqa: PLR0915 - one fan-out, merge, and cursor step
    client: RuntimeClient,
    default_headers: dict[str, str],
    resource_controller_client: RuntimeClient,
    resource_id: str,
    instance_directory_cache: TtlCache[str, list[str]],
    token_provider: IamTokenProvider,
    policy_client: RuntimeClient,
    user_management_client: RuntimeClient,
    user_profiles_cache: TtlCache[str, dict[str, dict[str, Any]]],
    *,
    user: str | None = None,
    order: str | None = None,
    sort: str | None = None,
    limit: int | None = _DEFAULT_LIMIT,
    next: str | None = None,  # matches the API parameter name (shadows the builtin)
    backend: str | None = None,
    search: str | None = None,
    status: list[str] | None = None,
    mode: str | None = None,
    created_after: str | None = None,
    created_before: str | None = None,
    tags: list[str] | None = None,
    function_id: str | None = None,
    instance_crns: list[str] | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """Search jobs, sessions, batches, and functions ("workloads") across instances and regions.

    There is no global workloads API: each regional host returns only its own region's workloads.
    So this function sends one ``GET /v1/workloads`` per region, with that region's CRNs joined
    into one comma-separated ``Service-CRN`` header, and merges the answers in the global order.
    A region with more than ``_MAX_CRNS_PER_REQUEST`` instances is asked in batches, one request
    per batch (see :func:`_streams`), and a failed batch is reported under its region.

    What is searched:

    - ``instance_crns``: those instances, grouped by region.
    - ``region``: every instance in that region. ``"all"`` means every region.
    - neither: the default instance (the ``Service-CRN`` in ``default_headers``). If there is no
      default instance, every instance in the account. ``MissingInstanceError`` is raised only if
      there is no instance to search, before any workloads request is sent.

    Regions in the client's ``skip_regions`` are left out and named in ``notes``. If nothing is
    left to search (an empty ``instance_crns``, a region with no instances, or only skipped
    regions), the result is empty, with a note that says why.

    Paging: ``next_cursor`` is an opaque token that holds each region's own position: the API
    cursor it was last asked with (``c``), how many workloads of that page were already returned
    (``s``), the id and creation time of the last one returned (``l`` and ``lc``), so that a
    workload created, deleted, or leaving a status filter while paging does not shift a page
    (see :func:`_resume_at`), and a checksum of its instances (``k``): a cursor whose region
    gained or lost an instance since is refused (see :func:`_check_streams`). A region with nothing left keeps only its ``total_count`` (``d`` and
    ``t``) and is not asked again. The merge returns a workload only when no region that has more
    pages can hold one that comes before it, so a page can have fewer than ``limit`` workloads
    before the end. The end is a ``next_cursor`` of ``None``. A cursor works only with the same
    filters, instances, region, and order. ``limit`` can change between pages.

    If more than one region is searched, a region that fails or times out does not fail the call.
    It is in ``failed_regions`` with its error, and it is left out of the later pages. If only one
    region is searched, its error is raised.

    IBM Quantum Function executions are workloads with ``mode="function"``. They carry ``function_name``
    and ``function_provider`` (absent for a custom function). The jobs and sessions a function ran
    are not listed at the top level. Pass ``function_id`` to list them.

    Each workload includes ``user_id``, the IAM id of the user who created it. It also includes
    ``user_name`` and ``user_email``. If the user cannot be resolved, both are ``None``.

    Args:
        client: The Quantum Compute API client.
        default_headers: The server's default per-request headers. The base for a comma-joined
            ``Service-CRN`` override.
        resource_controller_client: The Resource Controller API client. Resolves ``region`` to
            instance CRNs.
        resource_id: The IBM Quantum service's resource id, used to filter instances.
        instance_directory_cache: A TTL cache for the instance CRN listing.
        token_provider: Resolves the caller's account id for user-profile lookups.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        user_management_client: The IBM Cloud User Management API client. Resolves user_id to a name
            and email.
        user_profiles_cache: A TTL cache for batched user-profile lookups.
        user: If ``"me"``, only the caller's own workloads.
        order: ``"desc"`` (newest first, the default) or ``"asc"`` (oldest first).
        sort: Deprecated. The API's ``"createdAt"`` (oldest first) or ``"-createdAt"``.
        limit: Maximum number of workloads in the merged page (1-50). Above 50, 50, with a note.
        next: The ``next_cursor`` of a previous result.
        backend: Filter by backend name.
        search: Free-text search filter.
        status: Filter by one or more workload statuses (see :func:`normalize_statuses`).
        mode: Filter by workload kind: ``"job"``, ``"session"``, ``"batch"``, or ``"function"``.
        created_after: Only include workloads created at or after this ISO 8601 timestamp.
        created_before: Only include workloads created at or before this ISO 8601 timestamp.
        tags: Filter by one or more tags.
        function_id: Only the jobs and sessions that this IBM Quantum Function ran. Jobs and sessions
            that belong to a function are left out of the unfiltered results.
        instance_crns: Search these instances.
        region: Search every instance in this region, or ``"all"`` for every region.

    Returns:
        ``workloads``, ``total_count`` (the sum of the regions' counts), ``limit``, ``order``,
        ``next_cursor``, ``regions_queried``, ``failed_regions``, and ``notes``. Each entry in
        ``workloads``
        has ``user_name``, ``user_email``, and ``instance_crn`` (see :func:`with_instance_crn`).

    Raises:
        ValueError: For an unknown status, order, or sort, a limit below 1, or a cursor that is
            not valid here (another search's, or one whose regions' instances changed).
        MissingInstanceError: If no instance, region, or default instance was given and the
            account has no instances.
        ApiError: If only one region is searched and it fails.
    """
    resolved_order = resolve_order(order, sort)
    statuses = normalize_statuses(status)
    page_limit, notes = _page_limit(limit)
    notes.extend(_status_filter_notes(statuses, mode))

    # Omit unset params. Do not send them as empty-string query values.
    search_params = drop_none(
        {
            "user": user,
            "sort": _API_SORT[resolved_order],
            "backend": backend,
            "search": search,
            "status": statuses,
            "mode": mode,
            "created_after": created_after,
            "created_before": created_before,
            "tags": tags,
            "function_id": function_id,
        }
    )
    fingerprint = _fingerprint(
        {
            **search_params,
            "instance_crns": sorted(instance_crns) if instance_crns is not None else None,
            "region": region,
        }
    )
    states = _decode_cursor(next, fingerprint) if next is not None else None

    grouped = await _group_crns_by_region(
        instance_crns,
        region,
        client.default_service_crn,
        resource_controller_client,
        token_provider,
        resource_id,
        instance_directory_cache,
    )
    skipped = sorted(name for name in grouped if name.lower() in client.skip_regions)
    for name in skipped:
        del grouped[name]
    if skipped:
        notes.append(
            f"Not searched, because IBM_QUANTUM_MCP_SKIP_REGIONS lists them: {', '.join(skipped)}."
        )
    if not grouped:
        if not skipped:
            notes.append(_nothing_to_search(instance_crns, region))
        return {
            "workloads": [],
            "total_count": 0,
            "limit": page_limit,
            "order": resolved_order,
            "next_cursor": None,
            "regions_queried": [],
            "failed_regions": [],
            "notes": notes,
        }
    streams = _streams(grouped)
    if states is None:
        states = {
            name: {"c": None, "s": 0, "l": None, "k": _crn_checksum(crns)}
            for name, crns in streams.items()
        }
    else:
        _check_streams(states, streams)

    # Only the streams that the cursor holds are asked, so a region that is new since the first
    # page cannot put workloads out of order. A stream with nothing left ("d") is not asked again.
    active = {
        name: crns for name, crns in streams.items() if name in states and "d" not in states[name]
    }

    async def _fetch(crns: list[str], cursor: str | None, fetch_limit: int) -> dict[str, Any]:
        # instance_crn routes the request to the region's host. The Service-CRN header then
        # replaces that one CRN with all of the region's CRNs.
        params = {**search_params, "limit": fetch_limit}
        if cursor:
            params["next"] = cursor
        response: dict[str, Any] = await request_checked(
            client,
            "GET",
            "/v1/workloads",
            policy_client,
            token_provider,
            "quantum-computing.workload.list",
            instance_crn=crns[0],
            params=params,
            headers={**default_headers, "Service-CRN": ",".join(crns)},
        )
        return response

    async def _ask_region(name: str) -> dict[str, Any]:
        crns = active[name]
        state = states[name]
        cursor: str | None = state.get("c")
        last_id = state.get("l")
        last_created = state.get("lc")
        skip = int(state.get("s") or 0)
        fetch_limit = min(_MAX_API_LIMIT, skip + page_limit)
        response = await _fetch(crns, cursor, fetch_limit)
        page = list(response.get("workloads") or [])
        # Start after the last workload returned (see _resume_at).
        base = _resume_at(page, last_id, last_created, skip, resolved_order)
        api_next = _api_next(response)
        if base > skip and api_next and fetch_limit < _MAX_API_LIMIT:
            # Workloads created since the last page moved it down. Ask once more for a full page.
            response = await _fetch(crns, cursor, min(_MAX_API_LIMIT, base + page_limit))
            page = list(response.get("workloads") or [])
            base = _resume_at(page, last_id, last_created, skip, resolved_order)
            api_next = _api_next(response)
        # Everything in this page was returned already: go on to the API's next page.
        while base >= len(page) and api_next:
            cursor, last_id, last_created, base = api_next, None, None, 0
            response = await _fetch(crns, cursor, page_limit)
            page = list(response.get("workloads") or [])
            api_next = _api_next(response)
        return {
            "cursor": cursor,
            "page": with_instance_crn(page, crns[0] if len(crns) == 1 else None),
            "base": base,
            "last_id": last_id,
            "last_created": last_created,
            "api_next": api_next,
            "total": response.get("total_count") or 0,
        }

    async def _ask_region_or_failure(name: str) -> dict[str, Any]:
        if len(active) == 1:
            return await _ask_region(name)
        try:
            return await asyncio.wait_for(_ask_region(name), client.timeout_seconds)
        except REGION_CALL_ERRORS as error:
            return {"error": region_failure(error, client.timeout_seconds)}

    names = sorted(active)
    results = await asyncio.gather(*(_ask_region_or_failure(name) for name in names))
    answers = dict(zip(names, results, strict=True))
    failed = [
        {"region": _stream_region(name), "instance_crns": active[name], "error": answer["error"]}
        for name, answer in answers.items()
        if "error" in answer
    ]
    good = {name: answer for name, answer in answers.items() if "error" not in answer}

    # A k-way merge. A region whose answer is used up but that has more pages may hold the next
    # workload in order, so the page stops there instead of guessing.
    taken = dict.fromkeys(good, 0)
    merged: list[dict[str, Any]] = []
    pick_first = max if resolved_order == "desc" else min
    while len(merged) < page_limit:
        heads: dict[str, dict[str, Any]] = {}
        blocked = False
        for name, answer in good.items():
            position = answer["base"] + taken[name]
            if position < len(answer["page"]):
                heads[name] = answer["page"][position]
            elif answer["api_next"]:
                blocked = True
        if blocked or not heads:
            break
        pick = pick_first(heads, key=lambda name: _sort_key(heads[name]))
        merged.append(heads[pick])
        taken[pick] += 1

    new_states = {name: s for name, s in states.items() if "d" in s}
    for name, answer in good.items():
        new_states[name] = _next_state(answer, taken[name], _crn_checksum(active[name]))

    total_count = sum(answer["total"] for answer in good.values()) + sum(
        s["t"] for name, s in new_states.items() if name not in good
    )
    has_more = any("d" not in s for s in new_states.values())

    account_id = await token_provider.get_account_id()
    workloads = await enrich_all_with_user_profiles(
        merged,
        user_management_client,
        token_provider,
        account_id,
        user_profiles_cache,
    )
    return {
        "workloads": name_usage_metrics(workloads),
        "total_count": total_count,
        "limit": page_limit,
        "order": resolved_order,
        "next_cursor": _encode_cursor(fingerprint, new_states) if has_more else None,
        "regions_queried": sorted({_stream_region(name) for name in names}),
        "failed_regions": failed,
        "notes": notes,
    }
