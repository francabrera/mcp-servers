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
"""Job retrieval and lifecycle management."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked
from qiskit_ibm_runtime_mcp_server.domains.decode_job_results import (
    MAX_ANSWER_CHARS,
    bound_results_answer,
    decode_job_results,
    register_maps,
)
from qiskit_ibm_runtime_mcp_server.domains.enrichment import (
    enrich_all_with_user_profiles,
    enrich_with_user_profile,
)
from qiskit_ibm_runtime_mcp_server.domains.usage_metrics import name_usage_metrics
from qiskit_ibm_runtime_mcp_server.ibm_runtime import path_segment
from qiskit_ibm_runtime_mcp_server.utils import drop_none


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.domains.decode_sandbox import CircuitDecoder
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


# A job is done polling once it reaches one of these statuses; wait_for_job returns as soon
# as it observes one, without waiting out the rest of poll_timeout_seconds.
_TERMINAL_JOB_STATUSES = frozenset({"Completed", "Cancelled", "Cancelled - Ran too long", "Failed"})

# A job's params can hold its circuits as base64 QPY: tens of MB for a large circuit, more than an
# MCP client accepts in one message. Strings longer than this are replaced by a marker, and the
# params go whole if they are still over the answer budget. The logs keep their last part.
_MAX_PARAM_STRING_CHARS = 2_000
_MAX_PARAMS_CHARS = 200_000
_MAX_LOG_CHARS = 200_000
_PARAMS_NOTE = (
    "Long values in params (such as circuits as base64 QPY) were replaced by "
    '{"omitted": true, "chars": n} to keep the answer small. For the circuits, use '
    "job_get_circuits."
)


def _omit_long_strings(value: Any) -> tuple[Any, int]:
    """``value`` with strings over the limit replaced by a marker, and how many were replaced."""
    if isinstance(value, str):
        if len(value) > _MAX_PARAM_STRING_CHARS:
            return {"omitted": True, "chars": len(value)}, 1
        return value, 0
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        count = 0
        for key, item in value.items():
            out[key], n = _omit_long_strings(item)
            count += n
        return out, count
    if isinstance(value, list):
        items = [_omit_long_strings(item) for item in value]
        return [item for item, _ in items], sum(n for _, n in items)
    return value, 0


def bound_job_params(job: dict[str, Any]) -> dict[str, Any]:
    """The job with its ``params`` small enough to return, and ``params_note`` if any were cut."""
    params = job.get("params")
    if not isinstance(params, (dict, list)):
        return job
    shrunk, omitted = _omit_long_strings(params)
    size = len(json.dumps(shrunk, default=str))
    if size > _MAX_PARAMS_CHARS:
        note = (
            f"params were {size:,} characters even without their long values, over the "
            f"{_MAX_PARAMS_CHARS:,}-character budget, so they were left out. For the circuits, "
            "use job_get_circuits."
        )
        return {**job, "params": {"omitted": True, "chars": size}, "params_note": note}
    if omitted:
        return {**job, "params": shrunk, "params_note": _PARAMS_NOTE}
    return job


def bound_job_logs(logs: Any) -> dict[str, Any]:
    """The logs as ``{"logs": ...}``, keeping their last part if they are too long."""
    if not isinstance(logs, str) or len(logs) <= _MAX_LOG_CHARS:
        return {"logs": logs}
    return {
        "logs": logs[-_MAX_LOG_CHARS:],
        "truncated": True,
        "total_chars": len(logs),
        "note": (
            f"The logs have {len(logs):,} characters, so only the last {_MAX_LOG_CHARS:,} are "
            "returned."
        ),
    }


# GET /v1/jobs returns at most this many jobs per request.
MAX_JOBS_PAGE = 200


async def list_session_jobs(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    user_management_client: RuntimeClient,
    user_profiles_cache: TtlCache[str, dict[str, dict[str, Any]]],
    *,
    session_id: str,
    limit: int = 50,
    offset: int = 0,
    instance_crn: str | None = None,
) -> dict[str, Any]:
    """List the jobs inside one session or batch, oldest first.

    ``/v1/workloads`` lists a session or batch as one record, never the jobs inside it, so
    ``GET /v1/jobs`` with ``session_id`` is the only way to reach their ids. It uses
    offset/limit paging and has no cursor.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check, and the account
            id for user-profile lookups.
        user_management_client: The IBM Cloud User Management API client. Resolves user_id to a name
            and email.
        user_profiles_cache: A TTL cache for batched user-profile lookups.
        session_id: The session or batch id.
        limit: Maximum number of jobs to return, clamped to 1-200.
        offset: Number of jobs to skip.
        instance_crn: The instance the session is in.

    Returns:
        ``jobs`` (each with ``user_name``, ``user_email``, and ``instance_crn``), ``count`` (the
        jobs in the session), ``limit``, ``offset``, and ``next_offset``, the offset of the next
        page, or ``None`` on the last page. Input params are left out.
    """
    limit = max(1, min(limit, MAX_JOBS_PAGE))
    offset = max(0, offset)
    response: dict[str, Any] = await request_checked(
        client,
        "GET",
        "/v1/jobs",
        policy_client,
        token_provider,
        "quantum-computing.job.read",
        instance_crn=instance_crn,
        params={
            "session_id": session_id,
            "limit": limit,
            "offset": offset,
            "sort": "ASC",
            "exclude_params": True,
        },
    )
    account_id = await token_provider.get_account_id()
    jobs = await enrich_all_with_user_profiles(
        response.get("jobs") or [],
        user_management_client,
        token_provider,
        account_id,
        user_profiles_cache,
    )
    # GET /v1/jobs does not say which instance a job is in. Every job here is in the instance the
    # call targeted, so each record carries that crn: the other job tools need it with the id.
    crn = client.resolve_instance_crn(instance_crn)
    count = response.get("count")
    end = offset + len(jobs)
    more = end < count if isinstance(count, int) else len(jobs) == limit
    return {
        "jobs": [{**job, "instance_crn": crn} for job in jobs],
        "count": count,
        "limit": limit,
        "offset": offset,
        "next_offset": end if more and jobs else None,
    }


async def get_job(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    user_management_client: RuntimeClient,
    user_profiles_cache: TtlCache[str, dict[str, dict[str, Any]]],
    *,
    id: str,
    exclude_params: bool | None = False,
    instance_crn: str | None = None,
) -> dict[str, Any]:
    """Get one job by id.

    Each job includes ``user_id``, the IAM id of the user who created it. It also includes
    ``user_name`` and ``user_email``. If the user cannot be resolved, both are ``None``.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check, and the account
            id for user-profile lookups.
        user_management_client: The IBM Cloud User Management API client. Resolves user_id to a name
            and email.
        user_profiles_cache: A TTL cache for batched user-profile lookups.
        id: The job's id.
        exclude_params: Omit the job's input params (default ``False``).
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``GET /v1/jobs/{id}``, with ``user_name``, ``user_email``, and
        ``instance_crn``, the instance the job is in.
    """
    search_params = drop_none({"exclude_params": exclude_params})

    job = await request_checked(
        client,
        "GET",
        f"/v1/jobs/{path_segment(id, 'job id')}",
        policy_client,
        token_provider,
        "quantum-computing.job.read",
        instance_crn=instance_crn,
        params=search_params,
        # With exclude_params false (the default), the job includes its circuits.
        large_response=not exclude_params,
    )

    account_id = await token_provider.get_account_id()
    enriched = await enrich_with_user_profile(
        job, user_management_client, token_provider, account_id, user_profiles_cache
    )
    return bound_job_params({**enriched, "instance_crn": client.resolve_instance_crn(instance_crn)})


async def wait_for_job(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    poll_interval_seconds: float | None = 5,
    poll_timeout_seconds: float | None = 600,
    instance_crn: str | None = None,
) -> dict[str, Any]:
    """Poll a job until it reaches a terminal status or the timeout elapses.

    The terminal statuses are ``Completed``, ``Failed``, ``Cancelled``, and ``Cancelled - Ran too
    long``.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        poll_interval_seconds: Time between polls (1-60, default 5).
        poll_timeout_seconds: Maximum total wait (1-3600, default 600).
        instance_crn: Target this instance instead of the default one.

    Returns:
        A dict with ``job`` (the last job payload), ``status_history`` (each distinct status seen,
        as ``{status, observed_at}``, in order), and ``timed_out`` (``True`` if polling stopped
        before a terminal status).
    """
    interval = poll_interval_seconds if poll_interval_seconds is not None else 5
    timeout = poll_timeout_seconds if poll_timeout_seconds is not None else 600

    deadline = time.monotonic() + timeout
    status_history: list[dict[str, str]] = []

    while True:
        job = await request_checked(
            client,
            "GET",
            f"/v1/jobs/{path_segment(id, 'job id')}",
            policy_client,
            token_provider,
            "quantum-computing.job.read",
            instance_crn=instance_crn,
            params={"exclude_params": True},
        )
        status = job["status"]

        if not status_history or status_history[-1]["status"] != status:
            status_history.append({"status": status, "observed_at": datetime.now(UTC).isoformat()})

        if status in _TERMINAL_JOB_STATUSES:
            return {"job": job, "status_history": status_history, "timed_out": False}

        if time.monotonic() + interval > deadline:
            return {"job": job, "status_history": status_history, "timed_out": True}

        await asyncio.sleep(interval)


async def delete_job(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    instance_crn: str | None = None,
) -> Any:
    """Delete a job by id. Destructive and idempotent.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``DELETE /v1/jobs/{id}``.
    """

    return await request_checked(
        client,
        "DELETE",
        f"/v1/jobs/{path_segment(id, 'job id')}",
        policy_client,
        token_provider,
        "quantum-computing.job.delete",
        instance_crn=instance_crn,
    )


def _unplottable_reason(answer: dict[str, Any]) -> str | None:
    """Say why ``plot(chart="job_results")`` cannot chart these results, or None if it can.

    It follows :func:`qiskit_ibm_runtime_mcp_server.domains.plots.job_results_chart`: a pub (or an
    executor item) can be charted if it has expectation values or a register with counts. A
    register whose counts the answer budget cut still has the ``counts`` key, and ``plot`` reads
    every count itself.
    """
    decoded = answer.get("decoded")
    if not isinstance(decoded, dict):
        return str(answer.get("decode_error") or "the results could not be decoded")
    if decoded.get("type") == "quantum_program_result":
        return _unplottable_items_reason(decoded)
    if decoded.get("type") != "primitive_result":
        return "the results are tensors without counts or expectation values"
    pubs = decoded.get("pubs")
    if not isinstance(pubs, list) or not pubs:
        return "the results have no pubs"
    for data in register_maps(decoded):
        if "evs" in data or any(
            isinstance(value, dict) and "counts" in value for value in data.values()
        ):
            return None
    return "no pub has counts or expectation values"


def _unplottable_items_reason(decoded: dict[str, Any]) -> str | None:
    """:func:`_unplottable_reason` for an Executor result: it needs a register with counts."""
    if not decoded.get("items"):
        return "the results have no items"
    if any(
        isinstance(value, dict) and "counts" in value
        for data in register_maps(decoded)
        for value in data.values()
    ):
        return None
    return "the results are tensors without classified measurement counts"


def with_plottable(answer: dict[str, Any]) -> dict[str, Any]:
    """Add ``plottable``, and a ``plot_note`` if it is false, to a ``job_get_results`` answer."""
    reason = _unplottable_reason(answer)
    if reason is None:
        return {**answer, "plottable": True}
    return {
        **answer,
        "plottable": False,
        "plot_note": f'plot(chart="job_results") cannot chart this job: {reason}.',
    }


async def get_job_results(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    instance_crn: str | None = None,
    bounded: bool = True,
    max_chars: int = MAX_ANSWER_CHARS,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Get a job's results.

    The result has the raw payload and, if a decoder exists for the payload's schema version, a
    decoded form with readable counts. See :func:`bound_results_answer` for its shape and budget.

    The endpoint can return a bare string instead of an object. This happens if the upstream
    content-type is not ``application/json``, because the HTTP client then returns raw text. The
    payload goes under ``raw`` either way.

    Decoding and bounding run in a worker thread, so a large payload does not stall the event loop
    that serves every other tool call. Payloads over the decoder's input limits are not decoded.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        instance_crn: Target this instance instead of the default one.
        bounded: Cut counts to the top bitstrings and keep the answer under the budget. ``plot``
            passes ``False``: it needs every count and sends back only its own chart data.
        max_chars: The answer budget, in characters of JSON. The tool passes
            ``IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS``.
        include_raw: Keep the data arrays in ``raw`` even when ``decoded`` holds the same data.

    Returns:
        ``raw``, ``decoded``, ``decode_error``, ``truncated``, ``truncation_notes`` and
        ``raw_omitted``, as :func:`bound_results_answer` describes. A bounded answer also has
        ``plottable`` and, if it is false, ``plot_note`` (see :func:`with_plottable`).
    """

    raw = await request_checked(
        client,
        "GET",
        f"/v1/jobs/{path_segment(id, 'job id')}/results",
        policy_client,
        token_provider,
        "quantum-computing.job.read",
        instance_crn=instance_crn,
        large_response=True,
    )

    def decode_and_bound() -> dict[str, Any]:
        raw_json = raw if isinstance(raw, str) else json.dumps(raw)
        outcome = decode_job_results(raw_json)
        if bounded:
            return with_plottable(
                bound_results_answer(raw, outcome, max_chars=max_chars, include_raw=include_raw)
            )
        return bound_results_answer(
            raw, outcome, max_chars=None, top_counts=None, include_raw=include_raw
        )

    return await asyncio.to_thread(decode_and_bound)


async def get_job_circuits(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    sandbox: CircuitDecoder,
    include_drawing: bool = False,
    instance_crn: str | None = None,
) -> dict[str, Any]:
    """Get the circuits a job was submitted with, decoded into readable form.

    The job is fetched with its params, and the circuits are read from them. Decoding
    runs in the sandbox's child process, under memory, CPU and time limits.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        sandbox: Decodes the circuits, normally in a limited child process; see decode_sandbox.
        include_drawing: Also build a text drawing of each circuit (default ``False``).
        instance_crn: Target this instance instead of the default one.

    Returns:
        A dict with ``job_id``, ``program``, ``schema_version``, ``semantic_role``, ``circuits``
        and ``decode_error``. If nothing could be decoded, ``circuits`` is empty and
        ``decode_error`` gives the reason.
    """
    job = await request_checked(
        client,
        "GET",
        f"/v1/jobs/{path_segment(id, 'job id')}",
        policy_client,
        token_provider,
        "quantum-computing.job.read",
        instance_crn=instance_crn,
        params={"exclude_params": False},
        large_response=True,
    )

    empty: dict[str, Any] = {
        "schema_version": None,
        "semantic_role": None,
        "circuits": [],
    }

    # The client returns raw text for a non-JSON response, and a JSON value need not be an object.
    if not isinstance(job, dict):
        return {
            "job_id": id,
            "program": None,
            **empty,
            "decode_error": f"job response is not a JSON object (got {type(job).__name__})",
        }

    program = job.get("program")
    program_id = program.get("id") if isinstance(program, dict) else None
    if not isinstance(program_id, str):
        program_id = None
    outcome = await sandbox.decode(program_id, job.get("params"), include_drawing=include_drawing)

    # The tool's output schema declares job_id a string, so use the response id only if it is one.
    response_id = job.get("id")
    base: dict[str, Any] = {
        "job_id": response_id if isinstance(response_id, str) else id,
        "program": program_id,
    }
    if outcome.ok:
        return {**base, **bound_decoded_circuits(outcome.decoded), "decode_error": None}
    return {**base, **empty, "decode_error": outcome.reason}


# A job's circuits are written by whoever submitted the job, possibly another member of the
# instance, and the decoded answer goes to the assistant. So the parent re-checks what the
# decode worker returns: only the expected fields, names reduced to safe characters, and every
# other string and list cut to a bound. qasm3 and drawing are already under the text budget.
_MAX_CIRCUIT_ENTRIES = 500
_MAX_NAME_CHARS = 64
_MAX_MESSAGE_CHARS = 300
_MAX_NAMES = 100
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_.:\-]")
_CIRCUIT_INT_FIELDS = (
    "index",
    "shots",
    "num_qubits",
    "num_clbits",
    "depth",
    "num_ops",
    "num_parameters",
    "qasm3_inputs_collapsed",
    "observables_count",
)
_CIRCUIT_NAME_FIELDS = ("item_type", "encoding")
_CIRCUIT_MESSAGE_FIELDS = (
    "qasm3_error",
    "drawing_skipped_reason",
    "text_omitted_reason",
    "decode_error",
)
_CIRCUIT_TEXT_FIELDS = ("qasm3", "drawing")


def _safe_name(value: Any) -> str | None:
    """A name from a payload, reduced to ``[A-Za-z0-9_.:-]`` and ``_MAX_NAME_CHARS`` characters."""
    if not isinstance(value, str):
        return None
    return _UNSAFE_NAME_CHARS.sub("_", value[:_MAX_NAME_CHARS])


def _bounded_message(value: Any) -> str | None:
    return value[:_MAX_MESSAGE_CHARS] if isinstance(value, str) else None


def _int_list(value: Any, limit: int) -> list[int] | None:
    if not isinstance(value, list):
        return None
    return [item for item in value[:limit] if type(item) is int]


def _bounded_circuit_entry(entry: Any) -> dict[str, Any] | None:
    """Keep the known fields of one decoded circuit, with names and strings bounded."""
    if not isinstance(entry, dict):
        return None
    bounded: dict[str, Any] = {}
    for key in _CIRCUIT_INT_FIELDS:
        value = entry.get(key)
        bounded[key] = value if type(value) is int else None
    for key in _CIRCUIT_NAME_FIELDS:
        bounded[key] = _safe_name(entry.get(key))
    for key in _CIRCUIT_MESSAGE_FIELDS:
        bounded[key] = _bounded_message(entry.get(key))
    for key in _CIRCUIT_TEXT_FIELDS:
        value = entry.get(key)
        bounded[key] = value if isinstance(value, str) else None
    bounded["truncated"] = entry.get("truncated") is True
    precision = entry.get("precision")
    bounded["precision"] = (
        precision
        if isinstance(precision, int | float) and not isinstance(precision, bool)
        else None
    )
    bounded["active_qubits"] = _int_list(entry.get("active_qubits"), 10_000)
    bounded["circuit_arguments_shape"] = _int_list(entry.get("circuit_arguments_shape"), 64)

    count_ops = entry.get("count_ops")
    if isinstance(count_ops, dict):
        counted = sorted(
            ((name, count) for name, count in count_ops.items() if type(count) is int),
            key=lambda item: -item[1],
        )
        kept: dict[str, int] = {}
        for name, count in counted[:_MAX_NAMES]:
            safe = _safe_name(str(name)) or "_"
            kept[safe] = kept.get(safe, 0) + count
        bounded["count_ops"] = kept
        if len(counted) > _MAX_NAMES:
            bounded["count_ops_truncated"] = True
    else:
        bounded["count_ops"] = None

    names = entry.get("samplex_argument_names")
    if isinstance(names, list):
        bounded["samplex_argument_names"] = [
            name for name in (_safe_name(str(item)) for item in names[:_MAX_NAMES]) if name
        ]
        if len(names) > _MAX_NAMES:
            bounded["samplex_argument_names_truncated"] = True
    else:
        bounded["samplex_argument_names"] = None
    return bounded


def bound_decoded_circuits(decoded: Any) -> dict[str, Any]:
    """Re-check a decode worker's ``job_get_circuits`` answer before it reaches the assistant.

    Keeps ``schema_version``, ``semantic_role``, and ``circuits`` only, with at most
    ``_MAX_CIRCUIT_ENTRIES`` circuits (``circuits_omitted`` counts the rest) and every field
    bounded by :func:`_bounded_circuit_entry`.
    """
    decoded = decoded if isinstance(decoded, dict) else {}
    raw_circuits = decoded.get("circuits")
    raw_circuits = raw_circuits if isinstance(raw_circuits, list) else []
    circuits = [
        entry
        for entry in (_bounded_circuit_entry(item) for item in raw_circuits[:_MAX_CIRCUIT_ENTRIES])
        if entry is not None
    ]
    result: dict[str, Any] = {
        "schema_version": _safe_name(decoded.get("schema_version")),
        "semantic_role": _safe_name(decoded.get("semantic_role")),
        "circuits": circuits,
    }
    if len(raw_circuits) > _MAX_CIRCUIT_ENTRIES:
        result["circuits_omitted"] = len(raw_circuits) - _MAX_CIRCUIT_ENTRIES
    return result


async def get_job_logs(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    instance_crn: str | None = None,
) -> Any:
    """Get a job's logs.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``GET /v1/jobs/{id}/logs``.
    """

    return await request_checked(
        client,
        "GET",
        f"/v1/jobs/{path_segment(id, 'job id')}/logs",
        policy_client,
        token_provider,
        "quantum-computing.job.read",
        instance_crn=instance_crn,
        large_response=True,
    )


async def cancel_job(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    parent_job_id: str | None = None,
    instance_crn: str | None = None,
) -> Any:
    """Cancel a running or queued job. Destructive.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        parent_job_id: The parent job id, sent as a ``Parent-Job-Id`` header.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``POST /v1/jobs/{id}/cancel``.
    """

    return await request_checked(
        client,
        "POST",
        f"/v1/jobs/{path_segment(id, 'job id')}/cancel",
        policy_client,
        token_provider,
        "quantum-computing.job.cancel",
        instance_crn=instance_crn,
        headers={"Parent-Job-Id": parent_job_id} if parent_job_id else None,
    )


async def get_job_metrics(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    instance_crn: str | None = None,
) -> Any:
    """Get a job's execution metrics.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``GET /v1/jobs/{id}/metrics``, with ``metric.name`` added to
        each known metric in ``usage.details`` (see :func:`name_usage_metrics`).
    """

    metrics = await request_checked(
        client,
        "GET",
        f"/v1/jobs/{path_segment(id, 'job id')}/metrics",
        policy_client,
        token_provider,
        "quantum-computing.job.read",
        instance_crn=instance_crn,
    )
    return name_usage_metrics(metrics)


async def replace_job_tags(
    client: RuntimeClient,
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    id: str,
    tags: list[str],
    instance_crn: str | None = None,
) -> Any:
    """Replace a job's tags. Idempotent.

    Args:
        client: The Quantum Compute API client.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the account and IAM identity for the access check.
        id: The job's id.
        tags: The job's new tags (up to 8, each 0-86 characters).
        instance_crn: Target this instance instead of the default one.

    Returns:
        The parsed JSON response from ``PUT /v1/jobs/{id}/tags``.
    """

    return await request_checked(
        client,
        "PUT",
        f"/v1/jobs/{path_segment(id, 'job id')}/tags",
        policy_client,
        token_provider,
        "quantum-computing.job.update",
        instance_crn=instance_crn,
        json_body={"tags": tags},
    )
