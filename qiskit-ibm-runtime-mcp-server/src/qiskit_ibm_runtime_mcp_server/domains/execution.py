"""The executor_estimate and executor_run flows: prepare, estimate, confirm, submit."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.domains.execution_confirm import (
    RUN_CHOICE,
    SKIP_CHOICE,
    ConfirmationTokens,
    answer_from,
    confirm_mode,
    input_required,
    limit_message,
    read_state,
    summary_message,
)
from qiskit_ibm_runtime_mcp_server.domains.execution_gateway import ResolvedBackend, SubmitError
from qiskit_ibm_runtime_mcp_server.domains.execution_program import (
    DEFAULT_MAX_TOTAL_SHOTS,
    ExecutionInputError,
    ExecutorRequest,
    PreparedProgram,
    check_request,
    prepare_program,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mcp import types as mcp_types


DRY_RUN_TIMEOUT_SECONDS = 120.0
TRANSPILE_TIMEOUT_SECONDS = 60.0


@dataclass
class ExecutionDeps:
    """What the flows need from the server."""

    gateway: Any
    resolve_instance: Callable[[str, str | None], Awaitable[str]]
    read_usage: Callable[[str], Awaitable[dict[str, Any]]]
    tokens: ConfirmationTokens
    max_total_shots: int = DEFAULT_MAX_TOTAL_SHOTS
    dry_run_timeout: float = DRY_RUN_TIMEOUT_SECONDS
    transpile_timeout: float = TRANSPILE_TIMEOUT_SECONDS


def _remaining_ru(usage: dict[str, Any]) -> float | None:
    """RU left under the instance's own limit, or None if it has none.

    The allocation is not a cap, and the usage endpoint rounds it, so it is never used here.
    """
    limit = usage.get("usage_limit_ru")
    if not isinstance(limit, int | float):
        return None
    consumed = usage.get("usage_consumed_ru")
    consumed = consumed if isinstance(consumed, int | float) else 0.0
    return max(float(limit) - float(consumed), 0.0)


async def _prepare(
    deps: ExecutionDeps, request: ExecutorRequest
) -> tuple[ResolvedBackend, PreparedProgram]:
    check_request(request)  # before any network call
    instance_crn = await deps.resolve_instance(request.backend, request.instance_crn)
    backend = await deps.gateway.backend(request.backend, instance_crn)
    try:
        prepared = await asyncio.wait_for(
            asyncio.to_thread(
                prepare_program,
                request,
                backend.sdk_backend,
                instance_crn=instance_crn,
                max_total_shots=deps.max_total_shots,
            ),
            timeout=deps.transpile_timeout,
        )
    except TimeoutError as error:
        raise ExecutionInputError(
            "transpile_timed_out",
            f"Transpiling took longer than {deps.transpile_timeout:g} s; use smaller circuits "
            "or a lower optimization_level.",
        ) from error
    return backend, prepared


async def _estimate(
    deps: ExecutionDeps,
    prepared: PreparedProgram,
    backend: ResolvedBackend,
    request: ExecutorRequest,
) -> dict[str, Any]:
    estimate = dict(
        await deps.gateway.dry_run(prepared, backend, request, timeout=deps.dry_run_timeout)
    )
    try:
        usage = await deps.read_usage(backend.instance_crn)
    except Exception:
        usage = {}
    estimate["remaining_ru"] = _remaining_ru(usage)
    reason = usage.get("limit_reached_reason")
    if usage.get("usage_limit_reached") is True and isinstance(reason, str):
        estimate["limit_reached_reason"] = reason
    return estimate


async def estimate_tool(deps: ExecutionDeps, request: ExecutorRequest) -> dict[str, Any]:
    """Build the program and dry-run it. Nothing is charged."""
    try:
        backend, prepared = await _prepare(deps, request)
        estimate = await _estimate(deps, prepared, backend, request)
    except ExecutionInputError as error:
        return error.content()
    return {"status": "estimated", "summary": prepared.summary, "estimate": estimate}


async def _submit(
    deps: ExecutionDeps,
    prepared: PreparedProgram,
    backend: ResolvedBackend,
    request: ExecutorRequest,
    estimate: dict[str, Any] | None,
) -> dict[str, Any]:
    try:
        job_id = await deps.gateway.submit(prepared, backend, request)
    except SubmitError as error:
        return error.content()
    return {
        "status": "submitted",
        "job_id": job_id,
        "instance_crn": backend.instance_crn,
        "backend": backend.name,
        "estimate": estimate,
        "summary": prepared.summary,
    }


def _declined(prepared: PreparedProgram) -> dict[str, Any]:
    return {"status": "declined", "summary": prepared.summary}


async def _resume(
    deps: ExecutionDeps,
    request: ExecutorRequest,
    *,
    ctx: Any,
    confirmation_token: str | None,
    mode: str,
    prepared: PreparedProgram,
    backend: ResolvedBackend,
) -> dict[str, Any] | None:
    """Finish a run the user already answered, or return None when it still has to ask."""
    if mode == "input_required":
        state = read_state(ctx.request_state)
        answer = answer_from(ctx.input_responses)
        if state and state.get("fingerprint") == prepared.fingerprint and answer is not None:
            if answer == "accept":
                return await _submit(deps, prepared, backend, request, state.get("estimate"))
            return _declined(prepared)
    if (
        mode == "none"
        and confirmation_token
        and deps.tokens.check(confirmation_token, prepared.fingerprint)
    ):
        return await _submit(deps, prepared, backend, request, None)
    return None


async def _ask(
    deps: ExecutionDeps,
    request: ExecutorRequest,
    *,
    ctx: Any,
    mode: str,
    prepared: PreparedProgram,
    backend: ResolvedBackend,
    estimate: dict[str, Any],
) -> dict[str, Any] | mcp_types.InputRequiredResult:
    message = summary_message(prepared.summary, estimate)
    if mode == "input_required":
        return input_required(message, {"fingerprint": prepared.fingerprint, "estimate": estimate})
    if mode == "inline":
        result = await ctx.elicit(message, response_type=[RUN_CHOICE, SKIP_CHOICE])
        if (
            getattr(result, "action", None) == "accept"
            and getattr(result, "data", None) == RUN_CHOICE
        ):
            return await _submit(deps, prepared, backend, request, estimate)
        return _declined(prepared)
    return {
        "status": "confirmation_required",
        "summary": prepared.summary,
        "estimate": estimate,
        "message": message,
        "confirmation_token": deps.tokens.issue(prepared.fingerprint),
    }


async def run_tool(
    deps: ExecutionDeps, request: ExecutorRequest, ctx: Any, confirmation_token: str | None
) -> dict[str, Any] | mcp_types.InputRequiredResult:
    """Estimate, ask the user, and submit only after a yes."""
    try:
        backend, prepared = await _prepare(deps, request)
        mode = confirm_mode(ctx)
        resumed = await _resume(
            deps,
            request,
            ctx=ctx,
            confirmation_token=confirmation_token,
            mode=mode,
            prepared=prepared,
            backend=backend,
        )
        if resumed is not None:
            return resumed
        estimate = await _estimate(deps, prepared, backend, request)
    except ExecutionInputError as error:
        return error.content()
    reason = estimate.get("limit_reached_reason")
    if reason:
        return {
            "error": "limit_reached",
            "message": limit_message(reason),
            "limit_reached_reason": reason,
        }
    if estimate.get("reason") == "dry_run_failed":
        return {
            "error": "dry_run_failed",
            "message": estimate.get("message", ""),
            "dry_run_job_id": estimate.get("dry_run_job_id"),
        }
    return await _ask(
        deps, request, ctx=ctx, mode=mode, prepared=prepared, backend=backend, estimate=estimate
    )
