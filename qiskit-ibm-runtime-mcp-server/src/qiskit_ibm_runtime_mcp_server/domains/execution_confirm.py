"""How executor_run gets the user's yes: elicitation, or a confirmation token as the fallback."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from typing import TYPE_CHECKING, Any, Literal

from mcp import types as mcp_types
from mcp_types.version import MODERN_PROTOCOL_VERSIONS


if TYPE_CHECKING:
    from collections.abc import Callable


TOKEN_TTL_SECONDS = 600
RUN_CHOICE = "Run it"
SKIP_CHOICE = "Don't run"
_REQUEST_KEY = "confirm"
_CHOICE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "choice": {"type": "string", "title": "Run this job?", "enum": [RUN_CHOICE, SKIP_CHOICE]}
    },
    "required": ["choice"],
}

ConfirmMode = Literal["input_required", "inline", "none"]

# The same reasons, and the same advice, as instance_get_usage's limit_reached_reason.
LIMIT_REACHED_MESSAGES = {
    "instance_usage_limit": (
        "The instance has reached its own usage limit, so a job on it would not run. "
        "To raise the limit, use instance_update."
    ),
    "account_plan_exhausted": (
        "The account's plan has no capacity left, so a job would not run, and changing the "
        "instance limit does not help. On a 28-day rolling window, this clears as the window "
        "moves past the jobs that caused it. In a fixed period, it clears when the period ends."
    ),
}


def limit_message(reason: str) -> str:
    """What ``limit_reached_reason`` means for a run."""
    return LIMIT_REACHED_MESSAGES.get(reason, "The instance or its plan has reached its limit.")


class ConfirmationTokens:
    """HMAC tokens that tie a confirmation to one fingerprint, for clients without elicitation.

    The key lives in memory for the life of the process. A token guards against mistakes,
    such as submitting a program the user did not see, but it is not proof of a human yes:
    an agent can pass a token by itself.
    """

    def __init__(self, key: bytes | None = None, clock: Callable[[], float] = time.time) -> None:
        self._key = key or secrets.token_bytes(32)
        self._clock = clock

    def _mac(self, fingerprint: str, expires: int) -> str:
        message = f"{fingerprint}:{expires}".encode()
        return hmac.new(self._key, message, hashlib.sha256).hexdigest()

    def issue(self, fingerprint: str) -> str:
        """A token for ``fingerprint`` that expires in 10 minutes."""
        expires = int(self._clock()) + TOKEN_TTL_SECONDS
        return f"{expires}.{self._mac(fingerprint, expires)}"

    def check(self, token: str, fingerprint: str) -> bool:
        """Whether ``token`` was issued here for ``fingerprint`` and has not expired."""
        expires_text, _, mac = token.partition(".")
        try:
            expires = int(expires_text)
        except ValueError:
            return False
        if not mac or expires < self._clock():
            return False
        return hmac.compare_digest(mac.encode("utf-8"), self._mac(fingerprint, expires).encode())


def confirm_mode(ctx: Any) -> ConfirmMode:
    """How to ask this client: an input-required result (2026-07-28), inline, or not at all."""
    try:
        supported = bool(
            ctx.session.check_client_capability(
                mcp_types.ClientCapabilities(elicitation=mcp_types.ElicitationCapability())
            )
        )
    except Exception:
        return "none"
    if not supported:
        return "none"
    request_context = getattr(ctx, "request_context", None)
    protocol = getattr(request_context, "protocol_version", None)
    return "input_required" if protocol in MODERN_PROTOCOL_VERSIONS else "inline"


def _ru(value: float) -> str:
    return f"{value:,.4g} RU"


def summary_message(summary: dict[str, Any], estimate: dict[str, Any] | None) -> str:
    """The text the user confirms."""
    twirling = [
        name
        for name, on in (
            ("gates", summary["twirl_gates"]),
            ("measurements", summary["twirl_measures"]),
        )
        if on
    ]
    lines = [
        f"Run on {summary['backend']} (instance {summary['instance_crn']}):",
        f"{summary['circuits']} circuit(s), using {', '.join(map(str, summary['active_qubits']))} qubits (per circuit), "
        f"{summary['shots']:,} shots",
        f"Twirling: {', '.join(twirling) if twirling else 'off'}"
        + (f", {summary['randomizations']} randomizations" if summary["randomizations"] else ""),
        f"{summary['configurations']:,} configurations, {summary['total_shots']:,} shots in all, "
        f"stopped after {summary['max_execution_time']} s of QPU time",
    ]
    if estimate and estimate.get("available"):
        line = f"Estimated usage: {_ru(estimate['usage_ru'])}"
        if estimate.get("remaining_ru") is not None:
            line += f" of {_ru(estimate['remaining_ru'])} left under the instance's limit"
        lines.append(line + " (from a free dry run).")
    else:
        why = (estimate or {}).get("message") or "the dry run gave no figure"
        lines.append(f"No estimate: {why}")
    reason = (estimate or {}).get("limit_reached_reason")
    if reason:
        lines.append(f"Limit reached: {limit_message(reason)}")
    return "\n".join(lines)


def input_required(message: str, state: dict[str, Any]) -> mcp_types.InputRequiredResult:
    """Ask with an input-required result, carrying ``state`` to the next round (sealed)."""
    form = mcp_types.ElicitRequestFormParams(
        mode="form", message=message, requested_schema=_CHOICE_SCHEMA
    )
    return mcp_types.InputRequiredResult(
        result_type="input_required",
        input_requests={
            _REQUEST_KEY: mcp_types.ElicitRequest(method="elicitation/create", params=form)
        },
        request_state=json.dumps(state),
    )


def read_state(raw: str | None) -> dict[str, Any] | None:
    """The state from an earlier round, or ``None`` if there is none or it is not an object."""
    if raw is None:
        return None
    try:
        state = json.loads(raw)
    except ValueError:
        return None
    return state if isinstance(state, dict) else None


def answer_from(responses: Any) -> Literal["accept", "decline"] | None:
    """The user's answer from ``ctx.input_responses``, or ``None`` if there is none yet."""
    if not responses or _REQUEST_KEY not in responses:
        return None
    result = responses[_REQUEST_KEY]
    if getattr(result, "action", None) != "accept":
        return "decline"
    content = getattr(result, "content", None)
    if not isinstance(content, dict):
        return "decline"
    return "accept" if content.get("choice") == RUN_CHOICE else "decline"
