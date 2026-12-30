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
"""Account-level usage analytics and analytics filter values."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from qiskit_ibm_runtime_mcp_server.auth.access_check import request_checked
from qiskit_ibm_runtime_mcp_server.domains.enrichment import user_summary
from qiskit_ibm_runtime_mcp_server.ibm_runtime import (
    DEFAULT_REGION,
    REGION_CALL_ERRORS,
    ApiError,
    region_failure,
    region_from_crn,
)
from qiskit_ibm_runtime_mcp_server.utils import drop_none


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient


# Takes the call's account id (``None`` for the caller's default account) and returns
# ``{crn: name}`` for every instance in that account. It gives the regions to query and the
# instance names. The server passes a cached lookup.
InstanceDirectory = Callable[[str | None], Awaitable[dict[str, str]]]
# Account id to ``{crn: plan_name}`` (``None`` if no source names the plan).
InstancePlans = Callable[[str | None], Awaitable[dict[str, str | None]]]

# Takes the call's account id (``None`` for the caller's default account) and returns the regions
# the account can use, from the Global Catalog (see domains/account_regions.py). The server passes
# a cached lookup that leaves out IBM_QUANTUM_MCP_SKIP_REGIONS.
AccountRegions = Callable[[str | None], Awaitable[list[str]]]

# Takes the call's account id (``None`` for the caller's default account) and returns the account
# config's ``plans_by_region`` (see ``accounts.get_account``): one ``{region, plans}`` entry per
# region, or ``{region, error}`` for a region that failed. Each plan region's ``start_time`` and
# ``end_time``, if present, give its fixed usage period. The server passes a cached lookup.
AccountPlans = Callable[[str | None], Awaitable[list[dict[str, Any]]]]

# Takes an account id and a batch of IAM ids and returns ``{iam_id: profile}``. The server passes
# the cached lookup of ``domains/enrichment.py``. Unresolved ids are absent.
UserProfiles = Callable[[str, list[str]], Awaitable[dict[str, dict[str, Any]]]]

# The plans whose limit is usually a 28-day rolling window. With no dates, a plan region of these
# plans defaults to that window, unless the account config gives it a start_time and end_time
# (some Open subscriptions have a year): then that period (see _resolve_interval). Values are the
# plan keys the API uses in the plan filter and in group_by="plan" rows, compared without case.
# Keep every key the API can return here, even one the tool descriptions do not name.
ROLLING_WINDOW_PLANS = frozenset({"open", "premium", "internal"})
ROLLING_WINDOW_DAYS = 28

# The most IAM ids sent in one user-profile lookup. The lookup asks for at most 100 results, and
# a shorter search keeps the URL short.
_USER_LOOKUP_CHUNK = 50


# These 4 tools are account-scoped, not instance-scoped. They select their target only through
# the Account-Id header (see _with_account_override). Every call below passes
# require_instance=False, so a missing default Service-CRN is never an error here.


# The 21 flat fields the analytics API returns per usage-stats record, reshaped by
# _reshape_usage_stats into execution_modes{individual_jobs,batch_sessions,dedicated_sessions}
# + totals, dropping the redundant sessions/sessions_usage/avg/max fields (recoverable as
# batch_sessions + dedicated_sessions) and passing through any other keys unchanged.
_USAGE_STATS_FIELDS = (
    "usage",
    "jobs",
    "sessions",
    "sessions_usage",
    "avg_sessions_usage",
    "max_sessions_usage",
    "batch_sessions",
    "batch_sessions_usage",
    "avg_batch_sessions_usage",
    "max_batch_sessions_usage",
    "dedicated_sessions",
    "dedicated_sessions_usage",
    "avg_dedicated_sessions_usage",
    "max_dedicated_sessions_usage",
    "individual_jobs",
    "individual_jobs_usage",
    "avg_individual_jobs_usage",
    "max_individual_jobs_usage",
    "queue_time",
    "avg_queue_time",
    "max_queue_time",
)

# Resource-unit counterparts (``<field>_ru``) of the usage fields above. Same reshaping rules.
# They are fractional RUs, not milliseconds, and only present once the API returns them.
_USAGE_STATS_RU_FIELDS = (
    "usage_ru",
    "sessions_usage_ru",
    "avg_sessions_usage_ru",
    "max_sessions_usage_ru",
    "batch_sessions_usage_ru",
    "avg_batch_sessions_usage_ru",
    "max_batch_sessions_usage_ru",
    "dedicated_sessions_usage_ru",
    "avg_dedicated_sessions_usage_ru",
    "max_dedicated_sessions_usage_ru",
    "individual_jobs_usage_ru",
    "avg_individual_jobs_usage_ru",
    "max_individual_jobs_usage_ru",
)

# Functions usage. Reported in RUs only, apart from the quantum part, which also has a ms value.
# Mapped to the keys of the ``functions`` execution mode.
_USAGE_STATS_FUNCTIONS_FIELDS = {
    "functions": "count",
    "functions_usage_ru": "usage_ru",
    "avg_functions_usage_ru": "avg_usage_ru",
    "max_functions_usage_ru": "max_usage_ru",
    "functions_quantum_usage_ms": "quantum_usage_ms",
    "functions_quantum_usage_ru": "quantum_usage_ru",
    "functions_classical_usage_ru": "classical_usage_ru",
    "functions_license_cost_ru": "license_cost_ru",
}


def _present(values: dict[str, Any]) -> dict[str, Any]:
    """Return ``values`` without the keys whose value is ``None`` (a field the API did not send)."""
    return {key: value for key, value in values.items() if value is not None}


def _reshape_usage_stats(raw: dict[str, Any]) -> dict[str, Any]:
    """Reshape a flat usage-stats record into ``execution_modes`` and ``totals``.

    Moves the 21 known flat fields into ``execution_modes`` (one ``{count, usage_ms, avg_usage_ms,
    max_usage_ms}`` dict per mode) and ``totals``. The resource-unit counterparts (``*_ru``) go in
    the same place as ``usage_ru``, ``avg_usage_ru``, and ``max_usage_ru``. They are left out if the
    API did not return them. The Functions fields become a ``functions`` execution mode, if the API
    returned any. Other keys in ``raw`` pass through unchanged.

    Args:
        raw: One flat usage-stats record from the Analytics API.

    Returns:
        The reshaped record.
    """
    consumed = (
        set(_USAGE_STATS_FIELDS) | set(_USAGE_STATS_RU_FIELDS) | set(_USAGE_STATS_FUNCTIONS_FIELDS)
    )
    rest = {key: value for key, value in raw.items() if key not in consumed}

    def _mode(prefix: str) -> dict[str, Any]:
        return {
            "count": raw.get(prefix.removesuffix("_usage")),
            "usage_ms": raw.get(prefix),
            "avg_usage_ms": raw.get(f"avg_{prefix}"),
            "max_usage_ms": raw.get(f"max_{prefix}"),
            **_present(
                {
                    "usage_ru": raw.get(f"{prefix}_ru"),
                    "avg_usage_ru": raw.get(f"avg_{prefix}_ru"),
                    "max_usage_ru": raw.get(f"max_{prefix}_ru"),
                }
            ),
        }

    execution_modes: dict[str, Any] = {
        "individual_jobs": _mode("individual_jobs_usage"),
        "batch_sessions": _mode("batch_sessions_usage"),
        "dedicated_sessions": _mode("dedicated_sessions_usage"),
    }
    functions = {
        target: raw[source]
        for source, target in _USAGE_STATS_FUNCTIONS_FIELDS.items()
        if raw.get(source) is not None
    }
    if functions:
        execution_modes["functions"] = functions

    return {
        **rest,
        "execution_modes": execution_modes,
        "totals": {
            "jobs_across_all_modes": raw.get("jobs"),
            "usage_ms": raw.get("usage"),
            **_present({"usage_ru": raw.get("usage_ru")}),
            "queue_time_ms": raw.get("queue_time"),
            "avg_queue_time_ms": raw.get("avg_queue_time"),
            "max_queue_time_ms": raw.get("max_queue_time"),
        },
    }


def _count_field(sum_field: str) -> str:
    """The count field that an average of ``sum_field`` divides by.

    ``queue_time`` is per job. Otherwise the count is the sum field without its ``_ru`` and
    ``_usage`` suffixes, for example ``batch_sessions_usage_ru`` -> ``batch_sessions``.
    """
    if sum_field == "queue_time":
        return "jobs"
    return sum_field.removesuffix("_ru").removesuffix("_usage")


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _merge_usage_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge flat usage-stats records from several regions into one.

    Sums and counts are added, ``max_*`` fields take the largest value, and ``avg_*`` fields are
    recomputed from the merged sum and count (0 over no items). A field whose sum or count is
    missing gets ``None``. Other fields, such as a grouping ``key`` or a date, keep the first
    record's value. A single record is returned unchanged.
    """
    if len(records) == 1:
        return records[0]
    merged: dict[str, Any] = {}
    for record in records:
        for field, value in record.items():
            current = merged.get(field)
            if field.startswith("avg_"):
                merged[field] = None
            elif current is None:
                merged[field] = value
            elif not (_is_number(current) and _is_number(value)):
                continue  # an identifying field: keep the first value
            elif field.startswith("max_"):
                merged[field] = max(current, value)
            else:
                merged[field] = current + value
    for field in [name for name in merged if name.startswith("avg_")]:
        total = merged.get(field.removeprefix("avg_"))
        count = merged.get(_count_field(field.removeprefix("avg_")))
        if _is_number(total) and _is_number(count):
            merged[field] = total / count if count else 0
    return merged


def _row_identity(row: dict[str, Any]) -> str:
    """The fields that identify a grouped or dated row: its key and its interval."""
    return json.dumps([row.get("key"), row.get("interval_start"), row.get("interval_end")])


def _merge_rows(rows_by_region: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Merge the rows of several regions by key and interval, in order of first appearance.

    Only rows from different regions are merged. Two rows of one region with the same identity
    stay apart: the n-th such row of each region is merged with the n-th of the others.
    """
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for rows in rows_by_region:
        seen: dict[str, int] = {}
        for row in rows:
            identity = _row_identity(row)
            seen[identity] = seen.get(identity, -1) + 1
            groups.setdefault((identity, seen[identity]), []).append(row)
    return [_merge_usage_stats(group) for group in groups.values()]


def _merge_filters(responses: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge filter responses: each list is the union of the regions' lists, in order."""
    if len(responses) == 1:
        return dict(responses[0])
    merged: dict[str, Any] = {}
    for response in responses:
        for field, value in response.items():
            if isinstance(value, list):
                current = merged.setdefault(field, [])
                seen = {json.dumps(item, sort_keys=True) for item in current}
                current.extend(
                    item for item in value if json.dumps(item, sort_keys=True) not in seen
                )
            else:
                merged.setdefault(field, value)
    return merged


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _start_of_day(day: datetime) -> str:
    return day.strftime("%Y-%m-%dT00:00:00.000Z")


def _end_of_day(day: datetime) -> str:
    return day.strftime("%Y-%m-%dT23:59:59.999Z")


def _plan_phrase(plans: list[str]) -> str:
    if len(plans) == 1:
        return f"the {plans[0]} plan uses"
    return f"the {' and '.join(plans)} plans use"


_ALL_TIME_NOTE = (
    "No dates were given, so this covers all the usage the platform keeps (within its "
    "retention policy), not a billing period or rolling window."
)


def _all_time() -> dict[str, Any]:
    return {"interval_start": None, "interval_end": None, "source": "all_time"}


def _rolling_interval(today: datetime) -> dict[str, Any]:
    return {
        "interval_start": _start_of_day(today - timedelta(days=ROLLING_WINDOW_DAYS)),
        "interval_end": _end_of_day(today),
        "source": "rolling_window_default",
    }


def _parse_time(value: Any) -> datetime | None:
    """Parse an ISO 8601 timestamp from the account config, in UTC. ``None`` if it is not one."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _plan_period(entry: dict[str, Any], today: datetime) -> dict[str, Any] | None:
    """The fixed period of one plan region of the account config, or ``None`` if it has none.

    The period runs from the start of ``start_time``'s day to the end of today, or to the end of
    ``end_time``'s day if the period has ended. The API counts whole UTC days.
    """
    start, end = _parse_time(entry.get("start_time")), _parse_time(entry.get("end_time"))
    if start is None or end is None:
        return None
    last = max(start, min(today, end))
    return {
        "interval_start": _start_of_day(start),
        "interval_end": _end_of_day(last),
        "source": "account_period",
    }


def _entry_plan_keys(entry: dict[str, Any]) -> set[str]:
    """The plan keys one account-config plan entry answers to: its plan name and subscription."""
    return {
        str(value).lower()
        for value in (entry.get("plan_name"), entry.get("subscription_name"))
        if value
    }


def _region_intervals(
    entries: list[Any],
    plans: list[str],
    subscription_ids: set[str],
    today: datetime,
) -> dict[str, tuple[dict[str, Any], list[str]]]:
    """The default intervals that the filter's plans need in one region of the account config.

    The account config decides, for any plan: an entry with ``start_time`` and ``end_time``
    (such as a Flex contract or an Open promotion of a year) needs that period, and one without
    is taken to be a 28-day rolling-window plan.
    Plans the region does not have play no part, and with a ``subscription_id`` filter, neither
    do other subscriptions.

    Returns:
        ``{key: (interval, [reason, ...])}``, one entry per distinct interval. Empty if the region
        has none of the filter's plans.
    """
    found: dict[str, tuple[dict[str, Any], list[str]]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if subscription_ids and entry.get("subscription_id") not in subscription_ids:
            continue
        for key in sorted(_entry_plan_keys(entry) & set(plans)):
            period = _plan_period(entry, today)
            if period is not None:
                interval = period
                reason = (
                    f"the {key} plan's period in account_get ({entry.get('start_time')} to "
                    f"{entry.get('end_time')})"
                )
            else:
                interval = _rolling_interval(today)
                reason = (
                    f"the {ROLLING_WINDOW_DAYS}-day rolling window, as the {key} plan has no period "
                    "in account_get"
                )
            slot = found.setdefault(json.dumps(interval, sort_keys=True), (interval, []))
            if reason not in slot[1]:
                slot[1].append(reason)
    return found


@dataclass
class _IntervalChoice:
    """The default interval of a call, per region, and the notes that explain it.

    ``fallback`` applies to a region the account config says nothing about. ``own`` holds the
    regions whose interval the account config decides, with the reasons. A region in
    ``any_region`` has none of the filter's plans, so its interval does not matter: it takes the
    interval the ``own`` regions share, or ``fallback`` if they differ.

    ``split`` is true when the filter's plans need different default intervals, so no one
    interval fits them: the caller can then query each plan on its own (see
    :func:`_fetch_usage`).
    """

    fallback: dict[str, Any]
    plans: list[str] = dataclasses.field(default_factory=list)
    own: dict[str, tuple[dict[str, Any], str]] = dataclasses.field(default_factory=dict)
    any_region: frozenset[str] = frozenset()
    notes: list[str] = dataclasses.field(default_factory=list)
    fallback_notes: list[str] | None = None
    resolved: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    reasons: dict[str, str] = dataclasses.field(default_factory=dict)
    split: bool = False

    def resolve(self, regions: list[str]) -> dict[str, dict[str, Any]]:
        """Pick each region's interval and remember it for :meth:`report`."""
        own = {region: self.own[region] for region in regions if region in self.own}
        distinct = {json.dumps(interval, sort_keys=True): interval for interval, _ in own.values()}
        shared = next(iter(distinct.values())) if len(distinct) == 1 else None
        for region in regions:
            if region in own:
                self.resolved[region], self.reasons[region] = own[region]
            elif region in self.any_region and shared is not None:
                self.resolved[region] = shared
                self.reasons[region] = "none of the filter's plans is configured there"
            else:
                self.resolved[region] = self.fallback
                self.reasons[region] = self._fallback_reason()
        return self.resolved

    def _fallback_reason(self) -> str:
        source = self.fallback["source"]
        if source == "rolling_window_default":
            return f"the {ROLLING_WINDOW_DAYS}-day rolling window"
        if source == "all_time":
            return "all time"
        return "the dates given"

    def report(self) -> tuple[dict[str, Any], list[str]]:
        """Return the ``interval`` field and the notes for the regions :meth:`resolve` saw."""
        intervals = list(self.resolved.values()) or [self.fallback]
        distinct = {json.dumps(interval, sort_keys=True): interval for interval in intervals}
        if len(distinct) > 1:
            by_region = [{"region": region, **self.resolved[region]} for region in self.resolved]
            parts = [
                f"{region}: {_interval_text(self.resolved[region])} ({self.reasons[region]})"
                for region in self.resolved
            ]
            return {
                "interval_start": None,
                "interval_end": None,
                "source": "per_region",
                "by_region": by_region,
            }, [
                *self.notes,
                "No dates were given, and the default interval differs by region, so each "
                f"region was asked for its own: {'; '.join(parts)}. The totals add up each "
                "region's usage over its own interval. Pass interval_start and interval_end for "
                "one interval in every region.",
            ]
        interval = next(iter(distinct.values()))
        return dict(interval), [*self.notes, *self._uniform_notes(interval)]

    def _uniform_notes(self, interval: dict[str, Any]) -> list[str]:
        source = interval["source"]
        if self.fallback_notes is not None and interval == self.fallback:
            return self.fallback_notes
        if source == "rolling_window_default":
            rolling = [plan for plan in self.plans if plan in ROLLING_WINDOW_PLANS]
            return [
                f"No dates were given and {_plan_phrase(rolling)} a {ROLLING_WINDOW_DAYS}-day "
                f"rolling window, so this tool defaulted to all of today plus the "
                f"{ROLLING_WINDOW_DAYS} days before it (UTC): {interval['interval_start']} to "
                f"{interval['interval_end']}. Today counts up to the last hourly refresh. Pass "
                "interval_start and interval_end for another interval."
            ]
        if source == "account_period":
            reasons = list(dict.fromkeys(self.reasons[region] for region in self.own_seen()))
            return [
                "No dates were given, so this tool used the fixed period that account_get "
                f"gives: {'; '.join(reasons)}. The interval runs from the start of the "
                "period's first day to the end of today, or to the end of the period if it has "
                f"ended: {interval['interval_start']} to {interval['interval_end']}. Pass "
                "interval_start and interval_end for another interval."
            ]
        return [_ALL_TIME_NOTE]

    def own_seen(self) -> list[str]:
        """The resolved regions whose interval the account config decided."""
        return [region for region in self.resolved if region in self.own]


def _interval_text(interval: dict[str, Any]) -> str:
    if interval.get("interval_start") is None and interval.get("interval_end") is None:
        return "all time"
    return f"{interval.get('interval_start')} to {interval.get('interval_end')}"


def _plan_rule(plans: list[str], today: datetime) -> tuple[dict[str, Any], list[str]]:
    """The default interval from the plan types alone, without the account config.

    A filter of rolling-window plans only gets all of today plus the 28 days before it. Any
    other filter gets all time, with a note if it mixes rolling-window plans with others.
    """
    rolling = [name for name in plans if name in ROLLING_WINDOW_PLANS]
    if plans and len(rolling) == len(plans):
        interval = _rolling_interval(today)
        return interval, [
            f"No dates were given and {_plan_phrase(rolling)} a {ROLLING_WINDOW_DAYS}-day "
            f"rolling window, so this tool defaulted to all of today plus the "
            f"{ROLLING_WINDOW_DAYS} days before it (UTC): {interval['interval_start']} to "
            f"{interval['interval_end']}. Today counts up to the last hourly refresh. Pass "
            "interval_start and interval_end for another interval."
        ]
    notes = [_ALL_TIME_NOTE]
    if rolling:
        others = [name for name in plans if name not in ROLLING_WINDOW_PLANS]
        notes.append(
            f"The plan filter mixes rolling-window plans ({', '.join(rolling)}) with other plans "
            f"({', '.join(others)}), so no default window applies. Make separate calls: "
            f"plan={rolling} gets the {ROLLING_WINDOW_DAYS}-day window by default."
        )
    return _all_time(), notes


async def _resolve_interval(
    interval_start: str | None,
    interval_end: str | None,
    plan: list[str] | None,
    *,
    account_id: str | None = None,
    subscription_id: list[str] | None = None,
    account_plans: AccountPlans | None = None,
) -> _IntervalChoice:
    """Choose the interval to send to each region, and say why.

    The API counts whole UTC days: it moves interval_start back to the start of its day and
    interval_end on to the end of its day, and it needs both or neither. Dates the caller gives
    are sent unchanged to every region; a start alone gets the end of today. With no dates and
    no plan filter, no dates are sent, so the API returns all the usage it keeps.

    With no dates and a plan filter, the account config (``account_plans``, read once) decides
    each region: a plan region with ``start_time`` and ``end_time`` uses that period (see
    :func:`_plan_period`), and one without the 28-day rolling window, whatever the plan. If the filter's plans need
    different intervals in one region, the whole call gets all time, with a note. A region the
    config does not cover, or every region if it cannot be read, follows :func:`_plan_rule`.
    """
    today = _utc_now()
    if interval_start is not None and interval_end is None:
        end = _end_of_day(today)
        return _IntervalChoice(
            fallback={"interval_start": interval_start, "interval_end": end, "source": "caller"},
            fallback_notes=[
                "Only interval_start was given, so the interval runs through the end of today "
                f"({end})."
            ],
        )
    if interval_start is not None or interval_end is not None:
        return _IntervalChoice(
            fallback={
                "interval_start": interval_start,
                "interval_end": interval_end,
                "source": "caller",
            },
            fallback_notes=[],
        )
    plans = sorted({name.lower() for name in plan or []})
    fallback, fallback_notes = _plan_rule(plans, today)
    rolling = {name for name in plans if name in ROLLING_WINDOW_PLANS}
    rule_mixed = bool(rolling) and len(rolling) < len(plans)
    if not plans or account_plans is None:
        return _IntervalChoice(
            fallback=fallback, plans=plans, fallback_notes=fallback_notes, split=rule_mixed
        )

    try:
        config: list[dict[str, Any]] | None = await account_plans(account_id)
    except Exception:  # the plan rule is the fallback; the usage itself still works
        config = None
    regions = [entry for entry in config or [] if isinstance(entry, dict)]
    readable = [entry for entry in regions if isinstance(entry.get("plans"), list)]
    if not readable:
        return _IntervalChoice(
            fallback=fallback,
            plans=plans,
            fallback_notes=[
                *fallback_notes,
                "The account's plan configuration (account_get) could not be read, so the "
                "default interval follows the plan type alone.",
            ],
            split=rule_mixed,
        )

    notes: list[str] = []
    unread = [str(entry.get("region")) for entry in regions if entry not in readable]
    if unread:
        notes.append(
            f"account_get could not read the plans in {', '.join(unread)}, so the default "
            "interval there follows the plan type alone."
        )
    subscription_ids = set(subscription_id or [])
    own: dict[str, tuple[dict[str, Any], str]] = {}
    any_region: set[str] = set()
    for entry in readable:
        region = str(entry.get("region"))
        found = _region_intervals(entry["plans"], plans, subscription_ids, today)
        if not found:
            any_region.add(region)
        elif len(found) == 1:
            interval, reasons = next(iter(found.values()))
            own[region] = (interval, " and ".join(reasons))
        else:
            needs = "; ".join(
                f"{_interval_text(interval)} for {' and '.join(reasons)}"
                for interval, reasons in found.values()
            )
            return _IntervalChoice(
                fallback=_all_time(),
                plans=plans,
                notes=notes,
                fallback_notes=[
                    _ALL_TIME_NOTE,
                    f"In {region}, the plans in the filter need different default intervals "
                    f"({needs}), so no default applies. Make one call per plan, or pass "
                    "interval_start and interval_end.",
                ],
                split=len(plans) > 1,
            )
    return _IntervalChoice(
        fallback=fallback,
        plans=plans,
        own=own,
        any_region=frozenset(any_region),
        notes=notes,
        fallback_notes=fallback_notes,
    )


async def _regions_to_query(
    account_id: str | None,
    instance: list[str] | None,
    instance_directory: InstanceDirectory | None,
    account_regions: AccountRegions | None = None,
) -> tuple[list[str], dict[str, str] | None, list[str]]:
    """Pick the regions to query.

    The ``instance`` filter's regions if given. Otherwise the regions the account can use, from
    the Global Catalog (``account_regions``). If that is not given, fails, or finds none, every
    region where the account has an instance now, with a note. Without either source, or if both
    fail, only the default region.

    Returns:
        ``(regions, directory, notes)``. ``directory`` is ``{crn: name}``, or ``None`` if it was
        not looked up or the lookup failed. It also gives the instance names.
    """
    directory: dict[str, str] | None = None
    notes: list[str] = []
    if instance_directory is not None:
        try:
            directory = await instance_directory(account_id)
        except Exception:  # names are a nicety; the regions have other sources
            directory = None
    if instance:
        return sorted({region_from_crn(crn) or DEFAULT_REGION for crn in instance}), directory, []

    if account_regions is not None:
        try:
            regions = await account_regions(account_id)
        except Exception:  # fall back to the instance-based set below
            regions = []
        if regions:
            return sorted(regions), directory, []
        notes.append(
            "The account's regions could not be read from the IBM Cloud Global Catalog, so "
            "only the regions of its current instances were queried. Usage in a region whose "
            "instances were all deleted is missing."
        )
    if directory:
        regions = sorted({region_from_crn(crn) or DEFAULT_REGION for crn in directory})
        return regions, directory, notes
    if instance_directory is not None:
        notes.append(
            f"The instance list could not be read, so only {DEFAULT_REGION} was queried. Usage "
            "in other regions is missing; pass instance=[...] to query their regions."
        )
    return [DEFAULT_REGION], directory, notes


async def _fan_out(
    client: RuntimeClient,
    regions: list[str],
    call: Callable[[str], Awaitable[Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run ``call(region)`` for every region at once, each bounded by the client's timeout.

    Returns:
        ``({region: response}, failed_regions)``.

    Raises:
        ApiError: If every region failed: the first region's API error (a request timeout is
            one), or else a 502 ``all_regions_failed`` that lists each region's failure. Empty
            totals would read as no usage, so the call fails instead.
    """

    async def _one(region: str) -> tuple[str, Any, Exception | None]:
        try:
            return region, await asyncio.wait_for(call(region), client.timeout_seconds), None
        except REGION_CALL_ERRORS as error:
            return region, None, error

    results = await asyncio.gather(*(_one(region) for region in regions))
    responses = {region: response for region, response, error in results if error is None}
    errors = [(region, error) for region, _, error in results if error is not None]
    if not responses and errors:
        api_errors = [error for _, error in errors if isinstance(error, ApiError)]
        if api_errors:
            raise api_errors[0]
        failures = [
            {"region": region, "error": region_failure(error, client.timeout_seconds)}
            for region, error in errors
        ]
        raise ApiError(
            502,
            "Bad Gateway",
            {
                "error": "all_regions_failed",
                "message": "Every region failed, so there is no usage to report. Retry, or pass "
                "instance or a shorter interval to make the call smaller.",
                "failed_regions": failures,
            },
            "",
        )
    failed = [
        {"region": region, "error": region_failure(error, client.timeout_seconds)}
        for region, error in errors
    ]
    return responses, failed


def _failed_region_notes(failed: list[dict[str, Any]]) -> list[str]:
    if not failed:
        return []
    names = ", ".join(entry["region"] for entry in failed)
    return [f"Usage from {names} is missing: see failed_regions. The totals cover the rest."]


def _with_instance_names(row: dict[str, Any], directory: dict[str, str] | None) -> dict[str, Any]:
    crn = str(row.get("key") or "")
    return {
        **row,
        "instance_name": (directory or {}).get(crn),
        "region": region_from_crn(crn),
        "instance_in_directory": None if directory is None else crn in directory,
    }


def _zero_usage_rows(
    rows: list[dict[str, Any]],
    directory: dict[str, str],
    *,
    instance: list[str] | None,
    meta: dict[str, Any],
    plan: list[str] | None = None,
    plans: dict[str, str | None] | None = None,
) -> list[dict[str, Any]]:
    """Return a row of zero usage for each instance in ``directory`` that has no row.

    The API leaves out an instance with no usage, so without these rows an idle instance looks
    missing. Only instances in a region that answered are added, and with an ``instance`` filter
    only those instances. With a ``plan`` filter, only instances whose plan name (from ``plans``)
    is one of those plans; none if ``plans`` is not known.
    """
    answered = set(meta["regions_queried"]) - {entry["region"] for entry in meta["failed_regions"]}
    present = {str(row.get("key") or "") for row in rows}
    wanted = set(instance) if instance else set(directory)
    if plan:
        keys = {key.casefold() for key in plan}
        wanted = {crn for crn in wanted if ((plans or {}).get(crn) or "").casefold() in keys}
    zero_fields = dict.fromkeys(
        (*_USAGE_STATS_FIELDS, *_USAGE_STATS_RU_FIELDS, *_USAGE_STATS_FUNCTIONS_FIELDS), 0
    )
    return [
        {"key": crn, **zero_fields}
        for crn in sorted(wanted & set(directory) - present)
        if (region_from_crn(crn) or DEFAULT_REGION) in answered
    ]


async def _with_user_names(
    rows: list[dict[str, Any]], account_id: str, user_profiles: UserProfiles
) -> list[dict[str, Any]]:
    ids = list(dict.fromkeys(str(row["key"]) for row in rows if row.get("key")))
    chunks = [ids[i : i + _USER_LOOKUP_CHUNK] for i in range(0, len(ids), _USER_LOOKUP_CHUNK)]
    profiles: dict[str, dict[str, Any]] = {}
    for found in await asyncio.gather(*(user_profiles(account_id, chunk) for chunk in chunks)):
        profiles.update(found)
    return [{**row, **user_summary(profiles.get(str(row.get("key"))))} for row in rows]


async def _with_account_override(
    default_headers: dict[str, str],
    token_provider: IamTokenProvider,
    account_id: str | None,
) -> dict[str, str]:
    """Return headers with ``Account-Id`` set.

    The analytics service gets the account only from the ``Account-Id`` header, not from the bearer
    token. Every call must send it, so it defaults to the caller's own account. Without the header,
    the call always returns a 401.
    """
    resolved_account_id = account_id or await token_provider.get_account_id()
    return {**default_headers, "Account-Id": resolved_account_id}


_USAGE_ACTION = "quantum-computing.account-analytics-usage.read"
_FILTERS_ACTION = "quantum-computing.account-analytics-filters.read"


async def _query_regions(
    client: RuntimeClient,
    default_headers: dict[str, str],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    path: str,
    action_id: str,
    account_id: str | None,
    instance: list[str] | None,
    instance_directory: InstanceDirectory | None,
    account_regions: AccountRegions | None,
    params: dict[str, Any] | Callable[[list[str]], dict[str, dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str] | None]:
    """Send one analytics request per region and collect the answers.

    Each regional host answers for its own region only, and there is no global endpoint. So the
    request goes to every region in :func:`_regions_to_query`. ``params`` is the same for every
    region, or a function that takes the regions and returns ``{region: params}``.

    Returns:
        ``({region: response}, meta, directory)``. ``meta`` has ``regions_queried``,
        ``failed_regions``, and ``notes``.
    """
    override_headers = await _with_account_override(default_headers, token_provider, account_id)
    regions, directory, notes = await _regions_to_query(
        account_id, instance, instance_directory, account_regions
    )

    params_by_region = params(regions) if callable(params) else dict.fromkeys(regions, params)

    async def _call(region: str) -> Any:
        return await request_checked(
            client,
            "GET",
            path,
            policy_client,
            token_provider,
            action_id,
            require_instance=False,
            params=params_by_region[region],
            headers=override_headers,
            region=region,
        )

    responses, failed = await _fan_out(client, regions, _call)
    meta = {
        "regions_queried": regions,
        "failed_regions": failed,
        "notes": [*notes, *_failed_region_notes(failed)],
    }
    return responses, meta, directory


def _usage_params(
    *,
    instance: list[str] | None,
    interval: dict[str, Any],
    backend: list[str] | None,
    user_id: list[str] | None,
    simulators: bool | None,
    plan: list[str] | None,
    subscription_id: list[str] | None,
    group_by: str | None = None,
) -> dict[str, Any]:
    return drop_none(
        {
            "group_by": group_by,
            "instance": instance,
            "interval_start": interval["interval_start"],
            "interval_end": interval["interval_end"],
            "backend": backend,
            "user_id": user_id,
            "simulators": simulators,
            "plan": plan,
            "subscription_id": subscription_id,
        }
    )


def _params_by_region(
    choice: _IntervalChoice, **filters: Any
) -> Callable[[list[str]], dict[str, dict[str, Any]]]:
    """Build the per-region request params: the same filters, with each region's interval."""

    def _build(regions: list[str]) -> dict[str, dict[str, Any]]:
        return {
            region: _usage_params(interval=interval, **filters)
            for region, interval in choice.resolve(regions).items()
        }

    return _build


@dataclass
class _Fetched:
    """The regions' answers to one analytics request, with the interval used and its notes."""

    responses: list[Any]
    meta: dict[str, Any]
    directory: dict[str, str] | None
    interval: dict[str, Any]
    interval_notes: list[str]


_T = TypeVar("_T")


def _once(
    source: Callable[[str | None], Awaitable[_T]] | None,
) -> Callable[[str | None], Awaitable[_T]] | None:
    """Wrap a lookup so that the calls of one request share its answer, or its failure."""
    if source is None:
        return None
    answers: dict[str | None, asyncio.Task[_T]] = {}

    async def _lookup(account_id: str | None) -> _T:
        if account_id not in answers:
            answers[account_id] = asyncio.ensure_future(source(account_id))
        return await answers[account_id]

    return _lookup


def _part_interval_text(interval: dict[str, Any]) -> str:
    if interval.get("source") == "per_region":
        return "; ".join(
            f"{entry['region']} {_interval_text(entry)}" for entry in interval.get("by_region", [])
        )
    return _interval_text(interval)


async def _fetch_usage(
    client: RuntimeClient,
    default_headers: dict[str, str],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    path: str,
    account_id: str | None,
    instance: list[str] | None,
    interval_start: str | None,
    interval_end: str | None,
    plan: list[str] | None,
    subscription_id: list[str] | None,
    instance_directory: InstanceDirectory | None,
    account_regions: AccountRegions | None,
    account_plans: AccountPlans | None,
    filters: dict[str, Any],
    split_plans: bool,
) -> _Fetched:
    """Ask every region for usage over the default interval of :func:`_resolve_interval`.

    If the plans in the filter need different default intervals and ``split_plans`` is true,
    each plan is asked on its own, over its own default interval, and the answers are pooled.
    ``interval`` then has source ``per_plan`` and ``by_plan``, one entry per plan.
    """
    if split_plans:
        instance_directory = _once(instance_directory)
        account_regions = _once(account_regions)
        account_plans = _once(account_plans)
    choice = await _resolve_interval(
        interval_start,
        interval_end,
        plan,
        account_id=account_id,
        subscription_id=subscription_id,
        account_plans=account_plans,
    )
    if not (choice.split and split_plans and plan):
        responses, meta, directory = await _query_regions(
            client,
            default_headers,
            policy_client,
            token_provider,
            path=path,
            action_id=_USAGE_ACTION,
            account_id=account_id,
            instance=instance,
            instance_directory=instance_directory,
            account_regions=account_regions,
            params=_params_by_region(
                choice, instance=instance, plan=plan, subscription_id=subscription_id, **filters
            ),
        )
        interval, interval_notes = choice.report()
        return _Fetched(list(responses.values()), meta, directory, interval, interval_notes)

    spelled: dict[str, str] = {}
    for name in plan:
        spelled.setdefault(name.lower(), name)
    parts = await asyncio.gather(
        *(
            _fetch_usage(
                client,
                default_headers,
                policy_client,
                token_provider,
                path=path,
                account_id=account_id,
                instance=instance,
                interval_start=None,
                interval_end=None,
                plan=[name],
                subscription_id=subscription_id,
                filters=filters,
                instance_directory=instance_directory,
                account_regions=account_regions,
                account_plans=account_plans,
                split_plans=False,
            )
            for name in spelled.values()
        )
    )
    keys = list(spelled)
    regions: list[str] = []
    failed: list[dict[str, Any]] = []
    notes: list[str] = []
    for key, part in zip(keys, parts, strict=True):
        regions.extend(region for region in part.meta["regions_queried"] if region not in regions)
        failed.extend({**entry, "plan": key} for entry in part.meta["failed_regions"])
        notes.extend(note for note in part.meta["notes"] if note not in notes)
    by_plan = [{"plan": key, **part.interval} for key, part in zip(keys, parts, strict=True)]
    lead = (
        "No dates were given, and the plans in the filter need different default intervals, "
        "so each plan was asked for its own: "
        + "; ".join(
            f"{key}: {_part_interval_text(part.interval)}"
            for key, part in zip(keys, parts, strict=True)
        )
        + ". A total or row that covers several plans adds each plan's usage over its own "
        "interval. Pass interval_start and interval_end for one interval for every plan."
    )
    interval_notes = [lead]
    for key, part in zip(keys, parts, strict=True):
        interval_notes.extend(f"{key}: {note}" for note in part.interval_notes)
    return _Fetched(
        [response for part in parts for response in part.responses],
        {"regions_queried": regions, "failed_regions": failed, "notes": notes},
        next((part.directory for part in parts if part.directory is not None), None),
        {"interval_start": None, "interval_end": None, "source": "per_plan", "by_plan": by_plan},
        interval_notes,
    )


async def get_usage_analytics(
    client: RuntimeClient,
    default_headers: dict[str, str],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    account_id: str | None = None,
    instance: list[str] | None = None,
    interval_start: str | None = None,
    interval_end: str | None = None,
    backend: list[str] | None = None,
    user_id: list[str] | None = None,
    simulators: bool | None = True,
    plan: list[str] | None = None,
    subscription_id: list[str] | None = None,
    instance_directory: InstanceDirectory | None = None,
    account_regions: AccountRegions | None = None,
    account_plans: AccountPlans | None = None,
) -> dict[str, Any]:
    """Get one account-level usage total, merged across regions.

    With no dates, the interval follows :func:`_resolve_interval`: all the usage the platform
    keeps, or, with a plan filter, each region's default from the account config.

    Args:
        client: The Analytics API client.
        default_headers: The server's default per-request headers.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the default account id if ``account_id`` is omitted, and the
            account and IAM identity for the access check.
        account_id: Inspect this IBM Cloud account instead of the caller's default account.
        instance: Filter by one or more instance CRNs. Only their regions are queried.
        interval_start: First day to include (ISO 8601). The API counts whole UTC days.
        interval_end: Last day to include (ISO 8601), whole. Defaults to the end of today if only
            ``interval_start`` is given.
        backend: Filter by one or more backend names.
        user_id: Filter by one or more user IAM ids.
        simulators: Include simulator usage (default ``True``).
        plan: Filter by one or more plan keys, for example ``premium``.
        subscription_id: Filter by one or more subscription ids.
        instance_directory: Gives the account's instances: the fallback regions to query.
        account_regions: Gives the regions the account can use, from the Global Catalog. Used
            when there is no ``instance`` filter.
        account_plans: Gives the account config's plans per region, for the default interval
            of a plan filter. Read once, and only with a plan filter and no dates.

    Returns:
        The reshaped usage-stats record from ``GET /v1/analytics/usage``, summed over the regions,
        plus ``interval``, ``regions_queried``, ``failed_regions``, and ``notes``.
    """
    fetched = await _fetch_usage(
        client,
        default_headers,
        policy_client,
        token_provider,
        path="/v1/analytics/usage",
        account_id=account_id,
        instance=instance,
        interval_start=interval_start,
        interval_end=interval_end,
        plan=plan,
        subscription_id=subscription_id,
        instance_directory=instance_directory,
        account_regions=account_regions,
        account_plans=account_plans,
        filters={"backend": backend, "user_id": user_id, "simulators": simulators},
        split_plans=True,
    )
    meta, interval, interval_notes = fetched.meta, fetched.interval, fetched.interval_notes
    merged = _merge_usage_stats(fetched.responses) if fetched.responses else {}
    return {
        **_reshape_usage_stats(merged),
        "interval": interval,
        **meta,
        "notes": [*interval_notes, *meta["notes"]],
    }


def _sum_or_none(values: list[Any]) -> int | float | None:
    """The sum of ``values``, or ``None`` if any is missing or not a number."""
    if not values or not all(_is_number(value) for value in values):
        return None
    total: int | float = 0
    for value in values:
        total += value
    return total


def _totals_by_interval(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add up the reshaped rows of each time bucket, in the order the buckets first appear.

    The by-date endpoint returns one row per instance and bucket, so a bucket's total is the sum of
    its rows. A total is ``None`` if a row of that bucket lacks the value.
    """
    buckets: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault((row.get("interval_start"), row.get("interval_end")), []).append(row)
    return [
        {
            "interval_start": start,
            "interval_end": end,
            "usage_ru": _sum_or_none([(row.get("totals") or {}).get("usage_ru") for row in group]),
            "usage_ms": _sum_or_none([(row.get("totals") or {}).get("usage_ms") for row in group]),
        }
        for (start, end), group in buckets.items()
    ]


async def _get_usage_analytics_grouped(
    client: RuntimeClient,
    default_headers: dict[str, str],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    path: str,
    group_by: str,
    account_id: str | None,
    instance: list[str] | None,
    interval_start: str | None,
    interval_end: str | None,
    backend: list[str] | None,
    user_id: list[str] | None,
    simulators: bool | None,
    plan: list[str] | None,
    subscription_id: list[str] | None,
    instance_directory: InstanceDirectory | None,
    account_regions: AccountRegions | None,
    account_plans: AccountPlans | None,
    user_profiles: UserProfiles | None,
    by_date: bool,
    instance_plans: InstancePlans | None = None,
) -> dict[str, Any]:
    """Shared implementation of the "grouped" and "grouped by date" analytics endpoints.

    Both endpoints take the same filters. They differ only in ``path`` and in the ``group_by``
    values they accept, which their public wrappers type separately. Rows from several regions are
    merged by key and interval. Dated rows are sorted by date. Instance rows get the instance name
    and region, and user rows get the user's name and email.
    """
    fetched = await _fetch_usage(
        client,
        default_headers,
        policy_client,
        token_provider,
        path=path,
        account_id=account_id,
        instance=instance,
        interval_start=interval_start,
        interval_end=interval_end,
        plan=plan,
        subscription_id=subscription_id,
        instance_directory=instance_directory,
        account_regions=account_regions,
        account_plans=account_plans,
        filters={
            "group_by": group_by,
            "backend": backend,
            "user_id": user_id,
            "simulators": simulators,
        },
        # Dated rows come in buckets sized to the interval, so plans over different intervals
        # would give buckets that do not line up.
        split_plans=not by_date,
    )
    meta, directory = fetched.meta, fetched.directory
    interval, interval_notes = fetched.interval, fetched.interval_notes
    rows = _merge_rows([response.get("data") or [] for response in fetched.responses])
    if by_date:
        rows.sort(key=lambda row: str(row.get("interval_start") or ""))
    notes: list[str] = []
    if group_by == "instance" and not by_date and instance_directory is not None:
        plans: dict[str, str | None] | None = None
        if plan and instance_plans is not None:
            try:
                plans = await instance_plans(account_id)
            except Exception:  # the zero rows are a nicety; the usage rows stand on their own
                plans = None
        if directory is not None and not subscription_id:
            zero_rows = _zero_usage_rows(
                rows, directory, instance=instance, meta=meta, plan=plan, plans=plans
            )
            if zero_rows:
                rows = [*rows, *zero_rows]
                notes.append(
                    f"{len(zero_rows)} instance(s) had no usage in the interval and are listed "
                    "with 0."
                )
        rows = [_with_instance_names(row, directory) for row in rows]
    if group_by == "user_id" and user_profiles is not None and rows:
        resolved_account_id = account_id or await token_provider.get_account_id()
        rows = await _with_user_names(rows, resolved_account_id, user_profiles)
    return {
        "data": [_reshape_usage_stats(row) for row in rows],
        "interval": interval,
        **meta,
        "notes": [*interval_notes, *meta["notes"], *notes],
    }


async def get_usage_analytics_grouped(
    client: RuntimeClient,
    default_headers: dict[str, str],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    group_by: Literal["instance", "backend", "user_id", "plan", "subscription_id"],
    account_id: str | None = None,
    instance: list[str] | None = None,
    interval_start: str | None = None,
    interval_end: str | None = None,
    backend: list[str] | None = None,
    user_id: list[str] | None = None,
    simulators: bool | None = True,
    plan: list[str] | None = None,
    subscription_id: list[str] | None = None,
    instance_directory: InstanceDirectory | None = None,
    account_regions: AccountRegions | None = None,
    account_plans: AccountPlans | None = None,
    user_profiles: UserProfiles | None = None,
    instance_plans: InstancePlans | None = None,
) -> dict[str, Any]:
    """Get account-level usage analytics grouped by a field, merged across regions.

    Args:
        client: The Analytics API client.
        default_headers: The server's default per-request headers.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the default account id if ``account_id`` is omitted, and the
            account and IAM identity for the access check.
        group_by: The field to group usage by.
        account_id: Inspect this IBM Cloud account instead of the caller's default account.
        instance: Filter by one or more instance CRNs. Only their regions are queried.
        interval_start: First day to include (ISO 8601). The API counts whole UTC days.
        interval_end: Last day to include (ISO 8601), whole. Defaults to the end of today if only
            ``interval_start`` is given.
        backend: Filter by one or more backend names.
        user_id: Filter by one or more user IAM ids.
        simulators: Include simulator usage (default ``True``).
        plan: Filter by one or more plan keys, for example ``premium``.
        subscription_id: Filter by one or more subscription ids.
        instance_directory: Gives the instance names for ``group_by="instance"``, and the
            fallback regions to query.
        account_regions: Gives the regions the account can use, from the Global Catalog. Used
            when there is no ``instance`` filter.
        account_plans: Gives the account config's plans per region, for the default interval
            of a plan filter.
        user_profiles: Resolves user names and emails for ``group_by="user_id"``.
        instance_plans: Gives each instance's plan name, so that with a ``plan`` filter the
            idle instances of those plans get rows of zeros.

    Returns:
        A dict with ``data``, a list of reshaped usage-stats records, one per group, plus
        ``interval``, ``regions_queried``, ``failed_regions``, and ``notes``.
    """
    return await _get_usage_analytics_grouped(
        client,
        default_headers,
        policy_client,
        token_provider,
        path="/v1/analytics/usage_grouped",
        group_by=group_by,
        account_id=account_id,
        instance=instance,
        interval_start=interval_start,
        interval_end=interval_end,
        backend=backend,
        user_id=user_id,
        simulators=simulators,
        plan=plan,
        subscription_id=subscription_id,
        instance_directory=instance_directory,
        account_regions=account_regions,
        account_plans=account_plans,
        user_profiles=user_profiles,
        by_date=False,
        instance_plans=instance_plans,
    )


async def get_usage_analytics_grouped_by_date(
    client: RuntimeClient,
    default_headers: dict[str, str],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    group_by: Literal["instance"],
    account_id: str | None = None,
    instance: list[str] | None = None,
    interval_start: str | None = None,
    interval_end: str | None = None,
    backend: list[str] | None = None,
    user_id: list[str] | None = None,
    simulators: bool | None = True,
    plan: list[str] | None = None,
    subscription_id: list[str] | None = None,
    instance_directory: InstanceDirectory | None = None,
    account_regions: AccountRegions | None = None,
    account_plans: AccountPlans | None = None,
) -> dict[str, Any]:
    """Get account-level usage analytics grouped by date, merged across regions.

    Args:
        client: The Analytics API client.
        default_headers: The server's default per-request headers.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the default account id if ``account_id`` is omitted, and the
            account and IAM identity for the access check.
        group_by: The field to group usage by. Only ``"instance"`` is supported.
        account_id: Inspect this IBM Cloud account instead of the caller's default account.
        instance: Filter by one or more instance CRNs. Only their regions are queried.
        interval_start: First day to include (ISO 8601). The API counts whole UTC days.
        interval_end: Last day to include (ISO 8601), whole. Defaults to the end of today if only
            ``interval_start`` is given.
        backend: Filter by one or more backend names.
        user_id: Filter by one or more user IAM ids.
        simulators: Include simulator usage (default ``True``).
        plan: Filter by one or more plan keys, for example ``premium``.
        subscription_id: Filter by one or more subscription ids.
        instance_directory: Gives the fallback regions to query.
        account_regions: Gives the regions the account can use, from the Global Catalog. Used
            when there is no ``instance`` filter.
        account_plans: Gives the account config's plans per region, for the default interval
            of a plan filter.

    Returns:
        A dict with ``data``, a list of reshaped usage-stats records, one per instance and time
        bucket, in date order, and ``totals_by_interval``, one ``{interval_start, interval_end,
        usage_ru, usage_ms}`` per bucket, the sum of its rows. It also has ``interval``,
        ``regions_queried``, ``failed_regions``, and ``notes``.
    """
    result = await _get_usage_analytics_grouped(
        client,
        default_headers,
        policy_client,
        token_provider,
        path="/v1/analytics/usage_grouped_by_date",
        group_by=group_by,
        account_id=account_id,
        instance=instance,
        interval_start=interval_start,
        interval_end=interval_end,
        backend=backend,
        user_id=user_id,
        simulators=simulators,
        plan=plan,
        subscription_id=subscription_id,
        instance_directory=instance_directory,
        account_regions=account_regions,
        account_plans=account_plans,
        user_profiles=None,
        by_date=True,
    )
    return {**result, "totals_by_interval": _totals_by_interval(result["data"])}


async def get_analytics_filters(
    client: RuntimeClient,
    default_headers: dict[str, str],
    policy_client: RuntimeClient,
    token_provider: IamTokenProvider,
    *,
    account_id: str | None = None,
    instance: list[str] | None = None,
    instance_directory: InstanceDirectory | None = None,
    account_regions: AccountRegions | None = None,
) -> Any:
    """Get the filter values available for the account's usage analytics, across regions.

    Args:
        client: The Analytics API client.
        default_headers: The server's default per-request headers.
        policy_client: The IAM Policy Management API client. Used for the access check on a 401/403.
        token_provider: Supplies the default account id if ``account_id`` is omitted, and the
            account and IAM identity for the access check.
        account_id: Inspect this IBM Cloud account instead of the caller's default account.
        instance: Filter by one or more instance CRNs. Only their regions are queried.
        instance_directory: Gives the fallback regions to query.
        account_regions: Gives the regions the account can use, from the Global Catalog. Used
            when there is no ``instance`` filter.

    Returns:
        The ``GET /v1/analytics/filters`` response, with each list the union over the regions,
        plus ``regions_queried``, ``failed_regions``, and ``notes``.
    """
    responses, meta, _ = await _query_regions(
        client,
        default_headers,
        policy_client,
        token_provider,
        path="/v1/analytics/filters",
        action_id=_FILTERS_ACTION,
        account_id=account_id,
        instance=instance,
        instance_directory=instance_directory,
        account_regions=account_regions,
        params=drop_none({"instance": instance}),
    )
    merged = _merge_filters([r for r in responses.values() if isinstance(r, dict)])
    return {**merged, **meta}
