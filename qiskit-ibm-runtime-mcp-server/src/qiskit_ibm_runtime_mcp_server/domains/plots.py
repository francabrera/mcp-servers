# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""The plot tool: chart a job's results, account usage, or backend calibration.

Each chart fetches its data through an existing domain function and turns it into a
:mod:`qiskit_ibm_runtime_mcp_server.charts` spec, the numbers it plots (``data``), and ``notes`` on anything cut,
merged, clamped, or switched. The spec is rendered as text or as a PNG (matplotlib, the
optional ``png`` extra). A drawing failure still returns ``data``.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from qiskit_ibm_runtime_mcp_server.charts.grid import is_grid_neighbour, topology_text_size
from qiskit_ibm_runtime_mcp_server.charts.png import png_available, render_png
from qiskit_ibm_runtime_mcp_server.charts.spec import MAX_PANELS, Bars, Panels, Topology
from qiskit_ibm_runtime_mcp_server.charts.text import render_text, text_size
from qiskit_ibm_runtime_mcp_server.domains import analytics, backends, jobs


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.charts.spec import ChartSpec
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
    from qiskit_ibm_runtime_mcp_server.utils import TtlCache


MAX_GROUPS = 30
MAX_BARS = 150
HISTOGRAM_BINS = 20
# With only one side given, a topology PNG is square. With none, the height follows the grid.
_TOPOLOGY_PNG_HEIGHT = 1000
# Pixels a topology PNG spends beside the grid (colour bar, margins) and above/below it (title,
# colour bar, caption). With these, a square grid at the default width is 1000 x 1000.
_TOPOLOGY_MARGIN_WIDTH = 120
_TOPOLOGY_MARGIN_HEIGHT = 120

# (default, minimum, maximum) per format: characters and lines for text, pixels for png.
_SIZES: dict[str, dict[str, tuple[int, int, int]]] = {
    "text": {"width": (100, 40, 200), "height": (25, 10, 60)},
    "png": {"width": (1000, 400, 2000), "height": (500, 300, 1200)},
}

# Every chart parameter with its default. A parameter left at its default is never "set".
_DEFAULTS: dict[str, Any] = {
    "instance_crn": None,
    "job_id": None,
    "pub_index": 0,
    "top": 20,
    "group_by": "date",
    "account_id": None,
    "interval_start": None,
    "interval_end": None,
    "backend": None,
    "instance": None,
    "user_id": None,
    "simulators": True,
    "plan": None,
    "subscription_id": None,
    "backend_id": None,
    "metric": None,
    "gate": None,
    "layout": None,
}

_CHART_PARAMS: dict[str, tuple[str, ...]] = {
    "job_results": ("job_id", "pub_index", "top", "instance_crn"),
    "usage": (
        "group_by",
        "account_id",
        "interval_start",
        "interval_end",
        "backend",
        "instance",
        "user_id",
        "simulators",
        "plan",
        "subscription_id",
    ),
    "backend_properties": ("backend_id", "metric", "instance_crn"),
    "topology": ("backend_id", "metric", "gate", "instance_crn", "layout"),
}


class PlotError(Exception):
    """A problem the caller can fix. The tool returns it as content; it never escapes the tool."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def content(self) -> dict[str, Any]:
        """Return the error in the flat shape the other tools use."""
        return {"error": self.code, "message": self.message}


@dataclass(frozen=True)
class PlotContext:
    """The shared clients the chart builders pass to the domain functions."""

    client: RuntimeClient
    default_headers: dict[str, str]
    # Both None in public mode (no API key): only the backend charts work then.
    policy_client: RuntimeClient | None
    token_provider: IamTokenProvider | None
    calibration_cache: TtlCache[str, Any] | None = None
    # Takes the chart's account_id, returns {crn: name} for that account's instances. One call per
    # usage-by-instance chart.
    instance_names: Callable[[str | None], Awaitable[dict[str, str]]] | None = None
    # Takes the chart's account_id, returns the regions the account can use (Global Catalog).
    account_regions: Callable[[str | None], Awaitable[list[str]]] | None = None
    # Takes a backend id and the chart's instance_crn, returns None (the given or default instance
    # is used) or {"instance_crn", "instance_note"} for an instance that lists the backend.
    backend_instance: Callable[[str, str | None], Awaitable[dict[str, Any] | None]] | None = None
    # Takes the chart's account_id, returns account_get's plans_by_region, for the usage chart's
    # default interval (the analytics tools' account_plans).
    account_plans: Callable[[str | None], Awaitable[list[dict[str, Any]]]] | None = None


@dataclass
class Built:
    """What a builder returns: the spec to draw (``None`` if there is no data) and the numbers."""

    spec: ChartSpec | None
    title: str
    data: dict[str, Any]
    notes: list[str] = field(default_factory=list)


@dataclass
class PlotOutput:
    """The tool's result: structured content, plus the text chart or the PNG bytes."""

    structured: dict[str, Any]
    text: str | None = None
    png: bytes | None = None


def _check_params(chart: str, params: dict[str, Any], *, public: bool = False) -> None:
    """Refuse unknown parameters and parameters of another chart.

    ``public`` (no API key) leaves ``instance_crn`` out of the parameters the message lists, as
    the public plot tool does not take it.
    """
    unknown = sorted(set(params) - set(_DEFAULTS))
    if unknown:
        raise PlotError("invalid_parameter", f"Unknown parameters: {', '.join(unknown)}.")
    allowed = _CHART_PARAMS[chart]
    if public:
        allowed = tuple(name for name in allowed if name != "instance_crn")
    misplaced = sorted(
        name for name, value in params.items() if name not in allowed and value != _DEFAULTS[name]
    )
    if misplaced:
        verb = "does" if len(misplaced) == 1 else "do"
        raise PlotError(
            "invalid_parameter",
            f"{', '.join(misplaced)} {verb} not apply to chart={chart!r}. "
            f"It takes: {', '.join(allowed)}.",
        )


def _clamp(format: str, width: int | None, height: int | None) -> tuple[int, int, list[str]]:
    notes: list[str] = []
    sizes: list[int] = []
    for name, value in (("width", width), ("height", height)):
        default, low, high = _SIZES[format][name]
        if value is None:
            sizes.append(default)
            continue
        clamped = min(max(value, low), high)
        if clamped != value:
            notes.append(
                f"{name} {value} is outside {low} to {high} for format={format!r}, "
                f"so {clamped} was used."
            )
        sizes.append(clamped)
    return sizes[0], sizes[1], notes


def topology_png_height(spec: Topology) -> int:
    """The default PNG height for a topology of the default width.

    The grid is as wide as the image less the colour bar and margins, and as tall as its aspect
    ratio ``rows / columns`` says (each the grid span, as the PNG renderer draws it). Title,
    colour bar and caption add to that. A square grid gives 1000. The result is clamped to the
    PNG height range.
    """
    columns_seen = [column for column, _ in spec.positions]
    rows_seen = [row for _, row in spec.positions]
    columns = max(columns_seen) - min(columns_seen) + 1
    rows = max(rows_seen) - min(rows_seen) + 1
    default_width = _SIZES["png"]["width"][0]
    _, low, high = _SIZES["png"]["height"]
    grid = (default_width - _TOPOLOGY_MARGIN_WIDTH) * rows / columns
    return min(max(round(grid + _TOPOLOGY_MARGIN_HEIGHT), low), high)


def _square_size(width: int | None, height: int | None) -> tuple[int | None, int | None]:
    """A topology PNG is about square: a missing side follows the given one, else 1000 x 1000."""
    if height is None:
        return width, width if width is not None else _TOPOLOGY_PNG_HEIGHT
    return (height if width is None else width), height


def _ranges(numbers: list[int], prefix: str = "") -> str:
    """List sorted ints, with each run of 3 or more consecutive ones as ``q2-q155``."""
    parts: list[str] = []
    start = 0
    values = sorted(set(numbers))
    for index in range(1, len(values) + 1):
        if index < len(values) and values[index] == values[index - 1] + 1:
            continue
        run = values[start:index]
        if len(run) >= 3:
            parts.append(f"{prefix}{run[0]}-{prefix}{run[-1]}")
        else:
            parts.extend(f"{prefix}{value}" for value in run)
        start = index
    return ", ".join(parts)


def _rounded(value: Any) -> Any:
    """Round every float to 6 significant figures, recursively. NaN and inf become None."""
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return value


# ---- job_results ---------------------------------------------------------------------------


def _credentials(ctx: PlotContext, chart: str) -> tuple[RuntimeClient, IamTokenProvider]:
    """The policy client and token provider that ``chart`` needs, which public mode lacks."""
    if ctx.policy_client is None or ctx.token_provider is None:
        raise PlotError("needs_api_key", f"chart={chart!r} needs an IBM Cloud API key.")
    return ctx.policy_client, ctx.token_provider


def _not_plottable(job_id: str, reason: str) -> PlotError:
    return PlotError(
        "not_plottable",
        f"Job {job_id} can't be charted: {reason.rstrip('.')}. "
        "Use job_get_results for the raw data.",
    )


def _sampler_chart(
    job_id: str,
    pub_index: int,
    registers: dict[str, dict[str, Any]],
    top: int,
    unit: str = "pub",
) -> Built:
    title = f"Job {job_id}, {unit} {pub_index}: counts"
    names = list(registers)
    notes: list[str] = []
    if top > MAX_BARS - 1:
        notes.append(f"top={top} is above the maximum {MAX_BARS - 1}; used {MAX_BARS - 1}.")
        top = MAX_BARS - 1
    if len(names) > MAX_PANELS:
        notes.append(
            f"Only the first {MAX_PANELS} registers are drawn. "
            f"Left out: {', '.join(names[MAX_PANELS:])}."
        )
    charts: list[Bars] = []
    register_data: dict[str, Any] = {}
    for name in names[:MAX_PANELS]:
        entry = registers[name]
        ranked = sorted(entry["counts"].items(), key=lambda item: (-item[1], item[0]))
        kept, rest = ranked[:top], ranked[top:]
        register_data[name] = {"num_shots": entry.get("num_shots"), "counts": dict(kept)}
        labels = [bitstring for bitstring, _ in kept]
        values = [float(count) for _, count in kept]
        if rest:
            other = sum(count for _, count in rest)
            register_data[name]["other"] = other
            labels.append("other")
            values.append(float(other))
            notes.append(f"{name}: {len(rest)} less frequent bitstrings summed into 'other'.")
        if labels:
            charts.append(Bars(name, "bitstring", "count", labels, values))
    data = {"pub_index": pub_index, "registers": register_data}
    if not charts:
        return Built(None, title, data, [*notes, "No shots in this pub."])
    if len(charts) == 1:
        return Built(replace(charts[0], title=title), title, data, notes)
    return Built(Panels(title, charts), title, data, notes)


def _estimator_chart(job_id: str, pub_index: int, pub_data: dict[str, Any]) -> Built:
    title = f"Job {job_id}, pub {pub_index}: expectation values"
    evs = np.asarray(pub_data["evs"], dtype=float)
    stds = np.asarray(pub_data.get("stds", np.zeros_like(evs)), dtype=float)
    notes: list[str] = []
    if stds.shape != evs.shape:
        stds = np.zeros_like(evs)
        notes.append("stds do not match the shape of evs, so no error bars are drawn.")
    if evs.ndim <= 1:
        labels = [str(index) for index in range(evs.size)]
    else:
        labels = [str(index) for index in np.ndindex(evs.shape)]
    values = [float(value) for value in evs.reshape(-1)]
    errors = [float(value) for value in stds.reshape(-1)]
    if len(values) > MAX_BARS:
        notes.append(f"Only the first {MAX_BARS} of {len(values)} values are drawn.")
        labels, values, errors = labels[:MAX_BARS], values[:MAX_BARS], errors[:MAX_BARS]
    data = {"pub_index": pub_index, "labels": labels, "evs": values, "stds": errors}
    if not values:
        return Built(None, title, data, [*notes, "No expectation values in this pub."])
    spec = Bars(title, "index", "expectation value", labels, values, errors=errors)
    return Built(spec, title, data, notes)


def job_results_chart(result: dict[str, Any], *, job_id: str, pub_index: int, top: int) -> Built:
    """Build the chart for one pub of a job's decoded results (``job_get_results`` output).

    For an Executor job (``quantum_program_result``), ``pub_index`` selects an item, and its
    classified registers' counts are charted.

    Raises:
        PlotError: ``not_plottable`` if the results have no counts or expectation values, or
            ``invalid_parameter`` if ``pub_index`` is out of range.
    """
    decoded = result.get("decoded")
    if not isinstance(decoded, dict):
        decoded = {}
    kind = decoded.get("type")
    if kind == "quantum_program_result":
        unit = "item"
        entries = [item if isinstance(item, dict) else {} for item in decoded.get("items") or []]
    elif kind == "primitive_result":
        unit = "pub"
        entries = [
            (pub.get("data") if isinstance(pub, dict) else None) or {}
            for pub in decoded.get("pubs") or []
        ]
    else:
        reason = result.get("decode_error") or (
            "its results are tensors without counts or expectation values"
        )
        raise _not_plottable(job_id, reason)
    if not entries:
        raise _not_plottable(job_id, f"it has no {unit}s to plot")
    if not 0 <= pub_index < len(entries):
        raise PlotError(
            "invalid_parameter",
            f"pub_index must be between 0 and {len(entries) - 1}: job {job_id} has "
            f"{len(entries)} {unit}s.",
        )
    pub_data = entries[pub_index]
    if unit == "pub" and "evs" in pub_data:
        return _estimator_chart(job_id, pub_index, pub_data)
    registers = {
        name: value
        for name, value in pub_data.items()
        if isinstance(value, dict) and isinstance(value.get("counts"), dict)
    }
    if not registers:
        what = "neither counts nor expectation values" if unit == "pub" else "no classified counts"
        raise _not_plottable(job_id, f"{unit} {pub_index} has {what}")
    return _sampler_chart(job_id, pub_index, registers, top, unit)


async def _job_results(
    ctx: PlotContext, *, job_id: str | None, pub_index: int, top: int, instance_crn: str | None
) -> Built:
    if not job_id:
        raise PlotError(
            "missing_parameter",
            "chart='job_results' needs job_id. Get one from workload_find or session_get.",
        )
    if top < 1:
        raise PlotError("invalid_parameter", f"top must be at least 1, got {top}.")
    # Unbounded: the chart needs every count to rank them, and only its top bars go back.
    policy_client, token_provider = _credentials(ctx, "job_results")
    result = await jobs.get_job_results(
        ctx.client,
        policy_client,
        token_provider,
        id=job_id,
        instance_crn=instance_crn,
        bounded=False,
    )
    return job_results_chart(result, job_id=job_id, pub_index=pub_index, top=top)


# ---- usage -----------------------------------------------------------------------------------

_USAGE_GROUP_BY = ("date", "backend", "instance", "user_id", "plan")


def _usage_value(row: dict[str, Any], in_ru: bool) -> float:
    totals = row.get("totals") or {}
    if in_ru:
        return float(totals.get("usage_ru") or 0.0)
    return float(totals.get("usage_ms") or 0.0) / 1000


def _instance_guid(crn: str) -> str:
    parts = crn.split(":")
    return parts[7] if len(parts) > 7 and parts[7] else crn


def _instance_label(crn: str, names: dict[str, str] | None) -> str:
    """The instance name if known, else the CRN's instance id (its GUID segment)."""
    if names and names.get(crn):
        return names[crn]
    return _instance_guid(crn)


_UNKNOWN_BACKEND_NOTE = "The 'unknown' bar is IBM Quantum Functions usage, which the usage data records without a backend."


def usage_chart(
    response: dict[str, Any], *, group_by: str, instance_names: dict[str, str] | None = None
) -> Built:
    """Build the usage chart from an analytics response (``{"data": [row, ...]}``).

    By date, the rows of each day (one per instance) are summed and drawn in date order. Any other
    grouping is drawn as horizontal bars, largest first. By instance, a row is labelled with the
    instance name from ``instance_names`` (CRN to name), else the CRN's instance id; ``data`` keeps
    the full CRN.
    """
    rows = response.get("data") or []
    in_ru = any("usage_ru" in (row.get("totals") or {}) for row in rows)
    notes = (
        [] if in_ru or not rows else ["The response has no resource units, so usage is in seconds."]
    )
    totals: dict[str, float] = {}
    for row in rows:
        if group_by == "date":
            label = str(row.get("interval_start") or "")[:10]
        else:
            label = str(row.get("key") or "(none)")
        totals[label] = totals.get(label, 0.0) + _usage_value(row, in_ru)
    if group_by == "backend" and "unknown" in totals:
        notes.append(_UNKNOWN_BACKEND_NOTE)

    crns: dict[str, str] = {}
    if group_by == "instance":  # summed by CRN above; same-named instances keep their own bar
        names = {crn: _instance_label(crn, instance_names) for crn in totals}
        shared = {name for name, count in Counter(names.values()).items() if count > 1}
        labelled: dict[str, float] = {}
        for crn, value in totals.items():
            label = names[crn]
            if label in shared:
                label = f"{label} ({_instance_guid(crn)[:8]}…)"
            labelled[label] = value
            crns[label] = crn
        totals = labelled

    if group_by == "date":
        points = sorted(totals.items())
    else:
        points = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    other: float | None = None
    if group_by != "date" and len(points) > MAX_GROUPS:
        points, rest = points[: MAX_GROUPS - 1], points[MAX_GROUPS - 1 :]
        other = sum(value for _, value in rest)
        notes.append(f"{len(rest)} smaller groups summed into 'other'.")

    title = "Usage by day" if group_by == "date" else f"Usage by {group_by}"
    data: dict[str, Any] = {
        "group_by": group_by,
        "unit": "resource_units" if in_ru else "seconds",
        "rows": [
            {"label": label, "value": value, **({"crn": crns[label]} if label in crns else {})}
            for label, value in points
        ],
    }
    if other is not None:
        data["other"] = other
    if not points:
        return Built(None, title, data, [*notes, "No usage in this interval."])
    labels = [label for label, _ in points] + (["other"] if other is not None else [])
    values = [value for _, value in points] + ([other] if other is not None else [])
    spec = Bars(
        title,
        group_by,
        "RU" if in_ru else "seconds",
        labels,
        values,
        horizontal=group_by != "date",
    )
    return Built(spec, title, data, notes)


async def _usage(
    ctx: PlotContext,
    *,
    group_by: str,
    account_id: str | None,
    interval_start: str | None,
    interval_end: str | None,
    backend: list[str] | None,
    instance: list[str] | None,
    user_id: list[str] | None,
    simulators: bool | None,
    plan: list[str] | None,
    subscription_id: list[str] | None,
) -> Built:
    if group_by not in _USAGE_GROUP_BY:
        raise PlotError(
            "invalid_parameter",
            f"group_by must be one of {list(_USAGE_GROUP_BY)}, got {group_by!r}.",
        )
    filters: dict[str, Any] = {
        "account_id": account_id,
        "instance": instance,
        "interval_start": interval_start,
        "interval_end": interval_end,
        "backend": backend,
        "user_id": user_id,
        "simulators": simulators,
        "plan": plan,
        "subscription_id": subscription_id,
        # The account's instances give the regions to ask; each region reports only its own.
        "instance_directory": ctx.instance_names,
        "account_regions": ctx.account_regions,
        "account_plans": ctx.account_plans,
    }
    clients = (ctx.client, ctx.default_headers, *_credentials(ctx, "usage"))
    if group_by == "date":
        response = await analytics.get_usage_analytics_grouped_by_date(
            *clients, group_by="instance", **filters
        )
    else:
        response = await analytics.get_usage_analytics_grouped(
            *clients, group_by=cast("Any", group_by), **filters
        )
    names: dict[str, str] | None = None
    rows = response.get("data") or []
    if group_by == "instance" and any("instance_name" in row for row in rows):
        names = {row["key"]: row["instance_name"] for row in rows if row.get("instance_name")}
    elif group_by == "instance" and ctx.instance_names is not None and rows:
        try:
            names = await ctx.instance_names(account_id)
        except Exception:  # names are a nicety: fall back to the CRN's instance id
            names = None
    built = usage_chart(response, group_by=group_by, instance_names=names)
    built.notes = [*response.get("notes", []), *built.notes]
    if response.get("failed_regions"):
        built.data["failed_regions"] = response["failed_regions"]
    return built


# ---- backend_properties ------------------------------------------------------------------------

# The per-qubit metrics of the qubits view, with their units.
_QUBIT_METRIC_UNITS = {"t1_us": "µs", "t2_us": "µs", "readout_error": "", "init_error": ""}
_DEFAULT_METRIC = "readout_error"


def _pair(qubits: list[int]) -> str:
    return f"{qubits[0]}-{qubits[1]}"


def _backend_points(
    view: dict[str, Any], metric: str, kind: str
) -> tuple[list[tuple[str, float]], list[str]]:
    """Return ``(label, value)`` for the usable entries, and the labels of the unusable ones."""
    if kind == "coupler":
        points = [
            (_pair(row["qubits"]), float(row["gate_error"]))
            for row in view.get("rows", [])
            if row.get("gate_error") is not None
        ]
        return points, [_pair(entry["qubits"]) for entry in view.get("unusable", [])]
    unusable = sorted({entry["qubit"] for entry in view.get("unusable", [])})
    points = []
    for row in view.get("rows", []):
        value = row.get(metric)
        if isinstance(value, dict):  # a single-qubit gate: {gate_error, gate_length_ns}
            value = value.get("gate_error")
        if row["qubit"] not in unusable and value is not None:
            points.append((f"q{row['qubit']}", float(value)))
    return points, [f"q{qubit}" for qubit in unusable]


def backend_properties_chart(
    view: dict[str, Any], *, backend_id: str, metric: str, kind: str
) -> Built:
    """Build the calibration chart from a ``qubits`` or ``couplers`` view.

    ``kind`` is ``"qubit"`` (a per-qubit metric), ``"gate"`` (a single-qubit gate's error), or
    ``"coupler"`` (a two-qubit gate's error). Unusable entries are not drawn. Above
    :data:`MAX_BARS` entries, a histogram is drawn instead.
    """
    points, unusable = _backend_points(view, metric, kind)
    unit = _QUBIT_METRIC_UNITS.get(metric, "") if kind == "qubit" else ""
    value_label = metric if kind == "qubit" else f"{metric} gate error"
    if unit:
        value_label += f" ({unit})"
    calibrated_at = view.get("calibrated_at")
    title = f"{backend_id}: {value_label}" + (
        f", calibrated {calibrated_at}" if calibrated_at else ""
    )
    unusable_numbers = [int(label[1:]) for label in unusable if label[:1] == "q"]
    listed = (
        _ranges(unusable_numbers, "q")
        if len(unusable_numbers) == len(unusable)
        else ", ".join(unusable)
    )
    notes = [f"Unusable in this calibration, not drawn: {listed}."] if unusable else []
    data: dict[str, Any] = {
        "metric": metric,
        "unit": unit,
        "calibrated_at": calibrated_at,
        "unusable": unusable,
    }

    if not points:
        data["rows"] = []
        return Built(None, title, data, [*notes, "No calibrated values for this metric."])
    if len(points) <= MAX_BARS:
        data["rows"] = [{"label": label, "value": value} for label, value in points]
        x_label = "coupler" if kind == "coupler" else "qubit"
        spec = Bars(
            title, x_label, value_label, [label for label, _ in points], [v for _, v in points]
        )
        return Built(spec, title, data, notes)

    counts, edges = np.histogram([value for _, value in points], bins=HISTOGRAM_BINS)
    data["histogram"] = {"bin_edges": edges.tolist(), "counts": counts.tolist()}
    notes.append(
        f"{len(points)} values, so a histogram ({HISTOGRAM_BINS} bins) is drawn instead of one "
        "bar each."
    )
    spec = Bars(
        title,
        value_label,
        "count",
        [f"{edge:.3g}" for edge in edges[:-1]],
        [float(count) for count in counts],
    )
    return Built(spec, title, data, notes)


def _reader(
    ctx: PlotContext, backend_id: str, instance_crn: str | None
) -> Callable[..., Awaitable[Any]]:
    """Return a function that reads one ``get_backend_properties`` view of ``backend_id``."""

    async def read(**view: Any) -> Any:
        return await backends.get_backend_properties(
            ctx.client,
            ctx.policy_client,
            ctx.token_provider,
            id=backend_id,
            instance_crn=instance_crn,
            calibration_cache=ctx.calibration_cache,
            **view,
        )

    return read


async def _metric_kind(read: Callable[..., Awaitable[Any]], backend_id: str, metric: str) -> str:
    """Return ``"qubit"``, ``"gate"`` (single-qubit gate), or ``"coupler"`` (two-qubit gate).

    Raises:
        PlotError: If ``metric`` is not calibrated on this backend.
    """
    if metric in _QUBIT_METRIC_UNITS:
        return "qubit"
    summary = await read(view="summary")
    two_qubit_gates = summary["available_views"]["couplers"]["rows_per_gate"]
    gates = summary["calibration_summary"]["by_gate_type"]
    if metric in two_qubit_gates:
        return "coupler"
    if metric in gates:
        return "gate"
    choices = [*_QUBIT_METRIC_UNITS, *sorted(gates)]
    raise PlotError(
        "invalid_parameter",
        f"metric {metric!r} is not calibrated on {backend_id}. Use one of: {', '.join(choices)}.",
    )


async def _backend_properties(
    ctx: PlotContext, *, backend_id: str | None, metric: str | None, instance_crn: str | None
) -> Built:
    if not backend_id:
        raise PlotError(
            "missing_parameter",
            "chart='backend_properties' needs backend_id. Get one from backend_list.",
        )
    metric = metric or _DEFAULT_METRIC

    read = _reader(ctx, backend_id, instance_crn)

    def chart(view: dict[str, Any], kind: str) -> Built:
        return backend_properties_chart(view, backend_id=backend_id, metric=metric, kind=kind)

    try:
        kind = await _metric_kind(read, backend_id, metric)
        if kind == "coupler":
            return chart(await read(view="couplers", gate=metric), "coupler")
        include = [metric] if kind == "gate" else None
        return chart(await read(view="qubits", include_gates=include), kind)
    except ValueError as error:
        raise PlotError("invalid_parameter", str(error)) from error


# ---- topology ------------------------------------------------------------------------------


def _positions(topology: dict[str, Any], backend_id: str) -> list[tuple[int, int]]:
    count = topology.get("n_qubits") or 0
    coords = topology.get("coords") or []
    valid = (
        isinstance(count, int)
        and not isinstance(count, bool)
        and count >= 1
        and isinstance(coords, list)
        and len(coords) >= count
        and all(_is_coordinate(entry) for entry in coords[:count])
    )
    if not valid:
        raise PlotError(
            "not_plottable",
            f"The configuration of {backend_id} has no qubit coordinates, so its topology can't "
            "be drawn. Use chart='backend_properties' for its calibration.",
        )
    return [(entry[0], entry[1]) for entry in coords[:count]]


def _is_coordinate(entry: Any) -> bool:
    """Return whether ``entry`` is a ``[column, row]`` pair of integers, both at least 1."""
    return (
        isinstance(entry, list | tuple)
        and len(entry) == 2
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 1 for value in entry
        )
    )


def topology_chart(
    topology: dict[str, Any],
    qubits_view: dict[str, Any],
    couplers_view: dict[str, Any],
    *,
    backend_id: str,
    metric: str,
    kind: str,
    layout: list[int] | None = None,
) -> Built:
    """Build the topology chart from a topology (``backends.topology_of``) and two views.

    ``kind`` is ``"qubit"`` (a per-qubit metric) or ``"gate"`` (a single-qubit gate's error).
    ``layout`` highlights those qubits and every coupler between two of them.

    Raises:
        PlotError: ``not_plottable`` if the configuration has no coordinates for every qubit, or
            ``invalid_parameter`` if ``layout`` names a qubit the backend does not have.
    """
    positions = _positions(topology, backend_id)
    count = len(positions)
    couplers = [
        (int(a), int(b)) for a, b in topology.get("couplers", []) if 0 <= int(a) < int(b) < count
    ]
    layout_qubits = frozenset(layout or [])
    if outside := sorted(q for q in layout_qubits if not 0 <= q < count):
        raise PlotError(
            "invalid_parameter",
            f"layout has qubits that {backend_id} does not have (it has 0 to {count - 1}): "
            f"{outside}.",
        )
    layout_couplers = frozenset(
        pair for pair in couplers if pair[0] in layout_qubits and pair[1] in layout_qubits
    )
    unusable_qubits = frozenset(
        entry["qubit"] for entry in qubits_view.get("unusable", []) if 0 <= entry["qubit"] < count
    )
    qubit_values: list[float | None] = [None] * count
    for row in qubits_view.get("rows", []):
        value = row.get(metric)
        if isinstance(value, dict):  # a single-qubit gate: {gate_error, gate_length_ns}
            value = value.get("gate_error")
        qubit = row["qubit"]
        if 0 <= qubit < count and qubit not in unusable_qubits and value is not None:
            qubit_values[qubit] = float(value)

    in_topology = set(couplers)
    unusable_couplers = frozenset(
        pair
        for entry in couplers_view.get("unusable", [])
        if (pair := (min(entry["qubits"]), max(entry["qubits"]))) in in_topology
    )
    by_pair = {
        (min(row["qubits"]), max(row["qubits"])): float(row["gate_error"])
        for row in couplers_view.get("rows", [])
        if row.get("gate_error") is not None
    }
    coupler_values = [None if pair in unusable_couplers else by_pair.get(pair) for pair in couplers]

    gate = couplers_view.get("gate")
    unit = _QUBIT_METRIC_UNITS.get(metric, "") if kind == "qubit" else ""
    qubit_label = (metric if kind == "qubit" else f"{metric} gate error") + (
        f" ({unit})" if unit else ""
    )
    coupler_label = f"{gate} gate error"
    calibrated_at = qubits_view.get("calibrated_at")
    title = f"{backend_id}: qubits {qubit_label}, couplers {coupler_label}" + (
        f", calibrated {calibrated_at}" if calibrated_at else ""
    )
    spec = Topology(
        title,
        positions,
        couplers,
        qubit_values,
        coupler_values,
        unusable_qubits,
        unusable_couplers,
        qubit_label,
        coupler_label,
        highlight_qubits=layout_qubits,
        highlight_couplers=layout_couplers,
    )

    notes = []
    if unusable_qubits:
        listed = _ranges(list(unusable_qubits))
        notes.append(f"Unusable qubits in this calibration: {listed}.")
    if unusable_couplers:
        listed = ", ".join(_pair(list(pair)) for pair in sorted(unusable_couplers))
        notes.append(f"Unusable couplers in this calibration: {listed}.")
    off_grid = [pair for pair in couplers if not is_grid_neighbour(positions, pair)]
    if off_grid:
        listed = ", ".join(_pair(list(pair)) for pair in off_grid)
        notes.append(f"Couplers that do not join grid neighbours, not drawn in text: {listed}.")
    data = {
        "metric": metric,
        "gate": gate,
        "calibrated_at": calibrated_at,
        "qubits": {str(q): v for q, v in enumerate(qubit_values) if v is not None},
        "couplers": {
            _pair(list(pair)): value
            for pair, value in zip(couplers, coupler_values, strict=True)
            if value is not None
        },
        "unusable_qubits": sorted(unusable_qubits),
        "unusable_couplers": [_pair(list(pair)) for pair in sorted(unusable_couplers)],
    }
    if layout:
        data["layout"] = {
            "qubits": list(layout),
            "couplers": [_pair(list(pair)) for pair in sorted(layout_couplers)],
        }
        if bad := sorted(layout_qubits & unusable_qubits):
            notes.append(f"The layout has qubits that are unusable in this calibration: {bad}.")
        if bad_links := sorted(layout_couplers & unusable_couplers):
            listed = ", ".join(_pair(list(pair)) for pair in bad_links)
            notes.append(
                f"The layout has couplers that are unusable in this calibration: {listed}."
            )
        if len(layout_qubits) > 1 and not layout_couplers:
            notes.append("No two qubits of the layout are coupled.")
    return Built(spec, title, data, notes)


async def _topology(
    ctx: PlotContext,
    *,
    backend_id: str | None,
    metric: str | None,
    gate: str | None,
    instance_crn: str | None,
    layout: list[int] | None = None,
) -> Built:
    if not backend_id:
        raise PlotError(
            "missing_parameter", "chart='topology' needs backend_id. Get one from backend_list."
        )
    if layout is not None and len(set(layout)) != len(layout):
        raise PlotError("invalid_parameter", "layout must not list a qubit twice.")
    metric = metric or _DEFAULT_METRIC
    configuration = await backends.get_backend_configuration(
        ctx.client,
        ctx.policy_client,
        ctx.token_provider,
        id=backend_id,
        view="full",
        instance_crn=instance_crn,
        calibration_cache=ctx.calibration_cache,
    )
    topology = backends.topology_of(configuration)
    _positions(topology, backend_id)  # fail before reading the calibration
    read = _reader(ctx, backend_id, instance_crn)
    try:
        kind = await _metric_kind(read, backend_id, metric)
        if kind == "coupler":
            raise PlotError(
                "invalid_parameter",
                f"metric {metric!r} is a two-qubit gate. For chart='topology', metric colours "
                f"the qubits; pass gate={metric!r} to colour the couplers.",
            )
        qubits_view = await read(view="qubits", include_gates=[metric] if kind == "gate" else None)
        couplers_view = await read(view="couplers", gate=gate)
    except ValueError as error:
        raise PlotError("invalid_parameter", str(error)) from error
    return topology_chart(
        topology,
        qubits_view,
        couplers_view,
        backend_id=backend_id,
        metric=metric,
        kind=kind,
        layout=layout,
    )


# ---- plot ------------------------------------------------------------------------------------

_BUILDERS: dict[str, Callable[..., Awaitable[Built]]] = {
    "job_results": _job_results,
    "usage": _usage,
    "backend_properties": _backend_properties,
    "topology": _topology,
}


# Sent with every text chart. Agents tend to read the chart for its numbers and answer with a
# table, but the user does not see tool results, so the chart never reaches them.
DISPLAY_HINT = (
    "The user cannot see this tool result. Show them the chart: copy text unchanged into your "
    "reply, inside a code block, then explain it. Do not replace it with a table."
)


def _fit_text(spec: Bars | Panels, width: int, height: int) -> tuple[int, int, list[str]]:
    """Grow a text bar chart to the size it needs to draw every bar, with a note for each side.

    A horizontal bar needs a line and a vertical bar a column, so that no bar hides another.
    """
    fit_width, fit_height = text_size(spec, width, height)
    notes = []
    if fit_width > width:
        notes.append(
            f"width {width} is too narrow to give each bar its own column, so {fit_width} was used."
        )
    if fit_height > height:
        notes.append(
            f"height {height} is too short to give each bar its own line, so {fit_height} was used."
            if isinstance(spec, Bars)
            else f"height {height} is too short for {len(spec.charts)} panels, so {fit_height} "
            "was used."
        )
    return fit_width, fit_height, notes


def _chart_size(
    chart: str, format: str, width: int | None, height: int | None, built: Built
) -> tuple[int, int, list[str]]:
    """The size to render at, and notes.

    A topology's default PNG height follows its grid. A text bar chart grows to fit its bars.
    """
    if chart != "topology":
        chart_width, chart_height, notes = _clamp(format, width, height)
        if format == "text" and isinstance(built.spec, Bars | Panels):
            chart_width, chart_height, fit_notes = _fit_text(built.spec, chart_width, chart_height)
            notes.extend(fit_notes)
        return chart_width, chart_height, notes
    if format == "text":
        notes = (
            ["width and height do not apply to a text topology; its size follows the device grid."]
            if width is not None or height is not None
            else []
        )
        return 0, 0, notes  # the grid sets the size
    if width is None and height is None and isinstance(built.spec, Topology):
        width, height = _SIZES["png"]["width"][0], topology_png_height(built.spec)
    else:
        width, height = _square_size(width, height)
    return _clamp(format, width, height)


_BACKEND_CHARTS = frozenset({"backend_properties", "topology"})


async def plot(
    ctx: PlotContext,
    *,
    chart: str,
    format: str = "text",  # matches the tool parameter name (shadows the builtin)
    width: int | None = None,
    height: int | None = None,
    **params: Any,
) -> PlotOutput:
    """Fetch the data for ``chart``, build it, and render it.

    ``params`` are the chart parameters (see ``_DEFAULTS``). A parameter of another chart is an
    error unless it is left at its default.

    Raises:
        PlotError: On a parameter problem, data that can't be charted, or a missing PNG extra.
        ApiError: If fetching the data fails.
    """
    if chart not in _BUILDERS:
        raise PlotError(
            "invalid_parameter", f"chart must be one of {list(_BUILDERS)}, got {chart!r}."
        )
    if format not in _SIZES:
        raise PlotError("invalid_parameter", f"format must be 'text' or 'png', got {format!r}.")
    _check_params(chart, params, public=ctx.policy_client is None or ctx.token_provider is None)
    if format == "png" and not png_available():
        raise PlotError(
            "png_unavailable",
            'format="png" needs matplotlib. Install the png extra in the environment the server '
            'runs in, for example pip install "qiskit-ibm-runtime-mcp-server[png]" or uvx --from '
            '"qiskit-ibm-runtime-mcp-server[png]" qiskit-ibm-runtime-mcp-server. '
            'Or use format="text".',
        )
    arguments = {name: params.get(name, _DEFAULTS[name]) for name in _CHART_PARAMS[chart]}
    picked = None
    if chart in _BACKEND_CHARTS and arguments.get("backend_id") and ctx.backend_instance:
        picked = await ctx.backend_instance(arguments["backend_id"], arguments["instance_crn"])
        if picked is not None:
            arguments["instance_crn"] = picked["instance_crn"]
    built = await _BUILDERS[chart](ctx, **arguments)
    if picked is not None:
        built.notes.insert(0, picked["instance_note"])
    chart_width, chart_height, size_notes = _chart_size(chart, format, width, height, built)
    structured: dict[str, Any] = {
        "chart": chart,
        "format": format,
        "title": built.title,
        "data": _rounded(built.data),
        "notes": [*built.notes, *size_notes],
    }
    if picked is not None:
        structured["instance_crn"] = picked["instance_crn"]
    if built.spec is None:
        return PlotOutput(structured)
    if format == "text" and isinstance(built.spec, Topology):
        text_width, text_lines = topology_text_size(built.spec)
        max_width, max_lines = _SIZES["text"]["width"][2], _SIZES["text"]["height"][2]
        if text_width > max_width or text_lines > max_lines:
            raise PlotError(
                "not_plottable",
                f"The text topology of this device would be {text_width} x {text_lines} "
                f"characters, over {max_width} x {max_lines}. Use format='png'.",
            )
    try:
        if format == "text":
            text = render_text(built.spec, chart_width, chart_height)
            return PlotOutput({**structured, "text": text, "display": DISPLAY_HINT}, text=text)
        png = await asyncio.to_thread(render_png, built.spec, chart_width, chart_height)
        return PlotOutput(structured, png=png)
    except Exception as error:  # a drawing bug must not lose the numbers the caller asked for
        return PlotOutput(
            {
                "error": "render_failed",
                "message": f"Drawing the chart failed: {error}. data has the numbers.",
                **structured,
            }
        )
