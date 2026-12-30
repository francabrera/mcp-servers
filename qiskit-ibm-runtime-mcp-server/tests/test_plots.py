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
"""Tests for domains/plots.py: parameter checks, the chart builders, and rendering."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from qiskit_ibm_runtime_mcp_server.charts.spec import Bars, Panels, Topology, shorten
from qiskit_ibm_runtime_mcp_server.charts.text import _format_value
from qiskit_ibm_runtime_mcp_server.domains import analytics, backends, jobs, plots
from qiskit_ibm_runtime_mcp_server.domains.decode_job_results import decode_job_results
from qiskit_ibm_runtime_mcp_server.domains.plots import (
    PlotContext,
    PlotError,
    _positions,
    backend_properties_chart,
    job_results_chart,
    topology_chart,
    usage_chart,
)


_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def ctx() -> PlotContext:
    return PlotContext(
        client=MagicMock(),
        default_headers={},
        policy_client=MagicMock(),
        token_provider=MagicMock(),
    )


def _sampler(registers: dict[str, dict[str, int]], pubs: int = 1) -> dict[str, Any]:
    data = {
        name: {"num_shots": sum(counts.values()), "num_bits": 2, "counts": counts}
        for name, counts in registers.items()
    }
    return {"decoded": {"type": "primitive_result", "pubs": [{"data": data}] * pubs}}


class TestJobResultsChart:
    def test_one_register_is_one_bar_chart_sorted_by_count(self) -> None:
        built = job_results_chart(
            _sampler({"c": {"01": 5, "00": 500, "11": 480}}), job_id="j1", pub_index=0, top=20
        )

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["00", "11", "01"]
        assert built.spec.values == [500.0, 480.0, 5.0]
        assert built.title == "Job j1, pub 0: counts"
        assert built.data == {
            "pub_index": 0,
            "registers": {"c": {"num_shots": 985, "counts": {"00": 500, "11": 480, "01": 5}}},
        }
        assert built.notes == []

    def test_less_frequent_bitstrings_are_summed_into_other(self) -> None:
        built = job_results_chart(
            _sampler({"c": {"00": 50, "01": 30, "10": 15, "11": 5}}),
            job_id="j",
            pub_index=0,
            top=2,
        )

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["00", "01", "other"]
        assert built.spec.values == [50.0, 30.0, 20.0]
        assert built.data["registers"]["c"]["other"] == 20
        assert built.notes == ["c: 2 less frequent bitstrings summed into 'other'."]

    def test_several_registers_are_panels_and_extra_registers_are_noted(self) -> None:
        registers = {f"r{i}": {"0": 1} for i in range(5)}

        built = job_results_chart(_sampler(registers), job_id="j", pub_index=0, top=20)

        assert isinstance(built.spec, Panels)
        assert [chart.title for chart in built.spec.charts] == ["r0", "r1", "r2", "r3"]
        assert "Left out: r4." in built.notes[0]

    def test_estimator_values_get_error_bars_and_index_labels(self) -> None:
        result = {
            "decoded": {
                "type": "primitive_result",
                "pubs": [{"data": {"evs": [[0.5, -0.25]], "stds": [[0.1, 0.2]]}}],
            }
        }

        built = job_results_chart(result, job_id="j", pub_index=0, top=20)

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["(0, 0)", "(0, 1)"]
        assert built.spec.values == [0.5, -0.25]
        assert built.spec.errors == [0.1, 0.2]
        assert built.data == {
            "pub_index": 0,
            "labels": ["(0, 0)", "(0, 1)"],
            "evs": [0.5, -0.25],
            "stds": [0.1, 0.2],
        }

    def test_one_dimensional_estimator_values_use_plain_index_labels(self) -> None:
        result = {"decoded": {"type": "primitive_result", "pubs": [{"data": {"evs": [1.0, 2.0]}}]}}

        built = job_results_chart(result, job_id="j", pub_index=0, top=20)

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["0", "1"]
        assert built.spec.errors == [0.0, 0.0]

    def test_more_than_max_bars_estimator_values_are_cut(self) -> None:
        result = {
            "decoded": {
                "type": "primitive_result",
                "pubs": [{"data": {"evs": [0.1] * 200}}],
            }
        }

        built = job_results_chart(result, job_id="j", pub_index=0, top=20)

        assert isinstance(built.spec, Bars)
        assert len(built.spec.values) == 150
        assert built.notes == ["Only the first 150 of 200 values are drawn."]

    def test_an_empty_pub_has_no_chart_and_a_note(self) -> None:
        built = job_results_chart(_sampler({"c": {}}), job_id="j", pub_index=0, top=20)

        assert built.spec is None
        assert built.notes == ["No shots in this pub."]

    def test_the_legacy_sampler_fixture_keeps_every_shot(self) -> None:
        outcome = decode_job_results(
            (_FIXTURES / "sampler_v2_pre_schema_versioned_raw_result.json").read_text()
        )

        built = job_results_chart({"decoded": outcome.decoded}, job_id="j", pub_index=0, top=20)

        register = built.data["registers"]["c"]
        assert len(register["counts"]) == 20
        assert sum(register["counts"].values()) + register["other"] == register["num_shots"]

    def test_an_executor_v2_0_fixture_with_no_semantic_role_is_plottable(self) -> None:
        outcome = decode_job_results(
            (_FIXTURES / "sampler_v2_executor_v2_0_no_semantic_role_raw_result.json").read_text()
        )

        built = job_results_chart({"decoded": outcome.decoded}, job_id="j", pub_index=0, top=20)

        assert built.spec is not None
        assert built.data["registers"]["c"]["counts"] == {
            "0011": 537,
            "0010": 447,
            "0001": 25,
            "0000": 15,
        }

    def test_executor_items_with_classified_counts_are_charted_per_item(self) -> None:
        decoded = {
            "type": "quantum_program_result",
            "items": [
                {"meas": {"shape": [1, 3, 2], "dtype": "bool", "counts": {"01": 2, "11": 1}}},
                {
                    "meas": {"shape": [4, 2], "dtype": "bool", "counts": {"10": 4}},
                    "iq": {"shape": [4, 2], "dtype": "complex128"},
                },
            ],
        }

        built = job_results_chart({"decoded": decoded}, job_id="j", pub_index=1, top=20)

        assert built.spec is not None
        assert built.title == "Job j, item 1: counts"
        assert built.data["registers"] == {"meas": {"num_shots": None, "counts": {"10": 4}}}

    def test_executor_item_index_out_of_range(self) -> None:
        decoded = {"type": "quantum_program_result", "items": [{"m": {"counts": {"0": 1}}}]}
        with pytest.raises(PlotError) as error:
            job_results_chart({"decoded": decoded}, job_id="j", pub_index=3, top=20)
        assert error.value.code == "invalid_parameter"
        assert "1 items" in error.value.message

    @pytest.mark.parametrize(
        ("result", "reason"),
        [
            ({"decoded": None, "decode_error": "decode failed: boom"}, "decode failed: boom"),
            (
                {
                    "decoded": {
                        "type": "quantum_program_result",
                        "items": [{"iq": {"shape": [10, 2], "dtype": "complex128"}}],
                    }
                },
                "no classified counts",
            ),
            ({"decoded": {"type": "primitive_result", "pubs": [{"data": {"x": [1]}}]}}, "neither"),
        ],
        ids=["decode-error", "tensors-only", "no-counts-or-evs"],
    )
    def test_results_without_counts_or_evs_are_not_plottable(
        self, result: dict[str, Any], reason: str
    ) -> None:
        with pytest.raises(PlotError) as error:
            job_results_chart(result, job_id="j", pub_index=0, top=20)

        assert error.value.code == "not_plottable"
        assert reason in error.value.message
        assert "job_get_results" in error.value.message

    def test_pub_index_out_of_range(self) -> None:
        with pytest.raises(PlotError) as error:
            job_results_chart(_sampler({"c": {"0": 1}}, pubs=2), job_id="j", pub_index=2, top=20)

        assert error.value.code == "invalid_parameter"
        assert "has 2 pubs" in error.value.message

    def test_job_without_pubs_is_not_plottable(self) -> None:
        result = {"decoded": {"type": "primitive_result", "pubs": []}}

        with pytest.raises(PlotError) as error:
            job_results_chart(result, job_id="j9", pub_index=0, top=20)

        assert error.value.code == "not_plottable"
        assert "no pubs to plot" in error.value.message
        assert "-1" not in error.value.message

    def test_top_above_the_bar_limit_is_clamped_with_a_note(self) -> None:
        counts = {format(i, "012b"): 1000 - i for i in range(400)}

        built = job_results_chart(_sampler({"c": counts}), job_id="j", pub_index=0, top=500)

        assert isinstance(built.spec, Bars)
        assert len(built.spec.labels) == 150
        assert built.spec.labels[-1] == "other"
        assert "top=500 is above the maximum 149; used 149." in built.notes

    def test_non_finite_floats_become_null_in_data(self) -> None:
        rounded = plots._rounded({"a": [float("nan"), float("inf"), 1.23456789]})

        assert rounded == {"a": [None, None, 1.23457]}
        assert "NaN" not in json.dumps(rounded)


class TestPlot:
    @pytest.fixture
    def results(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        mock = AsyncMock(return_value=_sampler({"c": {"00": 500, "11": 480}}))
        monkeypatch.setattr(jobs, "get_job_results", mock)
        return mock

    async def test_text_chart_returns_the_chart_and_the_numbers(
        self, ctx: PlotContext, results: AsyncMock
    ) -> None:
        output = await plots.plot(ctx, chart="job_results", job_id="j1", instance_crn="crn:x")

        results.assert_awaited_once_with(
            ctx.client,
            ctx.policy_client,
            ctx.token_provider,
            id="j1",
            instance_crn="crn:x",
            bounded=False,  # plot ranks every count itself; its own answer is small
        )
        assert output.png is None
        assert output.text is not None
        assert output.structured["text"] == output.text
        assert output.structured["display"] == plots.DISPLAY_HINT
        assert len(output.text.splitlines()) == 25
        assert output.structured["chart"] == "job_results"
        assert output.structured["format"] == "text"
        assert output.structured["data"]["registers"]["c"]["counts"] == {"00": 500, "11": 480}

    async def test_sizes_are_clamped_with_a_note(
        self, ctx: PlotContext, results: AsyncMock
    ) -> None:
        output = await plots.plot(ctx, chart="job_results", job_id="j", width=500, height=5)

        assert output.text is not None
        assert len(output.text.splitlines()) == 10
        assert output.structured["notes"] == [
            "width 500 is outside 40 to 200 for format='text', so 200 was used.",
            "height 5 is outside 10 to 60 for format='text', so 10 was used.",
        ]

    async def test_parameters_of_another_chart_are_rejected(
        self, ctx: PlotContext, results: AsyncMock
    ) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="job_results", job_id="j", group_by="backend")

        assert error.value.code == "invalid_parameter"
        assert "group_by does not apply to chart='job_results'" in error.value.message
        results.assert_not_awaited()

    async def test_parameters_left_at_their_default_are_accepted(
        self, ctx: PlotContext, results: AsyncMock
    ) -> None:
        output = await plots.plot(
            ctx, chart="job_results", job_id="j", group_by="date", simulators=True, metric=None
        )

        assert output.text is not None

    async def test_missing_job_id(self, ctx: PlotContext, results: AsyncMock) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="job_results")

        assert error.value.code == "missing_parameter"
        assert "session_get" in error.value.message

    async def test_png_without_matplotlib_fails_before_fetching(
        self, ctx: PlotContext, results: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(plots, "png_available", lambda: False)

        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="job_results", job_id="j", format="png")

        assert error.value.code == "png_unavailable"
        assert "png extra" in error.value.message
        assert "uvx --from" in error.value.message
        results.assert_not_awaited()

    async def test_png_chart_returns_png_bytes(self, ctx: PlotContext, results: AsyncMock) -> None:
        pytest.importorskip("matplotlib")

        output = await plots.plot(ctx, chart="job_results", job_id="j", format="png")

        assert output.png is not None
        assert output.png[:8] == b"\x89PNG\r\n\x1a\n"
        assert output.text is None
        assert "text" not in output.structured
        assert "display" not in output.structured

    async def test_a_render_failure_still_returns_the_numbers(
        self, ctx: PlotContext, results: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*_: object) -> str:
            raise RuntimeError("plotext exploded")

        monkeypatch.setattr(plots, "render_text", broken)

        output = await plots.plot(ctx, chart="job_results", job_id="j")

        assert output.structured["error"] == "render_failed"
        assert "plotext exploded" in output.structured["message"]
        assert output.structured["data"]["registers"]["c"]["counts"] == {"00": 500, "11": 480}

    async def test_floats_in_data_are_rounded(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = {
            "decoded": {"type": "primitive_result", "pubs": [{"data": {"evs": [0.123456789]}}]}
        }
        monkeypatch.setattr(jobs, "get_job_results", AsyncMock(return_value=result))

        output = await plots.plot(ctx, chart="job_results", job_id="j")

        assert output.structured["data"]["evs"] == [0.123457]


def _usage_row(
    label_key: str, label: str, ru: float | None = None, ms: float = 0.0
) -> dict[str, Any]:
    totals: dict[str, Any] = {"usage_ms": ms}
    if ru is not None:
        totals["usage_ru"] = ru
    return {label_key: label, "totals": totals}


_DELETED_CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:deleted-instance::"


class TestUsageChart:
    def test_by_backend_explains_the_unknown_backend(self) -> None:
        response = {
            "data": [
                _usage_row("key", "ibm_a", ru=2.0),
                _usage_row("key", "unknown", ru=1.0),
            ]
        }

        built = usage_chart(response, group_by="backend")
        plain = usage_chart({"data": [_usage_row("key", "ibm_a", ru=2.0)]}, group_by="backend")

        assert any("'unknown'" in note and "IBM Quantum Functions" in note for note in built.notes)
        assert plain.notes == []

    def test_by_date_sums_the_instances_of_each_day_in_date_order(self) -> None:
        response = {
            "data": [
                _usage_row("interval_start", "2026-11-02T00:00:00Z", ru=1.5),
                _usage_row("interval_start", "2026-11-01T00:00:00Z", ru=2.0),
                _usage_row("interval_start", "2026-11-02T00:00:00Z", ru=0.5),
            ]
        }

        built = usage_chart(response, group_by="date")

        assert isinstance(built.spec, Bars)
        assert built.spec.horizontal is False
        assert built.spec.labels == ["2026-11-01", "2026-11-02"]
        assert built.spec.values == [2.0, 2.0]
        assert built.title == "Usage by day"
        assert built.data == {
            "group_by": "date",
            "unit": "resource_units",
            "rows": [
                {"label": "2026-11-01", "value": 2.0},
                {"label": "2026-11-02", "value": 2.0},
            ],
        }
        assert built.notes == []

    def test_by_group_is_horizontal_largest_first_and_keeps_deleted_instances(self) -> None:
        response = {
            "data": [
                _usage_row("key", "crn:live", ru=1.0),
                _usage_row("key", _DELETED_CRN, ru=9.0),
            ]
        }

        built = usage_chart(response, group_by="instance")

        assert isinstance(built.spec, Bars)
        assert built.spec.horizontal is True
        assert built.spec.labels == ["deleted-instance", "crn:live"]
        assert built.data["rows"][0] == {
            "label": "deleted-instance",
            "value": 9.0,
            "crn": _DELETED_CRN,
        }

    def test_instances_are_labelled_by_name_or_by_the_crn_instance_id(self) -> None:
        prefix = "crn:v1:bluemix:public:quantum-computing:us-east:a/0123456789abcdef:"
        named = f"{prefix}f479b630-5a7c-4e8e-9d11-aaaaaaaaaaaa::"
        unnamed = f"{prefix}8a1c2d3e-5a7c-4e8e-9d11-bbbbbbbbbbbb::"
        response = {
            "data": [
                _usage_row("key", named, ru=1.0),
                _usage_row("key", unnamed, ru=2.0),
            ]
        }

        built = usage_chart(response, group_by="instance", instance_names={named: "my-instance"})

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["8a1c2d3e-5a7c-4e8e-9d11-bbbbbbbbbbbb", "my-instance"]
        assert built.data["rows"] == [
            {"label": "8a1c2d3e-5a7c-4e8e-9d11-bbbbbbbbbbbb", "value": 2.0, "crn": unnamed},
            {"label": "my-instance", "value": 1.0, "crn": named},
        ]
        # The CRNs share a long prefix; the shortened labels must still differ.
        assert len({shorten(label) for label in built.spec.labels}) == 2

    def test_same_named_instances_keep_separate_bars_labelled_by_id(self) -> None:
        east = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:aaaaaaaa-1111-2222-3333-444444444444::"
        west = "crn:v1:bluemix:public:quantum-computing:eu-de:a/1:bbbbbbbb-1111-2222-3333-444444444444::"
        response = {"data": [_usage_row("key", east, ru=1.0), _usage_row("key", west, ru=2.0)]}

        built = usage_chart(
            response, group_by="instance", instance_names={east: "open", west: "open"}
        )

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["open (bbbbbbbb…)", "open (aaaaaaaa…)"]
        assert built.spec.values == [2.0, 1.0]
        assert {row["crn"] for row in built.data["rows"]} == {east, west}

    def test_more_than_max_groups_sums_the_rest_into_other(self) -> None:
        response = {"data": [_usage_row("key", f"b{i:02d}", ru=float(100 - i)) for i in range(35)]}

        built = usage_chart(response, group_by="backend")

        assert isinstance(built.spec, Bars)
        assert len(built.spec.labels) == 30
        assert built.spec.labels[-1] == "other"
        assert built.data["other"] == sum(float(100 - i) for i in range(29, 35))
        assert built.notes == ["6 smaller groups summed into 'other'."]

    def test_without_resource_units_usage_is_in_seconds(self) -> None:
        built = usage_chart({"data": [_usage_row("key", "ibm_x", ms=2500.0)]}, group_by="backend")

        assert built.data["unit"] == "seconds"
        assert built.data["rows"] == [{"label": "ibm_x", "value": 2.5}]
        assert built.notes == ["The response has no resource units, so usage is in seconds."]
        assert isinstance(built.spec, Bars)
        assert built.spec.y_label == "seconds"

    def test_no_usage_has_no_chart_and_a_note(self) -> None:
        built = usage_chart({"data": []}, group_by="date")

        assert built.spec is None
        assert built.data["rows"] == []
        assert built.notes == ["No usage in this interval."]


class TestPlotUsage:
    async def test_date_uses_the_by_date_endpoint_with_the_filters(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        by_date = AsyncMock(return_value={"data": []})
        grouped = AsyncMock()
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped_by_date", by_date)
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped", grouped)

        await plots.plot(ctx, chart="usage", user_id=["u1"], interval_start="2026-11-01")

        by_date.assert_awaited_once_with(
            ctx.client,
            ctx.default_headers,
            ctx.policy_client,
            ctx.token_provider,
            group_by="instance",
            account_id=None,
            instance=None,
            interval_start="2026-11-01",
            interval_end=None,
            backend=None,
            user_id=["u1"],
            simulators=True,
            plan=None,
            subscription_id=None,
            instance_directory=ctx.instance_names,
            account_regions=ctx.account_regions,
            account_plans=ctx.account_plans,
        )
        grouped.assert_not_awaited()

    async def test_the_analytics_notes_become_chart_notes(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        grouped = AsyncMock(
            return_value={
                "data": [_usage_row("key", "ibm_x", ru=1.0)],
                "notes": ["Usage from eu-de is missing: see failed_regions."],
                "failed_regions": [{"region": "eu-de", "error": {"message": "500"}}],
            }
        )
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped", grouped)

        output = await plots.plot(ctx, chart="usage", group_by="backend")

        assert "Usage from eu-de is missing: see failed_regions." in output.structured["notes"]
        assert output.structured["data"]["failed_regions"] == [
            {"region": "eu-de", "error": {"message": "500"}}
        ]

    async def test_more_backends_than_lines_raise_the_height_and_draw_every_bar(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A live run: 17 backends at height 15 drew an axis ending at 84.7 and bars under the
        # wrong labels.
        values = [1280.93, 900.0, 700.0, 500.0, 400.0, 300.0, 200.0, 150.0, 100.0]
        values += [80.0, 60.0, 40.0, 30.0, 20.0, 10.6, 5.0, 1.0]
        rows = [_usage_row("key", f"ibm_b{i:02d}", ru=v) for i, v in enumerate(values)]
        monkeypatch.setattr(
            analytics, "get_usage_analytics_grouped", AsyncMock(return_value={"data": rows})
        )

        output = await plots.plot(ctx, chart="usage", group_by="backend", width=80, height=15)

        assert output.text is not None
        lines = output.text.splitlines()
        assert len(lines) == 17 + 5
        assert (
            "height 15 is too short to give each bar its own line, so 22 was used."
            in (output.structured["notes"])
        )
        drawn = [row["label"] for row in output.structured["data"]["rows"]]
        assert drawn == [f"ibm_b{i:02d}" for i in range(17)]
        for label, value in zip(drawn, values, strict=True):
            line = next(line for line in lines if line.lstrip().startswith(label + "┤"))
            assert re.search(rf"█ {re.escape(_format_value(value))}\b", line), label
        ticks = [float(t) for t in re.findall(r"\d+(?:\.\d+)?", lines[-2])]
        assert max(ticks) >= 1280.93

    async def test_instance_names_on_the_rows_are_used_without_another_lookup(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:eu-de:a/0123:abcd-guid::"
        row = {**_usage_row("key", crn, ru=1.0), "instance_name": "eu-instance"}
        grouped = AsyncMock(return_value={"data": [row]})
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped", grouped)
        names = AsyncMock(return_value={})

        output = await plots.plot(
            replace(ctx, instance_names=names), chart="usage", group_by="instance"
        )

        assert output.structured["data"]["rows"][0]["label"] == "eu-instance"
        names.assert_not_awaited()
        assert grouped.await_args is not None
        assert grouped.await_args.kwargs["instance_directory"] is names

    async def test_other_group_by_uses_the_grouped_endpoint(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        grouped = AsyncMock(return_value={"data": [_usage_row("key", "ibm_x", ru=1.0)]})
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped", grouped)

        output = await plots.plot(ctx, chart="usage", group_by="backend")

        assert grouped.await_args is not None
        assert grouped.await_args.kwargs["group_by"] == "backend"
        assert output.structured["data"]["rows"] == [{"label": "ibm_x", "value": 1.0}]
        assert output.text is not None

    async def test_instance_names_get_the_charts_account_and_skip_empty_data(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/0123:abcd-guid::"
        names = AsyncMock(return_value={crn: "my-instance"})
        grouped = AsyncMock(return_value={"data": [_usage_row("key", crn, ru=1.0)]})
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped", grouped)

        await plots.plot(
            replace(ctx, instance_names=names), chart="usage", group_by="instance", account_id="acc"
        )
        names.assert_awaited_once_with("acc")

        names.reset_mock()
        grouped.return_value = {"data": []}
        await plots.plot(replace(ctx, instance_names=names), chart="usage", group_by="instance")
        names.assert_not_awaited()

    async def test_instance_names_come_from_the_context_and_fall_back_on_failure(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/0123:abcd-guid::"
        grouped = AsyncMock(return_value={"data": [_usage_row("key", crn, ru=1.0)]})
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped", grouped)

        named = await plots.plot(
            replace(ctx, instance_names=AsyncMock(return_value={crn: "my-instance"})),
            chart="usage",
            group_by="instance",
        )
        failing = await plots.plot(
            replace(ctx, instance_names=AsyncMock(side_effect=RuntimeError("boom"))),
            chart="usage",
            group_by="instance",
        )

        assert named.structured["data"]["rows"][0]["label"] == "my-instance"
        assert failing.structured["data"]["rows"][0]["label"] == "abcd-guid"
        assert failing.structured["data"]["rows"][0]["crn"] == crn

    async def test_unknown_group_by(self, ctx: PlotContext) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="usage", group_by="subscription_id")

        assert error.value.code == "invalid_parameter"
        assert "group_by must be one of" in error.value.message

    async def test_job_id_is_rejected_for_usage(self, ctx: PlotContext) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="usage", job_id="j")

        assert error.value.code == "invalid_parameter"

    async def test_plan_and_subscription_id_reach_the_analytics_call(
        self, ctx: PlotContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        by_date = AsyncMock(return_value={"data": []})
        grouped = AsyncMock(return_value={"data": []})
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped_by_date", by_date)
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped", grouped)

        await plots.plot(ctx, chart="usage", plan=["premium"], subscription_id=["s1"])
        await plots.plot(ctx, chart="usage", group_by="backend", plan=["open"])

        assert by_date.await_args is not None
        assert by_date.await_args.kwargs["plan"] == ["premium"]
        assert by_date.await_args.kwargs["subscription_id"] == ["s1"]
        assert grouped.await_args is not None
        assert grouped.await_args.kwargs["plan"] == ["open"]
        assert grouped.await_args.kwargs["subscription_id"] is None

    async def test_the_account_config_reaches_the_analytics_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """So an Open plan with a fixed period charts that period, as analytics does."""
        account_plans = AsyncMock(return_value=[])
        ctx = PlotContext(
            client=MagicMock(),
            default_headers={},
            policy_client=MagicMock(),
            token_provider=MagicMock(),
            account_plans=account_plans,
        )
        by_date = AsyncMock(return_value={"data": []})
        monkeypatch.setattr(analytics, "get_usage_analytics_grouped_by_date", by_date)

        await plots.plot(ctx, chart="usage", plan=["open"])

        assert by_date.await_args is not None
        assert by_date.await_args.kwargs["account_plans"] is account_plans

    async def test_a_layout_with_a_repeated_qubit_is_refused(self, ctx: PlotContext) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="topology", backend_id="ibm_x", layout=[1, 2, 1])

        assert error.value.code == "invalid_parameter"

    @pytest.mark.parametrize("chart", ["job_results", "usage", "backend_properties"])
    async def test_layout_is_rejected_for_other_charts(self, ctx: PlotContext, chart: str) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart=chart, layout=[1, 2])

        assert error.value.code == "invalid_parameter"

    @pytest.mark.parametrize("chart", ["job_results", "backend_properties", "topology"])
    async def test_plan_and_subscription_id_are_rejected_for_other_charts(
        self, ctx: PlotContext, chart: str
    ) -> None:
        for name in ("plan", "subscription_id"):
            with pytest.raises(PlotError) as error:
                await plots.plot(ctx, chart=chart, **{name: ["x"]})

            assert error.value.code == "invalid_parameter"
            assert f"{name} does not apply to chart={chart!r}" in error.value.message


class TestBackendPropertiesChart:
    def test_qubit_metric_draws_usable_qubits_and_notes_unusable_ones(self) -> None:
        view = {
            "rows": [
                {"qubit": 0, "t1_us": 120.0},
                {"qubit": 1, "t1_us": 5.0},
                {"qubit": 2},  # not measured
            ],
            "unusable": [{"qubit": 1, "gates": ["sx"]}],
            "calibrated_at": "2026-10-01T16:06:41Z",
        }

        built = backend_properties_chart(view, backend_id="ibm_x", metric="t1_us", kind="qubit")

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["q0"]
        assert built.spec.values == [120.0]
        assert built.spec.y_label == "t1_us (µs)"
        assert built.title == "ibm_x: t1_us (µs), calibrated 2026-10-01T16:06:41Z"
        assert built.data == {
            "metric": "t1_us",
            "unit": "µs",
            "calibrated_at": "2026-10-01T16:06:41Z",
            "unusable": ["q1"],
            "rows": [{"label": "q0", "value": 120.0}],
        }
        assert built.notes == ["Unusable in this calibration, not drawn: q1."]

    def test_single_qubit_gate_reads_the_gate_error(self) -> None:
        view = {
            "rows": [{"qubit": 0, "sx": {"gate_error": 2e-4, "gate_length_ns": 36.0}}],
            "unusable": [],
        }

        built = backend_properties_chart(view, backend_id="ibm_x", metric="sx", kind="gate")

        assert isinstance(built.spec, Bars)
        assert built.spec.values == [2e-4]
        assert built.spec.y_label == "sx gate error"

    def test_coupler_gate_labels_pairs(self) -> None:
        view = {
            "rows": [
                {"qubits": [0, 1], "gate_error": 3e-3},
                {"qubits": [1, 2], "gate_error": 4e-3},
            ],
            "unusable": [{"qubits": [2, 3]}],
        }

        built = backend_properties_chart(view, backend_id="ibm_x", metric="cz", kind="coupler")

        assert isinstance(built.spec, Bars)
        assert built.spec.labels == ["0-1", "1-2"]
        assert built.spec.x_label == "coupler"
        assert built.data["unusable"] == ["2-3"]

    def test_more_than_max_bars_is_a_histogram(self) -> None:
        view = {
            "rows": [{"qubit": q, "readout_error": q / 1000} for q in range(200)],
            "unusable": [],
        }

        built = backend_properties_chart(
            view, backend_id="ibm_x", metric="readout_error", kind="qubit"
        )

        assert isinstance(built.spec, Bars)
        assert len(built.spec.values) == 20
        assert sum(built.spec.values) == 200
        assert built.spec.y_label == "count"
        assert "rows" not in built.data
        assert len(built.data["histogram"]["bin_edges"]) == 21
        assert sum(built.data["histogram"]["counts"]) == 200
        assert built.notes == [
            "200 values, so a histogram (20 bins) is drawn instead of one bar each."
        ]

    def test_no_values_has_no_chart_and_a_note(self) -> None:
        built = backend_properties_chart(
            {"rows": [{"qubit": 0}], "unusable": []},
            backend_id="ibm_x",
            metric="t2_us",
            kind="qubit",
        )

        assert built.spec is None
        assert built.data["rows"] == []
        assert built.notes == ["No calibrated values for this metric."]


class TestPlotBackendProperties:
    @pytest.fixture
    def boston(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        """Serve the real ibm_boston payload to every get_backend_properties view."""
        raw = json.loads((_FIXTURES / "ibm_boston_properties_trimmed.json").read_text())
        read = AsyncMock(return_value=(raw, 0.0))
        monkeypatch.setattr(backends, "_cached_backend_read", read)
        return read

    async def test_an_instance_is_picked_when_none_is_given(
        self, boston: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        picker = AsyncMock(
            return_value={"instance_crn": "crn:picked", "instance_note": "Picked crn:picked."}
        )
        ctx = PlotContext(
            client=MagicMock(),
            default_headers={},
            policy_client=MagicMock(),
            token_provider=MagicMock(),
            backend_instance=picker,
        )
        read = AsyncMock(wraps=backends.get_backend_properties)
        monkeypatch.setattr(backends, "get_backend_properties", read)

        output = await plots.plot(ctx, chart="backend_properties", backend_id="ibm_boston")

        picker.assert_awaited_once_with("ibm_boston", None)
        assert output.structured["instance_crn"] == "crn:picked"
        assert output.structured["notes"][0] == "Picked crn:picked."
        assert read.await_args is not None
        assert read.await_args.kwargs["instance_crn"] == "crn:picked"

    async def test_no_pick_keeps_the_given_instance(self, boston: AsyncMock) -> None:
        picker = AsyncMock(return_value=None)
        ctx = PlotContext(
            client=MagicMock(),
            default_headers={},
            policy_client=MagicMock(),
            token_provider=MagicMock(),
            backend_instance=picker,
        )

        output = await plots.plot(
            ctx, chart="backend_properties", backend_id="ibm_boston", instance_crn="crn:mine"
        )

        picker.assert_awaited_once_with("ibm_boston", "crn:mine")
        assert "instance_crn" not in output.structured

    async def test_default_metric_is_readout_error(
        self, ctx: PlotContext, boston: AsyncMock
    ) -> None:
        output = await plots.plot(ctx, chart="backend_properties", backend_id="ibm_boston")

        assert output.structured["data"]["metric"] == "readout_error"
        assert [row["label"] for row in output.structured["data"]["rows"]] == ["q0", "q1"]
        assert output.text is not None

    async def test_two_qubit_gate_uses_the_couplers_view(
        self, ctx: PlotContext, boston: AsyncMock
    ) -> None:
        output = await plots.plot(
            ctx, chart="backend_properties", backend_id="ibm_boston", metric="cz"
        )

        assert output.structured["data"]["metric"] == "cz"
        assert output.structured["data"]["rows"][0]["label"] == "0-1"

    async def test_single_qubit_gate_uses_the_qubits_view(
        self, ctx: PlotContext, boston: AsyncMock
    ) -> None:
        output = await plots.plot(
            ctx, chart="backend_properties", backend_id="ibm_boston", metric="sx"
        )

        assert len(output.structured["data"]["rows"]) == 2

    async def test_unknown_metric_lists_the_choices(
        self, ctx: PlotContext, boston: AsyncMock
    ) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="backend_properties", backend_id="ibm_boston", metric="ecr")

        assert error.value.code == "invalid_parameter"
        assert "t1_us" in error.value.message
        assert "cz" in error.value.message

    async def test_missing_backend_id(self, ctx: PlotContext) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="backend_properties")

        assert error.value.code == "missing_parameter"
        assert "backend_list" in error.value.message


def _qubits_view(
    count: int, *, unusable: int | None = None, gate: str | None = None
) -> dict[str, Any]:
    def row(qubit: int) -> dict[str, Any]:
        base: dict[str, Any] = {"qubit": qubit, "readout_error": 0.01 + qubit / 10000}
        if gate:
            base[gate] = {"gate_error": 0.0002, "gate_length_ns": 32}
        return base

    return {
        "view": "qubits",
        "calibrated_at": "2026-12-03T10:00:00Z",
        "rows": [row(q) for q in range(count)],
        "unusable": [{"qubit": unusable}] if unusable is not None else [],
    }


def _couplers_view(
    couplers: list[list[int]], *, unusable: list[int] | None = None, gate: str = "cz"
) -> dict[str, Any]:
    return {
        "view": "couplers",
        "gate": gate,
        "rows": [{"qubits": p, "gate_error": 0.004} for p in couplers if p != unusable],
        "unusable": [{"qubits": unusable}] if unusable else [],
    }


def _fake_alpha() -> dict[str, Any]:
    return json.loads((_FIXTURES / "fake_alpha_topology.json").read_text())


class TestTopologyChart:
    def test_fake_alpha_spec_and_data(self) -> None:
        topology = _fake_alpha()

        built = topology_chart(
            topology,
            _qubits_view(120, unusable=17),
            _couplers_view(topology["couplers"], unusable=[7, 17]),
            backend_id="fake_alpha",
            metric="readout_error",
            kind="qubit",
        )

        assert isinstance(built.spec, Topology)
        assert len(built.spec.positions) == 120
        assert len(built.spec.couplers) == 218
        assert built.spec.unusable_qubits == frozenset({17})
        assert built.spec.unusable_couplers == frozenset({(7, 17)})
        assert built.data["gate"] == "cz"
        assert built.data["metric"] == "readout_error"
        assert built.data["calibrated_at"] == "2026-12-03T10:00:00Z"
        assert len(built.data["qubits"]) == 119
        assert "17" not in built.data["qubits"]
        assert built.data["qubits"]["0"] == 0.01
        assert len(built.data["couplers"]) == 217
        assert "7-17" not in built.data["couplers"]
        assert built.data["unusable_qubits"] == [17]
        assert built.data["unusable_couplers"] == ["7-17"]
        assert "readout_error" in built.title
        assert "cz gate error" in built.title
        assert any("17" in note for note in built.notes)

    def test_single_qubit_gate_reads_its_gate_error(self) -> None:
        topology = _fake_alpha()

        built = topology_chart(
            topology,
            _qubits_view(120, gate="sx"),
            _couplers_view(topology["couplers"]),
            backend_id="fake_alpha",
            metric="sx",
            kind="gate",
        )

        assert built.data["qubits"]["3"] == 0.0002
        assert isinstance(built.spec, Topology)
        assert built.spec.qubit_label == "sx gate error"

    def test_a_layout_is_highlighted_with_its_couplers(self) -> None:
        topology = _fake_alpha()
        a, b = topology["couplers"][0]
        layout = [a, b]

        built = topology_chart(
            topology,
            _qubits_view(120, unusable=17),
            _couplers_view(topology["couplers"]),
            backend_id="fake_alpha",
            metric="readout_error",
            kind="qubit",
            layout=layout,
        )

        assert isinstance(built.spec, Topology)
        assert built.spec.highlight_qubits == frozenset(layout)
        assert built.spec.highlight_couplers == frozenset({(min(a, b), max(a, b))})
        assert built.data["layout"] == {"qubits": layout, "couplers": [f"{min(a, b)}-{max(a, b)}"]}

    def test_a_layout_with_an_unusable_qubit_gets_a_note(self) -> None:
        topology = _fake_alpha()

        built = topology_chart(
            topology,
            _qubits_view(120, unusable=17),
            _couplers_view(topology["couplers"]),
            backend_id="fake_alpha",
            metric="readout_error",
            kind="qubit",
            layout=[17],
        )

        assert any("unusable" in note and "[17]" in note for note in built.notes)

    def test_a_layout_qubit_the_backend_lacks_is_refused(self) -> None:
        topology = _fake_alpha()

        with pytest.raises(PlotError) as error:
            topology_chart(
                topology,
                _qubits_view(120),
                _couplers_view(topology["couplers"]),
                backend_id="fake_alpha",
                metric="readout_error",
                kind="qubit",
                layout=[3, 500],
            )

        assert error.value.code == "invalid_parameter"
        assert "[500]" in error.value.message

    def test_without_coords_is_not_plottable(self) -> None:
        with pytest.raises(PlotError) as error:
            topology_chart(
                {"n_qubits": 2, "couplers": [[0, 1]]},
                _qubits_view(2),
                _couplers_view([[0, 1]]),
                backend_id="sim",
                metric="readout_error",
                kind="qubit",
            )

        assert error.value.code == "not_plottable"
        assert "backend_properties" in error.value.message


class TestTopologyCoordinates:
    @pytest.mark.parametrize(
        "topology",
        [
            {"n_qubits": 2, "coords": [[1, 1]]},
            {"n_qubits": 2, "coords": [[1, 1], [2]]},
            {"n_qubits": 2, "coords": [[1, 1], [2, 1, 3]]},
            {"n_qubits": 2, "coords": [[1, 1], [0, 1]]},
            {"n_qubits": 2, "coords": [[1, 1], [2, -1]]},
            {"n_qubits": 2, "coords": [[1, 1], [2.5, 1]]},
            {"n_qubits": 2, "coords": [[1, 1], ["2", 1]]},
            {"n_qubits": 2, "coords": [[1, 1], None]},
            {"n_qubits": 2, "coords": "ab"},
            {"n_qubits": "2", "coords": [[1, 1], [2, 1]]},
            {"n_qubits": 2.0, "coords": [[1, 1], [2, 1]]},
            {"n_qubits": 0, "coords": []},
        ],
    )
    def test_malformed_coords_are_not_plottable(self, topology: dict[str, Any]) -> None:
        with pytest.raises(PlotError) as error:
            _positions(topology, "bad")

        assert error.value.code == "not_plottable"
        assert "bad" in error.value.message

    def test_valid_coords_become_tuples(self) -> None:
        assert _positions({"n_qubits": 2, "coords": [[1, 1], [2, 3], [9, 9]]}, "b") == [
            (1, 1),
            (2, 3),
        ]


class TestPlotTopology:
    @pytest.fixture
    def device(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
        """Serve fake_alpha's configuration and calibration views; qubit 17 is unusable."""
        topology = _fake_alpha()
        configuration = {
            "n_qubits": topology["n_qubits"],
            "coupling_map": topology["couplers"],
            "coords": topology["coords"],
            "gates": [],
        }

        async def properties(
            *_: Any, view: str = "summary", gate: str | None = None, **__: Any
        ) -> Any:
            if view == "summary":
                return {
                    "available_views": {"couplers": {"rows_per_gate": {"cz": 218}}},
                    "calibration_summary": {"by_gate_type": {"sx": {}, "cz": {}}},
                }
            if view == "qubits":
                return _qubits_view(120, unusable=17)
            if gate not in (None, "cz"):
                raise ValueError(f"gate must be one of ['cz'], got {gate!r}")
            return _couplers_view(topology["couplers"])

        mocks = {
            "configuration": AsyncMock(return_value=configuration),
            "properties": AsyncMock(side_effect=properties),
        }
        monkeypatch.setattr(backends, "get_backend_configuration", mocks["configuration"])
        monkeypatch.setattr(backends, "get_backend_properties", mocks["properties"])
        return mocks

    async def test_text_grid_marks_the_unusable_qubit(
        self, ctx: PlotContext, device: dict[str, AsyncMock]
    ) -> None:
        output = await plots.plot(ctx, chart="topology", backend_id="fake_alpha")

        assert output.text is not None
        assert "16──x17" in output.text
        assert output.structured["chart"] == "topology"
        assert output.structured["data"]["unusable_qubits"] == [17]
        assert device["configuration"].await_args.kwargs["view"] == "full"

    async def test_width_and_height_do_not_apply_to_text(
        self, ctx: PlotContext, device: dict[str, AsyncMock]
    ) -> None:
        output = await plots.plot(ctx, chart="topology", backend_id="fake_alpha", width=80)

        assert any("do not apply" in note for note in output.structured["notes"])

    async def test_png_default_height_follows_the_grid_aspect_ratio(
        self,
        ctx: PlotContext,
        device: dict[str, AsyncMock],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        pytest.importorskip("matplotlib")
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))

        output = await plots.plot(ctx, chart="topology", backend_id="fake_alpha", format="png")

        assert output.png is not None
        # This grid is taller than wide, so the height follows its aspect ratio.
        assert struct.unpack(">II", output.png[16:24]) == (1000, 1176)

    @pytest.mark.parametrize(
        "case",
        [
            ({"width": 800}, (800, 800)),
            ({"height": 600}, (600, 600)),
            ({"width": 1000, "height": 500}, (1000, 500)),
        ],
    )
    async def test_png_missing_side_follows_the_given_one(
        self,
        ctx: PlotContext,
        device: dict[str, AsyncMock],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        case: tuple[dict[str, int], tuple[int, int]],
    ) -> None:
        given, expected = case
        pytest.importorskip("matplotlib")
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))

        output = await plots.plot(
            ctx, chart="topology", backend_id="fake_alpha", format="png", **given
        )

        assert output.png is not None
        assert struct.unpack(">II", output.png[16:24]) == expected

    async def test_a_two_qubit_gate_metric_points_to_gate(
        self, ctx: PlotContext, device: dict[str, AsyncMock]
    ) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="topology", backend_id="fake_alpha", metric="cz")

        assert error.value.code == "invalid_parameter"
        assert "gate" in error.value.message

    async def test_an_unknown_gate_lists_the_gates(
        self, ctx: PlotContext, device: dict[str, AsyncMock]
    ) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="topology", backend_id="fake_alpha", gate="ecr")

        assert error.value.code == "invalid_parameter"
        assert "cz" in error.value.message

    async def test_missing_backend_id(self, ctx: PlotContext) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="topology")

        assert error.value.code == "missing_parameter"
        assert "backend_list" in error.value.message

    async def test_gate_does_not_apply_to_other_charts(self, ctx: PlotContext) -> None:
        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="backend_properties", backend_id="b", gate="cz")

        assert error.value.code == "invalid_parameter"
        assert "gate" in error.value.message

    async def test_no_coords_fails_before_reading_the_calibration(
        self, ctx: PlotContext, device: dict[str, AsyncMock]
    ) -> None:
        device["configuration"].return_value = {"n_qubits": 2, "coupling_map": [[0, 1]]}

        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="topology", backend_id="sim")

        assert error.value.code == "not_plottable"
        device["properties"].assert_not_awaited()

    async def test_a_text_grid_over_200_wide_is_not_plottable(
        self, ctx: PlotContext, device: dict[str, AsyncMock]
    ) -> None:
        device["configuration"].return_value = {
            "n_qubits": 70,
            "coupling_map": [[q, q + 1] for q in range(69)],
            "coords": [[q + 1, 1] for q in range(70)],
        }

        with pytest.raises(PlotError) as error:
            await plots.plot(ctx, chart="topology", backend_id="wide")

        assert error.value.code == "not_plottable"
        assert "png" in error.value.message


class TestPlainJsonV2Plot:
    def test_sampler_fixture_is_plottable(self) -> None:
        outcome = decode_job_results(
            (_FIXTURES / "sampler_v2_plain_json_raw_result.json").read_text()
        )

        built = job_results_chart({"decoded": outcome.decoded}, job_id="j", pub_index=0, top=20)

        assert built.spec is not None
        register = built.data["registers"]["c"]
        assert sum(register["counts"].values()) == 4096

    def test_estimator_fixture_is_plottable(self) -> None:
        outcome = decode_job_results(
            (_FIXTURES / "estimator_v2_plain_json_raw_result.json").read_text()
        )

        built = job_results_chart({"decoded": outcome.decoded}, job_id="j", pub_index=0, top=20)

        assert built.spec is not None
        assert built.data["evs"] == [0.0078125]


class TestLiveCheckFixes:
    def test_a_reason_ending_in_a_full_stop_is_not_doubled(self) -> None:
        message = plots._not_plottable("j", "decode failed: Missing schema version.").message

        assert "version.." not in message
        assert message.endswith("Use job_get_results for the raw data.")
        assert "decode failed: Missing schema version. Use job_get_results" in message

    def test_backend_properties_unusable_note_uses_ranges_and_data_keeps_the_list(self) -> None:
        view = {
            "rows": [{"qubit": 0, "t1_us": 100.0}],
            "unusable": [{"qubit": q} for q in [*range(2, 156), 160]],
            "calibrated_at": "2026-10-01T16:06:41Z",
        }

        built = backend_properties_chart(view, backend_id="ibm_x", metric="t1_us", kind="qubit")

        assert built.notes == ["Unusable in this calibration, not drawn: q2-q155, q160."]
        assert len(built.data["unusable"]) == 155

    def test_topology_unusable_qubit_note_uses_ranges(self) -> None:
        topology = _fake_alpha()

        built = topology_chart(
            topology,
            {**_qubits_view(120), "unusable": [{"qubit": q} for q in range(120)]},
            _couplers_view(topology["couplers"], unusable=[7, 17]),
            backend_id="fake_alpha",
            metric="readout_error",
            kind="qubit",
        )

        assert "Unusable qubits in this calibration: 0-119." in built.notes
        assert built.data["unusable_qubits"] == list(range(120))
        assert "Unusable couplers in this calibration: 7-17." in built.notes

    def test_png_default_height_follows_the_grid(self) -> None:
        def spec(columns: int, rows: int) -> Topology:
            positions = [(c, r) for r in range(1, rows + 1) for c in range(1, columns + 1)]
            return Topology(
                "T",
                positions,
                [],
                [0.01] * len(positions),
                [],
                frozenset(),
                frozenset(),
                "readout_error",
                "cz gate error",
            )

        assert plots.topology_png_height(spec(12, 12)) == 1000
        assert plots.topology_png_height(spec(11, 5)) < 700
        assert plots.topology_png_height(spec(2, 30)) == 1200
        assert plots.topology_png_height(spec(30, 1)) == 300

    def test_png_default_height_uses_the_span_not_the_largest_coordinate(self) -> None:
        def spec(columns: int, rows: int, offset: int) -> Topology:
            positions = [
                (c + offset, r + offset) for r in range(1, rows + 1) for c in range(1, columns + 1)
            ]
            return Topology(
                "T",
                positions,
                [],
                [0.01] * len(positions),
                [],
                frozenset(),
                frozenset(),
                "readout_error",
                "cz gate error",
            )

        assert plots.topology_png_height(spec(11, 5, 40)) == plots.topology_png_height(
            spec(11, 5, 0)
        )
