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
"""Tests for charts/spec.py and charts/text.py."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import ClassVar

import pytest

from qiskit_ibm_runtime_mcp_server.charts.grid import LAYOUT_LEGEND, LEGEND, topology_text_size
from qiskit_ibm_runtime_mcp_server.charts.spec import (
    MAX_LABEL_CHARS,
    MAX_PANELS,
    Bars,
    Panels,
    Topology,
    shorten,
)
from qiskit_ibm_runtime_mcp_server.charts.text import render_text, text_size


_ANSI = re.compile(r"\x1b\[")
_DELETED_CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/1:deleted-instance::"


def _bars(title: str = "Counts", labels: list[str] | None = None) -> Bars:
    labels = labels or ["00", "11", "01"]
    return Bars(
        title, "bitstring", "count", labels, [float(10 * (i + 1)) for i in range(len(labels))]
    )


class TestShorten:
    def test_keeps_short_labels(self) -> None:
        assert shorten("ibm_boston") == "ibm_boston"

    def test_cuts_long_labels_with_an_ellipsis(self) -> None:
        label = shorten(_DELETED_CRN)

        assert len(label) == MAX_LABEL_CHARS
        assert label.endswith("…")
        assert _DELETED_CRN.startswith(label[:-1])


class TestSpecValidation:
    def test_bars_need_at_least_one_bar(self) -> None:
        with pytest.raises(ValueError, match="at least one bar"):
            Bars("t", "x", "y", [], [])

    def test_bars_need_one_value_per_label(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            Bars("t", "x", "y", ["a", "b"], [1.0])

    def test_bars_need_one_error_per_value(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            Bars("t", "x", "y", ["a"], [1.0], errors=[0.1, 0.2])

    def test_horizontal_bars_cannot_have_errors(self) -> None:
        with pytest.raises(ValueError, match="only supported on vertical bars"):
            Bars("t", "x", "y", ["a"], [1.0], errors=[0.1], horizontal=True)

    def test_panels_take_one_to_max_panels_charts(self) -> None:
        with pytest.raises(ValueError, match="1 to 4"):
            Panels("t", [])
        with pytest.raises(ValueError, match="1 to 4"):
            Panels("t", [_bars()] * (MAX_PANELS + 1))


class TestRenderText:
    def test_vertical_bars_fit_the_size_and_have_no_ansi_codes(self) -> None:
        text = render_text(_bars(), 60, 15)
        lines = text.splitlines()

        assert not _ANSI.search(text)
        assert len(lines) == 15
        assert max(len(line) for line in lines) <= 60
        assert all(line == line.rstrip() for line in lines)
        assert "Counts" in lines[0]
        for label in ("00", "11", "01", "bitstring", "count"):
            assert label in text

    def test_many_bars_show_every_kth_label(self) -> None:
        labels = [f"q{i}" for i in range(80)]
        spec = Bars("T1", "qubit", "t1_us", labels, [float(i) for i in range(80)])

        text = render_text(spec, 100, 20)

        # 100 characters fit 12 labels of 8 characters, so every 7th label is shown.
        assert re.search(r"\bq0\b", text)
        assert re.search(r"\bq7\b", text)
        assert not re.search(r"\bq5\b", text)

    def test_horizontal_bars_draw_the_first_label_on_top(self) -> None:
        spec = Bars(
            "Usage by backend",
            "backend",
            "RU",
            ["ibm_big", "ibm_mid", "ibm_small"],
            [10.0, 5.0, 1.0],
            horizontal=True,
        )

        text = render_text(spec, 60, 12)

        assert text.index("ibm_big") < text.index("ibm_mid") < text.index("ibm_small")

    def test_long_labels_are_shortened(self) -> None:
        spec = Bars("Usage by instance", "instance", "RU", [_DELETED_CRN], [1.0], horizontal=True)

        text = render_text(spec, 80, 10)

        assert shorten(_DELETED_CRN) in text
        assert _DELETED_CRN not in text

    def test_bars_with_errors_draw_error_bars(self) -> None:
        spec = Bars("evs", "index", "value", ["ZZ", "XX"], [0.5, -0.2], errors=[0.1, 0.2])

        text = render_text(spec, 60, 12)

        assert "ZZ" in text
        assert "XX" in text
        assert "┼" in text  # Plotext's error-bar marker

    def test_error_bar_range_fits_on_the_axis(self) -> None:
        # A real Estimator pub: evs 0.0078125, stds 0.0114. Plotext fits the axis to the
        # values only, so the bar's ends (-0.0036 and 0.0192) fell off the chart.
        spec = Bars("evs", "index", "value", ["0"], [0.0078125], errors=[0.011409])

        text = render_text(spec, 60, 16)
        ticks = [float(m) for m in re.findall(r"^\s*(-?\d+\.\d+)\s*┤", text, re.M)]

        assert min(ticks) <= 0.0078125 - 0.011409
        assert max(ticks) >= 0.0078125 + 0.011409

    def test_error_bar_spans_plus_and_minus_one_std(self) -> None:
        # Plotext's yerr is the bar's total length; the chart must draw value ± std.
        spec = Bars("evs", "index", "value", ["0"], [0.0], errors=[1.0])

        lines = render_text(spec, 40, 40).splitlines()
        ticks = {
            row: float(m.group(1))
            for row, line in enumerate(lines)
            if (m := re.match(r"^\s*(-?\d+\.\d+)\s*┤", line))
        }
        (top_row, top), (bottom_row, bottom) = min(ticks.items()), max(ticks.items())
        column = next(line.index("┼") for line in lines if "┼" in line)
        drawn = [
            row
            for row, line in enumerate(lines)
            if line[column : column + 1] in "│┼" and row in range(top_row, bottom_row + 1)
        ]

        def value(row: int) -> float:
            return top + (bottom - top) * (row - top_row) / (bottom_row - top_row)

        step = abs(value(1) - value(0))
        assert value(min(drawn)) >= 1.0 - 2 * step
        assert value(max(drawn)) <= -1.0 + 2 * step

    def test_panels_stack_charts_under_one_title(self) -> None:
        spec = Panels("Job j, pub 0", [_bars("c0", ["0", "1"]), _bars("c1", ["00"])])

        text = render_text(spec, 60, 30)
        lines = text.splitlines()

        assert "Job j, pub 0" in lines[0]
        assert "c0" in text
        assert "c1" in text
        assert len(lines) <= 30
        assert max(len(line) for line in lines) <= 60

    def test_state_does_not_leak_between_renders(self) -> None:
        render_text(Panels("P", [_bars("c0"), _bars("c1")]), 60, 30)

        text = render_text(_bars("single"), 40, 10)

        assert len(text.splitlines()) == 10
        assert "c1" not in text


class TestValueLabels:
    def _plot_rows(self, text: str) -> list[str]:
        return [line for line in text.splitlines() if "┤" in line or line.lstrip().startswith("│")]

    def test_vertical_bars_show_values_that_tell_close_bars_apart(self) -> None:
        # At 25 lines, 25 and 15 next to 537 are drawn as bars of the same height.
        spec = Bars(
            "Counts", "bitstring", "count", ["0011", "0010", "0001", "0000"], [537, 447, 25, 15]
        )

        rows = self._plot_rows(render_text(spec, 100, 25))

        for value in ("537", "447", "25", "15"):
            assert any(re.search(rf"\b{value}\b", row) for row in rows), value
        # Each label sits above its bar, not on it.
        for value in ("537", "447"):
            row = next(i for i, line in enumerate(rows) if re.search(rf"\b{value}\b", line))
            assert "█" not in rows[row][rows[row].index(value) :][: len(value)]

    def test_horizontal_bars_show_values_past_the_bar_end(self) -> None:
        spec = Bars("Usage", "backend", "RU", ["a", "b"], [12.345, 0.051], horizontal=True)

        text = render_text(spec, 80, 12)

        assert re.search(r"█ ?12\.3\b", text)
        assert re.search(r"█ ?0\.051\b", text)

    def test_values_are_whole_numbers_or_three_significant_figures(self) -> None:
        spec = Bars("Usage", "backend", "RU", ["a", "b"], [1024.0, 0.012345])

        text = render_text(spec, 60, 15)

        assert "1024" in text
        assert "1024.0" not in text
        assert "0.0123" in text

    def test_values_are_left_out_when_bars_are_too_narrow(self) -> None:
        labels = [f"q{i}" for i in range(40)]
        spec = Bars("readout", "qubit", "error", labels, [0.0123 + i * 1e-4 for i in range(40)])

        plot_area = [row.split("┤", 1)[-1] for row in self._plot_rows(render_text(spec, 100, 15))]

        assert not any(re.search(r"\d", row) for row in plot_area)

    def test_error_bars_have_no_value_labels(self) -> None:
        spec = Bars("evs", "index", "value", ["ZZ"], [0.5], errors=[0.1])

        assert not re.search(r"\b0\.5\b", " ".join(self._plot_rows(render_text(spec, 60, 12))))

    def test_panels_label_each_chart(self) -> None:
        spec = Panels(
            "Job j, pub 0",
            [
                Bars("c", "bitstring", "count", ["0", "1"], [600, 424]),
                Bars("d", "bitstring", "count", ["0", "1"], [1000, 24]),
            ],
        )

        text = render_text(spec, 80, 24)

        for value in ("600", "424", "1000", "24"):
            assert re.search(rf"\b{value}\b", text), value


class TestEveryBarIsDrawn:
    _VALUES: ClassVar[list[float]] = [
        *(1280.93, 900.0, 700.0, 500.0, 400.0, 300.0, 200.0, 150.0, 100.0),
        *(80.0, 60.0, 40.0, 30.0, 20.0, 10.6, 5.0, 1.0),
    ]

    def _usage(self) -> Bars:
        labels = [f"ibm_b{i:02d}" for i in range(len(self._VALUES))]
        return Bars("Usage by backend", "backend", "RU", labels, self._VALUES, horizontal=True)

    def test_more_horizontal_bars_than_lines_get_a_line_each(self) -> None:
        # 17 bars at height 15: Plotext drew several bars on one line, under the wrong labels,
        # and ended the axis at 900 although the largest value is 1280.93.
        spec = self._usage()

        assert text_size(spec, 80, 15) == (80, 22)
        lines = render_text(spec, 80, 15).splitlines()

        assert len(lines) == 22
        bars = [line for line in lines if "┤" in line]
        assert [line.split("┤")[0].strip() for line in bars] == spec.labels
        lengths = [line.split("┤")[1].count("█") for line in bars]
        assert lengths == sorted(lengths, reverse=True)
        # Each bar is as long as its value on the axis: the largest fills the bar area.
        assert lengths[0] / lengths[1] == pytest.approx(1280.93 / 900, rel=0.05)
        assert lengths[-3] < 3  # 10.6 is a short bar, not one across the chart
        ticks = [float(t) for t in re.findall(r"\d+(?:\.\d+)?", lines[-2])]
        assert max(ticks) >= 1280.93

    @pytest.mark.parametrize("height", [22, 25, 39, 60])
    def test_horizontal_bars_do_not_bleed_into_other_lines(self, height: int) -> None:
        lines = render_text(self._usage(), 80, height).splitlines()

        plot = lines[2:-3]
        assert len(lines) == height
        assert sum(1 for line in plot if "█" in line) == 17
        assert all("┤" in line for line in plot if "█" in line)

    def test_horizontal_value_axis_matches_the_bars(self) -> None:
        spec = Bars("Usage", "backend", "RU", ["a", "b"], [100.0, 50.0], horizontal=True)

        lines = render_text(spec, 60, 10).splitlines()
        bar = next(line for line in lines if line.startswith("a┤"))
        end = bar.index("█") + bar.count("█") - 1
        ticks = lines[-3]
        column = ticks.index("┬", end - 2)

        # The tick under the end of the 100 bar is labelled 100.
        label = lines[-2][column - 2 : column + 3].strip()
        assert label == "100", (bar, ticks, lines[-2])

    @pytest.mark.parametrize("dip", [0, 10, 75, 76, 149])
    def test_a_low_vertical_bar_between_high_ones_is_visible(self, dip: int) -> None:
        # Plotext rasterizes bars 0.8 units wide, so with about a column per bar a low bar
        # was covered by its neighbours: a qubit with a short T1 vanished.
        values = [100.0] * 150
        values[dip] = 1.0
        spec = Bars("T1", "qubit", "t1_us", [f"q{i}" for i in range(150)], values)

        width, _ = text_size(spec, 100, 15)
        lines = render_text(spec, 100, 15).splitlines()

        assert width > 150
        assert max(len(line) for line in lines) <= width
        top_bar_row = next(line for line in lines if "█" in line)
        plot = top_bar_row.split("┤")[-1].split("│")[-2]
        assert plot.count("█") == 149

    def test_panels_get_enough_lines_each(self) -> None:
        spec = Panels("P", [_bars("c0"), _bars("c1"), _bars("c2"), _bars("c3")])

        _, height = text_size(spec, 60, 12)
        lines = render_text(spec, 60, 12).splitlines()

        assert height > 12
        assert len(lines) == height
        assert [line.strip() for line in lines if line.strip() in {"c0", "c1", "c2", "c3"}] == [
            "c0",
            "c1",
            "c2",
            "c3",
        ]

    def test_error_bars_keep_the_size(self) -> None:
        spec = Bars("evs", "index", "value", ["0"], [0.5], errors=[0.1])

        assert text_size(spec, 60, 12) == (60, 12)


class TestSizeLimits:
    def test_largest_size_is_not_shrunk_by_plotext(self) -> None:
        labels = [f"{i:03d}" for i in range(20)]
        spec = Bars("Counts", "bitstring", "count", labels, [float(i + 1) for i in range(20)])

        lines = render_text(spec, 200, 60).splitlines()

        assert len(lines) == 60
        assert max(len(line) for line in lines) > 80
        assert max(len(line) for line in lines) <= 200


_FIXTURES = Path(__file__).parent / "fixtures"


def _topology(
    positions: list[tuple[int, int]],
    couplers: list[tuple[int, int]],
    *,
    unusable_qubits: frozenset[int] = frozenset(),
    unusable_couplers: frozenset[tuple[int, int]] = frozenset(),
) -> Topology:
    return Topology(
        "T",
        positions,
        couplers,
        [0.01] * len(positions),
        [0.005] * len(couplers),
        unusable_qubits,
        unusable_couplers,
        "readout_error",
        "cz gate error",
    )


_SQUARE = [(1, 1), (2, 1), (1, 2), (2, 2)]
_SQUARE_COUPLERS = [(0, 1), (0, 2), (1, 3), (2, 3)]


class TestTopologySpec:
    def test_needs_a_qubit(self) -> None:
        with pytest.raises(ValueError, match="at least one qubit"):
            _topology([], [])

    def test_values_must_match(self) -> None:
        with pytest.raises(ValueError, match="qubit_values"):
            Topology("T", [(1, 1)], [], [], [], frozenset(), frozenset(), "q", "c")

    def test_coupler_qubits_must_exist_and_be_ordered(self) -> None:
        with pytest.raises(ValueError, match="coupler"):
            _topology([(1, 1), (2, 1)], [(1, 0)])
        with pytest.raises(ValueError, match="coupler"):
            _topology([(1, 1), (2, 1)], [(0, 2)])


class TestRenderTopologyText:
    def test_square_grid(self) -> None:
        text = render_text(_topology(_SQUARE, _SQUARE_COUPLERS), 100, 25)

        assert text.splitlines() == ["T", " 0──1", " │  │", " 2──3", LEGEND]

    def test_unusable_qubit_and_vertical_coupler_are_marked(self) -> None:
        spec = _topology(
            _SQUARE,
            _SQUARE_COUPLERS,
            unusable_qubits=frozenset({0}),
            unusable_couplers=frozenset({(1, 3)}),
        )

        assert render_text(spec, 100, 25).splitlines()[1:4] == ["x0──1", " │  x", " 2──3"]

    def test_unusable_horizontal_coupler_is_marked(self) -> None:
        spec = _topology(_SQUARE, _SQUARE_COUPLERS, unusable_couplers=frozenset({(2, 3)}))

        assert render_text(spec, 100, 25).splitlines()[3] == " 2x─3"

    def test_couplers_that_skip_a_grid_point_are_not_drawn(self) -> None:
        spec = _topology([(1, 1), (2, 1), (3, 1)], [(0, 2)])

        assert render_text(spec, 100, 25).splitlines()[1] == " 0  1  2"

    def test_heron_grid(self) -> None:
        fixture = json.loads((_FIXTURES / "fake_heron_a_topology.json").read_text())
        spec = _topology(
            [tuple(c) for c in fixture["coords"]], [tuple(p) for p in fixture["couplers"]]
        )

        lines = render_text(spec, 100, 25).splitlines()

        assert len(lines) == 1 + 29 + 1
        assert max(len(line) for line in lines[1:-1]) == 79
        assert lines[1].startswith("   0────1────2────3────4")
        assert [i for i, char in enumerate(lines[2]) if char == "│"] == [18, 38, 58, 78]
        assert lines[3].split() == ["16", "17", "18", "19"]
        assert topology_text_size(spec) == (max(79, len(LEGEND)), 31)


class TestRenderTopologyLayout:
    def test_layout_qubits_and_couplers_are_marked(self) -> None:
        spec = dataclasses.replace(
            _topology(_SQUARE, _SQUARE_COUPLERS),
            highlight_qubits=frozenset({0, 1, 3}),
            highlight_couplers=frozenset({(0, 1), (1, 3)}),
        )

        lines = render_text(spec, 100, 25).splitlines()

        # A * takes the free character before a qubit's number, as an unusable qubit's x does.
        assert lines[1:4] == ["*0━*1", " │  ┃", " 2─*3"]
        assert lines[-1] == LAYOUT_LEGEND

    def test_an_unusable_qubit_keeps_its_x(self) -> None:
        spec = dataclasses.replace(
            _topology(_SQUARE, _SQUARE_COUPLERS, unusable_qubits=frozenset({0})),
            highlight_qubits=frozenset({0}),
        )

        assert render_text(spec, 100, 25).splitlines()[1].startswith("x0")

    def test_highlights_must_be_in_the_topology(self) -> None:
        with pytest.raises(ValueError, match="highlight_qubits"):
            dataclasses.replace(
                _topology(_SQUARE, _SQUARE_COUPLERS), highlight_qubits=frozenset({4})
            )
        with pytest.raises(ValueError, match="highlight_couplers"):
            dataclasses.replace(
                _topology(_SQUARE, _SQUARE_COUPLERS), highlight_couplers=frozenset({(0, 3)})
            )


def _full_width_row(
    *,
    unusable_qubits: frozenset[int] = frozenset(),
    unusable_couplers: frozenset[tuple[int, int]] = frozenset(),
) -> str:
    """Row 1 of a 142-qubit device (labels are 3 digits wide), with qubits 140 and 141 on it."""
    positions = [(1, 2 + qubit) for qubit in range(140)] + [(1, 1), (2, 1)]
    spec = _topology(
        positions,
        [(140, 141)],
        unusable_qubits=unusable_qubits,
        unusable_couplers=unusable_couplers,
    )
    return render_text(spec, 100, 25).splitlines()[1]


class TestFullWidthMarks:
    """With 3-digit labels, the two kinds of ``x`` must not share a character."""

    def test_usable(self) -> None:
        assert _full_width_row() == " 140──141"

    def test_unusable_coupler_next_to_a_usable_qubit(self) -> None:
        assert _full_width_row(unusable_couplers=frozenset({(140, 141)})) == " 140x─141"

    def test_unusable_qubit_next_to_a_usable_coupler(self) -> None:
        assert _full_width_row(unusable_qubits=frozenset({141})) == " 140─x141"

    def test_both_marks_are_distinct(self) -> None:
        row = _full_width_row(
            unusable_qubits=frozenset({141}), unusable_couplers=frozenset({(140, 141)})
        )

        assert row == " 140xx141"
