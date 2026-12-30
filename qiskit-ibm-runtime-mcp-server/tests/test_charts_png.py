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
"""Tests for charts/png.py. Skipped if matplotlib (the png extra) is not installed."""

from __future__ import annotations

import dataclasses
import json
import struct
import sys
from pathlib import Path

import pytest


pytest.importorskip("matplotlib")

from qiskit_ibm_runtime_mcp_server.charts.png import png_available, render_png
from qiskit_ibm_runtime_mcp_server.charts.spec import Bars, Panels, Topology


def _png_size(png: bytes) -> tuple[int, int]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png[16:24])  # the IHDR chunk
    return width, height


def _bars(**overrides: object) -> Bars:
    values: dict[str, object] = {
        "title": "Counts",
        "x_label": "bitstring",
        "y_label": "count",
        "labels": ["00", "11"],
        "values": [500.0, 480.0],
        **overrides,
    }
    return Bars(**values)  # type: ignore[arg-type]


def test_png_available_when_matplotlib_is_installed() -> None:
    assert png_available()


def test_bars_render_at_the_requested_pixel_size() -> None:
    assert _png_size(render_png(_bars(), 800, 400)) == (800, 400)


@pytest.mark.parametrize(
    "spec",
    [
        _bars(horizontal=True),
        _bars(errors=[10.0, 12.0]),
        _bars(labels=[f"q{i}" for i in range(150)], values=[float(i) for i in range(150)]),
        Panels("Job j", [_bars(title="c0"), _bars(title="c1")]),
    ],
    ids=["horizontal", "errors", "150-bars", "panels"],
)
def test_every_spec_kind_renders(spec: Bars | Panels) -> None:
    assert _png_size(render_png(spec, 1000, 500)) == (1000, 500)


def test_render_never_imports_pyplot() -> None:
    sys.modules.pop("matplotlib.pyplot", None)

    render_png(_bars(), 800, 400)

    assert "matplotlib.pyplot" not in sys.modules


def _fake_alpha(unusable: bool = True) -> Topology:
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "fake_alpha_topology.json").read_text()
    )
    positions = [tuple(c) for c in fixture["coords"]]
    couplers = [tuple(p) for p in fixture["couplers"]]
    qubit_values: list[float | None] = [0.01 + q / 10000 for q in range(len(positions))]
    qubit_values[5] = None
    return Topology(
        "fake_alpha",
        positions,
        couplers,
        qubit_values,
        [0.004 + k / 100000 for k in range(len(couplers))],
        frozenset({17}) if unusable else frozenset(),
        frozenset({(7, 17)}) if unusable else frozenset(),
        "readout_error",
        "cz gate error",
    )


class TestRenderTopologyPng:
    def test_is_a_png_of_the_requested_size(self) -> None:
        assert _png_size(render_png(_fake_alpha(), 1000, 1000)) == (1000, 1000)

    def test_a_highlighted_layout_renders(self) -> None:
        spec = dataclasses.replace(
            _fake_alpha(),
            highlight_qubits=frozenset({0, 1, 2}),
            highlight_couplers=frozenset(
                pair for pair in _fake_alpha().couplers if set(pair) <= {0, 1, 2}
            ),
        )

        assert _png_size(render_png(spec, 800, 800)) == (800, 800)

    def test_does_not_import_pyplot(self) -> None:
        render_png(_fake_alpha(), 600, 600)

        assert "matplotlib.pyplot" not in sys.modules

    def test_equal_values_and_no_values_render(self) -> None:
        spec = Topology(
            "T",
            [(1, 1), (2, 1)],
            [(0, 1)],
            [0.02, 0.02],
            [None],
            frozenset(),
            frozenset(),
            "readout_error",
            "cz gate error",
        )

        assert _png_size(render_png(spec, 400, 400)) == (400, 400)


def _capture_figure(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    from qiskit_ibm_runtime_mcp_server.charts import png

    figures: list[object] = []
    original = png._draw_topology

    def wrapper(figure: object, spec: Topology) -> None:
        figures.append(figure)
        original(figure, spec)

    monkeypatch.setattr(png, "_draw_topology", wrapper)
    return figures


class TestTopologyPngFixes:
    def test_title_is_two_lines_and_fits_a_400_px_figure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        figures = _capture_figure(monkeypatch)
        spec = _fake_alpha()
        title = (
            "fake_heron_a: qubits readout_error, couplers cz gate error, "
            "calibrated 2026-12-03T10:00:00Z"
        )
        spec = Topology(title, *[getattr(spec, f) for f in list(spec.__dataclass_fields__)[1:]])

        render_png(spec, 400, 400)

        figure = figures[0]
        title = figure.get_suptitle()
        assert title.count("\n") >= 1
        assert title.splitlines()[-1].startswith("calibrated ")
        figure.canvas.draw()
        extent = figure._suptitle.get_window_extent()
        assert extent.x0 >= 0
        assert extent.x1 <= 400

    def test_equal_values_show_one_tick_with_the_value_and_no_offset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        figures = _capture_figure(monkeypatch)
        spec = Topology(
            "T",
            [(1, 1), (2, 1), (3, 1)],
            [(0, 1), (1, 2)],
            [0.006666] * 3,
            [0.004] * 2,
            frozenset(),
            frozenset(),
            "readout_error",
            "cz gate error",
        )

        render_png(spec, 600, 400)

        figure = figures[0]
        figure.canvas.draw()
        bars = figure.axes[1:]
        assert len(bars) == 2
        for bar, expected in zip(bars, ["0.006666", "0.004"], strict=True):
            axis = bar.yaxis if bar.get_ylabel() else bar.xaxis
            labels = [t.get_text() for t in axis.get_ticklabels() if t.get_text()]
            assert labels == [expected]
            assert axis.get_offset_text().get_text() == ""


class TestTickLabel:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0.00005, "0.00005"),
            (0.012345, "0.012345"),
            (0.5, "0.5"),
            (0.0, "0"),
            (2.5, "2.5"),
            (1e-7, "1e-07"),
        ],
    )
    def test_small_values_avoid_scientific_notation(self, value: float, expected: str) -> None:
        from qiskit_ibm_runtime_mcp_server.charts.png import _tick_label

        assert _tick_label(value) == expected
