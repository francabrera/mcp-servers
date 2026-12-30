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
"""Render a chart spec as a PNG with matplotlib, the optional ``png`` extra.

matplotlib is imported inside :func:`render_png`, so the package works without it. Only the object
API is used (``Figure`` with the Agg canvas), never ``pyplot``: there is no global state and no GUI
backend, so renders can run in worker threads.
"""

from __future__ import annotations

import importlib.util
import io
import math
from typing import TYPE_CHECKING, Any

from qiskit_ibm_runtime_mcp_server.charts.spec import Bars, Panels, Topology, shorten


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.charts.spec import ChartSpec


DPI = 100
# Okabe-Ito blue and vermillion: colour-blind safe, and readable on a white figure shown in a
# light or a dark client.
_BAR_COLOR = "#0072B2"
_ERROR_COLOR = "#D55E00"
_MAX_TICK_LABELS = 40
# Category labels longer than this are rotated so they do not overlap.
_ROTATE_ABOVE_CHARS = 4
_COLORMAP = "viridis"
_UNUSABLE_COLOR = "#8c8c8c"
_NO_VALUE_COLOR = "#d9d9d9"
_TOPOLOGY_CAPTION = "Dark grey: unusable in this calibration. Light grey: no value."


_LAYOUT_COLOUR = "#161616"  # the ring and halo of a highlighted layout


def png_available() -> bool:
    """Return whether matplotlib is installed, without importing it."""
    return importlib.util.find_spec("matplotlib") is not None


def _draw(ax: Any, spec: Bars) -> None:
    labels = [shorten(label) for label in spec.labels]
    positions = list(range(len(labels)))
    step = max(1, math.ceil(len(labels) / _MAX_TICK_LABELS))
    ticks, tick_labels = positions[::step], labels[::step]
    if spec.horizontal:
        ax.barh(positions, spec.values, color=_BAR_COLOR)
        ax.invert_yaxis()  # the first label on top
        ax.set_yticks(ticks, tick_labels)
        ax.set_xlabel(spec.y_label)
        ax.set_ylabel(spec.x_label)
    else:
        ax.bar(
            positions,
            spec.values,
            color=_BAR_COLOR,
            yerr=spec.errors,
            ecolor=_ERROR_COLOR,
            capsize=3 if spec.errors is not None else 0,
        )
        rotate = any(len(label) > _ROTATE_ABOVE_CHARS for label in tick_labels)
        ax.set_xticks(
            ticks, tick_labels, rotation=45 if rotate else 0, ha="right" if rotate else "center"
        )
        ax.set_xlabel(spec.x_label)
        ax.set_ylabel(spec.y_label)
    ax.set_title(spec.title)


def _value_colours(
    values: list[float | None], unusable: list[bool]
) -> tuple[list[tuple[float, float, float, float]], Any, float | None]:
    """Return an RGBA colour per value, the ``Normalize`` used (``None`` if no values), and the
    one value when all usable values are equal (else ``None``)."""
    from matplotlib import colormaps  # noqa: PLC0415 - optional extra
    from matplotlib.colors import Normalize, to_rgba  # noqa: PLC0415 - optional extra

    colormap = colormaps[_COLORMAP]
    usable = [v for v, bad in zip(values, unusable, strict=True) if v is not None and not bad]
    norm = None
    single = None
    if usable:
        low, high = min(usable), max(usable)
        if high > low:
            norm = Normalize(low, high)
        else:  # all values equal: centre them, so the bar has one clean tick at the value
            single = low
            half = max(abs(low) * 0.5, 1e-12)
            norm = Normalize(low - half, low + half)
    colours = []
    for value, bad in zip(values, unusable, strict=True):
        if bad:
            colours.append(to_rgba(_UNUSABLE_COLOR))
        elif value is None or norm is None:
            colours.append(to_rgba(_NO_VALUE_COLOR))
        else:
            colours.append(tuple(colormap(norm(value))))
    return colours, norm, single


def _title_lines(title: str, figure_width_px: float) -> str:
    """Split a topology title into lines that fit the figure.

    ``", calibrated ..."`` goes on its own line. Each line is then wrapped at about the number of
    characters that fit the figure width (a 10 pt title is about 6.5 px per character at 100 dpi).
    """
    import textwrap  # noqa: PLC0415 - only needed here

    chars = max(20, int(figure_width_px / 7))
    head, separator, tail = title.partition(", calibrated ")
    lines = textwrap.wrap(head, chars) or [head]
    if separator:
        lines.extend(textwrap.wrap("calibrated " + tail, chars))
    return "\n".join(lines)


def _tick_label(value: float) -> str:
    """A tick label without scientific notation down to 1e-6 (``0.00005``, not ``5e-05``)."""
    if value == 0 or abs(value) < 1e-6 or abs(value) >= 1:
        return f"{value:.4g}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _tidy_colorbar(bar: Any, single: float | None) -> None:
    """Plain tick labels (no offset or scientific notation), one tick if all values are equal."""
    from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: PLC0415 - optional extra

    axis = bar.ax.yaxis if bar.orientation == "vertical" else bar.ax.xaxis
    axis.get_offset_text().set_visible(False)
    bar.formatter = FuncFormatter(lambda value, _: _tick_label(value))
    if single is None:
        bar.update_ticks()
        bar.locator.set_params(nbins=4)
    else:
        bar.locator = FixedLocator([single])
        bar.update_ticks()


def _draw_topology(figure: Any, spec: Topology) -> None:
    from matplotlib import colormaps  # noqa: PLC0415 - optional extra
    from matplotlib.cm import ScalarMappable  # noqa: PLC0415 - optional extra
    from matplotlib.collections import LineCollection  # noqa: PLC0415 - optional extra

    ax = figure.add_subplot()
    ax.set_aspect("equal")
    ax.set_axis_off()
    figure.suptitle(_title_lines(spec.title, figure.get_figwidth() * DPI), fontsize=10)
    xs = [column for column, _ in spec.positions]
    ys = [-row for _, row in spec.positions]  # row 1 on top
    cell = 10.0  # points per grid step; replaced by the measured size once the layout is known

    qubit_colours, qubit_norm, qubit_single = _value_colours(
        spec.qubit_values, [q in spec.unusable_qubits for q in range(len(spec.positions))]
    )
    coupler_colours, coupler_norm, coupler_single = _value_colours(
        spec.coupler_values, [pair in spec.unusable_couplers for pair in spec.couplers]
    )
    segments = [[(xs[a], ys[a]), (xs[b], ys[b])] for a, b in spec.couplers]
    lines = LineCollection(segments, colors=coupler_colours, linewidths=1, zorder=1)
    ax.add_collection(lines)
    # A highlighted layout: a dark halo under its links and a dark ring around its qubits.
    halo = LineCollection(
        [
            [(xs[a], ys[a]), (xs[b], ys[b])]
            for a, b in spec.couplers
            if (a, b) in spec.highlight_couplers
        ],
        colors=_LAYOUT_COLOUR,
        linewidths=1,
        zorder=0.5,
    )
    ax.add_collection(halo)
    ringed = [q in spec.highlight_qubits for q in range(len(spec.positions))]
    dots = ax.scatter(
        xs,
        ys,
        s=1,
        c=qubit_colours,
        edgecolors=[_LAYOUT_COLOUR if on else "none" for on in ringed],
        zorder=2,
    )
    labels = []
    for qubit, (x, y) in enumerate(zip(xs, ys, strict=True)):
        red, green, blue, _ = qubit_colours[qubit]
        light = 0.299 * red + 0.587 * green + 0.114 * blue > 0.5
        labels.append(
            ax.text(
                x,
                y,
                str(qubit),
                ha="center",
                va="center",
                color="black" if light else "white",
                zorder=3,
            )
        )
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)

    colormap = colormaps[_COLORMAP]
    bars = []
    singles = []
    if qubit_norm is not None:
        singles.append(qubit_single)
        bars.append(
            figure.colorbar(
                ScalarMappable(qubit_norm, colormap),
                ax=ax,
                location="right",
                shrink=0.6,
                fraction=0.04,
                aspect=25,
                label=spec.qubit_label,
            )
        )
    if coupler_norm is not None:
        singles.append(coupler_single)
        bars.append(
            figure.colorbar(
                ScalarMappable(coupler_norm, colormap),
                ax=ax,
                location="bottom",
                shrink=0.6,
                fraction=0.04,
                aspect=40,
                label=spec.coupler_label,
            )
        )
    for bar, single in zip(bars, singles, strict=True):
        _tidy_colorbar(bar, single)
    caption = _TOPOLOGY_CAPTION
    if spec.highlight_qubits:
        caption = "Black outline: the layout. " + caption
    figure.supxlabel(caption, fontsize=8, color="#555555")

    # Size the marks from the room the grid really got once the colour bars have taken theirs.
    figure.draw_without_rendering()
    box = ax.get_window_extent()
    points_per_pixel = 72 / DPI
    cell = min(
        box.width * points_per_pixel / (max(xs) - min(xs) + 1.2),
        box.height * points_per_pixel / (max(ys) - min(ys) + 1.2),
    )
    lines.set_linewidth(cell * 0.09)
    halo.set_linewidth(cell * 0.3)
    dots.set_sizes([(cell * 0.5) ** 2])
    dots.set_linewidths([cell * 0.08 if on else 0.0 for on in ringed])
    for label in labels:
        label.set_fontsize(max(2.0, cell * 0.22))


def render_png(spec: ChartSpec, width: int, height: int) -> bytes:
    """Render ``spec`` as a PNG of ``width`` x ``height`` pixels.

    Raises:
        ImportError: If matplotlib is not installed.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415 - optional extra
    from matplotlib.figure import Figure  # noqa: PLC0415 - optional extra

    figure = Figure(figsize=(width / DPI, height / DPI), dpi=DPI, layout="constrained")
    FigureCanvasAgg(figure)
    if isinstance(spec, Topology):
        _draw_topology(figure, spec)
    else:
        charts = spec.charts if isinstance(spec, Panels) else [spec]
        axes = figure.subplots(len(charts), 1, squeeze=False)[:, 0]
        for ax, chart in zip(axes, charts, strict=True):
            _draw(ax, chart)
        if isinstance(spec, Panels):
            figure.suptitle(spec.title)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI)
    return buffer.getvalue()
