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
"""Render a chart spec as plain text.

Bar charts are drawn here, one character cell per bar or more: one line per horizontal bar and
one column per vertical bar at the least, so no bar is hidden behind another and every label sits
beside its own bar. Plotext rasterizes each bar as a rectangle of 0.8 units, so with about one
cell per bar, neighbouring bars cover each other, and its value axis for horizontal bars can end
below the largest value. :func:`text_size` gives the size a chart needs.

Bars with error bars (vertical only) are still drawn with Plotext. Plotext keeps one figure,
``plotext.figure``, in module state, so a render clears it, draws, and builds in one synchronous
block under a lock. The ``colorless`` theme still ends each line with an ANSI reset code, so the
output is stripped of escape codes.
"""

from __future__ import annotations

import math
import re
import threading
from typing import TYPE_CHECKING, Any, cast

import plotext as plt

from qiskit_ibm_runtime_mcp_server.charts.grid import render_topology_text
from qiskit_ibm_runtime_mcp_server.charts.spec import Bars, Panels, Topology, shorten


if TYPE_CHECKING:
    from collections.abc import Callable

    from qiskit_ibm_runtime_mcp_server.charts.spec import ChartSpec


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# A tick label gets about this many characters of a horizontal axis.
_CHARS_PER_TICK_LABEL = 8
_LOCK = threading.Lock()
# Lines of a bar chart that are not plot rows: title, top and bottom frame, ticks, axis labels.
_FRAME_LINES = 5
# Plot rows a vertical bar chart (or a panel) needs at the least.
_MIN_ROWS = 3
# Lines of a vertical value axis per tick label, about.
_LINES_PER_TICK = 3


def _format_value(value: float) -> str:
    """A short label for a bar's value: whole numbers as is, others to 3 significant figures."""
    if value.is_integer() and abs(value) < 1e6:
        return str(int(value))
    return f"{value:.3g}"


def _tick_step(count: int, slots: int) -> int:
    """Show every k-th label so that at most ``slots`` labels are drawn."""
    return max(1, math.ceil(count / max(1, slots)))


def _ticks(low: float, high: float, slots: int) -> list[tuple[float, str]]:
    """Round tick values from ``low`` to ``high``, at most about ``slots`` of them, with labels."""
    raw = (high - low) / max(1, slots)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    multiple = next(m for m in (1.0, 2.0, 2.5, 5.0, 10.0) if m * magnitude >= raw * (1 - 1e-9))
    step = multiple * magnitude
    decimals = max(0, -math.floor(math.log10(step) + 1e-9) + (1 if multiple == 2.5 else 0))
    ticks = []
    index = math.ceil(low / step - 1e-9)
    while index * step <= high + step * 1e-9:
        value = index * step
        # Very small or large ticks in short form, such as 2e-09 and 1.5e+06.
        text = f"{value:.3g}" if decimals > 4 or abs(value) >= 1e6 else f"{value:.{decimals}f}"
        ticks.append((value, "0" if float(text) == 0 else text))
        index += 1
    return ticks


def _range(values: list[float]) -> tuple[float, float]:
    low, high = min(0.0, *values), max(0.0, *values)
    return low, (high if high > low else low + 1.0)


def _cells(value: float, unit: float) -> int:
    """The cells a bar of ``value`` fills: a bar that is not 0 gets at least one."""
    cells = round(abs(value) / unit)
    return max(cells, 1) if value != 0 else 0


def _place(line: list[str], start: int, text: str) -> bool:
    """Write ``text`` into ``line`` at ``start`` if it fits on blank cells with a space around."""
    end = start + len(text)
    if start < 0 or end > len(line):
        return False
    if any(cell != " " for cell in line[max(0, start - 1) : min(len(line), end + 1)]):
        return False
    line[start:end] = list(text)
    return True


def _axis_label_line(width: int, left: str, centre: str) -> str:
    line = list(left[:width].ljust(width))
    start = max(len(left) + 1, (width - len(centre)) // 2)
    if start + len(centre) <= width:
        line[start : start + len(centre)] = list(centre)
    return "".join(line)


def _category_axis(
    length: int, centres: list[int], labels: list[str], step: int
) -> tuple[str, str]:
    """The bottom frame with a tick at each shown label, and the line of labels under it."""
    frame = ["─"] * length
    names = [" "] * length
    for index in range(0, len(labels), step):
        centre, label = centres[index], labels[index]
        if _place(names, centre - (len(label) - 1) // 2, label):
            frame[centre] = "┬"
    return "".join(frame), "".join(names)


def _value_axis(
    length: int, ticks: list[tuple[float, str]], position: Callable[[float], int]
) -> tuple[str, str]:
    frame = ["─"] * length
    names = [" "] * length
    for value, text in ticks:
        column = position(value)
        if _place(names, column - (len(text) - 1) // 2, text):
            frame[column] = "┬"
    return "".join(frame), "".join(names)


def _vertical_layout(spec: Bars, width: int, height: int) -> tuple[int, int, float, float]:
    """``(rows, axis_chars, low, high)``: plot rows, value-axis width, and the value range."""
    rows = max(_MIN_ROWS, height - _FRAME_LINES)
    low, high = _range(spec.values)
    if low >= 0:  # a line of headroom for the value labels
        high += (high - low) / max(1, rows - 1)
    ticks = _ticks(low, high, max(1, rows // _LINES_PER_TICK))
    return rows, max(len(text) for _, text in ticks), low, high


def _horizontal_columns(spec: Bars, width: int) -> int:
    """Plot columns of a horizontal chart: the width less the labels and the frame."""
    return max(1, width - max(len(shorten(label)) for label in spec.labels) - 2)


def _bars_size(spec: Bars, width: int, height: int) -> tuple[int, int]:
    if spec.errors is not None:
        return width, height
    count = len(spec.labels)
    if spec.horizontal:
        return width, max(height, count + _FRAME_LINES)
    rows, axis, _, _ = _vertical_layout(spec, width, height)
    return max(width, count + axis + 2), max(height, rows + _FRAME_LINES)


def _panel_heights(spec: Panels, height: int) -> list[int]:
    count = len(spec.charts)
    share, extra = divmod(height - 1, count)
    return [share + (1 if index < extra else 0) for index in range(count)]


def text_size(spec: ChartSpec, width: int, height: int) -> tuple[int, int]:
    """The ``(width, height)`` :func:`render_text` draws ``spec`` at, given the size asked for.

    It is the size asked for, or more where a bar chart needs it: a line per horizontal bar, a
    column per vertical bar, and a few lines per panel. A ``Topology`` follows its grid instead.
    """
    if isinstance(spec, Topology):
        return width, height
    if isinstance(spec, Bars):
        return _bars_size(spec, width, height)
    # The title line, and each panel at least the lines the tallest-needing panel needs.
    needed = 1 + len(spec.charts) * max(_bars_size(chart, width, 0)[1] for chart in spec.charts)
    height = max(height, needed)
    sizes = [
        _bars_size(chart, width, panel)
        for chart, panel in zip(spec.charts, _panel_heights(spec, height), strict=True)
    ]
    return max(w for w, _ in sizes), height


def _vertical(spec: Bars, width: int, height: int) -> list[str]:
    count = len(spec.values)
    rows, axis, low, high = _vertical_layout(spec, width, height)
    columns = max(count, width - axis - 2)
    width = columns + axis + 2
    unit = (high - low) / rows
    zero = round(-low / unit)
    slot = columns // count
    bar = slot - 1 if slot >= 2 else 1
    first = (columns - slot * count) // 2
    starts = [first + index * slot for index in range(count)]
    centres = [start + (bar - 1) // 2 for start in starts]
    texts = [_format_value(value) for value in spec.values]
    labelled = low >= 0 and max(len(text) for text in texts) + 1 <= slot

    grid = [[" "] * columns for _ in range(rows)]  # grid[0] is the bottom row
    for start, centre, value, text in zip(starts, centres, spec.values, texts, strict=True):
        cells = _cells(value, unit)
        filled = (
            range(zero, min(rows, zero + cells))
            if value >= 0
            else range(max(0, zero - cells), zero)
        )
        for row in filled:
            grid[row][start : start + bar] = ["█"] * bar
        if labelled and zero + cells < rows:
            _place(grid[zero + cells], centre - (len(text) - 1) // 2, text)

    ticks = {
        max(0, min(rows - 1, round((value - low) / unit) - 1)): text
        for value, text in _ticks(low, high, max(1, rows // _LINES_PER_TICK))
    }
    lines = [spec.title[:width].center(width), " " * axis + "┌" + "─" * columns + "┐"]
    for row in range(rows - 1, -1, -1):
        edge = ticks[row].rjust(axis) + "┤" if row in ticks else " " * axis + "│"
        lines.append(edge + "".join(grid[row]) + "│")
    labels = [shorten(label) for label in spec.labels]
    step = _tick_step(count, width // _CHARS_PER_TICK_LABEL)
    frame, names = _category_axis(columns, centres, labels, step)
    lines.append(" " * axis + "└" + frame + "┘")
    lines.append(" " * (axis + 1) + names)
    lines.append(_axis_label_line(width, spec.y_label, spec.x_label))
    return lines


def _horizontal(spec: Bars, width: int, height: int) -> list[str]:
    count = len(spec.values)
    labels = [shorten(label) for label in spec.labels]
    label_chars = max(len(label) for label in labels)
    columns = _horizontal_columns(spec, width)
    rows = max(count, height - _FRAME_LINES)
    low, high = _range(spec.values)
    texts = [_format_value(value) for value in spec.values]
    labelled = low >= 0
    longest = max(len(text) for text in texts)
    bar_columns = max(1, columns - longest - 1) if labelled else columns
    unit = (high - low) / bar_columns
    zero = round(-low / unit)
    lines_per_bar = rows // count
    offset = (lines_per_bar - 1) // 2

    plot = [" " * label_chars + "│" + " " * columns + "│" for _ in range(rows)]
    for index, (label, value, text) in enumerate(zip(labels, spec.values, texts, strict=True)):
        line = [" "] * columns
        cells = _cells(value, unit)
        if value >= 0:
            line[zero : min(columns, zero + cells)] = ["█"] * (min(columns, zero + cells) - zero)
            if labelled:
                _place(line, zero + cells + 1, text)
        else:
            line[max(0, zero - cells) : zero] = ["█"] * (zero - max(0, zero - cells))
        plot[index * lines_per_bar + offset] = label.rjust(label_chars) + "┤" + "".join(line) + "│"

    def column(value: float) -> int:
        return max(0, min(columns - 1, round((value - low) / unit) - 1))

    ticks = _ticks(low, low + unit * columns, max(1, columns // _CHARS_PER_TICK_LABEL))
    frame, names = _value_axis(columns, ticks, column)
    return [
        spec.title[:width].center(width),
        " " * label_chars + "┌" + "─" * columns + "┐",
        *plot,
        " " * label_chars + "└" + frame + "┘",
        " " * (label_chars + 1) + names,
        _axis_label_line(width, spec.x_label, spec.y_label),
    ]


def _draw_errors(fig: Any, spec: Bars, width: int) -> None:
    """Draw vertical bars with ±error bars with Plotext."""
    labels = [shorten(label) for label in spec.labels]
    count = len(labels)
    positions = list(range(1, count + 1))
    errors = cast("list[float]", spec.errors)
    # Plotext's yerr is the bar's total length, so double it to draw value ± error.
    fig.draw(fig.error(positions, spec.values, [2 * e for e in errors]))
    # Plotext fits the axis to the values only, which cuts off the error bars.
    low = min(v - e for v, e in zip(spec.values, errors, strict=True))
    high = max(v + e for v, e in zip(spec.values, errors, strict=True))
    margin = (high - low) * 0.05 or 1.0
    fig.ruler("y").lim(low - margin, high + margin)
    step = _tick_step(count, width // _CHARS_PER_TICK_LABEL)
    fig.ruler("x").ticks(positions[::step], labels[::step])
    fig.label(spec.x_label, axis="x")
    fig.label(spec.y_label, axis="y")
    fig.title(spec.title)


def _plotext(spec: Bars, width: int, height: int) -> list[str]:
    with _LOCK:
        plt.figure.clear()
        try:
            # Plotext shrinks a plot to the terminal (80x24 without one); the caller sets the size.
            plt.terminal.limit(False, False)
            fig = plt.figure
            fig.plot_size(width, height)
            fig.theme("colorless")
            _draw_errors(fig, spec, width)
            text = str(fig.build().string())
        finally:
            plt.figure.clear()
    return _ANSI_ESCAPE.sub("", text).splitlines()


def _bars(spec: Bars, width: int, height: int) -> list[str]:
    if spec.errors is not None:
        return _plotext(spec, width, height)
    width, height = _bars_size(spec, width, height)
    return _horizontal(spec, width, height) if spec.horizontal else _vertical(spec, width, height)


def render_text(spec: ChartSpec, width: int, height: int) -> str:
    """Render ``spec`` as plain text at :func:`text_size` (``width`` by ``height`` or more).

    A ``Bars`` or ``Panels`` chart without error bars has exactly that many lines. A ``Topology``
    is drawn on its own grid
    (:func:`~qiskit_ibm_runtime_mcp_server.charts.grid.render_topology_text`); its size follows
    the device, and ``width`` and ``height`` do not apply.
    """
    if isinstance(spec, Topology):
        return render_topology_text(spec)
    width, height = text_size(spec, width, height)
    if isinstance(spec, Bars):
        lines = _bars(spec, width, height)
    else:
        lines = [spec.title[:width].center(width)]
        for chart, panel in zip(spec.charts, _panel_heights(spec, height), strict=True):
            lines.extend(_bars(chart, width, panel))
    return "\n".join(line.rstrip() for line in lines)
