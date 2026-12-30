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
"""Render a :class:`Topology` as a plain-text grid: qubit numbers joined by ─ and │.

Each grid column is ``w + 2`` characters, where ``w`` is the width of the largest qubit number.
The first character of a column is free, so an ``x`` can mark an unusable qubit, or a ``*`` a
qubit of a highlighted layout, without moving the grid, and every gap between two labels is at least two characters, so the ``x`` of an unusable
coupler never shares a character with the ``x`` of an unusable qubit. Row ``r`` of the device is
text line ``2 * (r - 1)``, and the line after it holds the vertical couplers to row ``r + 1``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from qiskit_ibm_runtime_mcp_server.charts.spec import Topology


LEGEND = "x = unusable in this calibration. Values are in data; format='png' colours them."
LAYOUT_LEGEND = "* and ━ ┃ = the layout. " + LEGEND
_UNUSABLE = "x"
_IN_LAYOUT = "*"


def _legend(spec: Topology) -> str:
    return LAYOUT_LEGEND if spec.highlight_qubits or spec.highlight_couplers else LEGEND


def is_grid_neighbour(positions: list[tuple[int, int]], pair: tuple[int, int]) -> bool:
    """Return whether the two qubits of ``pair`` are next to each other on the grid."""
    (column_a, row_a), (column_b, row_b) = positions[pair[0]], positions[pair[1]]
    return abs(column_a - column_b) + abs(row_a - row_b) == 1


def _label_width(spec: Topology) -> int:
    return len(str(len(spec.positions) - 1))


def _grid_size(spec: Topology) -> tuple[int, int]:
    columns = max(column for column, _ in spec.positions)
    rows = max(row for _, row in spec.positions)
    return columns * (_label_width(spec) + 2) - 1, 2 * rows - 1


def topology_text_size(spec: Topology) -> tuple[int, int]:
    """Return the ``(width, lines)`` of :func:`render_topology_text`, title and legend included."""
    width, lines = _grid_size(spec)
    return max(width, len(spec.title), len(_legend(spec))), lines + 2


def render_topology_text(spec: Topology) -> str:
    """Draw ``spec`` as a title line, the grid, and a legend line."""
    label_width = _label_width(spec)
    cell = label_width + 2
    width, lines = _grid_size(spec)
    canvas = [[" "] * width for _ in range(lines)]

    def start(column: int) -> int:
        """The index of the first of a column's ``label_width`` label characters."""
        return (column - 1) * cell + 1

    for qubit, (column, row) in enumerate(spec.positions):
        first = start(column)
        canvas[2 * (row - 1)][first : first + label_width] = list(str(qubit).rjust(label_width))
    for pair in spec.couplers:
        if not is_grid_neighbour(spec.positions, pair):
            continue
        broken = pair in spec.unusable_couplers
        horizontal, vertical = ("━", "┃") if pair in spec.highlight_couplers else ("─", "│")
        (column_a, row_a), (column_b, row_b) = spec.positions[pair[0]], spec.positions[pair[1]]
        if row_a == row_b:
            left = min(column_a, column_b)
            right_qubit = pair[1] if column_b > column_a else pair[0]
            line = canvas[2 * (row_a - 1)]
            gap_start = start(left) + label_width
            digits_start = start(left + 1) + label_width - len(str(right_qubit))
            for index in range(gap_start, digits_start):
                line[index] = horizontal
            if broken:
                line[gap_start] = _UNUSABLE
        else:
            upper = min(row_a, row_b)
            canvas[2 * upper - 1][start(column_a) + label_width - 1] = (
                _UNUSABLE if broken else vertical
            )
    for qubit in spec.highlight_qubits:  # an unusable qubit's x, drawn next, wins
        column, row = spec.positions[qubit]
        canvas[2 * (row - 1)][start(column) + label_width - len(str(qubit)) - 1] = _IN_LAYOUT
    for qubit in spec.unusable_qubits:
        column, row = spec.positions[qubit]
        canvas[2 * (row - 1)][start(column) + label_width - len(str(qubit)) - 1] = _UNUSABLE

    grid = ["".join(line).rstrip() for line in canvas]
    return "\n".join([spec.title, *grid, _legend(spec)])
