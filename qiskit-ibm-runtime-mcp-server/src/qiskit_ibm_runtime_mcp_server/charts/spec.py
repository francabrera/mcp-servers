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
"""Chart specs: what to draw, independent of the renderer and of the API data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias


MAX_LABEL_CHARS = 24
MAX_PANELS = 4


@dataclass(frozen=True)
class Bars:
    """A bar chart. ``x_label`` names the categories and ``y_label`` the values.

    The two labels keep that meaning for horizontal bars, where the renderer puts the categories
    on the vertical axis. With ``errors`` (vertical bars only), each value is drawn with a ±error bar.
    """

    title: str
    x_label: str
    y_label: str
    labels: list[str]
    values: list[float]
    errors: list[float] | None = None
    horizontal: bool = False

    def __post_init__(self) -> None:
        if not self.labels:
            raise ValueError("a chart needs at least one bar")
        if len(self.labels) != len(self.values):
            raise ValueError("labels and values must have the same length")
        if self.errors is not None and len(self.errors) != len(self.values):
            raise ValueError("errors and values must have the same length")
        if self.horizontal and self.errors is not None:
            raise ValueError("error bars are only supported on vertical bars")


@dataclass(frozen=True)
class Panels:
    """Up to :data:`MAX_PANELS` bar charts stacked in one column under one title."""

    title: str
    charts: list[Bars]

    def __post_init__(self) -> None:
        if not 1 <= len(self.charts) <= MAX_PANELS:
            raise ValueError(f"Panels takes 1 to {MAX_PANELS} charts, got {len(self.charts)}")


@dataclass(frozen=True)
class Topology:
    """A QPU's coupling graph on its grid.

    ``positions[i]`` is qubit ``i``'s ``(column, row)``, 1-based, with row 1 drawn at the top.
    ``couplers`` are ``(a, b)`` pairs with ``a < b``. ``qubit_values[i]`` and ``coupler_values[k]``
    colour the PNG; ``None`` means no value. The text renderer shows the layout and marks the
    unusable qubits and couplers. ``highlight_qubits`` and ``highlight_couplers`` mark a chosen
    layout (such as one from ``backend_find_layout``) in both renderers.
    """

    title: str
    positions: list[tuple[int, int]]
    couplers: list[tuple[int, int]]
    qubit_values: list[float | None]
    coupler_values: list[float | None]
    unusable_qubits: frozenset[int]
    unusable_couplers: frozenset[tuple[int, int]]
    qubit_label: str
    coupler_label: str
    highlight_qubits: frozenset[int] = frozenset()
    highlight_couplers: frozenset[tuple[int, int]] = frozenset()

    def __post_init__(self) -> None:
        if not self.positions:
            raise ValueError("a topology needs at least one qubit")
        if len(self.qubit_values) != len(self.positions):
            raise ValueError("qubit_values and positions must have the same length")
        if len(self.coupler_values) != len(self.couplers):
            raise ValueError("coupler_values and couplers must have the same length")
        count = len(self.positions)
        for a, b in self.couplers:
            if not 0 <= a < b < count:
                raise ValueError(f"coupler {(a, b)} must be two qubits a < b below {count}")
        if any(not 0 <= q < count for q in self.highlight_qubits):
            raise ValueError(f"highlight_qubits must be qubits below {count}")
        if not self.highlight_couplers <= set(self.couplers):
            raise ValueError("highlight_couplers must be couplers of the topology")


ChartSpec: TypeAlias = "Bars | Panels | Topology"


def shorten(label: str) -> str:
    """Cut ``label`` to :data:`MAX_LABEL_CHARS` characters, ending with an ellipsis if cut."""
    if len(label) <= MAX_LABEL_CHARS:
        return label
    return label[: MAX_LABEL_CHARS - 1] + "…"
