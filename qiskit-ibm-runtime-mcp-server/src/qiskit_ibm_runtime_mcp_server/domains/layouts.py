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
"""Find good qubit layouts (chains, rings, and compact groups) on a backend from its calibration.

The search works on a :class:`LayoutGraph`: every usable qubit has a cost, and every usable
coupler has a cost. Costs are nonnegative. A chain's or ring's cost is the sum of the costs of its
qubits and links. A compact group's cost is the sum of the costs of its qubits and of every coupler
inside it, plus a connectivity penalty. :func:`search_layouts` returns the cheapest layouts.

It first runs a beam search, which is fast and gives good candidates. Then it runs an exact
branch-and-bound search, seeded with those candidates. If the exact search finishes within its
node budget, the result is exact. Otherwise the result is the best of what both found, and it is
marked heuristic.
"""

from __future__ import annotations

import asyncio
import heapq
import math
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import rustworkx as rx

from qiskit_ibm_runtime_mcp_server.domains.backends import get_backend_properties
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from qiskit_ibm_runtime_mcp_server.auth.iam import IamTokenProvider
    from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient


LAYOUT_SHAPES = ("line", "ring", "compact", "ladder", "grid")
# Shapes whose qubits form a rows x cols grid, listed row by row. A ladder has two rows.
GRID_SHAPES = ("ladder", "grid")
DISTINCT_MODES = ("any", "disjoint")
# The most layouts one call can score with ``score``.
MAX_SCORED_LAYOUTS = 50
# How much a compact group's connectivity penalty counts. See SCORE_DEFINITION.
DEFAULT_CONNECTIVITY_WEIGHT = 0.05

# Branch-and-bound steps before the exact search gives up: about a second in CPython. A step of
# the compact search costs more, so it gets fewer. With distinct="disjoint" the steps of all the
# searches share one budget.
_DEFAULT_NODE_BUDGET = 1_500_000
_COMPACT_NODE_BUDGET = 500_000
_BEAM_WIDTH = 1_000
_MIN_BEAM_WIDTH = 200
# Beam width times chain length: keeps long searches to about a second.
_BEAM_WORK = 30_000
# The same for compact groups, whose states cost more to grow.
_COMPACT_BEAM_WIDTH = 400
_MIN_COMPACT_BEAM_WIDTH = 50
_COMPACT_BEAM_WORK = 6_000
# Grid embeddings to enumerate before the grid search gives up. A 156-qubit square lattice has a
# few thousand embeddings of a small grid (each placement, with its 4 or 8 symmetries).
_GRID_MAPPING_BUDGET = 200_000


@dataclass(frozen=True)
class LayoutGraph:
    """Usable qubits and couplers, with the cost of each.

    ``edge_cost`` is keyed by the pair with the smaller qubit first. ``adjacency`` lists each
    qubit's neighbors, cheapest link first.
    """

    node_cost: dict[int, float]
    edge_cost: dict[tuple[int, int], float]
    adjacency: dict[int, list[int]] = field(default_factory=dict)

    @classmethod
    def from_costs(
        cls, node_cost: dict[int, float], edge_cost: dict[tuple[int, int], float]
    ) -> LayoutGraph:
        """Build the graph. Couplers whose qubits are not in ``node_cost`` are dropped."""
        edges = {
            (min(a, b), max(a, b)): cost
            for (a, b), cost in edge_cost.items()
            if a != b and a in node_cost and b in node_cost
        }
        adjacency: dict[int, list[int]] = {q: [] for q in node_cost}
        for a, b in edges:
            adjacency[a].append(b)
            adjacency[b].append(a)
        for q, neighbors in adjacency.items():

            def step_cost(u: int, q: int = q) -> tuple[float, int]:
                return edges[min(q, u), max(q, u)] + node_cost[u], u

            neighbors.sort(key=step_cost)
        return cls(dict(node_cost), edges, adjacency)

    def link(self, a: int, b: int) -> float:
        return self.edge_cost[(a, b) if a < b else (b, a)]

    def without(self, qubits: Iterable[int]) -> LayoutGraph:
        """The graph with ``qubits`` and their couplers removed."""
        gone = set(qubits)
        nodes = {q: cost for q, cost in self.node_cost.items() if q not in gone}
        return LayoutGraph.from_costs(nodes, self.edge_cost)


@dataclass(frozen=True)
class SearchResult:
    """The cheapest layouts found, cheapest first, as ``(cost, qubits)``.

    ``exact`` is ``True`` if no layout of the shape is cheaper than the ones returned (ties
    aside). That includes the case where no layout exists. ``explored`` counts the exact
    search's expansions.
    """

    layouts: list[tuple[float, tuple[int, ...]]]
    exact: bool
    explored: int


class _BudgetSpentError(Exception):
    pass


def _canonical(path: tuple[int, ...], ring: bool) -> tuple[int, ...]:
    """One spelling per layout: a line is the same reversed, a ring also when rotated."""
    if not ring:
        return min(path, path[::-1])
    i = path.index(min(path))
    rotated = path[i:] + path[:i]
    return min(rotated, (rotated[0], *rotated[1:][::-1]))


def _walk_bounds(graph: LayoutGraph, steps: int) -> list[dict[int, float]]:
    """``bounds[r][v]``: the cheapest walk of ``r`` more links from ``v``, qubit costs included.

    A walk may revisit qubits, so it costs no more than any chain or ring that continues from
    ``v``. That makes it an admissible bound for the branch-and-bound search and a good guide for
    the beam.
    """
    bounds = [dict.fromkeys(graph.node_cost, 0.0)]
    for _ in range(steps):
        previous = bounds[-1]
        bounds.append(
            {
                v: min(
                    (graph.link(v, u) + graph.node_cost[u] + previous[u] for u in neighbors),
                    default=math.inf,
                )
                for v, neighbors in graph.adjacency.items()
            }
        )
    return bounds


class _Best:
    """The ``top`` cheapest distinct layouts seen so far. ``key`` spells each layout one way."""

    def __init__(self, top: int, key: Callable[[tuple[int, ...]], tuple[int, ...]]) -> None:
        self.top = top
        self.key = key
        self._heap: list[tuple[float, tuple[int, ...]]] = []  # (-cost, canonical path)
        self._seen: set[tuple[int, ...]] = set()

    @property
    def threshold(self) -> float:
        """A layout must cost less than this to enter."""
        return -self._heap[0][0] if len(self._heap) >= self.top else math.inf

    def offer(self, cost: float, path: tuple[int, ...]) -> None:
        key = self.key(path)
        if key in self._seen or cost >= self.threshold:
            return
        self._seen.add(key)
        heapq.heappush(self._heap, (-cost, key))
        if len(self._heap) > self.top:
            _, dropped = heapq.heappop(self._heap)
            self._seen.discard(dropped)

    def sorted(self) -> list[tuple[float, tuple[int, ...]]]:
        return sorted(((-neg, path) for neg, path in self._heap), key=lambda item: item)


def _can_reach(graph: LayoutGraph, end: int, mask: int, remaining: int) -> bool:
    """Whether at least ``remaining`` qubits off the chain are connected to ``end`` through
    qubits off the chain. If not, the chain cannot grow to full length from ``end``."""
    if remaining == 0:
        return True
    seen = mask
    frontier = [end]
    found = 0
    while frontier:
        v = frontier.pop()
        for u in graph.adjacency[v]:
            bit = 1 << u
            if not seen & bit:
                seen |= bit
                found += 1
                if found >= remaining:
                    return True
                frontier.append(u)
    return False


# A chain in the beam as a linked list from its end: ``(qubit, rest)``.
_Linked = tuple[int, "_Linked | None"]
# ``(cost, mask of the chain's qubits, start, end, chain)``.
_BeamState = tuple[float, int, int, int, _Linked]


def _beam(
    graph: LayoutGraph, n: int, ring: bool, bounds: list[dict[int, float]], best: _Best
) -> None:
    """Grow chains one qubit at a time, keeping the most promising ones that can still grow.

    A state is ``(cost, mask, start, end, path)``; ``path`` is a linked list ``(qubit, rest)``.
    States with the same qubits and the same open ends have the same futures, so only the cheapest
    is kept. A state's promise is its cost plus the walk bound from its end.
    """
    width = max(_MIN_BEAM_WIDTH, min(_BEAM_WIDTH, _BEAM_WORK // n))
    states: list[_BeamState] = [
        (graph.node_cost[v], 1 << v, v, v, (v, None))
        for v in graph.node_cost
        if bounds[n - 1][v] < math.inf
    ]
    for length in range(2, n + 1):
        remaining = n - length
        grown: dict[tuple[int, int, int], _BeamState] = {}
        for cost, mask, start, end, path in states:
            for u in graph.adjacency[end]:
                bit = 1 << u
                if mask & bit or (ring and u < start):
                    continue
                new_cost = cost + graph.link(end, u) + graph.node_cost[u]
                key = (mask | bit, start if ring else -1, u)
                held = grown.get(key)
                if held is None or new_cost < held[0]:
                    grown[key] = (new_cost, mask | bit, start, u, (u, path))
        bound = bounds[remaining]
        ranked = sorted(grown.values(), key=lambda state: state[0] + bound[state[3]])
        states = []
        for state in ranked:
            if _can_reach(graph, state[3], state[1], remaining):
                states.append(state)
                if len(states) == width:
                    break
    for cost, _, start, end, linked in states:
        if ring and (n < 3 or start not in graph.adjacency[end]):
            continue
        qubits: list[int] = []
        node: _Linked | None = linked
        while node is not None:
            qubits.append(node[0])
            node = node[1]
        best.offer(cost + (graph.link(end, start) if ring else 0.0), tuple(reversed(qubits)))


def _branch_and_bound(
    graph: LayoutGraph,
    n: int,
    ring: bool,
    bounds: list[dict[int, float]],
    best: _Best,
    *,
    budget: int,
) -> int:
    """Depth-first search over every chain (or ring), pruning with the walk bounds.

    A line is accepted only when its first qubit is smaller than its last, and a ring only from
    its smallest qubit with its second qubit smaller than its last, so each layout is accepted
    once. Raises :class:`_BudgetSpentError` after ``budget`` expansions. Returns the expansions made.
    """
    explored = 0
    path: list[int] = []
    on_path: set[int] = set()

    def extend(cost: float, end: int) -> None:
        nonlocal explored
        if len(path) == n:
            if ring:
                if n < 3 or path[0] not in graph.adjacency[end] or path[1] > path[-1]:
                    return
                best.offer(cost + graph.link(end, path[0]), tuple(path))
            elif n == 1 or path[0] < path[-1]:
                best.offer(cost, tuple(path))
            return
        explored += 1
        if explored > budget:
            raise _BudgetSpentError
        remaining = n - len(path) - 1
        for u in graph.adjacency[end]:
            if u in on_path or (ring and u < path[0]):
                continue
            new_cost = cost + graph.link(end, u) + graph.node_cost[u]
            if new_cost + bounds[remaining][u] >= best.threshold:
                continue
            path.append(u)
            on_path.add(u)
            extend(new_cost, u)
            path.pop()
            on_path.discard(u)

    starts = sorted(graph.node_cost, key=lambda v: graph.node_cost[v] + bounds[n - 1][v])
    for v in starts:
        if graph.node_cost[v] + bounds[n - 1][v] >= best.threshold:
            break
        path.append(v)
        on_path.add(v)
        extend(graph.node_cost[v], v)
        path.pop()
        on_path.discard(v)
    return explored


# ---- Position weights ----------------------------------------------------------------------


@dataclass(frozen=True)
class PositionWeights:
    """How much each position of a chain or ring counts, in chain order.

    ``qubits[i]`` multiplies the cost of the qubit at position ``i``, and ``links[i]`` the cost of
    the link from position ``i`` to ``i + 1``. A ring's last link closes it, from the last
    position back to the first.
    """

    qubits: tuple[float, ...]
    links: tuple[float, ...]

    @classmethod
    def build(
        cls,
        n: int,
        ring: bool,
        qubit_weights: Iterable[float] | None,
        link_weights: Iterable[float] | None,
    ) -> PositionWeights:
        """Weights for ``n`` qubits; a list left out counts every position once."""
        links = n if ring else n - 1
        return cls(
            tuple(qubit_weights) if qubit_weights is not None else (1.0,) * n,
            tuple(link_weights) if link_weights is not None else (1.0,) * links,
        )

    def key(self, ring: bool) -> Callable[[tuple[int, ...]], tuple[int, ...]]:
        """How to spell a layout once: as given, unless the weights make two spellings equal."""
        if ring:
            if len(set(self.qubits)) <= 1 and len(set(self.links)) <= 1:
                return lambda path: _canonical(path, ring=True)
        elif self.qubits == self.qubits[::-1] and self.links == self.links[::-1]:
            return lambda path: _canonical(path, ring=False)
        return lambda path: path


def _position_bounds(
    graph: LayoutGraph, n: int, weights: PositionWeights
) -> list[dict[int, float]]:
    """``bounds[k][v]``: the cheapest walk that fills positions ``k + 1`` to ``n - 1`` from ``v``
    at position ``k``, weighted by position. A ring's closing link is left out, which keeps the
    bound admissible because costs and weights are nonnegative."""
    bounds: list[dict[int, float]] = [{} for _ in range(n)]
    bounds[n - 1] = dict.fromkeys(graph.node_cost, 0.0)
    for k in range(n - 2, -1, -1):
        following, link_weight, qubit_weight = (
            bounds[k + 1],
            weights.links[k],
            weights.qubits[k + 1],
        )
        bounds[k] = {
            v: min(
                (
                    link_weight * graph.link(v, u)
                    + qubit_weight * graph.node_cost[u]
                    + following[u]
                    for u in neighbors
                ),
                default=math.inf,
            )
            for v, neighbors in graph.adjacency.items()
        }
    return bounds


def _weighted_beam(
    graph: LayoutGraph,
    n: int,
    ring: bool,
    *,
    weights: PositionWeights,
    bounds: list[dict[int, float]],
    best: _Best,
) -> None:
    """:func:`_beam` with costs weighted by position, so every start and direction counts."""
    width = max(_MIN_BEAM_WIDTH, min(_BEAM_WIDTH, _BEAM_WORK // n))
    states: list[_BeamState] = [
        (weights.qubits[0] * graph.node_cost[v], 1 << v, v, v, (v, None))
        for v in graph.node_cost
        if bounds[0][v] < math.inf
    ]
    for k in range(1, n):
        remaining = n - k - 1
        link_weight, qubit_weight = weights.links[k - 1], weights.qubits[k]
        grown: dict[tuple[int, int, int], _BeamState] = {}
        for cost, mask, start, end, path in states:
            for u in graph.adjacency[end]:
                bit = 1 << u
                if mask & bit:
                    continue
                new_cost = (
                    cost + link_weight * graph.link(end, u) + qubit_weight * graph.node_cost[u]
                )
                key = (mask | bit, start if ring else -1, u)
                held = grown.get(key)
                if held is None or new_cost < held[0]:
                    grown[key] = (new_cost, mask | bit, start, u, (u, path))
        bound = bounds[k]
        ranked = sorted(grown.values(), key=lambda state: state[0] + bound[state[3]])
        states = []
        for state in ranked:
            if _can_reach(graph, state[3], state[1], remaining):
                states.append(state)
                if len(states) == width:
                    break
    for cost, _, start, end, linked in states:
        if ring and (n < 3 or start not in graph.adjacency[end]):
            continue
        qubits: list[int] = []
        node: _Linked | None = linked
        while node is not None:
            qubits.append(node[0])
            node = node[1]
        closing = weights.links[n - 1] * graph.link(end, start) if ring else 0.0
        best.offer(cost + closing, tuple(reversed(qubits)))


def _weighted_branch_and_bound(
    graph: LayoutGraph,
    n: int,
    ring: bool,
    *,
    weights: PositionWeights,
    bounds: list[dict[int, float]],
    best: _Best,
    budget: int,
) -> int:
    """:func:`_branch_and_bound` with costs weighted by position.

    Reversing a line or rotating a ring changes its cost, so there is no symmetry pruning; the
    ``best`` key merges spellings only when the weights make them equal.
    """
    explored = 0
    path: list[int] = []
    on_path: set[int] = set()

    def extend(cost: float, end: int) -> None:
        nonlocal explored
        k = len(path)
        if k == n:
            if not ring:
                best.offer(cost, tuple(path))
            elif n >= 3 and path[0] in graph.adjacency[end]:
                best.offer(cost + weights.links[n - 1] * graph.link(end, path[0]), tuple(path))
            return
        explored += 1
        if explored > budget:
            raise _BudgetSpentError
        link_weight, qubit_weight, bound = weights.links[k - 1], weights.qubits[k], bounds[k]
        for u in graph.adjacency[end]:
            if u in on_path:
                continue
            new_cost = cost + link_weight * graph.link(end, u) + qubit_weight * graph.node_cost[u]
            if new_cost + bound[u] >= best.threshold:
                continue
            path.append(u)
            on_path.add(u)
            extend(new_cost, u)
            path.pop()
            on_path.discard(u)

    def start_cost(v: int) -> float:
        return weights.qubits[0] * graph.node_cost[v] + bounds[0][v]

    for v in sorted(graph.node_cost, key=start_cost):
        if start_cost(v) >= best.threshold:
            break
        path.append(v)
        on_path.add(v)
        extend(weights.qubits[0] * graph.node_cost[v], v)
        path.pop()
        on_path.discard(v)
    return explored


def chain_cost(
    graph: LayoutGraph, path: tuple[int, ...], ring: bool, weights: PositionWeights | None = None
) -> float:
    """A chain's or ring's cost in the order given, weighted by position if ``weights`` is set."""
    links = list(pairwise(path))
    if ring:
        links.append((path[-1], path[0]))
    if weights is None:
        return sum(graph.node_cost[q] for q in path) + sum(graph.link(a, b) for a, b in links)
    return sum(w * graph.node_cost[q] for w, q in zip(weights.qubits, path, strict=True)) + sum(
        w * graph.link(a, b) for w, (a, b) in zip(weights.links, links, strict=True)
    )


# ---- Compact groups ----------------------------------------------------------------------------


def connectivity_penalty(num_qubits: int, couplers: int, distance_sum: float) -> float:
    """``(average_path_length - 1) + (1 - connectivity_ratio)``. 0 for a fully connected group.

    ``distance_sum`` is the sum of the shortest-path lengths inside the group over all pairs.
    """
    if num_qubits < 2:
        return 0.0
    pairs = num_qubits * (num_qubits - 1) / 2
    return (distance_sum / pairs - 1) + (1 - couplers / pairs)


def _group_distance_sum(graph: LayoutGraph, group: Iterable[int]) -> int:
    """The sum over all pairs of the group of their shortest-path length inside the group."""
    members = set(group)
    total = 0
    for source in members:
        seen = {source}
        frontier = [source]
        depth = 0
        while frontier:
            depth += 1
            nxt = []
            for v in frontier:
                for u in graph.adjacency[v]:
                    if u in members and u not in seen:
                        seen.add(u)
                        nxt.append(u)
                        total += depth
            frontier = nxt
    return total // 2


def _internal_couplers(graph: LayoutGraph, group: Iterable[int]) -> list[tuple[int, int]]:
    members = set(group)
    return sorted((q, u) for q in members for u in graph.adjacency[q] if u in members and q < u)


def compact_cost(graph: LayoutGraph, group: tuple[int, ...], connectivity_weight: float) -> float:
    """A group's cost: its qubits, every coupler inside it, and the connectivity penalty."""
    couplers = _internal_couplers(graph, group)
    cost = sum(graph.node_cost[q] for q in group) + sum(graph.edge_cost[e] for e in couplers)
    penalty = connectivity_penalty(len(group), len(couplers), _group_distance_sum(graph, group))
    return cost + connectivity_weight * penalty


def _distances(graph: LayoutGraph) -> dict[int, dict[int, int]]:
    """Shortest-path lengths between all usable qubits, through usable couplers."""
    table: dict[int, dict[int, int]] = {}
    for source in graph.node_cost:
        row = {source: 0}
        frontier = [source]
        while frontier:
            nxt = []
            for v in frontier:
                for u in graph.adjacency[v]:
                    if u not in row:
                        row[u] = row[v] + 1
                        nxt.append(u)
            frontier = nxt
        table[source] = row
    return table


def _girth(graph: LayoutGraph) -> float:
    """The length of the shortest cycle, or infinity for a forest.

    A breadth-first search from every qubit: a coupler to an already-seen qubit that is not the
    parent closes a cycle of at most ``depth[u] + depth[v] + 1``, and the shortest cycle is found
    exactly from any of its own qubits.
    """
    girth = math.inf
    for source in graph.node_cost:
        depth = {source: 0}
        parent = {source: -1}
        frontier = [source]
        while frontier:
            nxt = []
            for v in frontier:
                for u in graph.adjacency[v]:
                    if u not in depth:
                        depth[u] = depth[v] + 1
                        parent[u] = v
                        nxt.append(u)
                    elif parent[v] != u:
                        girth = min(girth, depth[u] + depth[v] + 1)
            frontier = nxt
    return girth


class _CompactBounds:
    """Lower bounds on the cost of any connected group of ``n`` qubits that contains a given one.

    The cost of the qubits and couplers still to add is at least the sum of the ``n - k``
    cheapest "qubit plus its cheapest coupler" costs, because each added qubit brings itself and
    at least one coupler. For the connectivity penalty, the distances between the qubits already
    in the group are at least their distances on the whole device, each other pair is at least 1
    apart and at least 2 if not coupled, and the group can gain at most ``cap`` more couplers: no
    more than the pairs left, ``max_degree`` per added qubit, and, if ``n`` is below the girth
    (the shortest cycle), only enough to make a tree.
    """

    def __init__(self, graph: LayoutGraph, n: int, weight: float) -> None:
        self.n = n
        self.weight = weight
        self.distances = _distances(graph)
        self.girth = _girth(graph)
        self.max_degree = max((len(adj) for adj in graph.adjacency.values()), default=0)
        adds = sorted(
            graph.node_cost[u]
            + min((graph.link(u, w) for w in graph.adjacency[u]), default=math.inf)
            for u in graph.node_cost
        )
        self.prefix = [0.0]
        for cost in adds[: n - 1]:
            self.prefix.append(self.prefix[-1] + cost)

    def lower(self, cost: float, k: int, couplers: int, distance_sum: float) -> float:
        n = self.n
        if n - k >= len(self.prefix):
            return math.inf
        bound = cost + self.prefix[n - k]
        if self.weight == 0 or n < 2:
            return bound
        pairs = n * (n - 1) / 2
        remaining_pairs = pairs - k * (k - 1) / 2
        cap = min(remaining_pairs, (n - k) * self.max_degree)
        if n < self.girth:
            cap = min(cap, n - 1 - couplers)
        cap = max(cap, 0)
        least_distance = distance_sum + remaining_pairs + max(0.0, remaining_pairs - cap)
        penalty = (least_distance / pairs - 1) + (1 - (couplers + cap) / pairs)
        return bound + self.weight * max(penalty, 0.0)


# ``(cost of the qubits and couplers, couplers, device-distance sum, qubits)``.
_GroupState = tuple[float, int, int, tuple[int, ...]]


def _compact_beam(
    graph: LayoutGraph, n: int, weight: float, bounds: _CompactBounds, best: _Best
) -> None:
    """Grow groups one neighboring qubit at a time, keeping the most promising.

    A group's cost of qubits and couplers and its distance sum depend only on its qubits, so the
    same group reached twice is kept once. Groups are ranked by their cost so far plus the
    connectivity penalty, with distances on the whole device standing in for the distances
    inside the group. The final groups are scored exactly.
    """
    width = max(_MIN_COMPACT_BEAM_WIDTH, min(_COMPACT_BEAM_WIDTH, _COMPACT_BEAM_WORK // n))
    distances = bounds.distances
    states: dict[int, _GroupState] = {
        1 << v: (graph.node_cost[v], 0, 0, (v,)) for v in graph.node_cost
    }
    for k in range(2, n + 1):
        grown: dict[int, _GroupState] = {}
        for mask, (cost, couplers, distance_sum, members) in states.items():
            for x in members:
                for u in graph.adjacency[x]:
                    new_mask = mask | (1 << u)
                    if new_mask == mask or new_mask in grown:
                        continue
                    added, links = graph.node_cost[u], 0
                    for w in graph.adjacency[u]:
                        if mask >> w & 1:
                            added += graph.link(u, w)
                            links += 1
                    row = distances[u]
                    grown[new_mask] = (
                        cost + added,
                        couplers + links,
                        distance_sum + sum(row[w] for w in members),
                        (*members, u),
                    )

        def promise(state: _GroupState, k: int = k) -> float:
            return state[0] + weight * connectivity_penalty(k, state[1], state[2])

        kept = heapq.nsmallest(width, grown.items(), key=lambda item: promise(item[1]))
        states = dict(kept)
    for _, _, _, members in states.values():
        group = tuple(sorted(members))
        best.offer(compact_cost(graph, group, weight), group)


def _compact_branch_and_bound(
    graph: LayoutGraph,
    n: int,
    weight: float,
    bounds: _CompactBounds,
    best: _Best,
    *,
    budget: int,
) -> int:
    """Visit every connected group of ``n`` qubits once (the ESU enumeration), with pruning.

    Groups are enumerated from their smallest qubit ``v``. A group grows only by qubits above
    ``v`` from its extension list; adding ``w`` extends the list with the neighbors of ``w`` that
    are neither in the group nor next to it, so no group is reached twice (Wernicke, 2006).
    Every group in a subtree contains the current one, so :class:`_CompactBounds` prunes it.
    Raises :class:`_BudgetSpentError` after ``budget`` steps. Returns the steps made.
    """
    explored = 0
    closed = {q: (1 << q) | sum(1 << u for u in graph.adjacency[q]) for q in graph.node_cost}
    distances = bounds.distances

    def grow(
        members: list[int],
        mask: int,
        *,
        blocked: int,
        extension: list[int],
        cost: float,
        couplers: int,
        distance_sum: int,
    ) -> None:
        nonlocal explored
        explored += 1
        if explored > budget:
            raise _BudgetSpentError
        if bounds.lower(cost, len(members), couplers, distance_sum) >= best.threshold:
            return
        if len(members) == n:
            group = tuple(sorted(members))
            score = cost
            if weight:
                inside = _group_distance_sum(graph, group)
                score += weight * connectivity_penalty(n, couplers, inside)
            best.offer(score, group)
            return
        for i, w in enumerate(extension):
            added, links = graph.node_cost[w], 0
            for u in graph.adjacency[w]:
                if mask >> u & 1:
                    added += graph.link(w, u)
                    links += 1
            exclusive = [u for u in graph.adjacency[w] if u > members[0] and not blocked >> u & 1]
            row = distances[w]
            members.append(w)
            grow(
                members,
                mask | (1 << w),
                blocked=blocked | closed[w],
                extension=extension[i + 1 :] + exclusive,
                cost=cost + added,
                couplers=couplers + links,
                distance_sum=distance_sum + sum(row[x] for x in members[:-1]),
            )
            members.pop()

    for v in sorted(graph.node_cost, key=lambda q: graph.node_cost[q]):
        extension = [u for u in graph.adjacency[v] if u > v]
        grow(
            [v],
            1 << v,
            blocked=closed[v],
            extension=extension,
            cost=graph.node_cost[v],
            couplers=0,
            distance_sum=0,
        )
    return explored


# ---- Ladders and grids -------------------------------------------------------------------------


def grid_links(rows: int, cols: int) -> list[tuple[int, int]]:
    """The links of a ``rows`` x ``cols`` grid, as pairs of row-major positions."""
    links = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                links.append((i, i + 1))
            if r + 1 < rows:
                links.append((i, i + cols))
    return links


def grid_cost(graph: LayoutGraph, layout: tuple[int, ...], rows: int) -> float:
    """A grid's cost: its qubits and its row and column links, with ``layout`` row-major."""
    cols = len(layout) // rows
    return sum(graph.node_cost[q] for q in layout) + sum(
        graph.link(layout[i], layout[j]) for i, j in grid_links(rows, cols)
    )


def _grid_search(graph: LayoutGraph, n: int, rows: int, top: int, *, budget: int) -> SearchResult:
    """Every embedding of the grid in the usable graph, by VF2, scored; the ``top`` cheapest.

    Embeddings that use the same qubits and links (the grid's flips and rotations) count once,
    spelled by the smallest row-major tuple. Stops after ``budget`` embeddings, and is then not
    exact. A graph without 4-cycles (heavy-hex) has no grid, so it is not searched.
    """
    if n > len(graph.node_cost) or _girth(graph) > 4:
        return SearchResult([], exact=True, explored=0)
    cols = n // rows
    qubits = sorted(graph.node_cost)
    index = {q: i for i, q in enumerate(qubits)}
    device: rx.PyGraph = rx.PyGraph()
    device.add_nodes_from(qubits)
    device.add_edges_from_no_data([(index[a], index[b]) for a, b in graph.edge_cost])
    pattern: rx.PyGraph = rx.PyGraph()
    pattern.add_nodes_from(range(n))
    links = grid_links(rows, cols)
    pattern.add_edges_from_no_data(links)

    found: dict[tuple[tuple[int, ...], tuple[tuple[int, int], ...]], tuple[float, tuple[int, ...]]]
    found = {}
    explored = 0
    for mapping in rx.vf2_mapping(device, pattern, subgraph=True, induced=False, id_order=False):
        explored += 1
        if explored > budget:
            ranked = sorted(found.values())[:top]
            return SearchResult(ranked, exact=False, explored=budget)
        placed = [0] * n
        for node, position in mapping.items():
            placed[position] = qubits[node]
        layout = tuple(placed)
        used = tuple(
            sorted((min(layout[i], layout[j]), max(layout[i], layout[j])) for i, j in links)
        )
        key = (tuple(sorted(layout)), used)
        held = found.get(key)
        if held is None or layout < held[1]:
            found[key] = (grid_cost(graph, layout, rows), layout)
    return SearchResult(sorted(found.values())[:top], exact=True, explored=explored)


# ---- Entry point -------------------------------------------------------------------------------


def grid_rows(shape: str, rows: int | None) -> int | None:
    """The number of rows of a ladder or grid, or ``None`` for the other shapes."""
    return 2 if shape == "ladder" else rows if shape == "grid" else None


def _check_rows(shape: str, rows: int | None, num_qubits: int | None) -> None:
    """``rows`` goes with a grid (a ladder has 2), and a grid of ``num_qubits`` needs 2+ columns."""
    if shape not in GRID_SHAPES:
        if rows is not None:
            raise ValueError('rows applies to shape "grid" only')
        return
    if shape == "ladder" and rows not in (None, 2):
        raise ValueError(f'a ladder has 2 rows; for {rows} rows use shape "grid"')
    if shape == "grid" and (rows is None or rows < 2):
        raise ValueError(f'shape "grid" needs rows, 2 or more, got {rows!r}')
    count = grid_rows(shape, rows) or 2
    if num_qubits is not None and (num_qubits % count or num_qubits // count < 2):
        raise ValueError(
            f"a {shape} of {count} rows needs num_qubits to be a multiple of {count}, with at "
            f"least 2 columns ({2 * count} qubits or more), got {num_qubits}"
        )


def _check_search_arguments(
    shape: str,
    num_qubits: int,
    top: int,
    distinct: str,
    connectivity_weight: float,
) -> None:
    if shape not in LAYOUT_SHAPES:
        raise ValueError(f"shape must be one of {list(LAYOUT_SHAPES)}, got {shape!r}")
    if num_qubits < 1:
        raise ValueError(f"num_qubits must be a positive integer, got {num_qubits!r}")
    if top < 1:
        raise ValueError(f"top must be a positive integer, got {top!r}")
    if distinct not in DISTINCT_MODES:
        raise ValueError(f"distinct must be one of {list(DISTINCT_MODES)}, got {distinct!r}")
    if not (math.isfinite(connectivity_weight) and connectivity_weight >= 0):
        raise ValueError(f"connectivity_weight must be 0 or more, got {connectivity_weight!r}")


def _weighted_search(
    graph: LayoutGraph, n: int, ring: bool, top: int, *, budget: int, weights: PositionWeights
) -> SearchResult:
    best = _Best(top, weights.key(ring))
    bounds = _position_bounds(graph, n, weights)
    _weighted_beam(graph, n, ring, weights=weights, bounds=bounds, best=best)
    try:
        explored = _weighted_branch_and_bound(
            graph, n, ring, weights=weights, bounds=bounds, best=best, budget=budget
        )
    except _BudgetSpentError:
        return SearchResult(best.sorted(), exact=False, explored=budget)
    return SearchResult(best.sorted(), exact=True, explored=explored)


def _compact_search(
    graph: LayoutGraph, n: int, top: int, *, budget: int, weight: float
) -> SearchResult:
    best = _Best(top, lambda group: tuple(sorted(group)))
    if n > len(graph.node_cost):
        return SearchResult([], exact=True, explored=0)
    bounds = _CompactBounds(graph, n, weight)
    _compact_beam(graph, n, weight, bounds, best)
    try:
        explored = _compact_branch_and_bound(graph, n, weight, bounds, best, budget=budget)
    except _BudgetSpentError:
        return SearchResult(best.sorted(), exact=False, explored=budget)
    return SearchResult(best.sorted(), exact=True, explored=explored)


def _search_once(
    graph: LayoutGraph,
    n: int,
    shape: str,
    top: int,
    *,
    budget: int,
    weight: float,
    position_weights: PositionWeights | None = None,
    rows: int | None = None,
) -> SearchResult:
    if shape == "compact":
        return _compact_search(graph, n, top, budget=budget, weight=weight)
    if shape in GRID_SHAPES:
        return _grid_search(graph, n, grid_rows(shape, rows) or 2, top, budget=budget)
    ring = shape == "ring"
    if (ring and n < 3) or n > len(graph.node_cost):
        return SearchResult([], exact=True, explored=0)
    if position_weights is not None:
        return _weighted_search(graph, n, ring, top, budget=budget, weights=position_weights)
    best = _Best(top, lambda path: _canonical(path, ring))
    walk_bounds = _walk_bounds(graph, n - 1)
    _beam(graph, n, ring, walk_bounds, best)
    try:
        explored = _branch_and_bound(graph, n, ring, walk_bounds, best, budget=budget)
    except _BudgetSpentError:
        return SearchResult(best.sorted(), exact=False, explored=budget)
    return SearchResult(best.sorted(), exact=True, explored=explored)


def search_layouts(
    graph: LayoutGraph,
    num_qubits: int,
    *,
    shape: str = "line",
    top: int = 3,
    node_budget: int | None = None,
    connectivity_weight: float = DEFAULT_CONNECTIVITY_WEIGHT,
    distinct: str = "any",
    position_weights: PositionWeights | None = None,
    rows: int | None = None,
) -> SearchResult:
    """Return the ``top`` cheapest distinct layouts of ``num_qubits`` qubits.

    A ``"line"`` is a simple path: each qubit is coupled to the next. A ``"ring"`` is a simple
    cycle: the last qubit is also coupled to the first. Its cost includes that closing link. A
    ``"compact"`` group is any connected set of qubits, returned sorted. Its cost counts every
    coupler inside it, plus ``connectivity_weight`` times :func:`connectivity_penalty`. A
    ``"grid"`` of ``rows`` rows (a ``"ladder"`` has 2) is returned row-major; its cost counts its
    row and column links, which must all be couplers.

    With ``distinct="disjoint"`` the layouts share no qubits. They are chosen greedily: the best
    layout, then the best one on the qubits left, and so on. Each is the best of what the earlier
    ones left, but the set is not the best possible set. ``exact`` then says whether every step
    was exact. It can return fewer than ``top`` layouts. The searches share ``node_budget``, so
    once it is spent the remaining steps use only the beam search.

    ``node_budget`` defaults to about a second of exact search for the shape.

    With ``position_weights`` (a line or ring only), each qubit's and link's cost is multiplied by
    the weight of its position, so a chain and its reverse (or a ring and its rotations) are
    different layouts, returned in the order that scores best.

    Raises:
        ValueError: If an argument is invalid.
    """
    _check_search_arguments(shape, num_qubits, top, distinct, connectivity_weight)
    _check_rows(shape, rows, num_qubits)
    if position_weights is not None and shape not in ("line", "ring"):
        raise ValueError("position weights need a chain order, so they apply to line and ring")
    if node_budget is None:
        node_budget = (
            _COMPACT_NODE_BUDGET
            if shape == "compact"
            else _GRID_MAPPING_BUDGET
            if shape in GRID_SHAPES
            else _DEFAULT_NODE_BUDGET
        )
    if distinct == "any":
        return _search_once(
            graph,
            num_qubits,
            shape,
            top,
            budget=node_budget,
            weight=connectivity_weight,
            position_weights=position_weights,
            rows=rows,
        )

    layouts: list[tuple[float, tuple[int, ...]]] = []
    exact, explored, remaining = True, 0, graph
    for _ in range(top):
        budget = max(node_budget - explored, 0)
        step = _search_once(
            remaining,
            num_qubits,
            shape,
            1,
            budget=budget,
            weight=connectivity_weight,
            position_weights=position_weights,
            rows=rows,
        )
        exact = exact and step.exact
        explored += step.explored
        if not step.layouts:
            break
        layouts.append(step.layouts[0])
        remaining = remaining.without(step.layouts[0][1])
    return SearchResult(layouts, exact=exact, explored=explored)


# ---- From a backend's calibration to scored layouts ------------------------------------------

SCORE_DEFINITION = (
    "Lower is better; score_terms has each term: gate_weight * sum over links of "
    "-log(1 - gate_error) + readout_weight * sum over qubits of -log(1 - readout_error) + "
    "coherence_weight * coherence + (compact) connectivity_weight * connectivity. The tool "
    "description defines each term and estimated_fidelity."
)
FIELDS_NOTE = (
    "readout_error, t1_us, and t2_us line up with qubits; link_gate_error and "
    "link_gate_length_ns with links. null means not measured. Pass qubits unchanged as "
    "initial_layout (a ladder or grid is row by row). To draw one, pass its qubits as layout to "
    'plot with chart="topology".'
)
_LAYOUT_NOTE = (
    "Calibrations change through the day, so the best layout now may not be the best after the "
    "next calibration. Run this again just before you submit, and check calibrated_at."
)
_SHAPE_NAMES = {
    "line": "line",
    "ring": "ring",
    "compact": "connected group",
    "ladder": "ladder",
    "grid": "grid",
}


def _shape_name(shape: str, num_qubits: int, rows: int | None) -> str:
    """The shape for messages, with the grid's size: "line", or "2 x 5 ladder"."""
    count = grid_rows(shape, rows)
    if count is None:
        return _SHAPE_NAMES[shape]
    return f"{count} x {num_qubits // count} {_SHAPE_NAMES[shape]}"


def _layout_links(
    layout: tuple[int, ...], shape: str, rows: int | None = None
) -> list[tuple[int, int]]:
    """The links a line, ring, ladder, or grid uses, as given (not for a compact group)."""
    count = grid_rows(shape, rows)
    if count is not None:
        return [(layout[i], layout[j]) for i, j in grid_links(count, len(layout) // count)]
    links = list(pairwise(layout))
    if shape == "ring":
        links.append((layout[-1], layout[0]))
    return links


_TERM_DIGITS = 6


def _log_cost(error: float) -> float:
    return -math.log1p(-error)


def _decay_rate(row: dict[str, Any]) -> float | None:
    """``1/T1 + 1/T2`` in 1/us, or ``None`` if either is missing or not positive."""
    t1, t2 = row.get("t1_us"), row.get("t2_us")
    if t1 is None or t2 is None or t1 <= 0 or t2 <= 0:
        return None
    return 1.0 / float(t1) + 1.0 / float(t2)


@dataclass(frozen=True)
class ScoreWeights:
    """How much each term of the score counts. See :data:`SCORE_DEFINITION`."""

    gate: float = 1.0
    readout: float = 1.0
    coherence: float = 0.0
    connectivity: float = DEFAULT_CONNECTIVITY_WEIGHT
    # A line's or ring's weights by position in chain order, or None to count each once.
    positions: PositionWeights | None = None


def _qubit_costs(
    qubit_rows: dict[int, dict[str, Any]],
    *,
    unusable: set[int],
    exclude_qubits: set[int],
    readout_weight: float,
    coherence_weight: float,
    max_readout_error: float | None,
    missing: dict[str, list[Any]],
    above: dict[str, list[Any]],
) -> tuple[dict[int, float], dict[int, float]]:
    """Return each kept qubit's cost and, when coherence counts, its ``1/T1 + 1/T2``."""
    needs_readout = readout_weight > 0 or max_readout_error is not None
    node_cost: dict[int, float] = {}
    decay: dict[int, float] = {}
    for qubit, row in qubit_rows.items():
        if qubit in unusable:
            continue
        readout = row.get("readout_error")
        if max_readout_error is not None and readout is not None and readout > max_readout_error:
            above["qubits"].append(qubit)
            continue
        if qubit in exclude_qubits:
            continue
        if readout is None and needs_readout:
            missing.setdefault("qubits_without_readout_error", []).append(qubit)
            continue
        if readout == 0 and needs_readout:
            # No measured readout is exactly 0: the calibration did not measure this qubit, and
            # scoring it as perfect would make every layout prefer it.
            missing.setdefault("qubits_with_unmeasured_readout_error", []).append(qubit)
            continue
        if coherence_weight > 0:
            rate = _decay_rate(row)
            if rate is None:
                missing.setdefault("qubits_without_t1_t2", []).append(qubit)
                continue
            decay[qubit] = rate
        node_cost[qubit] = readout_weight * _log_cost(readout or 0.0)
    return node_cost, decay


def _coupler_costs(
    coupler_rows: dict[tuple[int, int], dict[str, Any]],
    *,
    node_cost: dict[int, float],
    decay: dict[int, float],
    gate_weight: float,
    coherence_weight: float,
    max_gate_error: float | None,
    missing: dict[str, list[Any]],
    above: dict[str, list[Any]],
) -> dict[tuple[int, int], float]:
    """Return each kept coupler's cost: gate error, plus decay when coherence counts."""
    needs_gate_error = gate_weight > 0 or max_gate_error is not None
    edge_cost: dict[tuple[int, int], float] = {}
    for (a, b), row in coupler_rows.items():
        error = row.get("gate_error")
        if max_gate_error is not None and error is not None and error > max_gate_error:
            above["couplers"].append([a, b])
            continue
        if a not in node_cost or b not in node_cost:
            continue
        if error is None and needs_gate_error:
            missing.setdefault("couplers_without_gate_error", []).append([a, b])
            continue
        cost = gate_weight * _log_cost(error or 0.0)
        if coherence_weight > 0:
            length = row.get("gate_length_ns")
            if length is None:
                missing.setdefault("couplers_without_gate_length", []).append([a, b])
                continue
            cost += coherence_weight * length / 1e3 * (decay[a] + decay[b])
        edge_cost[(a, b)] = cost
    return edge_cost


def build_layout_graph(
    qubits_view: dict[str, Any],
    couplers_view: dict[str, Any],
    *,
    readout_weight: float = 1.0,
    gate_weight: float = 1.0,
    coherence_weight: float = 0.0,
    exclude_qubits: Iterable[int] = (),
    max_gate_error: float | None = None,
    max_readout_error: float | None = None,
) -> tuple[
    LayoutGraph,
    dict[int, dict[str, Any]],
    dict[tuple[int, int], dict[str, Any]],
    dict[str, list[Any]],
    dict[str, list[Any]],
]:
    """Build the search graph from the ``qubits`` and ``couplers`` views of the properties.

    A qubit is left out if the calibration marks it unusable (see the ``qubits`` view), if it is
    in ``exclude_qubits``, if its ``readout_error`` is above ``max_readout_error``, or if a value
    the score needs is missing: ``readout_error`` when readout counts or is capped, T1 and T2
    when coherence counts. A coupler is left out if it is unusable (it has no row in the
    ``couplers`` view), if its ``gate_error`` is above ``max_gate_error``, if a value the score
    needs is missing (``gate_error``, or ``gate_length_ns`` when coherence counts), or if one of
    its qubits is left out.

    Returns:
        ``(graph, qubit rows by qubit, coupler rows by pair, missing_data, above_cutoff)``.
        ``missing_data`` lists what lacked a needed value, by kind, when not empty.
        ``above_cutoff`` has ``qubits`` and ``couplers`` above the cutoffs, when one is set.
    """
    qubit_rows = {row["qubit"]: row for row in qubits_view.get("rows", [])}
    missing: dict[str, list[Any]] = {}
    above: dict[str, list[Any]] = {"qubits": [], "couplers": []}
    node_cost, decay = _qubit_costs(
        qubit_rows,
        unusable={entry["qubit"] for entry in qubits_view.get("unusable", [])},
        exclude_qubits=set(exclude_qubits),
        readout_weight=readout_weight,
        coherence_weight=coherence_weight,
        max_readout_error=max_readout_error,
        missing=missing,
        above=above,
    )
    coupler_rows = {
        (min(row["qubits"]), max(row["qubits"])): row for row in couplers_view.get("rows", [])
    }
    edge_cost = _coupler_costs(
        coupler_rows,
        node_cost=node_cost,
        decay=decay,
        gate_weight=gate_weight,
        coherence_weight=coherence_weight,
        max_gate_error=max_gate_error,
        missing=missing,
        above=above,
    )

    missing = {kind: sorted(entries) for kind, entries in missing.items()}
    cutoffs = (
        {kind: sorted(entries) for kind, entries in above.items()}
        if max_gate_error is not None or max_readout_error is not None
        else {}
    )
    return LayoutGraph.from_costs(node_cost, edge_cost), qubit_rows, coupler_rows, missing, cutoffs


def _round(value: float | None, digits: int = 4) -> float | None:
    """Round to ``digits`` significant digits, to keep the output short."""
    return None if value is None else float(f"{value:.{digits}g}")


def _one_decimal(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def _describe(
    cost: float,
    layout: tuple[int, ...],
    *,
    shape: str,
    graph: LayoutGraph,
    weights: ScoreWeights,
    qubit_rows: dict[int, dict[str, Any]],
    coupler_rows: dict[tuple[int, int], dict[str, Any]],
    rows: int | None = None,
) -> dict[str, Any]:
    """One layout in the response: its qubits and links, the score and its terms, the columns."""
    if shape == "compact":
        links = _internal_couplers(graph, layout)
    else:
        links = _layout_links(layout, shape, rows)
    link_rows = [coupler_rows[min(a, b), max(a, b)] for a, b in links]
    raw_errors = [row.get("gate_error") for row in link_rows]
    raw_readouts = [qubit_rows[q].get("readout_error") for q in layout]
    positions = weights.positions if shape in ("line", "ring") else None
    qubit_weights = positions.qubits if positions else (1.0,) * len(layout)
    link_weights = positions.links if positions else (1.0,) * len(links)

    terms = {
        "gate": weights.gate
        * sum(
            w * _log_cost(e) for w, e in zip(link_weights, raw_errors, strict=True) if e is not None
        ),
        "readout": weights.readout
        * sum(
            w * _log_cost(r)
            for w, r in zip(qubit_weights, raw_readouts, strict=True)
            if r is not None
        ),
        "coherence": 0.0,
    }
    if weights.coherence > 0:
        terms["coherence"] = weights.coherence * sum(
            w
            * (row.get("gate_length_ns") or 0.0)
            / 1e3
            * ((_decay_rate(qubit_rows[a]) or 0.0) + (_decay_rate(qubit_rows[b]) or 0.0))
            for w, (a, b), row in zip(link_weights, links, link_rows, strict=True)
        )
    fidelity = math.prod(1 - e for e in raw_errors if e is not None) * math.prod(
        1 - r for r in raw_readouts if r is not None
    )

    link_errors = [_round(e) for e in raw_errors]
    readouts = [_round(r) for r in raw_readouts]
    described: dict[str, Any] = {"qubits": list(layout)}
    if (count := grid_rows(shape, rows)) is not None:
        cols = len(layout) // count
        described["grid"] = [list(layout[r * cols : (r + 1) * cols]) for r in range(count)]
    described["score"] = _round(cost, 6)
    if shape == "compact":
        n = len(layout)
        pairs = n * (n - 1) // 2
        distance_sum = _group_distance_sum(graph, layout)
        terms["connectivity"] = weights.connectivity * connectivity_penalty(
            n, len(links), distance_sum
        )
        described |= {
            "internal_couplers": len(links),
            "max_possible_couplers": pairs,
            "connectivity_ratio": round(len(links) / pairs, 3) if pairs else None,
            "average_path_length": round(distance_sum / pairs, 3) if pairs else 0.0,
        }
    described["score_terms"] = {name: _round(value, _TERM_DIGITS) for name, value in terms.items()}
    described["estimated_fidelity"] = _round(fidelity, 6)
    if positions is not None:
        described["weighted_fidelity"] = _round(math.exp(-cost), 6)
    if links:
        worst = max(range(len(links)), key=lambda i: link_errors[i] or 0.0)
        described["worst_link"] = {"qubits": list(links[worst]), "gate_error": link_errors[worst]}
    measured = [i for i, r in enumerate(readouts) if r is not None]
    if measured:
        worst = max(measured, key=lambda i: readouts[i] or 0.0)
        described["worst_readout"] = {"qubit": layout[worst], "readout_error": readouts[worst]}
    described["links"] = [list(link) for link in links]
    described["link_gate_error"] = link_errors
    described["link_gate_length_ns"] = [
        _one_decimal(row.get("gate_length_ns")) for row in link_rows
    ]
    described["readout_error"] = readouts
    described["t1_us"] = [_one_decimal(qubit_rows[q].get("t1_us")) for q in layout]
    described["t2_us"] = [_one_decimal(qubit_rows[q].get("t2_us")) for q in layout]
    return described


def _largest_group(graph: LayoutGraph) -> int:
    """The number of qubits in the largest connected group of the graph."""
    seen: set[int] = set()
    largest = 0
    for start in graph.node_cost:
        if start in seen:
            continue
        seen.add(start)
        frontier, size = [start], 0
        while frontier:
            v = frontier.pop()
            size += 1
            for u in graph.adjacency[v]:
                if u not in seen:
                    seen.add(u)
                    frontier.append(u)
        largest = max(largest, size)
    return largest


def _search_summary(
    found: SearchResult, shape: str, num_qubits: int, distinct: str, rows: int | None = None
) -> dict[str, Any]:
    name = _shape_name(shape, num_qubits, rows)
    if found.exact and not found.layouts:
        note = f"Exact: no {name} of {num_qubits} usable qubits exists; message says why."
    elif found.exact:
        note = f"Exact: no other {name} of {num_qubits} usable qubits scores better (ties aside)."
    elif shape in GRID_SHAPES:
        note = (
            f"Heuristic: the search stopped after {found.explored:,} placements of the {name}, "
            "so these are the best of those. A better layout may exist."
        )
    else:
        note = (
            f"Heuristic: the exhaustive search stopped after {found.explored:,} steps, so these "
            "are the best of a beam search and the partial exhaustive search. A better layout "
            "may exist."
        )
    if distinct == "disjoint":
        note += (
            " The layouts share no qubits. They are chosen greedily: each is the best on the "
            "qubits the earlier ones left free, which is not always the best set of layouts."
        )
    return {
        "method": "exact" if found.exact else "heuristic",
        "explored": found.explored,
        "note": note,
    }


# The missing_data kinds of qubits left out because the calibration did not measure readout.
_UNMEASURED_READOUT_KINDS = ("qubits_with_unmeasured_readout_error", "qubits_without_readout_error")


def readout_not_measured(missing: dict[str, list[Any]]) -> int:
    """The number of qubits left out because the calibration did not measure their readout."""
    return sum(len(missing.get(kind, [])) for kind in _UNMEASURED_READOUT_KINDS)


def _no_layout_message(
    found: SearchResult,
    graph: LayoutGraph,
    shape: str,
    num_qubits: int,
    rows: int | None = None,
    *,
    missing: dict[str, list[Any]] | None = None,
) -> str:
    name = _shape_name(shape, num_qubits, rows)
    unmeasured = readout_not_measured(missing or {})
    largest = _largest_group(graph)
    if unmeasured and largest < num_qubits:
        return (
            f"No {name} of {num_qubits} usable qubits exists with readout counting: "
            f"{unmeasured} qubits were left out because the calibration did not measure their "
            "readout_error (it is missing or exactly 0, which is placeholder data; see "
            f"missing_data). The largest connected group of the qubits left has {largest} "
            "qubits. Pass readout_weight=0 (and no max_readout_error) to score by gate error only."
        )
    if shape in GRID_SHAPES and found.exact and _girth(graph) > 4:
        return (
            f"No {name} fits: the usable couplers form no squares of 4 qubits, as on a heavy-hex "
            'device. Use shape="compact" for a well-connected group of qubits, or "line" or '
            '"ring" for a chain.'
        )
    if found.exact:
        return (
            f"No {name} of {num_qubits} usable qubits exists in this calibration. The largest "
            f"connected group of usable qubits has {largest} qubits."
        )
    return (
        f"The search found no {name} of {num_qubits} usable qubits, but it was not exhaustive, "
        "so one may still exist."
    )


def _check_weight(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be 0 or more, got {value!r}")


def _check_cutoff(name: str, value: float | None) -> None:
    if value is not None and not 0 < value <= 1:
        raise ValueError(f"{name} must be more than 0 and at most 1, got {value!r}")


def _check_given_layouts(
    score: list[list[int]], shape: str, num_qubits: int | None, rows: int | None = None
) -> None:
    """The checks on ``score`` that need no calibration: sizes, repeats, and the count."""
    if not score:
        raise ValueError("score must list at least one layout, such as [[0, 1, 2]]")
    if len(score) > MAX_SCORED_LAYOUTS:
        raise ValueError(
            f"score can list at most {MAX_SCORED_LAYOUTS} layouts, got {len(score)}. "
            "Split them across calls."
        )
    for i, layout in enumerate(score):
        if not layout:
            raise ValueError(f"score[{i}] is empty; each layout needs at least one qubit")
        if len(set(layout)) != len(layout):
            raise ValueError(f"score[{i}] lists a qubit twice: {layout}")
        if num_qubits is not None and len(layout) != num_qubits:
            raise ValueError(
                f"score[{i}] has {len(layout)} qubits, but num_qubits is {num_qubits}. "
                "Leave num_qubits out to score layouts of different sizes."
            )
        if shape == "ring" and len(layout) < 3:
            raise ValueError(f"score[{i}] has {len(layout)} qubits, but a ring needs at least 3")
        if shape in GRID_SHAPES:
            try:
                _check_rows(shape, rows, len(layout))
            except ValueError as error:
                raise ValueError(f"score[{i}]: {error}") from None


def _check_arguments(
    *,
    shape: str,
    num_qubits: int | None,
    top: int,
    distinct: str,
    weights: ScoreWeights,
    max_gate_error: float | None,
    max_readout_error: float | None,
    score: list[list[int]] | None = None,
    qubit_weights: list[float] | None = None,
    link_weights: list[float] | None = None,
    rows: int | None = None,
) -> None:
    if score is None:
        if num_qubits is None:
            raise ValueError("num_qubits is required, unless score lists the layouts to score")
        _check_search_arguments(shape, num_qubits, top, distinct, weights.connectivity)
    else:
        _check_search_arguments(
            shape, 1 if num_qubits is None else num_qubits, top, distinct, weights.connectivity
        )
        if distinct != "any":
            raise ValueError(
                "distinct chooses layouts in a search, so it cannot be used with score"
            )
        _check_given_layouts(score, shape, num_qubits, rows)
    _check_rows(shape, rows, num_qubits)
    _check_weight("gate_weight", weights.gate)
    _check_weight("readout_weight", weights.readout)
    _check_weight("coherence_weight", weights.coherence)
    if weights.gate == 0 and weights.readout == 0 and weights.coherence == 0:
        raise ValueError(
            "gate_weight, readout_weight, and coherence_weight cannot all be 0: nothing would be "
            "scored. Set coherence_weight above 0 to rank by T1 and T2 alone."
        )
    _check_cutoff("max_gate_error", max_gate_error)
    _check_cutoff("max_readout_error", max_readout_error)
    _check_position_weights(shape, num_qubits, score, qubit_weights, link_weights)


def _check_position_weights(
    shape: str,
    num_qubits: int | None,
    score: list[list[int]] | None,
    qubit_weights: list[float] | None,
    link_weights: list[float] | None,
) -> None:
    if qubit_weights is None and link_weights is None:
        return
    if shape not in ("line", "ring"):
        raise ValueError(
            'qubit_weights and link_weights need a chain order, so they apply to shape "line" '
            f'and "ring", not "{shape}"'
        )
    sizes = {num_qubits} if num_qubits is not None else {len(layout) for layout in score or []}
    if len(sizes) != 1:
        raise ValueError(
            "qubit_weights and link_weights need every layout in score to have the same number "
            "of qubits"
        )
    n = sizes.pop()
    links = n if shape == "ring" else n - 1
    if qubit_weights is not None and len(qubit_weights) != n:
        raise ValueError(
            f"qubit_weights needs {n} weights, one per qubit in chain order, "
            f"got {len(qubit_weights)}"
        )
    if link_weights is not None and len(link_weights) != links:
        closing = ", the last for the link that closes the ring" if shape == "ring" else ""
        raise ValueError(
            f"link_weights needs {links} weights, one per link in chain order{closing}, "
            f"got {len(link_weights)}"
        )
    for name, values in (("qubit_weights", qubit_weights), ("link_weights", link_weights)):
        for i, value in enumerate(values or []):
            _check_weight(f"{name}[{i}]", value)
    effective = (qubit_weights or [1.0] * n) + (link_weights or [1.0] * links)
    if not any(effective):
        raise ValueError("qubit_weights and link_weights cannot all be 0: nothing would be scored")


_GIVEN_NOTE = (
    "Scored the given layouts in the order given; no search ran. rank orders the layouts that "
    "could be scored, 1 being the best. A layout that cannot be scored in this calibration has "
    "problem instead of a score. A line or ring is scored in the order given, so its links are "
    "the pairs of neighbours in it (and, for a ring, the last and first qubits). A compact "
    "group is scored as a set, so its qubits are returned sorted."
)


def _qubit_reasons(
    device_qubits: int,
    graph: LayoutGraph,
    *,
    unusable: set[int],
    excluded: set[int],
    above: set[int],
) -> dict[int, str]:
    """Why each qubit left out of the graph was left out."""
    reasons: dict[int, str] = {}
    for qubit in range(device_qubits):
        if qubit in graph.node_cost:
            continue
        if qubit in unusable:
            reasons[qubit] = "unusable in this calibration"
        elif qubit in above:
            reasons[qubit] = "above max_readout_error"
        elif qubit in excluded:
            reasons[qubit] = "in exclude_qubits"
        else:
            reasons[qubit] = "missing a value the score needs"
    return reasons


def _link_reason(
    pair: tuple[int, int],
    graph: LayoutGraph,
    *,
    coupled: set[tuple[int, int]],
    unusable: set[tuple[int, int]],
    above: set[tuple[int, int]],
) -> str | None:
    """Why a link cannot be used, or ``None`` if it can or one of its qubits is the reason."""
    if pair in graph.edge_cost:
        return None
    if pair not in coupled:
        return "not coupled on this backend"
    if pair in unusable:
        return "unusable in this calibration"
    if pair in above:
        return "above max_gate_error"
    if pair[0] in graph.node_cost and pair[1] in graph.node_cost:
        return "missing a value the score needs"
    return None


def _given_links(
    layout: tuple[int, ...], shape: str, rows: int | None = None
) -> list[tuple[int, int]]:
    return [(min(a, b), max(a, b)) for a, b in _layout_links(layout, shape, rows)]


def _is_connected(graph: LayoutGraph, group: tuple[int, ...]) -> bool:
    members = set(group)
    seen = {group[0]}
    frontier = [group[0]]
    while frontier:
        v = frontier.pop()
        for u in graph.adjacency[v]:
            if u in members and u not in seen:
                seen.add(u)
                frontier.append(u)
    return len(seen) == len(members)


def _layout_problem(
    layout: tuple[int, ...],
    shape: str,
    graph: LayoutGraph,
    qubit_reasons: dict[int, str],
    link_reason: Callable[[tuple[int, int]], str | None],
    *,
    rows: int | None = None,
) -> str | None:
    """Why a given layout cannot be scored as ``shape``, or ``None`` if it can."""
    parts = []
    bad_qubits = [f"{q} ({qubit_reasons[q]})" for q in layout if q in qubit_reasons]
    if bad_qubits:
        parts.append(f"Qubits that cannot be used: {', '.join(bad_qubits)}.")
    if shape == "compact":
        if not bad_qubits and not _is_connected(graph, layout):
            parts.append("The qubits are not connected through usable couplers.")
    else:
        bad_links = [
            f"[{a}, {b}] ({reason})"
            for a, b in _given_links(layout, shape, rows)
            if (reason := link_reason((a, b))) is not None
        ]
        if bad_links:
            parts.append(f"Links that cannot be used: {', '.join(bad_links)}.")
    return " ".join(parts) or None


def _given_cost(
    graph: LayoutGraph,
    layout: tuple[int, ...],
    shape: str,
    weights: ScoreWeights,
    rows: int | None = None,
) -> float:
    """A valid given layout's cost, the same cost the search gives it."""
    if shape == "compact":
        return compact_cost(graph, layout, weights.connectivity)
    if (count := grid_rows(shape, rows)) is not None:
        return grid_cost(graph, layout, count)
    return chain_cost(graph, layout, shape == "ring", weights.positions)


def score_given_layouts(
    score: list[list[int]],
    *,
    shape: str,
    graph: LayoutGraph,
    weights: ScoreWeights,
    qubit_rows: dict[int, dict[str, Any]],
    coupler_rows: dict[tuple[int, int], dict[str, Any]],
    qubit_reasons: dict[int, str],
    link_reason: Callable[[tuple[int, int]], str | None],
    rows: int | None = None,
) -> list[dict[str, Any]]:
    """Describe each given layout, in the order given, with its rank or its problem."""
    described: list[dict[str, Any]] = []
    for given in score:
        layout = tuple(sorted(given)) if shape == "compact" else tuple(given)
        problem = _layout_problem(layout, shape, graph, qubit_reasons, link_reason, rows=rows)
        if problem is not None:
            described.append({"qubits": list(layout), "problem": problem})
            continue
        cost = _given_cost(graph, layout, shape, weights, rows)
        described.append(
            _describe(
                cost,
                layout,
                shape=shape,
                graph=graph,
                weights=weights,
                qubit_rows=qubit_rows,
                coupler_rows=coupler_rows,
                rows=rows,
            )
            | {"_cost": cost}
        )
    ranked = sorted(
        (entry for entry in described if "_cost" in entry), key=lambda entry: entry["_cost"]
    )
    ranks = {id(entry): rank for rank, entry in enumerate(ranked, start=1)}
    return [
        entry
        if id(entry) not in ranks
        else {
            "qubits": entry["qubits"],
            "rank": ranks[id(entry)],
            **{k: v for k, v in entry.items() if k not in ("qubits", "_cost")},
        }
        for entry in described
    ]


class _PinnedReads(TtlCache[str, Any]):
    """The calibration reads of one layout search: each key is read once, then reused.

    Both views (couplers and qubits) are built from the same properties payload, so they cannot
    come from two calibrations if the shared cache entry expires, or a new calibration lands,
    between the two reads. The first read of a key still goes through the shared cache.
    """

    def __init__(self, shared: TtlCache[str, Any]) -> None:
        super().__init__(ttl_seconds=math.inf)
        self._shared = shared
        self._reads: dict[str, tuple[Any, float]] = {}

    async def get_with_age(self, key: str, load: Callable[[], Awaitable[Any]]) -> tuple[Any, float]:
        if key not in self._reads:
            self._reads[key] = await self._shared.get_with_age(key, load)
        return self._reads[key]


async def find_backend_layouts(
    client: RuntimeClient,
    policy_client: RuntimeClient | None,
    token_provider: IamTokenProvider | None,
    *,
    id: str,
    num_qubits: int | None = None,
    shape: str = "line",
    gate: str | None = None,
    gate_weight: float = 1.0,
    readout_weight: float = 1.0,
    coherence_weight: float = 0.0,
    connectivity_weight: float = DEFAULT_CONNECTIVITY_WEIGHT,
    max_gate_error: float | None = None,
    max_readout_error: float | None = None,
    exclude_qubits: list[int] | None = None,
    top: int = 3,
    distinct: str = "any",
    updated_before: str | None = None,
    calibration_id: str | None = None,
    instance_crn: str | None = None,
    calibration_cache: TtlCache[str, Any] | None = None,
    score: list[list[int]] | None = None,
    qubit_weights: list[float] | None = None,
    link_weights: list[float] | None = None,
    rows: int | None = None,
) -> dict[str, Any]:
    """Find the ``top`` best-scoring layouts of ``num_qubits`` connected qubits on a backend.

    ``qubit_weights`` and ``link_weights`` (a line or ring only) weight each position of the chain,
    in chain order, for a circuit that uses some qubits or links more than others. A chain and
    its reverse then score differently, and the one returned is in the order that scores best.

    ``shape="ladder"`` (2 rows) and ``shape="grid"`` (``rows`` rows) find a grid of qubits whose
    row and column neighbours are all coupled, returned row by row.

    With ``score``, no search runs: each given layout is scored as ``shape`` from the same
    calibration and weights, in the order given, with a ``rank``, or a ``problem`` if it cannot
    be scored. ``top`` does not apply, and ``num_qubits``, if given, must be every layout's size.

    The calibration comes from :func:`get_backend_properties` (the ``qubits`` and ``couplers``
    views), so the unusable rules, the default gate, and the cache are the same as there. Without
    ``calibration_cache``, a cache local to this call still downloads the payload only once.
    See :data:`SCORE_DEFINITION` for the score.

    Returns:
        The layouts, cheapest first, with ``search.method`` (``"exact"`` or ``"heuristic"``),
        what was left out, and the calibration context. If no layout was found, ``layouts`` is
        empty and ``message`` says why.

    Raises:
        ValueError: If an argument is invalid.
    """
    weights = ScoreWeights(
        gate=gate_weight,
        readout=readout_weight,
        coherence=coherence_weight,
        connectivity=connectivity_weight,
    )
    _check_arguments(
        shape=shape,
        num_qubits=num_qubits,
        top=top,
        distinct=distinct,
        weights=weights,
        max_gate_error=max_gate_error,
        max_readout_error=max_readout_error,
        score=score,
        qubit_weights=qubit_weights,
        link_weights=link_weights,
        rows=rows,
    )
    rows = grid_rows(shape, rows)
    if qubit_weights is not None or link_weights is not None:
        size = num_qubits if num_qubits is not None else len((score or [[]])[0])
        weights = replace(
            weights,
            positions=PositionWeights.build(size, shape == "ring", qubit_weights, link_weights),
        )

    cache = _PinnedReads(calibration_cache if calibration_cache is not None else TtlCache(60.0))
    common: dict[str, Any] = {
        "id": id,
        "updated_before": updated_before,
        "calibration_id": calibration_id,
        "instance_crn": instance_crn,
        "calibration_cache": cache,
    }
    couplers_view = await get_backend_properties(
        client, policy_client, token_provider, view="couplers", gate=gate, **common
    )
    qubits_view = await get_backend_properties(
        client, policy_client, token_provider, view="qubits", **common
    )
    excluded = sorted(set(exclude_qubits or []))
    device_qubits = qubits_view["total_rows"]
    if bad := [q for q in excluded if not 0 <= q < device_qubits]:
        raise ValueError(
            f"exclude_qubits must be qubits of this backend (0 to {device_qubits - 1}), got {bad}"
        )
    for i, layout in enumerate(score or []):
        if bad := [q for q in layout if not 0 <= q < device_qubits]:
            raise ValueError(
                f"score[{i}] has qubits that {id} does not have (0 to {device_qubits - 1}): {bad}"
            )

    graph, qubit_rows, coupler_rows, missing, above_cutoff = build_layout_graph(
        qubits_view,
        couplers_view,
        readout_weight=readout_weight,
        gate_weight=gate_weight,
        coherence_weight=coherence_weight,
        exclude_qubits=excluded,
        max_gate_error=max_gate_error,
        max_readout_error=max_readout_error,
    )
    if score is not None:
        return _given_result(
            score,
            id=id,
            shape=shape,
            num_qubits=num_qubits,
            weights=weights,
            cutoffs={"max_gate_error": max_gate_error, "max_readout_error": max_readout_error},
            excluded=excluded,
            graph=graph,
            qubit_rows=qubit_rows,
            coupler_rows=coupler_rows,
            missing=missing,
            above_cutoff=above_cutoff,
            qubits_view=qubits_view,
            couplers_view=couplers_view,
            rows=rows,
        )
    # _check_arguments requires num_qubits when there is no score.
    size = cast("int", num_qubits)
    # The search is CPU-bound (up to a few seconds), so keep it off the event loop.
    found = await asyncio.to_thread(
        search_layouts,
        graph,
        size,
        shape=shape,
        top=top,
        connectivity_weight=connectivity_weight,
        distinct=distinct,
        position_weights=weights.positions,
        rows=rows,
    )

    result = _result_header(
        id,
        shape,
        num_qubits,
        couplers_view,
        weights=weights,
        cutoffs={"max_gate_error": max_gate_error, "max_readout_error": max_readout_error},
        excluded=excluded,
        distinct=distinct,
        rows=rows,
    )
    result["search"] = _search_summary(found, shape, size, distinct, rows)
    result["score_definition"] = SCORE_DEFINITION
    result["fields_note"] = FIELDS_NOTE
    result["layouts"] = [
        _describe(
            cost,
            layout,
            shape=shape,
            graph=graph,
            weights=weights,
            qubit_rows=qubit_rows,
            coupler_rows=coupler_rows,
            rows=rows,
        )
        for cost, layout in found.layouts
    ]
    if weights.positions is not None:
        _mark_reoriented(result["layouts"], ring=shape == "ring")
    if not found.layouts:
        result["message"] = _no_layout_message(found, graph, shape, size, rows, missing=missing)
        if readout_not_measured(missing) and _largest_group(graph) < size:
            result["no_layout_reason"] = "readout_not_measured"
    return _with_result_footer(result, qubits_view, couplers_view, above_cutoff, missing)


def _mark_reoriented(layouts: list[dict[str, Any]], *, ring: bool) -> None:
    """Mark a weighted layout that is an earlier one reversed (or, for a ring, rotated).

    With position weights the orientation changes the score, so both are returned. The mark says
    they are the same qubits and couplers, placed the other way round.
    """
    first: dict[tuple[int, ...], int] = {}
    for index, layout in enumerate(layouts):
        key = _canonical(tuple(layout["qubits"]), ring)
        if key in first:
            layout["same_qubits_as"] = first[key]
        else:
            first[key] = index


def _result_header(
    id: str,
    shape: str,
    num_qubits: int | None,
    couplers_view: dict[str, Any],
    *,
    weights: ScoreWeights,
    cutoffs: dict[str, float | None],
    excluded: list[int],
    distinct: str | None,
    rows: int | None = None,
) -> dict[str, Any]:
    """What was asked for: the backend, shape, gate, weights, cutoffs, and exclusions."""
    result: dict[str, Any] = {"backend": id, "shape": shape}
    if num_qubits is not None:
        result["num_qubits"] = num_qubits
    if rows is not None:
        result["rows"] = rows
        if num_qubits is not None:
            result["cols"] = num_qubits // rows
    result |= {
        "gate": couplers_view["gate"],
        "default_gate_source": couplers_view["default_gate_source"],
        "gate_weight": weights.gate,
        "readout_weight": weights.readout,
        "coherence_weight": weights.coherence,
    }
    if shape == "compact":
        result["connectivity_weight"] = weights.connectivity
    if weights.positions is not None:
        result["qubit_weights"] = list(weights.positions.qubits)
        result["link_weights"] = list(weights.positions.links)
    if distinct is not None:
        result["distinct"] = distinct
    result.update({key: value for key, value in cutoffs.items() if value is not None})
    if excluded:
        result["excluded_qubits"] = excluded
    return result


def _with_result_footer(
    result: dict[str, Any],
    qubits_view: dict[str, Any],
    couplers_view: dict[str, Any],
    above_cutoff: dict[str, list[Any]],
    missing: dict[str, list[Any]],
) -> dict[str, Any]:
    """Add what was left out and the calibration context."""
    result["unusable"] = {
        "qubits": sorted(entry["qubit"] for entry in qubits_view["unusable"]),
        "couplers": sorted(entry["qubits"] for entry in couplers_view["unusable"]),
    }
    if above_cutoff:
        result["above_cutoff"] = above_cutoff
    if missing:
        result["missing_data"] = missing
    for key in ("calibrated_at", "is_latest", "calibration_note"):
        if key in couplers_view:
            result[key] = couplers_view[key]
    result["layout_note"] = _LAYOUT_NOTE
    result["data_age_seconds"] = couplers_view["data_age_seconds"]
    return result


def _given_result(
    score: list[list[int]],
    *,
    id: str,
    shape: str,
    num_qubits: int | None,
    weights: ScoreWeights,
    cutoffs: dict[str, float | None],
    excluded: list[int],
    graph: LayoutGraph,
    qubit_rows: dict[int, dict[str, Any]],
    coupler_rows: dict[tuple[int, int], dict[str, Any]],
    missing: dict[str, list[Any]],
    above_cutoff: dict[str, list[Any]],
    qubits_view: dict[str, Any],
    couplers_view: dict[str, Any],
    rows: int | None = None,
) -> dict[str, Any]:
    """The result of scoring the given layouts, shaped like a search result."""
    unusable_couplers = {tuple(entry["qubits"]) for entry in couplers_view["unusable"]}
    above_couplers = {tuple(pair) for pair in above_cutoff.get("couplers", [])}
    coupled = set(coupler_rows) | {(min(p), max(p)) for p in unusable_couplers}
    qubit_reasons = _qubit_reasons(
        qubits_view["total_rows"],
        graph,
        unusable={entry["qubit"] for entry in qubits_view["unusable"]},
        excluded=set(excluded),
        above=set(above_cutoff.get("qubits", [])),
    )

    def link_reason(pair: tuple[int, int]) -> str | None:
        return _link_reason(
            pair,
            graph,
            coupled=coupled,
            unusable={(min(p), max(p)) for p in unusable_couplers},
            above={(min(p), max(p)) for p in above_couplers},
        )

    sizes = {len(layout) for layout in score}
    if num_qubits is None and len(sizes) == 1:
        num_qubits = sizes.pop()
    result = _result_header(
        id,
        shape,
        num_qubits,
        couplers_view,
        weights=weights,
        cutoffs=cutoffs,
        excluded=excluded,
        distinct=None,
        rows=rows,
    )
    result["search"] = {"method": "given", "explored": 0, "note": _GIVEN_NOTE}
    result["score_definition"] = SCORE_DEFINITION
    result["fields_note"] = FIELDS_NOTE
    result["layouts"] = score_given_layouts(
        score,
        shape=shape,
        graph=graph,
        weights=weights,
        qubit_rows=qubit_rows,
        coupler_rows=coupler_rows,
        qubit_reasons=qubit_reasons,
        link_reason=link_reason,
        rows=rows,
    )
    if all("problem" in layout for layout in result["layouts"]):
        result["message"] = (
            "None of the given layouts can be scored in this calibration. Each layout's problem "
            "says why."
        )
    return _with_result_footer(result, qubits_view, couplers_view, above_cutoff, missing)
