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
"""Tests for the qubit layout search in ``domains/layouts.py``."""

from __future__ import annotations

import json
import math
import random
import time
from itertools import pairwise
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from qiskit_ibm_runtime_mcp_server.domains import layouts as layouts_module
from qiskit_ibm_runtime_mcp_server.domains.backends import get_backend_properties
from qiskit_ibm_runtime_mcp_server.domains.layouts import (
    LayoutGraph,
    PositionWeights,
    build_layout_graph,
    chain_cost,
    find_backend_layouts,
    grid_cost,
    grid_links,
    search_layouts,
)
from qiskit_ibm_runtime_mcp_server.ibm_runtime import RuntimeClient
from qiskit_ibm_runtime_mcp_server.utils import TtlCache


_FIXTURES = Path(__file__).parent / "fixtures"


def _graph(
    edges: dict[tuple[int, int], float], nodes: dict[int, float] | None = None
) -> LayoutGraph:
    vertices = {q for pair in edges for q in pair} | set(nodes or {})
    node_cost = {q: (nodes or {}).get(q, 0.0) for q in vertices}
    return LayoutGraph.from_costs(node_cost, edges)


def _random_graph(rng: random.Random, couplers: list[tuple[int, int]]) -> LayoutGraph:
    edges = {pair: rng.uniform(0.001, 0.05) for pair in couplers}
    vertices = {q for pair in couplers for q in pair}
    return _graph(edges, {q: rng.uniform(0.0, 0.03) for q in vertices})


def _grid(rows: int, cols: int) -> list[tuple[int, int]]:
    couplers = []
    for r in range(rows):
        for c in range(cols):
            q = r * cols + c
            if c + 1 < cols:
                couplers.append((q, q + 1))
            if r + 1 < rows:
                couplers.append((q, q + cols))
    return couplers


def _topology(name: str) -> list[tuple[int, int]]:
    data = json.loads((_FIXTURES / f"{name}_topology.json").read_text())
    return [(a, b) for a, b in data["couplers"]]


def _cost(graph: LayoutGraph, path: tuple[int, ...], ring: bool) -> float:
    links = list(pairwise(path))
    if ring:
        links.append((path[-1], path[0]))
    return sum(graph.node_cost[q] for q in path) + sum(
        graph.edge_cost[min(a, b), max(a, b)] for a, b in links
    )


def _brute_force(graph: LayoutGraph, n: int, ring: bool) -> list[float]:
    """Every chain (or ring) of ``n`` qubits, each counted once, as a sorted list of costs."""
    found: dict[tuple[int, ...], float] = {}

    def extend(path: list[int]) -> None:
        if len(path) == n:
            if ring and (n < 3 or path[0] not in graph.adjacency[path[-1]]):
                return
            key = _canonical(tuple(path), ring)
            found[key] = _cost(graph, key, ring)
            return
        for u in graph.adjacency[path[-1]]:
            if u not in path:
                extend([*path, u])

    for start in graph.node_cost:
        extend([start])
    return sorted(found.values())


def _canonical(path: tuple[int, ...], ring: bool) -> tuple[int, ...]:
    if not ring:
        return min(path, path[::-1])
    i = path.index(min(path))
    rotated = path[i:] + path[:i]
    return min(rotated, (rotated[0], *rotated[1:][::-1]))


def _assert_valid(graph: LayoutGraph, path: tuple[int, ...], n: int, ring: bool) -> None:
    assert len(path) == n
    assert len(set(path)) == n
    for a, b in pairwise(path):
        assert b in graph.adjacency[a]
    if ring:
        assert path[0] in graph.adjacency[path[-1]]


class TestSearchMatchesBruteForce:
    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
    def test_line_top_scores_on_a_grid(self, seed: int, n: int) -> None:
        graph = _random_graph(random.Random(seed), _grid(3, 4))

        result = search_layouts(graph, n, shape="line", top=4)

        assert result.exact is True
        assert [round(c, 12) for c, _ in result.layouts] == [
            round(c, 12) for c in _brute_force(graph, n, ring=False)[:4]
        ]
        for cost, path in result.layouts:
            _assert_valid(graph, path, n, ring=False)
            assert cost == pytest.approx(_cost(graph, path, ring=False))

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("n", [4, 6, 8])
    def test_ring_top_scores_on_a_grid(self, seed: int, n: int) -> None:
        graph = _random_graph(random.Random(seed), _grid(3, 4))

        result = search_layouts(graph, n, shape="ring", top=3)

        assert result.exact is True
        assert [round(c, 12) for c, _ in result.layouts] == [
            round(c, 12) for c in _brute_force(graph, n, ring=True)[:3]
        ]
        for cost, path in result.layouts:
            _assert_valid(graph, path, n, ring=True)
            assert cost == pytest.approx(_cost(graph, path, ring=True))

    @pytest.mark.parametrize("seed", range(3))
    def test_line_on_a_heavy_hex_device(self, seed: int) -> None:
        graph = _random_graph(random.Random(seed), _topology("fake_heron_a"))

        result = search_layouts(graph, 8, shape="line", top=3)

        assert result.exact is True
        assert [round(c, 12) for c, _ in result.layouts] == [
            round(c, 12) for c in _brute_force(graph, 8, ring=False)[:3]
        ]

    def test_layouts_are_distinct_up_to_reversal(self) -> None:
        graph = _graph({(0, 1): 0.01, (1, 2): 0.01, (2, 3): 0.01})

        result = search_layouts(graph, 3, shape="line", top=5)

        assert sorted(_canonical(p, ring=False) for _, p in result.layouts) == [
            (0, 1, 2),
            (1, 2, 3),
        ]


def _weighted_brute_force(
    graph: LayoutGraph, n: int, ring: bool, weights: PositionWeights
) -> list[float]:
    """Every chain (or ring) as sorted costs. Weights tell spellings apart unless they are
    symmetric, so each spelling counts once unless the weights' own key merges them."""
    key = weights.key(ring)
    found: dict[tuple[int, ...], float] = {}

    def extend(path: list[int]) -> None:
        if len(path) == n:
            if not ring or (n >= 3 and path[0] in graph.adjacency[path[-1]]):
                cost = chain_cost(graph, tuple(path), ring, weights)
                spelling = key(tuple(path))
                found[spelling] = min(cost, found.get(spelling, math.inf))
            return
        for u in graph.adjacency[path[-1]]:
            if u not in path:
                extend([*path, u])

    for start in graph.node_cost:
        extend([start])
    return sorted(found.values())


def _random_weights(rng: random.Random, n: int, ring: bool) -> PositionWeights:
    return PositionWeights(
        tuple(rng.choice([0.0, 0.5, 1.0, 3.0]) for _ in range(n)),
        tuple(rng.choice([0.0, 0.5, 1.0, 3.0]) for _ in range(n if ring else n - 1)),
    )


class TestPositionWeights:
    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("n", [2, 3, 5, 6])
    def test_line_top_scores_match_brute_force(self, seed: int, n: int) -> None:
        rng = random.Random(seed)
        graph = _random_graph(rng, _grid(3, 4))
        weights = _random_weights(rng, n, ring=False)

        result = search_layouts(graph, n, shape="line", top=4, position_weights=weights)

        assert result.exact is True
        brute = _weighted_brute_force(graph, n, False, weights)
        assert [round(c, 12) for c, _ in result.layouts] == [round(c, 12) for c in brute[:4]]
        for cost, path in result.layouts:
            _assert_valid(graph, path, n, ring=False)
            assert cost == pytest.approx(chain_cost(graph, path, False, weights))

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("n", [4, 6])
    def test_ring_top_scores_match_brute_force(self, seed: int, n: int) -> None:
        rng = random.Random(seed)
        graph = _random_graph(rng, _grid(3, 4))
        weights = _random_weights(rng, n, ring=True)

        result = search_layouts(graph, n, shape="ring", top=3, position_weights=weights)

        assert result.exact is True
        brute = _weighted_brute_force(graph, n, True, weights)
        assert [round(c, 12) for c, _ in result.layouts] == [round(c, 12) for c in brute[:3]]
        for cost, path in result.layouts:
            _assert_valid(graph, path, n, ring=True)
            assert cost == pytest.approx(chain_cost(graph, path, True, weights))

    def test_asymmetric_weights_pick_the_direction(self) -> None:
        # Qubit 0 is noisy, so with the first position weighted most it must not come first.
        graph = _graph({(0, 1): 0.01, (1, 2): 0.01}, {0: 0.05, 1: 0.0, 2: 0.0})
        weights = PositionWeights((10.0, 1.0, 1.0), (1.0, 1.0))

        result = search_layouts(graph, 3, shape="line", top=5, position_weights=weights)

        assert [path for _, path in result.layouts] == [(2, 1, 0), (0, 1, 2)]

    def test_symmetric_weights_count_a_line_and_its_reverse_once(self) -> None:
        graph = _graph({(0, 1): 0.01, (1, 2): 0.01, (2, 3): 0.01})
        weights = PositionWeights((2.0, 1.0, 2.0), (1.0, 1.0))

        result = search_layouts(graph, 3, shape="line", top=5, position_weights=weights)

        assert sorted(path for _, path in result.layouts) == [(0, 1, 2), (1, 2, 3)]

    @pytest.mark.parametrize("shape", ["line", "ring"])
    def test_weights_of_one_score_as_no_weights(self, shape: str) -> None:
        graph = _random_graph(random.Random(7), _grid(3, 4))
        weights = PositionWeights.build(6, shape == "ring", None, None)

        plain = search_layouts(graph, 6, shape=shape, top=3)
        weighted = search_layouts(graph, 6, shape=shape, top=3, position_weights=weights)

        assert [round(c, 12) for c, _ in weighted.layouts] == [
            round(c, 12) for c, _ in plain.layouts
        ]
        assert [p for _, p in weighted.layouts] == [p for _, p in plain.layouts]

    def test_compact_takes_no_position_weights(self) -> None:
        graph = _graph({(0, 1): 0.01})

        with pytest.raises(ValueError, match="line and ring"):
            search_layouts(
                graph, 2, shape="compact", position_weights=PositionWeights((1.0, 1.0), (1.0,))
            )

    def test_disjoint_layouts_use_the_weights(self) -> None:
        graph = _graph({(0, 1): 0.01, (2, 3): 0.01}, {0: 0.05, 1: 0.0, 2: 0.05, 3: 0.0})
        weights = PositionWeights((10.0, 1.0), (1.0,))

        result = search_layouts(
            graph, 2, shape="line", top=2, distinct="disjoint", position_weights=weights
        )

        assert sorted(path for _, path in result.layouts) == [(1, 0), (3, 2)]

    def test_a_long_weighted_line_falls_back_to_heuristic(self) -> None:
        graph = _random_graph(random.Random(1), _grid(6, 6))
        weights = _random_weights(random.Random(2), 20, ring=False)

        result = search_layouts(
            graph, 20, shape="line", top=1, node_budget=1_000, position_weights=weights
        )

        assert result.exact is False
        ((cost, path),) = result.layouts
        _assert_valid(graph, path, 20, ring=False)
        assert cost == pytest.approx(chain_cost(graph, path, False, weights))


def _brute_force_grid(graph: LayoutGraph, rows: int, cols: int) -> list[float]:
    """Every placement of a rows x cols grid, each set of qubits and links once, as sorted costs."""
    links = grid_links(rows, cols)
    n = rows * cols
    found: dict[tuple[tuple[int, ...], tuple[tuple[int, int], ...]], float] = {}

    def extend(placed: list[int]) -> None:
        i = len(placed)
        if i == n:
            layout = tuple(placed)
            used = tuple(
                sorted((min(layout[a], layout[b]), max(layout[a], layout[b])) for a, b in links)
            )
            found[tuple(sorted(layout)), used] = grid_cost(graph, layout, rows)
            return
        for q in graph.node_cost:
            if q in placed:
                continue
            if all(placed[a] in graph.adjacency[q] for a, b in links if b == i):
                extend([*placed, q])

    extend([])
    return sorted(found.values())


class TestGrids:
    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize(("rows", "cols"), [(2, 2), (2, 3), (3, 3), (2, 4)])
    def test_top_scores_match_brute_force(self, seed: int, rows: int, cols: int) -> None:
        graph = _random_graph(random.Random(seed), _grid(3, 4))
        shape = "ladder" if rows == 2 else "grid"

        result = search_layouts(graph, rows * cols, shape=shape, rows=rows, top=4)

        assert result.exact is True
        assert [round(c, 12) for c, _ in result.layouts] == [
            round(c, 12) for c in _brute_force_grid(graph, rows, cols)[:4]
        ]
        for cost, layout in result.layouts:
            for a, b in grid_links(rows, cols):
                assert layout[b] in graph.adjacency[layout[a]]
            assert cost == pytest.approx(grid_cost(graph, layout, rows))

    def test_a_grid_with_a_broken_coupler_is_found_around_it(self) -> None:
        graph = _graph({pair: 0.01 for pair in _grid(2, 3) if pair != (1, 2)})

        result = search_layouts(graph, 4, shape="ladder", top=5)

        assert [sorted(layout) for _, layout in result.layouts] == [[0, 1, 3, 4]]

    def test_heavy_hex_has_no_grid(self) -> None:
        graph = _random_graph(random.Random(0), _topology("fake_heron_a"))

        result = search_layouts(graph, 4, shape="ladder")

        assert result.layouts == []
        assert result.exact is True

    def test_the_search_stops_at_its_budget(self) -> None:
        graph = _random_graph(random.Random(0), _grid(5, 5))

        result = search_layouts(graph, 4, shape="ladder", top=2, node_budget=10)

        assert result.exact is False
        assert result.explored == 10
        assert len(result.layouts) == 2

    def test_disjoint_ladders_share_no_qubits(self) -> None:
        graph = _random_graph(random.Random(3), _grid(4, 4))

        result = search_layouts(graph, 4, shape="ladder", top=4, distinct="disjoint")

        used = [q for _, layout in result.layouts for q in layout]
        assert len(used) == len(set(used))
        # Greedy: the first squares can leave the rest unable to hold four.
        assert 2 <= len(result.layouts) <= 4

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"shape": "grid", "num_qubits": 6}, "needs rows"),
            ({"shape": "grid", "num_qubits": 6, "rows": 1}, "needs rows, 2 or more"),
            ({"shape": "grid", "num_qubits": 7, "rows": 3}, "multiple of 3"),
            ({"shape": "grid", "num_qubits": 3, "rows": 3}, "at least 2 columns"),
            ({"shape": "ladder", "num_qubits": 6, "rows": 3}, "a ladder has 2 rows"),
            ({"shape": "ladder", "num_qubits": 5}, "multiple of 2"),
            ({"shape": "line", "num_qubits": 4, "rows": 2}, 'shape "grid" only'),
            (
                {
                    "shape": "ladder",
                    "num_qubits": 4,
                    "position_weights": PositionWeights((1.0,) * 4, (1.0,) * 3),
                },
                "line and ring",
            ),
        ],
    )
    def test_invalid_grid_arguments_raise_value_error(
        self, kwargs: dict[str, Any], match: str
    ) -> None:
        graph = _graph(dict.fromkeys(_grid(3, 3), 0.01))
        n = kwargs.pop("num_qubits")

        with pytest.raises(ValueError, match=match):
            search_layouts(graph, n, **kwargs)


class TestNoChain:
    def test_too_few_connected_qubits_gives_no_layouts_exactly(self) -> None:
        graph = _graph({(0, 1): 0.01, (1, 2): 0.01, (3, 4): 0.01, (4, 5): 0.01})

        result = search_layouts(graph, 4, shape="line", top=3)

        assert result.layouts == []
        assert result.exact is True

    def test_a_star_has_no_line_of_four(self) -> None:
        graph = _graph({(0, 1): 0.01, (0, 2): 0.01, (0, 3): 0.01, (0, 4): 0.01})

        result = search_layouts(graph, 4, shape="line", top=3)

        assert result.layouts == []
        assert result.exact is True

    def test_a_tree_has_no_ring(self) -> None:
        graph = _graph({(0, 1): 0.01, (1, 2): 0.01, (2, 3): 0.01})

        result = search_layouts(graph, 3, shape="ring", top=3)

        assert result.layouts == []
        assert result.exact is True

    def test_an_empty_graph_has_no_layouts(self) -> None:
        result = search_layouts(LayoutGraph.from_costs({}, {}), 2, shape="line", top=3)

        assert result.layouts == []
        assert result.exact is True


class TestHeuristicFallback:
    def test_a_spent_budget_falls_back_to_the_beam_result(self) -> None:
        graph = _random_graph(random.Random(1), _grid(3, 4))

        result = search_layouts(graph, 7, shape="line", top=2, node_budget=1)

        assert result.exact is False
        assert len(result.layouts) == 2
        for _, path in result.layouts:
            _assert_valid(graph, path, 7, ring=False)

    def test_the_beam_alone_finds_the_optimum_on_a_small_graph(self) -> None:
        graph = _random_graph(random.Random(2), _grid(3, 4))

        result = search_layouts(graph, 6, shape="line", top=1, node_budget=0)

        assert result.exact is False
        assert result.layouts[0][0] == pytest.approx(_brute_force(graph, 6, ring=False)[0])

    def test_the_beam_alone_matches_the_exact_search_on_a_heavy_hex_device(self) -> None:
        graph = _random_graph(random.Random(3), _topology("fake_heron_a"))

        exact = search_layouts(graph, 20, shape="line", top=1)
        beam = search_layouts(graph, 20, shape="line", top=1, node_budget=0)

        assert exact.exact is True
        assert beam.layouts[0][0] == pytest.approx(exact.layouts[0][0])


class TestSpeed:
    @pytest.mark.parametrize("topology", ["fake_heron_a", "fake_alpha"])
    def test_ten_qubits_is_exact_and_fast(self, topology: str) -> None:
        graph = _random_graph(random.Random(7), _topology(topology))

        started = time.perf_counter()
        result = search_layouts(graph, 10, shape="line", top=3)
        elapsed = time.perf_counter() - started

        assert result.exact is True
        assert len(result.layouts) == 3
        assert elapsed < 5.0

    @pytest.mark.parametrize("topology", ["fake_heron_a", "fake_alpha"])
    def test_a_hundred_qubits_returns_a_valid_chain_quickly(self, topology: str) -> None:
        graph = _random_graph(random.Random(7), _topology(topology))

        started = time.perf_counter()
        result = search_layouts(graph, 100, shape="line", top=3)
        elapsed = time.perf_counter() - started

        assert result.layouts
        for _, path in result.layouts:
            _assert_valid(graph, path, 100, ring=False)
        assert elapsed < 10.0


def _group_score(graph: LayoutGraph, group: tuple[int, ...], weight: float) -> float:
    """The compact score, computed from scratch: costs inside the group plus connectivity."""
    members = set(group)
    edges = [(a, b) for (a, b) in graph.edge_cost if a in members and b in members]
    cost = sum(graph.node_cost[q] for q in group) + sum(graph.edge_cost[e] for e in edges)
    n = len(group)
    if n < 2:
        return cost
    total = 0
    for source in group:
        distance = {source: 0}
        frontier = [source]
        while frontier:
            nxt = []
            for v in frontier:
                for u in graph.adjacency[v]:
                    if u in members and u not in distance:
                        distance[u] = distance[v] + 1
                        nxt.append(u)
            frontier = nxt
        total += sum(distance.values())
    pairs = n * (n - 1) / 2
    average = total / 2 / pairs
    return cost + weight * ((average - 1) + (1 - len(edges) / pairs))


def _connected(graph: LayoutGraph, group: tuple[int, ...]) -> bool:
    members = set(group)
    seen = {group[0]}
    frontier = [group[0]]
    while frontier:
        v = frontier.pop()
        for u in graph.adjacency[v]:
            if u in members and u not in seen:
                seen.add(u)
                frontier.append(u)
    return seen == members


def _all_groups(graph: LayoutGraph, n: int) -> set[tuple[int, ...]]:
    """Every connected group of ``n`` qubits, grown one neighbor at a time."""
    level = {frozenset([q]) for q in graph.node_cost}
    for _ in range(n - 1):
        level = {
            group | {u}
            for group in level
            for v in group
            for u in graph.adjacency[v]
            if u not in group
        }
    return {tuple(sorted(group)) for group in level}


def _brute_force_compact(graph: LayoutGraph, n: int, weight: float) -> list[float]:
    if n > len(graph.node_cost):
        return []
    return sorted(_group_score(graph, group, weight) for group in _all_groups(graph, n))


class TestCompactMatchesBruteForce:
    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("n", [1, 2, 3, 4, 6])
    @pytest.mark.parametrize("weight", [0.0, 0.05, 1.0])
    def test_top_scores_on_a_grid(self, seed: int, n: int, weight: float) -> None:
        graph = _random_graph(random.Random(seed), _grid(3, 4))

        result = search_layouts(graph, n, shape="compact", top=4, connectivity_weight=weight)

        assert result.exact is True
        assert [round(c, 9) for c, _ in result.layouts] == [
            round(c, 9) for c in _brute_force_compact(graph, n, weight)[:4]
        ]
        for cost, group in result.layouts:
            assert list(group) == sorted(group)
            assert len(set(group)) == n
            assert _connected(graph, group)
            assert cost == pytest.approx(_group_score(graph, group, weight))

    @pytest.mark.parametrize("n", [4, 5])
    def test_top_scores_on_a_heavy_hex_device(self, n: int) -> None:
        graph = _random_graph(random.Random(5), _topology("fake_heron_a"))

        result = search_layouts(graph, n, shape="compact", top=3, connectivity_weight=0.05)

        assert result.exact is True
        assert [round(c, 9) for c, _ in result.layouts] == [
            round(c, 9) for c in _brute_force_compact(graph, n, 0.05)[:3]
        ]

    def test_connectivity_prefers_a_square_to_a_line(self) -> None:
        # A 2x2 square and a tail. The line 3-0-1-2 has cheaper links, but the square is closer.
        edges = {(0, 1): 0.01, (1, 2): 0.01, (2, 4): 0.05, (0, 4): 0.05, (0, 3): 0.01}
        graph = _graph(edges)

        loose = search_layouts(graph, 4, shape="compact", top=1, connectivity_weight=0.0)
        tight = search_layouts(graph, 4, shape="compact", top=1, connectivity_weight=1.0)

        assert loose.layouts[0][1] == (0, 1, 2, 3)
        assert tight.layouts[0][1] == (0, 1, 2, 4)

    def test_a_group_larger_than_any_connected_part_gives_no_layouts(self) -> None:
        graph = _graph({(0, 1): 0.01, (2, 3): 0.01})

        result = search_layouts(graph, 3, shape="compact", top=2)

        assert result.layouts == []
        assert result.exact is True

    def test_a_spent_budget_still_returns_a_connected_group(self) -> None:
        graph = _random_graph(random.Random(1), _grid(3, 4))

        result = search_layouts(graph, 6, shape="compact", top=2, node_budget=1)

        assert result.exact is False
        for _, group in result.layouts:
            assert _connected(graph, group)

    @pytest.mark.parametrize("n", [5, 10, 20])
    @pytest.mark.parametrize("topology", ["fake_heron_a", "fake_alpha"])
    def test_is_fast_on_real_topologies(self, topology: str, n: int) -> None:
        graph = _random_graph(random.Random(7), _topology(topology))

        started = time.perf_counter()
        result = search_layouts(graph, n, shape="compact", top=3)
        elapsed = time.perf_counter() - started

        assert len(result.layouts) == 3
        for _, group in result.layouts:
            assert len(group) == n
            assert _connected(graph, group)
        assert elapsed < 10.0


class TestDisjointAlternatives:
    @pytest.mark.parametrize("shape", ["line", "compact"])
    def test_layouts_share_no_qubits_and_each_is_the_best_of_what_is_left(self, shape: str) -> None:
        graph = _random_graph(random.Random(4), _grid(4, 5))

        result = search_layouts(graph, 4, shape=shape, top=3, distinct="disjoint")

        assert result.exact is True
        assert len(result.layouts) == 3
        used: set[int] = set()
        for cost, layout in result.layouts:
            assert not used & set(layout)
            remaining = _graph(
                {e: c for e, c in graph.edge_cost.items() if not used & set(e)},
                {q: c for q, c in graph.node_cost.items() if q not in used},
            )
            best = search_layouts(remaining, 4, shape=shape, top=1)
            assert cost == pytest.approx(best.layouts[0][0])
            used |= set(layout)

    def test_stops_when_no_disjoint_layout_is_left(self) -> None:
        graph = _graph({(0, 1): 0.01, (1, 2): 0.01, (2, 3): 0.01, (3, 4): 0.01})

        result = search_layouts(graph, 3, shape="line", top=3, distinct="disjoint")

        assert len(result.layouts) == 1

    def test_rejects_an_unknown_distinct_mode(self) -> None:
        with pytest.raises(ValueError, match="distinct"):
            search_layouts(_graph({(0, 1): 0.01}), 2, distinct="some")


# ---- find_backend_layouts: the calibration in, compact layouts out ---------------------------

_RUNTIME_BASE_URL = "https://quantum.cloud.ibm.com/api"
_DEFAULT_HEADERS = {
    "Authorization": "apikey k",
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:default::",
    "IBM-API-Version": "2024-01-01",
}
_PLACEHOLDER_HEADERS = {
    "Service-CRN": "crn:v1:bluemix:public:quantum-computing:us-east:a/1:placeholder::"
}
_PROPERTIES_URL = f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/properties"
_CONFIGURATION_URL = f"{_RUNTIME_BASE_URL}/v1/backends/ibm_test/configuration"


def _param(name: str, value: float, unit: str = "") -> dict[str, Any]:
    return {"date": "2026-10-01T00:00:00Z", "name": name, "unit": unit, "value": value}


def _gate(gate: str, qubits: list[int], error: float | None) -> dict[str, Any]:
    parameters = [_param("gate_length", 68, "ns")]
    if error is not None:
        parameters.append(_param("gate_error", error))
    return {"gate": gate, "name": f"{gate}{qubits}", "parameters": parameters, "qubits": qubits}


def _properties() -> dict[str, Any]:
    """Six qubits. Qubit 3 has a broken readout, qubit 5 a broken sx, and (2, 4) a broken cz.

    The usable graph is 2 - 1 - 0 - 4, so the only line of four is [2, 1, 0, 4].
    """
    readouts = [0.01, 0.01, 0.02, 1.0, 0.01, 0.01]
    qubits = [
        [_param("T1", 100.0 + q, "us"), _param("T2", 50.0 + q, "us"), _param("readout_error", r)]
        for q, r in enumerate(readouts)
    ]
    gates = [_gate("sx", [q], 1.0 if q == 5 else 0.0002) for q in range(6)]
    couplers = {(0, 1): 0.002, (1, 2): 0.003, (2, 3): 0.004, (3, 4): 0.001, (4, 5): 0.001}
    couplers |= {(0, 4): 0.005, (2, 4): 1.0}
    for (a, b), error in couplers.items():
        gates += [_gate("cz", [a, b], error), _gate("cz", [b, a], error)]
    return {
        "backend_name": "ibm_test",
        "last_update_date": "2026-10-01T16:00:00Z",
        "qubits": qubits,
        "gates": gates,
    }


@pytest.fixture
def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


@pytest.fixture
def token_provider() -> AsyncMock:
    provider = AsyncMock()
    provider.get_token.return_value = "tok-123"
    provider.get_account_id.return_value = "account-1"
    provider.get_iam_id.return_value = "iam-id-1"
    return provider


@pytest.fixture
def clients(http_client: httpx.AsyncClient, token_provider: AsyncMock) -> tuple[Any, Any, Any]:
    client = RuntimeClient(http_client, token_provider, _RUNTIME_BASE_URL, _DEFAULT_HEADERS)
    policy_client = RuntimeClient(
        http_client, token_provider, _RUNTIME_BASE_URL, _PLACEHOLDER_HEADERS
    )
    return client, policy_client, token_provider


@pytest.fixture
def find(clients: tuple[Any, Any, Any]) -> Any:
    """Call ``find_backend_layouts`` for ``ibm_test`` with the cz gate unless told otherwise."""

    async def _find(**kwargs: Any) -> Any:
        kwargs.setdefault("gate", "cz")
        return await find_backend_layouts(*clients, id="ibm_test", **kwargs)

    return _find


def _serve(payload: dict[str, Any]) -> respx.Route:
    return respx.get(_PROPERTIES_URL).mock(return_value=httpx.Response(200, json=payload))


class TestFindBackendLayouts:
    @pytest.mark.asyncio
    @respx.mock
    async def test_both_views_come_from_one_calibration(self, find: Any) -> None:
        """Even if the shared cache entry expires and a new calibration lands in between."""
        newer = _properties()
        newer["last_update_date"] = "2026-10-01T17:00:00Z"
        newer["qubits"] = [
            [p if p["name"] != "readout_error" else _param("readout_error", 0.2) for p in row]
            for row in newer["qubits"]
        ]
        route = respx.get(_PROPERTIES_URL).mock(
            side_effect=[
                httpx.Response(200, json=_properties()),
                httpx.Response(200, json=newer),
            ]
        )

        result = await find(num_qubits=4, calibration_cache=TtlCache(0))

        assert route.call_count == 1
        assert result["calibrated_at"] == "2026-10-01T16:00:00Z"
        assert max(result["layouts"][0]["readout_error"]) < 0.1

    @pytest.mark.asyncio
    @respx.mock
    async def test_returns_the_only_chain_with_its_calibration(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=4)

        (layout,) = result["layouts"]
        assert layout["qubits"] == [2, 1, 0, 4]
        assert layout["link_gate_error"] == [0.003, 0.002, 0.005]
        assert layout["link_gate_length_ns"] == [68.0, 68.0, 68.0]
        assert layout["readout_error"] == [0.02, 0.01, 0.01, 0.01]
        assert layout["t1_us"] == [102.0, 101.0, 100.0, 104.0]
        assert layout["t2_us"] == [52.0, 51.0, 50.0, 54.0]
        assert layout["worst_link"] == {"qubits": [0, 4], "gate_error": 0.005}
        assert layout["worst_readout"] == {"qubit": 2, "readout_error": 0.02}

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_score_is_the_negative_log_of_the_estimated_fidelity(self, find: Any) -> None:
        _serve(_properties())

        (layout,) = (await find(num_qubits=4))["layouts"]

        expected = -sum(math.log(1 - e) for e in (0.003, 0.002, 0.005, 0.02, 0.01, 0.01, 0.01))
        assert layout["score"] == pytest.approx(expected, rel=1e-4)
        assert layout["estimated_fidelity"] == pytest.approx(math.exp(-expected), rel=1e-4)

    @pytest.mark.asyncio
    @respx.mock
    async def test_says_what_it_searched_and_what_it_left_out(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=4)

        assert result["backend"] == "ibm_test"
        assert result["shape"] == "line"
        assert result["num_qubits"] == 4
        assert result["gate"] == "cz"
        assert result["readout_weight"] == 1.0
        assert result["search"]["method"] == "exact"
        assert result["unusable"] == {"qubits": [3, 5], "couplers": [[2, 4]]}
        assert "-log(1 - gate_error)" in result["score_definition"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_reports_the_calibration_and_that_it_changes(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=2)

        assert result["calibrated_at"] == "2026-10-01T16:00:00Z"
        assert result["is_latest"] is True
        assert "through the day" in result["layout_note"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_historical_calibration_is_requested_and_not_latest(self, find: Any) -> None:
        route = _serve(_properties())

        result = await find(num_qubits=2, calibration_id="cal-1")

        assert result["is_latest"] is False
        assert route.calls.last.request.url.params["calibration_id"] == "cal-1"

    @pytest.mark.asyncio
    @respx.mock
    async def test_downloads_the_calibration_once(self, find: Any) -> None:
        route = _serve(_properties())

        await find(num_qubits=2)

        assert route.call_count == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_no_chain_is_a_result_with_a_reason(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=5)

        assert result["layouts"] == []
        assert result["search"]["method"] == "exact"
        assert "No line of 5" in result["message"]
        assert "4 qubits" in result["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_more_qubits_than_the_device_is_a_result_too(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=50)

        assert result["layouts"] == []
        assert "No line of 50" in result["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_excluded_qubits_are_avoided(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=2, exclude_qubits=[0], top=5)

        assert [layout["qubits"] for layout in result["layouts"]] == [[1, 2]]
        assert result["excluded_qubits"] == [0]

    @pytest.mark.asyncio
    @respx.mock
    async def test_readout_weight_zero_scores_only_the_links(self, find: Any) -> None:
        _serve(_properties())

        (layout,) = (await find(num_qubits=4, readout_weight=0.0))["layouts"]

        expected = -sum(math.log(1 - e) for e in (0.003, 0.002, 0.005))
        assert layout["score"] == pytest.approx(expected, rel=1e-4)

    @pytest.mark.asyncio
    @respx.mock
    async def test_alternatives_come_cheapest_first(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=2, top=3)

        scores = [layout["score"] for layout in result["layouts"]]
        assert len(scores) == 3
        assert scores == sorted(scores)
        assert result["layouts"][0]["qubits"] == [0, 1]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_coupler_without_a_gate_error_is_left_out(self, find: Any) -> None:
        payload = _properties()
        for entry in payload["gates"]:
            if entry["gate"] == "cz" and sorted(entry["qubits"]) == [0, 4]:
                entry["parameters"] = [p for p in entry["parameters"] if p["name"] != "gate_error"]
        _serve(payload)

        result = await find(num_qubits=4)

        assert result["layouts"] == []
        assert result["missing_data"] == {"couplers_without_gate_error": [[0, 4]]}

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_qubit_without_a_readout_error_is_left_out_unless_readout_is_ignored(
        self, find: Any
    ) -> None:
        payload = _properties()
        payload["qubits"][2] = [p for p in payload["qubits"][2] if p["name"] != "readout_error"]
        _serve(payload)

        scored = await find(num_qubits=4)
        ignored = await find(num_qubits=4, readout_weight=0.0)

        assert scored["layouts"] == []
        assert scored["missing_data"] == {"qubits_without_readout_error": [2]}
        assert ignored["layouts"][0]["qubits"] == [2, 1, 0, 4]
        assert ignored["layouts"][0]["readout_error"][0] is None

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_readout_error_of_exactly_zero_counts_as_unmeasured(self, find: Any) -> None:
        payload = _properties()
        for parameter in payload["qubits"][2]:
            if parameter["name"] == "readout_error":
                parameter["value"] = 0
        _serve(payload)

        scored = await find(num_qubits=4)
        ignored = await find(num_qubits=4, readout_weight=0.0)

        assert scored["layouts"] == []
        assert scored["missing_data"] == {"qubits_with_unmeasured_readout_error": [2]}
        assert scored["no_layout_reason"] == "readout_not_measured"
        assert "did not measure their readout_error" in scored["message"]
        assert "readout_weight=0" in scored["message"]
        assert ignored["layouts"][0]["qubits"] == [2, 1, 0, 4]
        assert "no_layout_reason" not in ignored

    @pytest.mark.asyncio
    @respx.mock
    async def test_placeholder_readout_on_every_qubit_says_so_not_zero_qubits(
        self, find: Any
    ) -> None:
        payload = _properties()
        for row in payload["qubits"]:
            for parameter in row:
                if parameter["name"] == "readout_error":
                    parameter["value"] = 0
        _serve(payload)

        result = await find(num_qubits=4)

        assert result["layouts"] == []
        assert result["no_layout_reason"] == "readout_not_measured"
        assert "qubits were left out because the calibration did not measure" in result["message"]
        assert "Pass readout_weight=0" in result["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_chain_that_does_not_fit_has_no_readout_reason(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=6)

        assert result["layouts"] == []
        assert "no_layout_reason" not in result
        assert "readout_weight=0" not in result["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_default_gate_comes_from_the_configuration(self, find: Any) -> None:
        _serve(_properties())
        respx.get(_CONFIGURATION_URL).mock(
            return_value=httpx.Response(
                200, json={"gates": [{"name": "cz", "parameters": [], "coupling_map": [[0, 1]]}]}
            )
        )

        result = await find(num_qubits=2, gate=None)

        assert result["gate"] == "cz"
        assert result["default_gate_source"] == "configuration"

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"num_qubits": 0}, "num_qubits"),
            ({"num_qubits": 3, "shape": "star"}, "shape"),
            ({"num_qubits": 3, "top": 0}, "top"),
            ({"num_qubits": 3, "readout_weight": -1.0}, "readout_weight"),
            ({"num_qubits": 3, "exclude_qubits": [6]}, "exclude_qubits"),
            ({"num_qubits": 3, "gate": "ecr"}, "gate"),
        ],
    )
    async def test_invalid_arguments_raise_value_error(
        self, find: Any, kwargs: dict[str, Any], match: str
    ) -> None:
        _serve(_properties())

        with pytest.raises(ValueError, match=match):
            await find(**kwargs)


class TestRecordedPayloads:
    """Recorded calibrations: a 156-qubit heavy-hex and a 120-qubit square lattice."""

    @staticmethod
    def _recorded(name: str) -> dict[str, Any]:
        payload = json.loads((_FIXTURES / f"{name}_properties_slim.json").read_text())
        payload["backend_name"] = "ibm_test"
        return payload

    async def _graph(self, clients: tuple[Any, Any, Any], readout_weight: float) -> LayoutGraph:
        views = [
            await get_backend_properties(*clients, id="ibm_test", view=view, gate=gate)
            for view, gate in (("qubits", None), ("couplers", "cz"))
        ]
        graph, *_ = build_layout_graph(*views, readout_weight=readout_weight, exclude_qubits=[])
        return graph

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(("name", "n"), [("fake_heron_a", 10), ("fake_nighthawk", 7)])
    async def test_the_best_chain_matches_brute_force(
        self, find: Any, clients: tuple[Any, Any, Any], name: str, n: int
    ) -> None:
        _serve(self._recorded(name))

        result = await find(num_qubits=n)
        graph = await self._graph(clients, readout_weight=1.0)

        assert result["search"]["method"] == "exact"
        best = result["layouts"][0]
        assert best["score"] == pytest.approx(_brute_force(graph, n, ring=False)[0], rel=1e-3)
        _assert_valid(graph, tuple(best["qubits"]), n, ring=False)

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_chain_avoids_unusable_entries(self, find: Any) -> None:
        _serve(self._recorded("fake_heron_a"))

        result = await find(num_qubits=10)

        bad_qubits = set(result["unusable"]["qubits"])
        bad_pairs = {tuple(pair) for pair in result["unusable"]["couplers"]}
        assert bad_pairs
        for layout in result["layouts"]:
            qubits = layout["qubits"]
            assert not bad_qubits & set(qubits)
            for pair in pairwise(qubits):
                assert (min(pair), max(pair)) not in bad_pairs
            assert all(e < 1 for e in layout["link_gate_error"])
            assert all(r < 1 for r in layout["readout_error"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_scores_restate_the_columns(self, find: Any) -> None:
        _serve(self._recorded("fake_nighthawk"))

        result = await find(num_qubits=12, top=3)

        for layout in result["layouts"]:
            errors = layout["link_gate_error"] + layout["readout_error"]
            assert layout["score"] == pytest.approx(-sum(math.log(1 - e) for e in errors), rel=1e-3)
            assert layout["worst_link"]["gate_error"] == max(layout["link_gate_error"])
            assert layout["worst_readout"]["readout_error"] == max(layout["readout_error"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_ring_on_the_square_lattice(self, find: Any) -> None:
        _serve(self._recorded("fake_nighthawk"))

        result = await find(num_qubits=8, shape="ring", top=2)

        assert result["search"]["method"] == "exact"
        for layout in result["layouts"]:
            assert len(layout["qubits"]) == 8
            assert len(layout["link_gate_error"]) == 8

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize("name", ["fake_heron_a", "fake_nighthawk"])
    async def test_fifty_qubits_is_fast_and_heuristic_or_exact(self, find: Any, name: str) -> None:
        _serve(self._recorded(name))

        started = time.perf_counter()
        result = await find(num_qubits=50)
        elapsed = time.perf_counter() - started

        assert result["search"]["method"] in ("exact", "heuristic")
        assert elapsed < 10.0
        if result["layouts"]:
            assert len(result["layouts"][0]["qubits"]) == 50
        else:
            assert "No line of 50" in result["message"] or "may still exist" in result["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_output_stays_compact(self, find: Any) -> None:
        _serve(self._recorded("fake_heron_a"))

        result = await find(num_qubits=10, top=3)

        assert len(json.dumps(result)) < 5_000


class TestNewScoringOptions:
    @pytest.mark.asyncio
    @respx.mock
    async def test_every_layout_lists_its_links(self, find: Any) -> None:
        _serve(_properties())

        (layout,) = (await find(num_qubits=4))["layouts"]

        assert layout["links"] == [[2, 1], [1, 0], [0, 4]]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_ring_lists_its_closing_link(self, find: Any) -> None:
        payload = _properties()
        payload["gates"] += [_gate("cz", [1, 4], 0.004), _gate("cz", [4, 1], 0.004)]
        _serve(payload)

        (layout,) = (await find(num_qubits=3, shape="ring"))["layouts"]

        assert layout["qubits"] == [0, 1, 4]
        assert layout["links"] == [[0, 1], [1, 4], [4, 0]]
        assert layout["link_gate_error"] == [0.002, 0.004, 0.005]

    @pytest.mark.asyncio
    @respx.mock
    async def test_cutoffs_exclude_and_list_entries_separately(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=2, top=5, max_gate_error=0.0045, max_readout_error=0.015)

        assert result["above_cutoff"] == {"qubits": [2], "couplers": [[0, 4]]}
        assert result["unusable"] == {"qubits": [3, 5], "couplers": [[2, 4]]}
        assert [layout["qubits"] for layout in result["layouts"]] == [[0, 1]]
        assert result["max_gate_error"] == 0.0045
        assert result["max_readout_error"] == 0.015

    @pytest.mark.asyncio
    @respx.mock
    async def test_gate_weight_zero_ranks_by_readout_only(self, find: Any) -> None:
        _serve(_properties())

        (layout,) = (await find(num_qubits=4, gate_weight=0.0))["layouts"]

        expected = -sum(math.log(1 - e) for e in (0.02, 0.01, 0.01, 0.01))
        assert layout["score"] == pytest.approx(expected, rel=1e-4)
        assert layout["score_terms"]["gate"] == 0.0

    @pytest.mark.asyncio
    @respx.mock
    async def test_coherence_weight_alone_ranks_by_t1_and_t2(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=2, gate_weight=0.0, readout_weight=0.0, coherence_weight=1.0)

        assert result["layouts"]
        for layout in result["layouts"]:
            terms = layout["score_terms"]
            assert terms["gate"] == 0.0
            assert terms["readout"] == 0.0
            assert terms["coherence"] > 0
            assert layout["score"] == pytest.approx(terms["coherence"], rel=1e-6)

    @pytest.mark.asyncio
    async def test_all_three_weights_zero_is_rejected(self, find: Any) -> None:
        with pytest.raises(ValueError, match="cannot all be 0"):
            await find(num_qubits=2, gate_weight=0.0, readout_weight=0.0)

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_estimated_fidelity_ignores_the_weights(self, find: Any) -> None:
        _serve(_properties())

        (layout,) = (await find(num_qubits=4, gate_weight=0.0, readout_weight=2.0))["layouts"]

        product = math.prod(1 - e for e in (0.003, 0.002, 0.005, 0.02, 0.01, 0.01, 0.01))
        assert layout["estimated_fidelity"] == pytest.approx(product, rel=1e-4)

    @pytest.mark.asyncio
    @respx.mock
    async def test_the_score_terms_add_up_to_the_score(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=4, shape="compact", coherence_weight=1.0)

        for layout in result["layouts"]:
            assert sum(layout["score_terms"].values()) == pytest.approx(layout["score"], rel=1e-4)

    @pytest.mark.asyncio
    @respx.mock
    async def test_coherence_counts_both_qubits_for_each_gate(self, find: Any) -> None:
        _serve(_properties())

        (layout,) = (await find(num_qubits=4, coherence_weight=1.0))["layouts"]

        # 68 ns per cz; qubit q has T1 = 100 + q and T2 = 50 + q microseconds.
        rate = {q: 1 / (100 + q) + 1 / (50 + q) for q in range(6)}
        expected = sum(0.068 * (rate[a] + rate[b]) for a, b in ((2, 1), (1, 0), (0, 4)))
        assert layout["score_terms"]["coherence"] == pytest.approx(expected, rel=1e-4)

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_qubit_without_t1_is_missing_data_only_when_coherence_counts(
        self, find: Any
    ) -> None:
        payload = _properties()
        payload["qubits"][4] = [p for p in payload["qubits"][4] if p["name"] != "T1"]
        _serve(payload)

        plain = await find(num_qubits=4)
        coherent = await find(num_qubits=4, coherence_weight=1.0)

        assert "missing_data" not in plain
        assert coherent["missing_data"] == {"qubits_without_t1_t2": [4]}
        assert coherent["layouts"] == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_compact_group_reports_its_connectivity(self, find: Any) -> None:
        payload = _properties()
        payload["gates"] += [_gate("cz", [1, 4], 0.004), _gate("cz", [4, 1], 0.004)]
        _serve(payload)

        result = await find(num_qubits=4, shape="compact", connectivity_weight=0.05)

        (layout,) = result["layouts"]
        assert layout["qubits"] == [0, 1, 2, 4]
        assert layout["links"] == [[0, 1], [0, 4], [1, 2], [1, 4]]
        assert layout["link_gate_error"] == [0.002, 0.005, 0.003, 0.004]
        assert layout["internal_couplers"] == 4
        assert layout["max_possible_couplers"] == 6
        assert layout["connectivity_ratio"] == pytest.approx(0.667, abs=1e-3)
        # Distances: 0-1, 0-4, 1-2, 1-4 are 1; 0-2 and 2-4 are 2.
        assert layout["average_path_length"] == pytest.approx(8 / 6, abs=1e-3)
        assert result["connectivity_weight"] == 0.05

    @pytest.mark.asyncio
    @respx.mock
    async def test_disjoint_layouts_share_no_qubits(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=2, top=3, distinct="disjoint")

        groups = [set(layout["qubits"]) for layout in result["layouts"]]
        # After 0-1, the only usable qubits left are 2 and 4, and their coupler is broken.
        assert groups == [{0, 1}]
        assert result["distinct"] == "disjoint"

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"gate_weight": 0.0, "readout_weight": 0.0}, "cannot all be 0"),
            ({"gate_weight": -1.0}, "gate_weight"),
            ({"coherence_weight": -1.0}, "coherence_weight"),
            ({"connectivity_weight": -1.0}, "connectivity_weight"),
            ({"max_gate_error": 0.0}, "max_gate_error"),
            ({"max_readout_error": 1.5}, "max_readout_error"),
            ({"distinct": "some"}, "distinct"),
        ],
    )
    async def test_invalid_new_arguments_raise_value_error(
        self, find: Any, kwargs: dict[str, Any], match: str
    ) -> None:
        _serve(_properties())

        with pytest.raises(ValueError, match=match):
            await find(num_qubits=2, **kwargs)


class TestScoreGivenLayouts:
    """``score`` scores the caller's layouts instead of searching.

    The fixture's usable graph is 2 - 1 - 0 - 4. Qubits 3 and 5 are unusable, the cz on (2, 4) is
    broken, and 0 and 2 are not coupled.
    """

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_given_layout_scores_as_the_search_scores_it(self, find: Any) -> None:
        _serve(_properties())

        searched = (await find(num_qubits=4))["layouts"][0]
        result = await find(score=[[2, 1, 0, 4]])

        (given,) = result["layouts"]
        assert given["rank"] == 1
        assert {k: v for k, v in given.items() if k != "rank"} == searched
        assert result["search"]["method"] == "given"
        assert result["num_qubits"] == 4
        assert "distinct" not in result
        assert "message" not in result

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_line_keeps_the_order_given(self, find: Any) -> None:
        _serve(_properties())

        result = await find(score=[[4, 0, 1, 2]])

        (given,) = result["layouts"]
        assert given["qubits"] == [4, 0, 1, 2]
        assert given["links"] == [[4, 0], [0, 1], [1, 2]]

    @pytest.mark.asyncio
    @respx.mock
    async def test_layouts_stay_in_the_order_given_and_rank_by_score(self, find: Any) -> None:
        _serve(_properties())

        # Errors summed: [0, 4] 0.005 + 0.02, [0, 1] 0.002 + 0.02, [1, 2] 0.003 + 0.03.
        result = await find(score=[[0, 4], [0, 1], [1, 2]])

        assert [layout["qubits"] for layout in result["layouts"]] == [[0, 4], [0, 1], [1, 2]]
        assert [layout["rank"] for layout in result["layouts"]] == [2, 1, 3]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("layout", "kwargs", "problem"),
        [
            ([2, 3, 4], {}, "3 (unusable in this calibration)"),
            ([0, 2], {}, "[0, 2] (not coupled on this backend)"),
            ([1, 2, 4], {}, "[2, 4] (unusable in this calibration)"),
            ([1, 0], {"exclude_qubits": [1]}, "1 (in exclude_qubits)"),
            ([1, 2], {"max_readout_error": 0.015}, "2 (above max_readout_error)"),
            ([1, 2], {"max_gate_error": 0.0025}, "[1, 2] (above max_gate_error)"),
        ],
    )
    async def test_a_layout_that_cannot_be_used_says_why(
        self, find: Any, layout: list[int], kwargs: dict[str, Any], problem: str
    ) -> None:
        _serve(_properties())

        # (0, 4) is usable in every case but the gate cutoff, and (0, 1) in every case but the
        # exclusion.
        good = [0, 1] if "max_gate_error" in kwargs else [0, 4]
        result = await find(score=[layout, good], **kwargs)

        bad, good = result["layouts"]
        assert bad["qubits"] == layout
        assert problem in bad["problem"]
        assert "score" not in bad
        assert "rank" not in bad
        assert good["rank"] == 1

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_qubit_or_link_missing_a_value_says_so(self, find: Any) -> None:
        payload = _properties()
        payload["qubits"][4] = [p for p in payload["qubits"][4] if p["name"] != "T1"]
        payload["gates"] = [
            _gate("cz", g["qubits"], None) if g["name"] in ("cz[0, 1]", "cz[1, 0]") else g
            for g in payload["gates"]
        ]
        _serve(payload)

        result = await find(score=[[0, 4], [0, 1]], coherence_weight=1.0)

        no_t1, no_error = result["layouts"]
        assert "4 (missing a value the score needs)" in no_t1["problem"]
        assert "[0, 1] (missing a value the score needs)" in no_error["problem"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_ring_is_checked_for_its_closing_link(self, find: Any) -> None:
        _serve(_properties())

        result = await find(score=[[0, 1, 2]], shape="ring")

        (layout,) = result["layouts"]
        assert "[0, 2] (not coupled on this backend)" in layout["problem"]
        assert "None of the given layouts" in result["message"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_compact_group_is_scored_as_a_sorted_set(self, find: Any) -> None:
        _serve(_properties())

        searched = (await find(num_qubits=4, shape="compact"))["layouts"][0]
        result = await find(score=[[4, 2, 0, 1], [0, 2]], shape="compact")

        group, apart = result["layouts"]
        assert {k: v for k, v in group.items() if k != "rank"} == searched
        assert group["qubits"] == [0, 1, 2, 4]
        assert apart["problem"] == "The qubits are not connected through usable couplers."

    @pytest.mark.asyncio
    @respx.mock
    async def test_layouts_of_different_sizes_leave_num_qubits_out(self, find: Any) -> None:
        _serve(_properties())

        result = await find(score=[[0, 1], [2, 1, 0]])

        assert "num_qubits" not in result
        assert [layout["rank"] for layout in result["layouts"]] == [1, 2]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"score": []}, "at least one layout"),
            ({"score": [[]]}, r"score\[0\] is empty"),
            ({"score": [[0, 1, 0]]}, "lists a qubit twice"),
            ({"score": [[0, 1]], "num_qubits": 3}, "num_qubits is 3"),
            ({"score": [[0, 1]], "shape": "ring"}, "a ring needs at least 3"),
            ({"score": [[0, 1]], "distinct": "disjoint"}, "cannot be used with score"),
            ({"score": [[0, 1]] * 51}, "at most 50"),
            ({"score": [[0, 9]]}, r"score\[0\] has qubits that ibm_test does not have"),
            ({}, "num_qubits is required"),
        ],
    )
    async def test_invalid_layouts_raise_value_error(
        self, find: Any, kwargs: dict[str, Any], match: str
    ) -> None:
        _serve(_properties())

        with pytest.raises(ValueError, match=match):
            await find(**kwargs)


class TestFindWithPositionWeights:
    """The fixture's only line of four is 2 - 1 - 0 - 4. Its readouts are 0.02, 0.01, 0.01, 0.01
    and its links (2, 1) 0.003, (1, 0) 0.002, (0, 4) 0.005, so weights pick its direction."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_qubit_weights_put_the_best_qubit_where_it_counts(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=4, qubit_weights=[10.0, 1.0, 1.0, 1.0])

        # The two directions are different layouts now, so both are returned, best first.
        layout, reverse = result["layouts"]
        assert layout["qubits"] == [4, 0, 1, 2]
        assert reverse["qubits"] == [2, 1, 0, 4]
        assert layout["score"] < reverse["score"]
        expected = 10 * _log(0.01) + 2 * _log(0.01) + _log(0.02)
        assert layout["score_terms"]["readout"] == pytest.approx(expected, rel=1e-5)
        assert result["qubit_weights"] == [10.0, 1.0, 1.0, 1.0]
        assert result["link_weights"] == [1.0, 1.0, 1.0]
        assert layout["weighted_fidelity"] == pytest.approx(math.exp(-layout["score"]), rel=1e-4)
        assert reverse["weighted_fidelity"] < layout["weighted_fidelity"]
        assert "same_qubits_as" not in layout
        assert reverse["same_qubits_as"] == 0

    @pytest.mark.asyncio
    @respx.mock
    async def test_link_weights_put_the_best_link_where_it_counts(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=4, link_weights=[1.0, 1.0, 10.0])

        layout, _ = result["layouts"]
        assert layout["qubits"] == [4, 0, 1, 2]
        expected = _log(0.005) + _log(0.002) + 10 * _log(0.003)
        assert layout["score_terms"]["gate"] == pytest.approx(expected, rel=1e-5)
        assert layout["score"] == pytest.approx(
            expected + layout["score_terms"]["readout"], rel=1e-5
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_without_weights_the_result_has_none(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=4)

        assert "qubit_weights" not in result
        assert "link_weights" not in result
        assert "weighted_fidelity" not in result["layouts"][0]
        assert all("same_qubits_as" not in layout for layout in result["layouts"])

    @pytest.mark.asyncio
    @respx.mock
    async def test_given_layouts_are_scored_with_the_weights(self, find: Any) -> None:
        _serve(_properties())

        result = await find(score=[[2, 1, 0, 4], [4, 0, 1, 2]], qubit_weights=[10.0, 1, 1, 1])

        assert [layout["rank"] for layout in result["layouts"]] == [2, 1]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"num_qubits": 4, "shape": "compact", "qubit_weights": [1.0] * 4}, "chain order"),
            ({"num_qubits": 4, "qubit_weights": [1.0] * 3}, "qubit_weights needs 4 weights"),
            ({"num_qubits": 4, "link_weights": [1.0] * 4}, "link_weights needs 3 weights"),
            (
                {"num_qubits": 4, "shape": "ring", "link_weights": [1.0] * 3},
                "needs 4 weights, one per link in chain order, the last",
            ),
            ({"num_qubits": 2, "qubit_weights": [1.0, -1.0]}, r"qubit_weights\[1\]"),
            ({"num_qubits": 2, "link_weights": [math.inf]}, r"link_weights\[0\]"),
            ({"num_qubits": 2, "qubit_weights": [0, 0], "link_weights": [0]}, "cannot all be 0"),
            ({"score": [[0, 1], [0, 1, 2]], "qubit_weights": [1.0, 1.0]}, "same number"),
        ],
    )
    async def test_invalid_weights_raise_value_error(
        self, find: Any, kwargs: dict[str, Any], match: str
    ) -> None:
        _serve(_properties())

        with pytest.raises(ValueError, match=match):
            await find(**kwargs)


def _log(error: float) -> float:
    return -math.log1p(-error)


def _lattice_properties(rows: int, cols: int) -> dict[str, Any]:
    """A rows x cols square lattice, qubits row-major, with errors that grow with the qubit."""
    count = rows * cols
    qubits = [
        [_param("T1", 100.0, "us"), _param("T2", 80.0, "us"), _param("readout_error", 0.01)]
        for _ in range(count)
    ]
    gates = [_gate("sx", [q], 0.0002) for q in range(count)]
    for a, b in _grid(rows, cols):
        error = 0.001 * (1 + a + b)
        gates += [_gate("cz", [a, b], error), _gate("cz", [b, a], error)]
    return {
        "backend_name": "ibm_test",
        "last_update_date": "2026-10-01T16:00:00Z",
        "qubits": qubits,
        "gates": gates,
    }


class TestFindGrids:
    @pytest.mark.asyncio
    @respx.mock
    async def test_finds_a_ladder_row_by_row(self, find: Any) -> None:
        _serve(_lattice_properties(3, 3))

        result = await find(num_qubits=4, shape="ladder")

        best = result["layouts"][0]
        # The cheapest square is the one with the smallest qubits: 0, 1, 3, 4.
        assert sorted(best["qubits"]) == [0, 1, 3, 4]
        assert best["grid"] == [best["qubits"][:2], best["qubits"][2:]]
        assert len(best["links"]) == 4
        assert result["rows"] == 2
        assert result["cols"] == 2
        assert result["search"]["method"] == "exact"
        assert "2 x 2 ladder" in result["search"]["note"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_finds_a_grid_of_given_rows(self, find: Any) -> None:
        _serve(_lattice_properties(3, 3))

        result = await find(num_qubits=6, shape="grid", rows=3, top=5)

        # A 3 x 2 grid also fits turned, across two rows of the device.
        assert {tuple(sorted(layout["qubits"])) for layout in result["layouts"]} == {
            (0, 1, 3, 4, 6, 7),
            (1, 2, 4, 5, 7, 8),
            (0, 1, 2, 3, 4, 5),
            (3, 4, 5, 6, 7, 8),
        }
        for layout in result["layouts"]:
            assert [len(row) for row in layout["grid"]] == [2, 2, 2]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_stopped_grid_search_says_it_is_heuristic(
        self, find: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(layouts_module, "_GRID_MAPPING_BUDGET", 3)
        _serve(_lattice_properties(3, 3))

        result = await find(num_qubits=4, shape="ladder")

        assert result["search"]["method"] == "heuristic"
        assert "after 3 placements of the 2 x 2 ladder" in result["search"]["note"]

    @pytest.mark.asyncio
    @respx.mock
    async def test_a_device_without_squares_points_to_compact(self, find: Any) -> None:
        _serve(_properties())

        result = await find(num_qubits=4, shape="ladder")

        assert result["layouts"] == []
        assert 'shape="compact"' in result["message"]
        assert "2 x 2 ladder" in result["message"]
        assert result["search"]["note"] == (
            "Exact: no 2 x 2 ladder of 4 usable qubits exists; message says why."
        )

    @pytest.mark.asyncio
    @respx.mock
    async def test_given_grids_are_scored_row_by_row(self, find: Any) -> None:
        _serve(_lattice_properties(2, 3))

        result = await find(score=[[0, 1, 2, 3, 4, 5], [0, 1, 2, 5, 4, 3]], shape="ladder")

        good, crossed = result["layouts"]
        assert good["rank"] == 1
        assert good["grid"] == [[0, 1, 2], [3, 4, 5]]
        assert result["cols"] == 3
        assert "[0, 5] (not coupled on this backend)" in crossed["problem"]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"score": [[0, 1, 2]], "shape": "ladder"}, r"score\[0\]: a ladder"),
            ({"score": [[0, 1, 3, 4]], "shape": "grid"}, "needs rows"),
            ({"num_qubits": 4, "shape": "ladder", "qubit_weights": [1.0] * 4}, '"ladder"'),
        ],
    )
    async def test_invalid_grid_requests_raise_value_error(
        self, find: Any, kwargs: dict[str, Any], match: str
    ) -> None:
        _serve(_lattice_properties(2, 3))

        with pytest.raises(ValueError, match=match):
            await find(**kwargs)
