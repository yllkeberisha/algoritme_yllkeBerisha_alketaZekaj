"""Hybrid solver: dynamic programming, proof of optimality, ruin & recreate.

One deterministic algorithm in one file. It needs only the shared modules of the
repository (parser, validator, scoring, output).

    python main.py <instance.txt> --algorithm hybrid             # one instance
    python -m clipp.hybrid <folder> --output <folder> --minutes 45   # many, in parallel

Steps
  1. DP       giant tour (nearest neighbour) + Split DP + optimal cleaning
              assignment + knapsack DP. Seconds, even for 140,000 junctions.
  2. Proof    the score is compared with an upper bound; if they are equal the
              plan is optimal and the solver stops.
  3. Search   otherwise deterministic ruin & recreate: rounds of four fixed
              configurations, each continuing from the best plan so far. It also
              repairs instances for which the DP finds no plan.

No randomness: there is no random generator, no seed and, inside the algorithm,
no clock. Effort is counted in iterations. The DP parts (sections 1-5) come from
the team's clipp/dp package.

Sections: 1 problem, 2 shortest paths, 3 tours and Split, 4 routes and score,
5 DP plan and upper bound, 6 ruin & recreate, 7 solver, 8 folder runner.
"""

import argparse
import csv
import os
import time
from array import array
from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush, nsmallest
from math import ceil, exp, isqrt, log
from pathlib import Path

from .output import write_solution
from .parser import parse_instance
from .scoring import calculate_score
from .solver import VEHICLE_CAPACITIES, Solution, VehicleRoute
from .validator import validate_solution

TYPE_OF_CAPACITY = {q: v for v, q in VEHICLE_CAPACITIES.items()}
INF = 1 << 60            # unreachable
NEG = float("-inf")      # infeasible DP state
DENSE_LIMIT = 2000       # junctions; all distance rows are cached below this
ORDERED_CELLS = 3_000_000  # largest tasks * vehicles for the fleet-ordered Split



# ============================================================================
# 1. Problem
# ============================================================================

@dataclass
class Problem:
    num_junctions: int
    num_streets: int
    time_limit: int
    num_vehicles: int
    depot: int
    alpha: float
    a: list[int]
    b: list[int]
    direction: list[int]
    time: list[int]
    length: list[int]
    category: list[str]
    requirement: list[int]
    fleet: list[str]
    coords: list[tuple[float, float]] | None = None
    name: str = "instance"
    l_max: float = 0.0
    w_max: float = 0.0
    capacities: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.capacities = [VEHICLE_CAPACITIES[v] for v in self.fleet]
        self.l_max = float(sum(self.length[j] for j in range(self.num_streets)
                               if self.category[j] != "C"))
        self.w_max = sum((30 - self.requirement[j]) * self.length[j] / 1000
                         for j in range(self.num_streets) if self.category[j] != "C")

    def cleanable(self, j: int) -> bool:
        return self.category[j] != "C"

    def delta(self, j: int, capacity: int) -> float | None:
        """Exact score contribution of cleaning street j with this capacity.

        Score = (1 - alpha) + sum of delta over cleaned streets (each once).
        None means the street cannot be cleaned by this capacity.
        """
        if self.category[j] == "C" or capacity < self.requirement[j]:
            return None
        coverage = self.alpha * self.length[j] / self.l_max if self.l_max > 0 else 0.0
        waste = 0.0
        if self.w_max > 0:
            waste = ((1.0 - self.alpha) * (capacity - self.requirement[j])
                     * self.length[j] / 1000 / self.w_max)
        return coverage - waste

    def fleet_capacities(self) -> list[int]:
        return sorted(set(self.capacities))

    def best_delta(self, j: int) -> float | None:
        """Best contribution of street j over vehicle types present in the fleet."""
        values = [d for q in self.fleet_capacities()
                  if (d := self.delta(j, q)) is not None]
        return max(values) if values else None


def problem_from_instance(instance, name: str = "instance") -> Problem:
    """Build the DP model from the repository's parsed `clipp.parser.Instance`."""
    streets = sorted(instance.streets, key=lambda s: s.id)
    return Problem(
        instance.num_junctions, instance.num_streets, instance.max_time,
        instance.num_vehicles, instance.depot,
        # the parser keeps alpha in the historical `water_waste_penalty` field
        instance.water_waste_penalty,
        [s.a for s in streets], [s.b for s in streets], [s.direction for s in streets],
        [s.time for s in streets], [s.length for s in streets],
        [s.category for s in streets], [s.requirement for s in streets],
        list(instance.vehicle_types), None, name)


def instance_name(path: str | Path) -> str:
    """Output name, same convention as main.py: real cities become `<City>_instance`."""
    path = Path(path)
    return f"{path.parent.name}_instance" if path.stem == "instance" else path.stem


# ============================================================================
# 2. Shortest paths
# ============================================================================

class Network:
    def __init__(self, problem: Problem) -> None:
        n = problem.num_junctions
        self.n = n
        self.out: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        self.rev: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        for j in range(problem.num_streets):
            a, b, t = problem.a[j], problem.b[j], problem.time[j]
            self.out[a].append((b, t, j))
            self.rev[b].append((a, t, j))
            if problem.direction[j] == 2:
                self.out[b].append((a, t, j))
                self.rev[a].append((b, t, j))
        for edges in self.out:
            edges.sort(key=lambda e: (e[1], e[2]))
        for edges in self.rev:
            edges.sort(key=lambda e: (e[1], e[2]))

    def tree(self, source: int, reverse: bool = False):
        """Full Dijkstra. Returns (dist, parent_node, parent_street).

        With reverse=True distances are *to* source and parent pointers give the
        next node/street on a shortest path towards source.
        """
        adjacency = self.rev if reverse else self.out
        dist = [INF] * self.n
        parent = [-1] * self.n
        street = [-1] * self.n
        dist[source] = 0
        heap = [(0, source)]
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            for v, t, j in adjacency[u]:
                nd = d + t
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    street[v] = j
                    heappush(heap, (nd, v))
        return dist, parent, street


class Oracle:
    """Distances d(u, v) and shortest paths, with an LRU cache of Dijkstra trees."""

    def __init__(self, problem: Problem, network: Network | None = None,
                 cache_entries: int | None = None) -> None:
        self.problem = problem
        self.net = network or Network(problem)
        n = self.net.n
        if cache_entries is None:
            cache_entries = n if n <= 2000 else max(16, 20_000_000 // max(1, n))
        self.cache_entries = cache_entries
        self._trees: OrderedDict[int, tuple] = OrderedDict()
        self.depot = problem.depot
        self.dijkstra_runs = 0
        self.from_depot = self._tree(self.depot)
        self.to_depot = self.net.tree(self.depot, reverse=True)
        self.dijkstra_runs += 1

    def _tree(self, source: int):
        tree = self._trees.get(source)
        if tree is not None:
            self._trees.move_to_end(source)
            return tree
        tree = self.net.tree(source)
        self.dijkstra_runs += 1
        self._trees[source] = tree
        if len(self._trees) > self.cache_entries:
            self._trees.popitem(last=False)
        return tree

    def d(self, u: int, v: int) -> int:
        if u == v:
            return 0
        if v == self.depot:
            return self.to_depot[0][u]
        if u == self.depot:
            return self.from_depot[0][v]
        return self._tree(u)[0][v]

    def dist_row(self, u: int) -> list[int]:
        return self._tree(u)[0]

    def path(self, u: int, v: int) -> tuple[list[int], list[int]]:
        """Shortest path u -> v as (nodes incl. both ends, streets)."""
        if u == v:
            return [u], []
        if v == self.depot:
            return self.path_to_depot(u)
        dist, parent, street = self.from_depot if u == self.depot else self._tree(u)
        if dist[v] >= INF:
            raise ValueError(f"junction {v} unreachable from {u}")
        nodes, streets = [v], []
        x = v
        while x != u:
            streets.append(street[x])
            x = parent[x]
            nodes.append(x)
        nodes.reverse()
        streets.reverse()
        return nodes, streets

    def path_to_depot(self, u: int) -> tuple[list[int], list[int]]:
        dist, nxt, street = self.to_depot
        if dist[u] >= INF:
            raise ValueError(f"depot unreachable from {u}")
        nodes, streets = [u], []
        x = u
        while x != self.depot:
            streets.append(street[x])
            x = nxt[x]
            nodes.append(x)
        return nodes, streets


# ============================================================================
# 3. Tasks, giant tours and Split DP
#
# A task is an oriented street: oid = 2 * street + orientation (1 = B -> A).
# ============================================================================

def start(problem: Problem, oid: int) -> int:
    j = oid >> 1
    return problem.b[j] if oid & 1 else problem.a[j]


def end(problem: Problem, oid: int) -> int:
    j = oid >> 1
    return problem.a[j] if oid & 1 else problem.b[j]


def orientations(problem: Problem, j: int) -> tuple[int, ...]:
    return (2 * j, 2 * j + 1) if problem.direction[j] == 2 else (2 * j,)


def servable(problem: Problem, oracle: Oracle, oid: int) -> bool:
    """A single-task route depot -> task -> depot fits within the time limit."""
    j = oid >> 1
    return (oracle.from_depot[0][start(problem, oid)] + problem.time[j]
            + oracle.to_depot[0][end(problem, oid)] <= problem.time_limit)


@dataclass
class Selection:
    mandatory: list[int]
    optional: list[int]
    unreachable_mandatory: list[int]


def select_streets(problem: Problem, oracle: Oracle) -> Selection:
    """Streets worth serving: every servable M street, and O streets with a positive
    contribution for some vehicle type present in the fleet."""
    mandatory, optional, unreachable = [], [], []
    for j in range(problem.num_streets):
        cat = problem.category[j]
        if cat == "C":
            continue
        ok = any(servable(problem, oracle, oid) for oid in orientations(problem, j))
        if cat == "M":
            (mandatory if ok else unreachable).append(j)
        elif ok:
            best = problem.best_delta(j)
            if best is not None and best > 0:
                optional.append(j)
    return Selection(mandatory, optional, unreachable)


@dataclass
class Tour:
    """Giant tour: ordered tasks; legs[h] = d(end(task h), start(task h+1))."""
    tasks: list[int]
    legs: list[int]
    leg_paths: list = field(default_factory=list)  # optional cached (nodes, streets)

    def __len__(self) -> int:
        return len(self.tasks)

    def leg_path(self, problem: Problem, oracle: Oracle, h: int):
        if self.leg_paths and self.leg_paths[h] is not None:
            return self.leg_paths[h]
        return oracle.path(end(problem, self.tasks[h]), start(problem, self.tasks[h + 1]))


def legs_for(problem: Problem, oracle: Oracle, tasks: list[int]) -> list[int]:
    return [oracle.d(end(problem, tasks[h]), start(problem, tasks[h + 1]))
            for h in range(len(tasks) - 1)]


def make_tour(problem: Problem, oracle: Oracle, tasks: list[int]) -> Tour:
    return Tour(list(tasks), legs_for(problem, oracle, tasks), [])


def nearest_neighbor(problem: Problem, oracle: Oracle, streets: list[int],
                     second_every: int = 0, origin: int | None = None) -> list[int]:
    """Orientation-aware nearest-neighbour ordering (dense distance rows).

    Deterministic. With second_every = k > 0, every k-th step takes the second
    nearest task instead of the nearest one, which gives
    different (but reproducible) starting tours.
    """
    options = {j: [oid for oid in orientations(problem, j) if servable(problem, oracle, oid)]
               for j in streets}
    remaining = set(j for j in streets if options[j])
    mandatory_first = {j: 0 if problem.category[j] == "M" else 1 for j in streets}
    current = problem.depot if origin is None else origin
    order: list[int] = []
    step = 0
    while remaining:
        row = oracle.from_depot[0] if current == problem.depot else oracle.dist_row(current)
        step += 1
        if second_every > 0 and step % second_every == 0:
            ranked = sorted((row[start(problem, oid)], mandatory_first[j], oid)
                            for j in remaining for oid in options[j])[:2]
            best = ranked[-1][2]
        else:
            best_key, best = None, None
            for j in remaining:
                for oid in options[j]:
                    key = (row[start(problem, oid)], mandatory_first[j], oid)
                    if best_key is None or key < best_key:
                        best_key, best = key, oid
        order.append(best)
        remaining.discard(best >> 1)
        current = end(problem, best)
    return order


def nearest_neighbor_sparse(problem: Problem, oracle: Oracle, streets: list[int]) -> Tour:
    """Nearest-neighbour tour for large networks via incremental multi-target Dijkstra.

    Each step grows a Dijkstra ball from the current position until it reaches the
    start of an unserved task, so no all-pairs distances are needed. The leg paths
    found are cached in the tour.
    """
    adjacency = oracle.net.out
    starts: dict[int, list[int]] = {}
    for j in streets:
        for oid in orientations(problem, j):
            if servable(problem, oracle, oid):
                starts.setdefault(start(problem, oid), []).append(oid)
    pending = set(oid >> 1 for lst in starts.values() for oid in lst)
    tasks: list[int] = []
    legs: list[int] = []
    paths: list = []
    current = problem.depot
    while pending:
        dist = {current: 0}
        parent: dict[int, tuple[int, int]] = {}
        heap = [(0, current)]
        chosen = None
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            bucket = starts.get(u)
            if bucket:
                live = [oid for oid in bucket if (oid >> 1) in pending]
                starts[u] = live
                if live:
                    live.sort(key=lambda oid: (problem.category[oid >> 1] != "M", oid))
                    chosen = live[0]
                    break
            for v, t, j in adjacency[u]:
                nd = d + t
                if nd < dist.get(v, INF):
                    dist[v] = nd
                    parent[v] = (u, j)
                    heappush(heap, (nd, v))
        if chosen is None:  # cannot happen when every task is servable
            raise ValueError("unreachable tasks remain")
        target = start(problem, chosen)
        if tasks:
            nodes, path_streets = [target], []
            x = target
            while x != current:
                x_prev, j = parent[x]
                path_streets.append(j)
                nodes.append(x_prev)
                x = x_prev
            nodes.reverse()
            path_streets.reverse()
            legs.append(dist[target])
            paths.append((nodes, path_streets))
        tasks.append(chosen)
        pending.discard(chosen >> 1)
        current = end(problem, chosen)
    return Tour(tasks, legs, paths)


def concatenate(problem: Problem, oracle: Oracle, parts: list[Tour]) -> Tour:
    tasks, legs, paths = [], [], []
    for part in parts:
        if not part.tasks:
            continue
        if tasks:
            legs.append(oracle.d(end(problem, tasks[-1]), start(problem, part.tasks[0])))
            paths.append(None)
        tasks.extend(part.tasks)
        legs.extend(part.legs)
        paths.extend(part.leg_paths if part.leg_paths else [None] * len(part.legs))
    return Tour(tasks, legs, paths)


def build_tour(problem: Problem, oracle: Oracle, streets: list[int], dense: bool) -> Tour:
    if dense:
        return make_tour(problem, oracle, nearest_neighbor(problem, oracle, streets))
    return nearest_neighbor_sparse(problem, oracle, streets)


def class_of(problem: Problem, j: int) -> int:
    """Smallest capacity present in the fleet that can clean street j (or 0)."""
    for q in problem.fleet_capacities():
        if q >= problem.requirement[j]:
            return q
    return 0


@dataclass(frozen=True)
class Segment:
    capacity: int
    first: int  # task index s
    last: int   # task index e (inclusive)


class SplitData:
    """Prefix arrays shared by all Split variants for one tour."""

    def __init__(self, problem: Problem, oracle: Oracle, tour: Tour) -> None:
        self.problem = problem
        self.tour = tour
        n = self.n = len(tour)
        tasks = tour.tasks
        streets = [oid >> 1 for oid in tasks]
        self.streets = streets
        dfrom, dto = oracle.from_depot[0], oracle.to_depot[0]
        self.from_ = [dfrom[start(problem, oid)] for oid in tasks]
        self.to = [dto[end(problem, oid)] for oid in tasks]
        self.t = [problem.time[j] for j in streets]
        cum = [0] * (n + 1)
        for h in range(n):
            cum[h + 1] = cum[h] + self.t[h] + (tour.legs[h] if h < n - 1 else 0)
        self.cum = cum
        self.mandatory = [problem.category[j] == "M" for j in streets]
        self.m_prefix = [0] * (n + 1)
        for h in range(n):
            self.m_prefix[h + 1] = self.m_prefix[h] + self.mandatory[h]
        self._values: dict[int, list[float]] = {}
        self._windows: dict[int, list[int]] = {}

    def time(self, s: int, e: int) -> int:
        return self.from_[s] + self.cum[e] - self.cum[s] + self.t[e] + self.to[e]

    def task_value(self, h: int, q: int) -> float:
        d = self.problem.delta(self.streets[h], q)
        if self.mandatory[h]:
            return d  # None means q cannot serve it; excluded by the window
        return d if d is not None and d > 0 else 0.0

    def values(self, q: int) -> list[float]:
        """Prefix sums V_q[i] = sum of task values of tasks 0..i-1 for capacity q."""
        if q not in self._values:
            prefix = [0.0] * (self.n + 1)
            for h in range(self.n):
                v = self.task_value(h, q)
                prefix[h + 1] = prefix[h] + (v if v is not None else 0.0)
            self._values[q] = prefix
        return self._values[q]

    def window(self, q: int) -> list[int]:
        """lo[e] = smallest feasible start of a segment ending at e for capacity q
        (lo[e] = e + 1 when no segment can end at e)."""
        if q not in self._windows:
            T = self.problem.time_limit
            req = self.problem.requirement
            lo = [0] * self.n
            s = 0
            last_bad = -1
            for e in range(self.n):
                if self.mandatory[e] and req[self.streets[e]] > q:
                    last_bad = e
                if s < last_bad + 1:
                    s = last_bad + 1
                while s <= e and self.time(s, e) > T:
                    s += 1
                lo[e] = s
            self._windows[q] = lo
        return self._windows[q]

    def prefix_has_mandatory(self, i: int) -> bool:
        return self.m_prefix[i] > 0


def split_ordered(data: SplitData, capacities: list[int]) -> tuple[float, list[Segment]]:
    """Selective Split for a fleet in a fixed order (Solution A).

    State  P_k[i] = best value covering tour prefix 0..i-1 with vehicles 1..k,
                    every mandatory task of the prefix inside some route.
    P_k[i] = max( P_{k-1}[i],                                   vehicle k unused
                  P_k[i-1]                       if task i-1 is optional (skip),
                  V_q[i] + max_{s in [lo(i-1), i-1]} (P_{k-1}[s] - V_q[s]) )
    with q the capacity of vehicle k. Optimal for the given tour and order.
    """
    n = data.n
    prev = [NEG if data.prefix_has_mandatory(i) else 0.0 for i in range(n + 1)]
    choices: list[list[int]] = []
    for q in capacities:
        values = data.values(q)
        lo = data.window(q)
        cur = [NEG] * (n + 1)
        choice = [-1] * (n + 1)
        cur[0] = prev[0]
        window: deque[int] = deque()
        for i in range(1, n + 1):
            cand = i - 1
            if prev[cand] > NEG:
                key = prev[cand] - values[cand]
                while window and prev[window[-1]] - values[window[-1]] <= key:
                    window.pop()
                window.append(cand)
            low = lo[i - 1]
            while window and window[0] < low:
                window.popleft()
            best, how = prev[i], -1
            if not data.mandatory[i - 1] and cur[i - 1] > best:
                best, how = cur[i - 1], -2
            if window:
                s = window[0]
                value = values[i] + prev[s] - values[s]
                if value > best:
                    best, how = value, s
            cur[i], choice[i] = best, how
        choices.append(choice)
        prev = cur
    if prev[n] == NEG:
        return NEG, []
    segments: list[Segment] = []
    i, k = n, len(capacities) - 1
    while i > 0 and k >= 0:
        how = choices[k][i]
        if how == -1:
            k -= 1
        elif how == -2:
            i -= 1
        else:
            segments.append(Segment(capacities[k], how, i - 1))
            i, k = how, k - 1
    segments.reverse()
    return prev[n], segments


def split_min_routes(data: SplitData, capacity: int) -> list[Segment] | None:
    """Cover every task of the tour with the fewest routes of one capacity.

    R[i] = 1 + min_{s in [lo(i-1), i-1]} R[s], R[0] = 0. Because R is
    non-decreasing and the window only moves right, this is O(n).
    Returns None if some task cannot be served by this capacity.
    """
    n = data.n
    lo = data.window(capacity)
    R = [0] + [None] * n
    parent = [-1] * (n + 1)
    window: deque[int] = deque()
    for i in range(1, n + 1):
        cand = i - 1
        if R[cand] is not None:
            while window and R[window[-1]] >= R[cand]:
                window.pop()
            window.append(cand)
        while window and window[0] < lo[i - 1]:
            window.popleft()
        if window:
            s = window[0]
            R[i] = R[s] + 1
            parent[i] = s
    if R[n] is None:
        return None
    segments = []
    i = n
    while i > 0:
        s = parent[i]
        segments.append(Segment(capacity, s, i - 1))
        i = s
    segments.reverse()
    return segments


def vehicles_for(problem: Problem, segments: list[Segment]) -> list[tuple[int, Segment]]:
    """Give each segment a concrete vehicle of its capacity (fleet order)."""
    free: dict[int, list[int]] = {}
    for v in range(problem.num_vehicles - 1, -1, -1):
        free.setdefault(problem.capacities[v], []).append(v)
    assigned = []
    for seg in segments:
        pool = free.get(seg.capacity)
        if not pool:
            raise ValueError(f"no free vehicle of type {TYPE_OF_CAPACITY[seg.capacity]}")
        assigned.append((pool.pop(), seg))
    return assigned


# ============================================================================
# 4. Routes, score, cleaning assignment, knapsack DP
# ============================================================================

@dataclass
class Route:
    vehicle: int
    capacity: int
    nodes: list[int]
    streets: list[int] = field(default_factory=list)
    cleaned: list[int] = field(default_factory=list)

    def duration(self, problem: Problem) -> int:
        return sum(problem.time[j] for j in self.streets)


@dataclass(frozen=True)
class Evaluation:
    score: float
    coverage: float
    efficiency: float
    cleaned_length: int
    waste: float
    errors: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.errors


def evaluate(problem: Problem, routes: list[Route]) -> Evaluation:
    """Validate literally against the statement's rules and compute the score."""
    errors: list[str] = []
    if len(routes) != problem.num_vehicles:
        errors.append(f"expected {problem.num_vehicles} routes, got {len(routes)}")
    cleaned: set[int] = set()
    waste = 0.0
    for v, route in enumerate(routes):
        label = f"vehicle {v}"
        if route.capacity != problem.capacities[v]:
            errors.append(f"{label}: capacity mismatch")
        if not route.nodes or route.nodes[0] != problem.depot or route.nodes[-1] != problem.depot:
            errors.append(f"{label}: must start and end at depot")
        if len(route.streets) != len(route.nodes) - 1:
            errors.append(f"{label}: {len(route.streets)} streets for {len(route.nodes)} nodes")
        traversed = set()
        total = 0
        for k, j in enumerate(route.streets):
            if not 0 <= j < problem.num_streets:
                errors.append(f"{label}: unknown street {j}")
                continue
            u, w = route.nodes[k], route.nodes[k + 1]
            forward = (u, w) == (problem.a[j], problem.b[j])
            backward = problem.direction[j] == 2 and (u, w) == (problem.b[j], problem.a[j])
            if not (forward or backward):
                errors.append(f"{label}: illegal move {u}->{w} on street {j}")
            traversed.add(j)
            total += problem.time[j]
        if total > problem.time_limit:
            errors.append(f"{label}: time {total} > {problem.time_limit}")
        for j in route.cleaned:
            if j not in traversed:
                errors.append(f"{label}: cleans untraversed street {j}")
            elif problem.category[j] == "C":
                errors.append(f"{label}: cleans connector {j}")
            elif route.capacity < problem.requirement[j]:
                errors.append(f"{label}: capacity too low for street {j}")
            else:
                cleaned.add(j)
                waste += (route.capacity - problem.requirement[j]) * problem.length[j] / 1000
    missing = [j for j in range(problem.num_streets)
               if problem.category[j] == "M" and j not in cleaned]
    if missing:
        errors.append(f"{len(missing)} mandatory streets not cleaned (first: {missing[:10]})")
    length = sum(problem.length[j] for j in cleaned)
    coverage = length / problem.l_max if problem.l_max > 0 else 0.0
    efficiency = 1.0 - waste / problem.w_max if problem.w_max > 0 else 1.0
    score = problem.alpha * coverage + (1.0 - problem.alpha) * efficiency
    return Evaluation(score, coverage, efficiency, length, waste, tuple(errors))


def to_repo_solution(problem: Problem, routes: list[Route]) -> Solution:
    """Convert to the repository's Solution so validator.py/scoring.py/output.py apply."""
    return Solution([
        VehicleRoute(
            vehicle_id=v,
            vehicle_type=problem.fleet[v],
            capacity=route.capacity,
            current_junction=route.nodes[-1],
            junctions=list(route.nodes),
            total_time=route.duration(problem),
            street_ids=list(route.streets),
            cleaned_street_ids=list(route.cleaned),
        )
        for v, route in enumerate(routes)
    ])


def route_from_tasks(problem: Problem, oracle: Oracle, vehicle: int, tasks: list[int],
                     tour: Tour | None = None, first_index: int = 0) -> Route:
    """depot -> tasks (in order, connected by shortest paths) -> depot.

    When the tasks are a contiguous slice of `tour` starting at `first_index`, the
    tour's cached leg paths are reused.
    """
    capacity = problem.capacities[vehicle]
    if not tasks:
        return Route(vehicle, capacity, [problem.depot], [], [])
    nodes, streets = oracle.path(problem.depot, start(problem, tasks[0]))
    nodes, streets = list(nodes), list(streets)
    for k, oid in enumerate(tasks):
        nodes.append(end(problem, oid))
        streets.append(oid >> 1)
        if k + 1 < len(tasks):
            if tour is not None:
                leg_nodes, leg_streets = tour.leg_path(problem, oracle, first_index + k)
            else:
                leg_nodes, leg_streets = oracle.path(end(problem, oid), start(problem, tasks[k + 1]))
            nodes.extend(leg_nodes[1:])
            streets.extend(leg_streets)
    back_nodes, back_streets = oracle.path_to_depot(end(problem, tasks[-1]))
    nodes.extend(back_nodes[1:])
    streets.extend(back_streets)
    return Route(vehicle, capacity, nodes, streets, [])


def routes_from_segments(problem: Problem, oracle: Oracle,
                         parts: list[tuple[SplitData, list[Segment]]]
                         ) -> tuple[list[Route], list[list[int]]]:
    """Materialise Split segments (possibly of several tours) as routes.

    Also returns each vehicle's ordered service list."""
    routes = [Route(v, problem.capacities[v], [problem.depot], [], [])
              for v in range(problem.num_vehicles)]
    services: list[list[int]] = [[] for _ in range(problem.num_vehicles)]
    all_segments = [(data, seg) for data, segs in parts for seg in segs]
    vehicles = vehicles_for(problem, [seg for _, seg in all_segments])
    for (data, seg), (vehicle, _) in zip(all_segments, vehicles):
        tasks = data.tour.tasks[seg.first:seg.last + 1]
        routes[vehicle] = route_from_tasks(problem, oracle, vehicle, tasks, data.tour, seg.first)
        services[vehicle] = tasks
    return routes, services


def assign_cleaning(problem: Problem, routes: list[Route]) -> list[str]:
    """Optimal cleaning assignment (Lemma 1). Overwrites route.cleaned.

    Returns a list of problems (mandatory streets nobody can clean)."""
    best: dict[int, tuple[float, int]] = {}
    for v, route in enumerate(routes):
        q = route.capacity
        for j in set(route.streets):
            d = problem.delta(j, q)
            if d is None:
                continue
            current = best.get(j)
            # tie-break: lower capacity, then lower vehicle id (deterministic)
            if current is None or (d, -q, -v) > (current[0], -routes[current[1]].capacity, -current[1]):
                best[j] = (d, v)
    for route in routes:
        route.cleaned = []
    for j, (d, v) in sorted(best.items()):
        if problem.category[j] == "M" or d > 0:
            routes[v].cleaned.append(j)
    missing = [j for j in range(problem.num_streets)
               if problem.category[j] == "M" and j not in best]
    return [f"mandatory street {j} not traversed by a capable vehicle" for j in missing]


def fill_idle_vehicles(problem: Problem, oracle: Oracle, routes: list[Route]) -> None:
    """Give vehicles without any move the cheapest depot -> x -> depot loop, so that
    every route has n >= 1 steps as the official format requires."""
    best = None
    for v_next, t, j in oracle.net.out[problem.depot]:
        back = oracle.to_depot[0][v_next]
        total = t + back
        if total <= problem.time_limit and (best is None or total < best[0]):
            best = (total, v_next, j)
    if best is None:
        return
    _, x, j = best
    for route in routes:
        if not route.streets:
            back_nodes, back_streets = oracle.path_to_depot(x)
            route.nodes = [problem.depot] + back_nodes
            route.streets = [j] + back_streets


def knapsack(weights: list[int], profits: list[float], capacity: int) -> list[int]:
    """Exact 0/1 knapsack; returns chosen item indices."""
    best = [0.0] * (capacity + 1)
    keep: list[bytearray] = []
    for w_i, p_i in zip(weights, profits):
        row = bytearray(capacity + 1)
        if w_i <= capacity:
            for w in range(capacity, w_i - 1, -1):
                value = best[w - w_i] + p_i
                if value > best[w]:
                    best[w] = value
                    row[w] = 1
        keep.append(row)
    chosen = []
    w = capacity
    for i in range(len(weights) - 1, -1, -1):
        if keep[i][w]:
            chosen.append(i)
            w -= weights[i]
    chosen.reverse()
    return chosen


def _insert_loops(route: Route, loops: list[tuple[int, list[int], list[int]]]) -> None:
    """Insert (anchor, nodes, streets) loops at the anchor's first visit."""
    positions = []
    for anchor, nodes, streets in loops:
        positions.append((route.nodes.index(anchor), nodes, streets))
    positions.sort(key=lambda x: -x[0])
    for p, nodes, streets in positions:
        route.nodes[p + 1:p + 1] = nodes[1:]
        route.streets[p:p] = streets


def fill_spare_time(problem: Problem, oracle: Oracle, routes: list[Route],
                    rounds: tuple[float, ...] = (0.35, 0.6, 0.85, 1.0),
                    max_items: int = 200, max_cells: int = 1500,
                    max_anchors: int = 400) -> int:
    """Knapsack-DP fill of spare time. Returns the number of streets added.

    Intended for networks where distance rows are cheap (dense oracle cache)."""
    T = problem.time_limit
    cleaned = {j for route in routes for j in route.cleaned}
    added = 0
    order = sorted(range(len(routes)), key=lambda v: (routes[v].capacity, v))
    for frac in rounds:
        for v in order:
            route = routes[v]
            q = route.capacity
            slack = T - route.duration(problem)
            budget = slack if frac >= 1.0 else int(slack * frac)
            if budget <= 0:
                continue
            anchors = list(dict.fromkeys(route.nodes))[:max_anchors]
            best: dict[int, tuple[int, int, int]] = {}  # street -> (cost, anchor, oid)
            pending = [j for j in range(problem.num_streets)
                       if j not in cleaned and problem.category[j] != "C"
                       and (d := problem.delta(j, q)) is not None and d > 0]
            if not pending:
                continue
            ends = {end(problem, oid) for j in pending for oid in orientations(problem, j)}
            back_rows = {b: oracle.dist_row(b) for b in ends}
            for u in anchors:
                row_u = oracle.from_depot[0] if u == problem.depot else oracle.dist_row(u)
                for j in pending:
                    for oid in orientations(problem, j):
                        go = row_u[start(problem, oid)]
                        if go >= INF:
                            continue
                        back = back_rows[end(problem, oid)][u]
                        cost = go + problem.time[j] + back
                        cur = best.get(j)
                        if cost <= budget and (cur is None or cost < cur[0]):
                            best[j] = (cost, u, oid)
            if not best:
                continue
            items = sorted(best.items(),
                           key=lambda kv: -problem.delta(kv[0], q) / max(1, kv[1][0]))[:max_items]
            beta = max(1, ceil(budget / max_cells))
            weights = [ceil(c / beta) for _, (c, _, _) in items]
            profits = [problem.delta(j, q) for j, _ in items]
            chosen = knapsack(weights, profits, budget // beta)
            loops = []
            for i in chosen:
                j, (cost, u, oid) = items[i]
                go_nodes, go_streets = oracle.path(u, start(problem, oid))
                back_nodes, back_streets = oracle.path(end(problem, oid), u)
                nodes = go_nodes + back_nodes
                streets = go_streets + [j] + back_streets
                loops.append((u, nodes, streets))
                cleaned.add(j)
                route.cleaned.append(j)
                added += 1
            _insert_loops(route, loops)
    return added


# ============================================================================
# 5. DP plan and upper bound
# ============================================================================

def _class_tours(problem: Problem, oracle: Oracle, selection: Selection, dense: bool,
                 classes_desc: bool = True) -> dict[int, Tour]:
    groups: dict[int, list[int]] = {}
    for j in selection.mandatory + selection.optional:
        groups.setdefault(class_of(problem, j), []).append(j)
    order = sorted(groups, reverse=classes_desc)
    return {q: build_tour(problem, oracle, groups[q], dense) for q in order}


def plan_ordered(problem: Problem, oracle: Oracle, tour: Tour):
    data = SplitData(problem, oracle, tour)
    caps = sorted(problem.capacities, reverse=True)
    value, segments = split_ordered(data, caps)
    return value, [(data, segments)]


def plan_by_class(problem: Problem, oracle: Oracle, tours: dict[int, Tour], log: list[str],
                  selection: Selection | None = None, dense: bool = False):
    parts = []
    total = 0.0
    counts: dict[int, int] = {}
    for q in problem.capacities:
        counts[q] = counts.get(q, 0) + 1
    for q, tour in tours.items():
        data = SplitData(problem, oracle, tour)
        segments = split_min_routes(data, q)
        if segments is not None and len(segments) <= counts.get(q, 0):
            log.append(f"class {q}: {len(tour)} tasks covered by {len(segments)}/{counts[q]} vehicles")
            value = data.values(q)[data.n]
        else:
            fleet = [q] * counts.get(q, 0)
            value, segments = split_ordered(data, fleet)
            log.append(f"class {q}: fleet short, selective split value {value:.6f}")
            if selection is not None:
                # A route must serve every task of its segment, so optional tasks lying
                # between mandatory ones can make the mixed tour uncoverable. A tour with
                # the class's mandatory streets first and its optional streets after lets
                # the Split DP cover the mandatory part and spend the remaining vehicles
                # on optional streets; keep whichever plan is better.
                mandatory = [j for j in selection.mandatory if class_of(problem, j) == q]
                optional = [j for j in selection.optional if class_of(problem, j) == q]
                first = concatenate(problem, oracle, [build_tour(problem, oracle, mandatory, dense),
                                                      build_tour(problem, oracle, optional, dense)])
                first_data = SplitData(problem, oracle, first)
                first_value, first_segments = split_ordered(first_data, fleet)
                log.append(f"class {q}: mandatory-first tour, selective split value {first_value:.6f}")
                if first_value > value:
                    data, value, segments = first_data, first_value, first_segments
            if value == NEG:
                raise ValueError(f"class {q}: mandatory streets cannot be covered")
        total += value
        parts.append((data, segments))
    return total, parts


def finish(problem: Problem, oracle: Oracle, routes: list[Route], dense: bool,
           log: list[str]) -> Evaluation:
    issues = assign_cleaning(problem, routes)
    if issues:
        log.extend(issues[:5])
    if dense:
        added = fill_spare_time(problem, oracle, routes)
        log.append(f"knapsack DP added {added} optional streets")
        assign_cleaning(problem, routes)
    fill_idle_vehicles(problem, oracle, routes)
    return evaluate(problem, routes)


def solve_simple(problem: Problem, oracle: Oracle) -> tuple[list[Route], Evaluation]:
    log: list[str] = []
    selection = select_streets(problem, oracle)
    largest = max(problem.capacities)
    too_heavy = [j for j in selection.mandatory if problem.requirement[j] > largest]
    if too_heavy:
        raise ValueError(f"no vehicle in the fleet can clean mandatory streets {too_heavy[:10]}")
    if selection.unreachable_mandatory:
        raise ValueError(f"mandatory streets unreachable within T: {selection.unreachable_mandatory[:10]}")
    dense = problem.num_junctions <= DENSE_LIMIT
    n_tasks = len(selection.mandatory) + len(selection.optional)
    log.append(f"tasks: {len(selection.mandatory)} mandatory + {len(selection.optional)} optional")

    if dense and n_tasks * problem.num_vehicles <= ORDERED_CELLS:
        mandatory_only = Selection(selection.mandatory, [], [])
        plans = [
            ("class-ordered tour (M+O)", concatenate(problem, oracle, list(
                _class_tours(problem, oracle, selection, dense).values()))),
            ("nearest-neighbour tour (M+O)", build_tour(
                problem, oracle, selection.mandatory + selection.optional, dense)),
            ("class-ordered tour (M only)", concatenate(problem, oracle, list(
                _class_tours(problem, oracle, mandatory_only, dense).values()))),
            ("nearest-neighbour tour (M only)", build_tour(
                problem, oracle, selection.mandatory, dense)),
        ]
        best = None
        for label, tour in plans:
            value, parts = plan_ordered(problem, oracle, tour)
            if value == NEG:
                log.append(f"{label}: no feasible split")
                continue
            plan_log: list[str] = []
            routes, services = routes_from_segments(problem, oracle, parts)
            evaluation = finish(problem, oracle, routes, dense, plan_log)
            log.append(f"{label}: split {(1 - problem.alpha) + value:.6f} -> "
                       f"final {evaluation.score:.6f} ({plan_log[-1] if plan_log else ''})")
            if evaluation.valid and (best is None or evaluation.score > best[1].score):
                best = (routes, evaluation, services)
        if best is None:
            raise ValueError("no feasible split for any tour")
        routes, evaluation, services = best
    else:
        tours = _class_tours(problem, oracle, selection, dense)
        _, parts = plan_by_class(problem, oracle, tours, log, selection, dense)
        routes, services = routes_from_segments(problem, oracle, parts)
        evaluation = finish(problem, oracle, routes, dense, log)
    return routes, evaluation


def upper_bound(problem: Problem, oracle: Oracle) -> float:
    total = 1.0 - problem.alpha
    capacity = problem.num_vehicles * problem.time_limit
    items = []
    for j in range(problem.num_streets):
        if problem.category[j] == "C":
            continue
        best = problem.best_delta(j)
        if best is None:
            continue
        if not any(servable(problem, oracle, oid) for oid in orientations(problem, j)):
            continue
        if problem.category[j] == "M":
            total += best
            capacity -= problem.time[j]
        elif best > 0:
            items.append((best / problem.time[j], best, problem.time[j]))
    items.sort(reverse=True)
    for _, value, weight in items:
        if capacity <= 0:
            break
        take = min(1.0, capacity / weight)
        total += take * value
        capacity -= weight
    return min(1.0, total)


# ============================================================================
# 6. Deterministic ruin & recreate
# ============================================================================

_ONE = 1 << 64
FAR = 1 << 30
GRID = float(1 << 50)
RETRY = 12  # unserved mandatory streets of other areas retried in every step


def on_grid(x: float) -> float:
    """x rounded to a multiple of 2^-50. Sums of such values are exact, so the
    search takes the same decisions on every Python version and computer."""
    return round(x * GRID) / GRID


@dataclass(frozen=True)
class Config:
    """One search trajectory. Different configs explore different regions."""
    start: int = 0            # where the fixed schedules begin
    string: int = 10          # longest removed string
    removed: float = 10.0     # average number of removed tasks
    price: float = 0.3        # value of a second relative to the average density
    hot: float = 0.5          # first / last threshold, in average optional values
    cold: float = 0.01
    density: int = 2          # every n-th step reinserts by value per second


CONFIGS = (
    Config(),
    Config(start=1009, price=1.0),
    Config(start=2003, string=20, removed=16.0, hot=0.1, density=3),
    Config(start=3001, hot=0.05, cold=0.005, price=0.5),
)


class Sweep:
    """Fixed schedule for choices such as "which street next".

    It visits [0, 1) in the order step, 2*step, 3*step, ... (modulo 1) with an
    irrational step, so all choices come up equally often. This is a counter,
    not a random generator.
    """

    __slots__ = ("step", "state")

    def __init__(self, prime: int, start: int = 0) -> None:
        # fractional part of sqrt(prime), as a 64-bit integer
        self.step = isqrt(prime << 128) % _ONE
        self.state = self.step * start % _ONE

    def pick(self, count: int) -> int:
        """Next entry of the schedule as an index 0..count-1."""
        self.state = (self.state + self.step) % _ONE
        return self.state * count >> 64


class Model:
    """Compact data for the search: tasks, values and endpoint distances."""

    def __init__(self, problem: Problem, oracle: Oracle, neighbours: int = 100) -> None:
        self.problem = p = problem
        self.limit = p.time_limit
        self.caps = sorted(set(p.capacities))
        self.streets: list[int] = []
        self.time: list[int] = []
        self.mandatory: list[bool] = []
        self.value: dict[int, list[float | None]] = {q: [] for q in self.caps}
        self.oids: list[tuple[int, ...]] = []
        index: dict[int, int] = {p.depot: 0}
        nodes = [p.depot]
        for j in range(p.num_streets):
            if p.category[j] == "C":
                continue
            fits = tuple(o for o in orientations(p, j) if servable(p, oracle, o))
            if not fits:
                continue
            must = p.category[j] == "M"
            values = [None if (v := p.delta(j, q)) is None else on_grid(v) for q in self.caps]
            if not must:
                values = [v if v is not None and v > 0 else None for v in values]
                if all(v is None for v in values):
                    continue
            self.streets.append(j)
            self.time.append(p.time[j])
            self.mandatory.append(must)
            for q, v in zip(self.caps, values):
                self.value[q].append(v)
            self.oids.append(fits)
            for x in (p.a[j], p.b[j]):
                if x not in index:
                    index[x] = len(nodes)
                    nodes.append(x)
        self.n = len(self.streets)
        self.task_of = {j: i for i, j in enumerate(self.streets)}
        # ends[i] = ((oid, start index, end index), ...)
        self.ends = [tuple((o, index[start(p, o)], index[end(p, o)]) for o in fits)
                     for fits in self.oids]
        self.of_oid = {o: (i, s, e) for i, options in enumerate(self.ends)
                       for o, s, e in options}
        # Lists are faster, arrays are smaller: use arrays on bigger networks.
        big = len(nodes) > 1200
        self.fwd = []
        for x in nodes:
            row = oracle.from_depot[0] if x == p.depot else oracle.net.tree(x)[0]
            picked = [d if (d := row[y]) < INF else FAR for y in nodes]
            self.fwd.append(array("i", picked) if big else picked)
        if big:
            size = len(nodes)
            self.bwd = [array("i", bytes(4 * size)) for _ in range(size)]
            for x, row in enumerate(self.fwd):
                for y, d in enumerate(row):
                    self.bwd[y][x] = d
        else:
            self.bwd = [list(column) for column in zip(*self.fwd)]
        self._neighbours = min(neighbours, self.n)
        self._near: dict[int, list[int]] = {}
        self._starts = [options[0][1] for options in self.ends]
        self._stops = [options[0][2] for options in self.ends]

    def near(self, i: int) -> list[int]:
        """Tasks nearest to task i (itself first), computed on first use."""
        found = self._near.get(i)
        if found is None:
            out_a, out_b = self.fwd[self._starts[i]], self.fwd[self._stops[i]]
            in_a, in_b = self.bwd[self._starts[i]], self.bwd[self._stops[i]]
            keys = [min(out_a[s], out_b[s], out_a[e], out_b[e])
                    + min(in_a[s], in_b[s], in_a[e], in_b[e])
                    for s, e in zip(self._starts, self._stops)]
            keys[i] = -1
            found = self._near[i] = nsmallest(self._neighbours, range(self.n), keys.__getitem__)
        return found


class Search:
    """Route sequences plus the ruin & recreate loop.

    One iteration removes short strings of consecutive streets near a chosen
    street, reinserts them together with unserved streets of that area at the
    best positions, and keeps the result unless it is worse than the current plan
    by more than a shrinking threshold. Streets a route already drives over cost
    0 seconds to insert. Mandatory streets that stay unserved get a growing
    weight, which drives the search towards feasibility.
    """

    def __init__(self, model: Model, config: Config, capacities: list[int]) -> None:
        self.m = model
        self.cfg = config
        self.capacities = capacities
        self.k = len(capacities)
        self.val = [model.value[q] for q in capacities]
        self.weight = [1.0] * model.n  # penalty weight of unserved mandatory tasks
        self.where = [-1] * model.n
        self.seq: list[list[int]] = [[] for _ in capacities]
        # E[h] -> S[h] is the leg before task h; the last leg returns to the depot
        self.E: list[list[int]] = [[0] for _ in capacities]
        self.S: list[list[int]] = [[0] for _ in capacities]
        self.L: list[list[int]] = [[0] for _ in capacities]
        self.dur = [0] * self.k
        self.open = set(range(model.n))
        optional = [max(v for q in model.caps if (v := model.value[q][i]) is not None)
                    for i in range(model.n) if not model.mandatory[i]]
        self.unit = sum(optional) / len(optional) if optional else 1.0 / max(1, model.n)
        budget = max(1, self.k * model.limit)
        self.price = config.price * max(sum(optional), self.unit) / budget
        self.static_cost = [-self._density(i) for i in range(model.n)]
        self.longest_first = [-t for t in model.time]
        self.target = sum(max(v for q in model.caps if (v := model.value[q][i]) is not None)
                          for i in range(model.n))

    def _density(self, i: int) -> float:
        best = max(v for q in self.m.caps if (v := self.m.value[q][i]) is not None)
        return best / max(1, self.m.time[i])

    # ------------------------------------------------------------ route edits
    def load(self, sequences: list[list[int]]) -> None:
        """Start from existing routes given as lists of oriented streets."""
        m = self.m
        for r, sequence in enumerate(sequences):
            for oid in sequence:
                known = m.of_oid.get(oid)
                if known is None or known[0] not in self.open:
                    continue
                i, s, e = known
                if self.val[r][i] is None:
                    continue
                self._place(r, len(self.seq[r]), i, oid, s, e)

    def _place(self, r: int, h: int, i: int, oid: int, s: int, e: int) -> None:
        E, S, L, fwd = self.E[r], self.S[r], self.L[r], self.m.fwd
        first, last = fwd[E[h]][s], fwd[e][S[h]]
        self.dur[r] += first + last - L[h] + self.m.time[i]
        L[h:h + 1] = (first, last)
        E.insert(h + 1, e)
        S.insert(h, s)
        self.seq[r].insert(h, oid)
        self.where[i] = r
        self.open.discard(i)

    def _cut(self, r: int, lo: int, hi: int) -> list[int]:
        """Remove tasks lo..hi-1 of route r and return them."""
        m = self.m
        E, S, L = self.E[r], self.S[r], self.L[r]
        gone = [m.of_oid[o][0] for o in self.seq[r][lo:hi]]
        joined = m.fwd[E[lo]][S[hi]]
        self.dur[r] += joined - sum(L[lo:hi + 1]) - sum(m.time[i] for i in gone)
        L[lo:hi + 1] = (joined,)
        del E[lo + 1:hi + 1], S[lo:hi], self.seq[r][lo:hi]
        for i in gone:
            self.where[i] = -1
            self.open.add(i)
        return gone

    def _best(self, i: int, routes, dense: bool = False):
        """Best feasible insertion of task i over `routes`, or None.

        Returns (rating, route, position, oid, start, end). The rating is
        value - price * added time, or value per added second when `dense`.
        """
        m = self.m
        fwd, bwd, T, t, price = m.fwd, m.bwd, m.limit, m.time[i], self.price
        top, best = -1e300, None
        for r in routes:
            v = self.val[r][i]
            if v is None:
                continue
            room = T - self.dur[r]
            if room < 0:
                continue
            E, S, L = self.E[r], self.S[r], self.L[r]
            for oid, s, e in m.ends[i]:
                into, out = bwd[s], fwd[e]
                costs = [into[x] + out[y] - l for x, y, l in zip(E, S, L)]
                c = min(costs)
                if c + t <= room:
                    rating = v / (c + t + 1) if dense else v - price * (c + t)
                    if rating > top:
                        top, best = rating, (rating, r, costs.index(c), oid, s, e)
        return best

    def _insert(self, i: int, routes, saved: dict | None = None) -> bool:
        """Best insertion of task i over `routes`; False when it fits nowhere."""
        best = self._best(i, routes)
        if best is None:
            return False
        _, r, h, oid, s, e = best
        if saved is not None:
            self._save(r, saved)
        self._place(r, h, i, oid, s, e)
        return True

    def _insert_by_density(self, tasks: list[int], old_where, saved: dict) -> None:
        """Insert optional tasks one by one, always the one with the highest value
        per added second at that moment (positions are updated after each step)."""
        found = {}
        for i in tasks:
            best = self._best(i, range(self.k) if i in old_where else sorted(saved), True)
            if best is not None:
                found[i] = best
        while found:
            i = max(found, key=lambda x: (found[x][0], -x))
            _, r, h, oid, s, e = found.pop(i)
            self._save(r, saved)
            self._place(r, h, i, oid, s, e)
            for x in list(found):
                if found[x][1] == r:
                    best = self._best(x, range(self.k) if x in old_where else sorted(saved), True)
                    if best is None:
                        del found[x]
                    else:
                        found[x] = best
                else:
                    best = self._best(x, (r,), True)
                    if best is not None and best[0] > found[x][0]:
                        found[x] = best

    # -------------------------------------------------------------- objective
    def gain(self) -> float:
        """Value of the served tasks (the part of the score that can change)."""
        return sum(self.val[r][i] for i, r in enumerate(self.where) if r >= 0)

    def missing(self) -> int:
        return sum(1 for i in self.open if self.m.mandatory[i])

    # ----------------------------------------------------------------- search
    def fill(self, order: list[int] | None = None) -> None:
        """Insert every unserved task that fits, mandatory tasks first."""
        m = self.m
        if order is None:
            order = sorted(self.open, key=lambda i: (not m.mandatory[i], self.static_cost[i], i))
        routes = range(self.k)
        for i in order:
            self._insert(i, routes)

    def snapshot(self) -> list[list[int]]:
        return [list(s) for s in self.seq]

    def run(self, iterations: int, report=None) -> tuple[int, float, list[list[int]]]:
        """Returns (unserved mandatory tasks, value, sequences) of the best plan."""
        m, cfg = self.m, self.cfg
        # one independent schedule per kind of decision
        area, lost, amount, length_, offset, skipped = (
            Sweep(prime, cfg.start) for prime in (2, 3, 5, 7, 11, 13))
        mandatory, where, val = m.mandatory, self.where, self.val
        BIG = 10.0
        best_missing, best_gain, best = self.missing(), self.gain(), self.snapshot()
        gain, total = best_gain, sum(self.dur)
        lack = sum(self.weight[i] for i in self.open if mandatory[i])
        n_missing = best_missing
        hot, cold = cfg.hot * self.unit, cfg.cold * self.unit
        cooling = round(log(cold / hot), 9)
        for step in range(iterations):
            if best_missing == 0 and best_gain >= self.target - 1e-12:
                break
            heat = on_grid(hot * exp(cooling * step / iterations))
            # -- choose the area: alternate unserved streets and all streets
            if self.open and (step & 1 or n_missing):
                pool = ([i for i in self.open if mandatory[i]] if n_missing and step % 4
                        else list(self.open))
                pool.sort()
                seed = pool[lost.pick(len(pool))]
            else:
                seed = area.pick(m.n)
            near = m.near(seed)
            # -- ruin: strings from the routes around the seed
            served = m.n - len(self.open)
            longest = min(cfg.string, max(1.0, served / self.k))
            count = 1 + amount.pick(max(1, int(4.0 * cfg.removed / (1.0 + longest))))
            saved: dict[int, tuple] = {}
            removed: list[int] = []
            for i in near:
                r = where[i]
                if r < 0 or r in saved:
                    continue
                size = len(self.seq[r])
                length = 1 + length_.pick(max(1, int(min(longest, size))))
                self._save(r, saved)
                h = next(h for h, o in enumerate(self.seq[r]) if m.of_oid[o][0] == i)
                low = max(0, h - length + 1)
                lo = low + offset.pick(min(h, size - length) - low + 1)
                removed += self._cut(r, lo, lo + length)
                if len(saved) >= count:
                    break
            was_open = [i for i in near if where[i] < 0]
            old_where = dict.fromkeys(removed)
            for r, (sequence, *_rest) in saved.items():
                for o in sequence:
                    i = m.of_oid[o][0]
                    if i in old_where:
                        old_where[i] = r
            # -- recreate
            todo = list(dict.fromkeys(removed + was_open))
            if n_missing:
                known = set(todo)
                rest = [i for i in self.open if mandatory[i] and i not in known]
                todo += nsmallest(RETRY, rest, key=lambda i: (-self.weight[i], i))
            rule = step % 5
            if rule in (0, 1):
                key = self.static_cost.__getitem__            # densest value first
            elif rule == 2:
                key = {i: x for x, i in enumerate(near)}.get  # closest first
            elif rule == 3:
                key = {i: -x for x, i in enumerate(near)}.get # farthest first
            else:
                key = self.longest_first.__getitem__
            todo.sort(key=lambda i: (not mandatory[i], -self.weight[i], key(i) or 0, i))
            greedy = todo
            if step % cfg.density == 0:
                greedy = [i for i in todo if mandatory[i]]
            for i in greedy:
                # an unserved task can only fit into a route that has changed
                options = range(self.k) if i in old_where else sorted(saved)
                if len(options) > 1 and skipped.pick(32) == 0:
                    # now and then leave out one route: avoids always repeating
                    # the same greedy choice
                    drop = skipped.pick(len(options))
                    options = [r for x, r in enumerate(options) if x != drop]
                self._insert(i, options, saved)
            if greedy is not todo:
                self._insert_by_density([i for i in todo if not mandatory[i]], old_where, saved)
            # -- evaluate the changed tasks only
            new_gain, new_lack, new_missing = gain, lack, n_missing
            for i in todo:
                r0 = old_where.get(i, -1)
                r1 = where[i]
                if r0 == r1:
                    continue
                if r0 >= 0:
                    new_gain -= val[r0][i]
                elif mandatory[i]:
                    new_lack -= self.weight[i]
                    new_missing -= 1
                if r1 >= 0:
                    new_gain += val[r1][i]
                elif mandatory[i]:
                    new_lack += self.weight[i]
                    new_missing += 1
            new_total = sum(self.dur)
            change = (new_gain - gain) - self.price * (new_total - total) - BIG * (new_lack - lack)
            if change > -heat:
                gain, lack, n_missing, total = new_gain, new_lack, new_missing, new_total
                if (n_missing, -gain) < (best_missing, -best_gain - 1e-13):
                    best_missing, best_gain, best = n_missing, gain, self.snapshot()
                    if report:
                        report(step, best_missing, best_gain)
            else:
                self._restore(saved, todo, old_where)
            if n_missing and step % 50 == 49:
                for i in self.open:
                    if mandatory[i]:
                        self.weight[i] += 1.0
                        lack += 1.0
        return best_missing, best_gain, best

    def _save(self, r: int, saved: dict) -> None:
        if r not in saved:
            saved[r] = (list(self.seq[r]), list(self.E[r]), list(self.S[r]),
                        list(self.L[r]), self.dur[r])

    def _restore(self, saved, todo, old_where) -> None:
        for r, (sequence, E, S, L, duration) in saved.items():
            self.seq[r], self.E[r], self.S[r], self.L[r] = sequence, E, S, L
            self.dur[r] = duration
        for i in todo:
            r = old_where.get(i, -1)
            self.where[i] = r
            if r >= 0:
                self.open.discard(i)
            else:
                self.open.add(i)


# ============================================================================
# 7. Solver
# ============================================================================

EPS = 1e-12
MAX_NODES = 6000        # the search keeps all distances between street ends
WORK = 12_000_000       # default effort of one run: iterations * (tasks + 200)
ROUNDS = 3


class InfeasibleInstanceError(ValueError):
    """The instance provably has no valid solution."""


@dataclass
class Plan:
    routes: list[Route] | None
    evaluation: Evaluation | None
    sequences: list[list[int]] | None  # search form; None for a pure DP plan

    @property
    def score(self) -> float:
        return self.evaluation.score if self.evaluation else -1.0


def default_iterations(problem: Problem) -> int:
    tasks = sum(c != "C" for c in problem.category)
    return max(2_000, min(40_000, WORK // (tasks + 200)))


def check_feasible(problem: Problem, oracle: Oracle) -> None:
    largest = max(problem.capacities)
    heavy = [j for j in range(problem.num_streets)
             if problem.category[j] == "M" and problem.requirement[j] > largest]
    if heavy:
        raise InfeasibleInstanceError(
            f"no vehicle can clean mandatory streets {heavy[:10]}")
    far = select_streets(problem, oracle).unreachable_mandatory
    if far:
        raise InfeasibleInstanceError(
            f"{len(far)} mandatory streets need more than T for depot -> street -> "
            f"depot: {far[:10]}")


class HybridSolver:
    """The steps of the solver; the batch runner calls them one by one."""

    def __init__(self, problem: Problem) -> None:
        # Same value as in dp/io.py but summed in integers: float sum() rounds
        # differently before and after Python 3.12, which could change DP ties.
        problem.w_max = sum((30 - problem.requirement[j]) * problem.length[j]
                            for j in range(problem.num_streets)
                            if problem.category[j] != "C") / 1000
        self.problem = problem
        self.oracle = Oracle(problem)
        check_feasible(problem, self.oracle)
        self.bound = upper_bound(problem, self.oracle)
        self._model: Model | None = None

    def proven(self, plan: Plan | None) -> bool:
        return plan is not None and plan.score >= self.bound - EPS

    # -- step 1 ------------------------------------------------------------
    def dp(self) -> Plan | None:
        try:
            routes, evaluation = solve_simple(self.problem, self.oracle)
        except ValueError:  # no feasible Split for these tours
            return None
        return Plan(routes, evaluation, None) if evaluation.valid else None

    # -- step 3 ------------------------------------------------------------
    def searchable(self) -> bool:
        p = self.problem
        used = {x for j in range(p.num_streets) if p.category[j] != "C" for x in (p.a[j], p.b[j])}
        return len(used) <= MAX_NODES

    def model(self) -> Model:
        if self._model is None:
            self._model = Model(self.problem, self.oracle)
        return self._model

    def tasks_of(self, plan: Plan) -> list[list[int]]:
        """Oriented street sequence of a plan's routes (each cleaned street once)."""
        if plan.sequences is not None:
            return plan.sequences
        p, result = self.problem, []
        for route in plan.routes:
            todo, sequence = set(route.cleaned), []
            for h, j in enumerate(route.streets):
                if j in todo:
                    todo.discard(j)
                    sequence.append(2 * j + (route.nodes[h] != p.a[j]))
            result.append(sequence)
        return result

    def search(self, index: int, number: int, iterations: int, plan: Plan | None) -> Plan:
        """Configuration `index` in round `number` (0, 1, ...)."""
        config = CONFIGS[index]
        if number:  # later rounds: other schedule positions, smaller threshold
            config = replace(config, start=config.start + 7919 * number,
                             hot=max(config.cold * 2, config.hot * 0.4))
        search = Search(self.model(), config, self.problem.capacities)
        # round 0: configurations 0 and 2 start from insertion, 1 and 3 from the DP
        if plan is not None and (number or index % 2):
            search.load(self.tasks_of(plan))
        search.fill()
        _, _, best = search.run(iterations)
        return self.finish(best)

    def finish(self, sequences: list[list[int]]) -> Plan:
        """Real routes + optimal cleaning assignment + validation."""
        p, o = self.problem, self.oracle
        routes = [route_from_tasks(p, o, v, s) for v, s in enumerate(sequences)]
        assign_cleaning(p, routes)
        fill_idle_vehicles(p, o, routes)
        assign_cleaning(p, routes)
        evaluation = evaluate(p, routes)
        return Plan(routes, evaluation, sequences)


def better(new: Plan | None, old: Plan | None) -> bool:
    if new is None or not new.evaluation.valid:
        return False
    return old is None or not old.evaluation.valid or new.score > old.score + EPS


def improve(solver: HybridSolver, plan: Plan | None, rounds: int, iterations: int,
            log=lambda text: None) -> Plan | None:
    """All rounds, one configuration after the other."""
    for number in range(rounds):
        results = []
        for index in range(len(CONFIGS)):
            found = solver.search(index, number, iterations, plan)
            results.append(found)
            if solver.proven(found) and found.evaluation.valid:
                break
        for found in results:  # fixed order: ties go to the lower index
            if better(found, plan):
                plan = found
        log(f"round {number + 1}: best {plan.score if plan else 'none'}")
        if solver.proven(plan):
            break
    return plan


def solve(instance, rounds: int = ROUNDS, iterations: int | None = None,
          log=print) -> Solution:
    """`main.py --algorithm hybrid` interface."""
    problem = problem_from_instance(instance)
    solver = HybridSolver(problem)
    plan = solver.dp()
    log(f"DP: {plan.score if plan else 'no feasible plan'} (upper bound {solver.bound})")
    if not solver.proven(plan) and solver.searchable():
        plan = improve(solver, plan, rounds, iterations or default_iterations(problem), log)
    if plan is None:
        raise ValueError("no valid solution found (infeasibility is not proven)")
    log("Proven optimal" if solver.proven(plan)
        else f"Gap to the upper bound: {solver.bound - plan.score:.6f}")
    return to_repo_solution(problem, plan.routes)


# ============================================================================
# 8. Folder runner (the only part that uses the clock)
# ============================================================================

CACHED = 3
_cache: dict[str, tuple] = {}  # per worker: recent instances and their distances


def _solver(path: str) -> tuple:
    if path not in _cache:
        while len(_cache) >= CACHED:
            del _cache[next(iter(_cache))]
        instance = parse_instance(path)
        _cache[path] = (instance, HybridSolver(problem_from_instance(instance)))
    return _cache[path]


def save(instance, problem, plan, target: str) -> float:
    """Validate, write atomically, return the official score."""
    solution = to_repo_solution(problem, plan.routes)
    errors = validate_solution(instance, solution)
    if errors:
        raise RuntimeError("invalid solution: " + "; ".join(errors[:3]))
    temporary = Path(target + ".tmp")
    write_solution(solution, temporary)
    os.replace(temporary, target)
    return calculate_score(instance, solution).score


def first_pass(path: str, target: str) -> dict:
    started = time.perf_counter()
    row = {"status": "NONE", "plan": None, "score": None, "bound": None, "open": False,
           "iterations": 0, "note": ""}
    try:
        instance, solver = _solver(path)
        problem = solver.problem
        row["bound"] = solver.bound
        plan = solver.dp()
        searchable = solver.searchable()
        proven = solver.proven(plan)
        if plan is not None:
            row["score"] = save(instance, problem, plan, target)
            row["status"] = "OPTIMAL" if proven else "VALID"
        if not proven and searchable:
            row.update(open=True, plan=plan, iterations=default_iterations(problem))
        elif not proven:
            row["note"] = "too large for the search phase"
    except InfeasibleInstanceError as exc:
        row.update(status="INFEASIBLE", note=str(exc))
    except Exception as exc:  # keep the other instances running
        row.update(status="ERROR", note=f"{type(exc).__name__}: {exc}"[:300])
    row["seconds"] = time.perf_counter() - started
    return row


def search_job(path: str, index: int, number: int, iterations: int, plan):
    solver = _solver(path)[1]
    found = solver.search(index, number, iterations, plan)
    return found, solver.proven(found)


def collect(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in map(Path, inputs):
        files += sorted(item.rglob("instance*.txt")) if item.is_dir() else [item]
    return list(dict.fromkeys(files))


def main() -> int:
    """Pass 1 writes a DP solution for every instance within seconds. Pass 2 uses
    the remaining time on the instances that are not proven optimal; a file is
    only replaced by a better solution. --minutes decides how many jobs finish; for
    an exactly repeatable run use --minutes 0 (no limit) with a fixed --rounds."""
    parser = argparse.ArgumentParser(description="Solve a folder of instances in parallel.")
    parser.add_argument("inputs", nargs="+", help="instance files or folders")
    parser.add_argument("--output", default=str(Path("data") / "output" / "hybrid"))
    parser.add_argument("--minutes", type=float, default=45.0, help="0 = no limit")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    begun = time.perf_counter()
    deadline = begun + 60 * args.minutes if args.minutes > 0 else float("inf")
    files = collect(args.inputs)
    if not files:
        parser.error("no instance files found")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    targets: dict[str, str] = {}
    for path in files:
        target = str(output / f"{instance_name(path)}_solution.txt")
        if target in targets.values():
            parser.error(f"two instances would both be written to {target}")
        targets[str(path)] = target

    def say(text: str) -> None:
        print(f"[{(time.perf_counter() - begun) / 60:5.1f} min] {text}", flush=True)

    rows: dict[str, dict] = {}
    pool = ProcessPoolExecutor(args.workers)
    # Largest files first: better use of the workers.
    order = sorted(files, key=lambda f: (-f.stat().st_size, str(f)))
    jobs = {pool.submit(first_pass, str(f), targets[str(f)]): str(f) for f in order}
    pending = set(jobs)
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            path = jobs[job]
            row = rows[path] = job.result()
            say(f"{row['status']:10} {instance_name(path):38} score {row['score']}  "
                f"{row['seconds']:.1f}s {row['note']}")

    # Pass 2. All instances get round 1 before any gets round 2.
    todo = [str(f) for f in files if rows[str(f)]["open"]]
    say(f"pass 1 finished; {len(todo)} instances are not proven optimal")
    for number in range(args.rounds):
        if not todo or time.perf_counter() >= deadline:
            break
        queue = [(path, index) for path in todo for index in range(len(CONFIGS))]
        base = {path: rows[path]["plan"] for path in todo}
        results: dict[tuple, tuple] = {}
        left = {path: len(CONFIGS) for path in todo}
        running: dict = {}

        def merge(path: str) -> None:
            row, best = rows[path], rows[path]["plan"]
            for index in range(len(CONFIGS)):  # fixed order: ties go to the lower index
                found, proven = results.get((path, index), (None, False))
                if better(found, best):
                    best, row["status"] = found, "OPTIMAL" if proven else "VALID"
            if best is not row["plan"]:
                instance = parse_instance(path)
                row["plan"] = best
                row["score"] = save(instance, problem_from_instance(instance), best, targets[path])
                say(f"round {number + 1:<3} {row['status']:8} {instance_name(path):30} "
                    f"score {row['score']}")

        while (queue or running) and time.perf_counter() < deadline:
            while queue and len(running) < args.workers:
                path, index = queue.pop(0)
                job = pool.submit(search_job, path, index, number,
                                  rows[path]["iterations"], base[path])
                running[job] = (path, index)
            timeout = None if deadline == float("inf") else max(0, deadline - time.perf_counter())
            done, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
            for job in done:
                key = running.pop(job)
                results[key] = job.result()
                left[key[0]] -= 1
                if left[key[0]] == 0:
                    merge(key[0])
        for path in todo:  # searches that finished before the time limit still count
            if left[path]:
                merge(path)
        todo = [path for path in todo if rows[path]["status"] != "OPTIMAL"]
    if time.perf_counter() >= deadline:
        say("time limit reached")
        for process in list(pool._processes.values()):  # only this script's workers
            process.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
    else:
        pool.shutdown()

    summary: dict[str, int] = {}
    with open(output / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance", "status", "score", "upper_bound", "gap", "note"])
        for path in map(str, files):
            row = rows[path]
            if row["status"] == "NONE":
                row["status"] = "FAILED"
            gap = max(0.0, row["bound"] - row["score"]) if row["score"] is not None else ""
            writer.writerow([instance_name(path), row["status"], row["score"], row["bound"],
                             gap, row["note"]])
            summary[row["status"]] = summary.get(row["status"], 0) + 1
    say(f"{summary}; solutions in {output}")
    return 0 if set(summary) <= {"OPTIMAL", "VALID", "INFEASIBLE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
