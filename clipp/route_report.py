"""Operational metrics derived from the modeled vehicle routes."""

from dataclasses import dataclass
from pathlib import Path

from .dp.io import problem_from_instance
from .dp.objective import read_solution, to_repo_solution
from .parser import Instance, Street, parse_instance
from .solver import Solution, VehicleRoute


@dataclass(frozen=True)
class RouteMetrics:
    distance: int
    work_time: int
    cleaning_time: int
    mandatory: tuple[int, ...]
    optional: tuple[int, ...]
    time_after_last_cleaning: int
    distance_after_last_cleaning: int
    depot_status: str

    @property
    def movement_time(self) -> int:
        return self.work_time - self.cleaning_time


def _measure_route(route: VehicleRoute, streets: dict[int, Street], depot: int) -> RouteMetrics:
    cleaned = set(route.cleaned_street_ids)
    remaining = cleaned.copy()
    distance = work_time = cleaning_time = 0
    distance_at_last_clean = time_at_last_clean = 0
    for street_id in route.street_ids:
        street = streets[street_id]
        distance += street.length
        work_time += street.time
        # The saved format identifies cleaned streets, but has no per-step flags.
        if street_id in remaining:
            remaining.remove(street_id)
            cleaning_time += street.time
            distance_at_last_clean = distance
            time_at_last_clean = work_time

    if remaining:
        raise ValueError(f"Vehicle {route.vehicle_id}: untraversed cleaned streets {sorted(remaining)}")
    mandatory, optional = [], []
    for street_id in sorted(cleaned):
        street = streets[street_id]
        if street.category not in {"M", "O"} or street.requirement > route.capacity:
            raise ValueError(f"Vehicle {route.vehicle_id}: cannot clean street {street_id}")
        (mandatory if street.category == "M" else optional).append(street_id)

    start, end = route.junctions[0], route.junctions[-1]
    if start != depot:
        status = "ended at depot, started elsewhere" if end == depot else "outside depot"
    elif end != depot:
        status = "did not return to depot"
    else:
        status = "returned" if route.street_ids else "idle at depot"
    return RouteMetrics(
        distance, work_time, cleaning_time, tuple(mandatory), tuple(optional),
        work_time - time_at_last_clean, distance - distance_at_last_clean, status,
    )


def load_saved_routes(instance_path: Path, solution_path: Path) -> tuple[Instance, Solution]:
    """Read the matching instance and reconstruct the saved vehicle routes."""
    instance = parse_instance(instance_path)
    problem = problem_from_instance(instance)
    routes = read_solution(problem, solution_path, strict=True)
    return instance, to_repo_solution(problem, routes)


def measure_routes(instance: Instance, solution: Solution) -> list[tuple[VehicleRoute, RouteMetrics]]:
    """Compute operational metrics for every vehicle, including idle ones."""
    streets = {street.id: street for street in instance.streets}
    return [(route, _measure_route(route, streets, instance.depot)) for route in solution.routes]


def _street_ids(ids: tuple[int, ...]) -> str:
    return ", ".join(map(str, ids)) if ids else "none"


def format_route_report(instance: Instance, solution: Solution) -> str:
    """Format one report for a solution with known, legal traversals."""
    routes = measure_routes(instance, solution)
    mandatory = {street_id for _, metrics in routes for street_id in metrics.mandatory}
    optional = {street_id for _, metrics in routes for street_id in metrics.optional}
    mandatory_total = sum(street.category == "M" for street in instance.streets)
    optional_total = sum(street.category == "O" for street in instance.streets)
    lines = [
        f"Route report | Depot {instance.depot} | Time limit {instance.max_time} s per vehicle",
        f"Fleet distance {sum(m.distance for _, m in routes)} m | "
        f"Work {sum(m.work_time for _, m in routes)} s | "
        f"Cleaning {sum(m.cleaning_time for _, m in routes)} s | "
        f"Movement without cleaning {sum(m.movement_time for _, m in routes)} s",
        f"Unique streets cleaned | Mandatory {len(mandatory)}/{mandatory_total} | "
        f"Optional {len(optional)}/{optional_total}",
    ]
    for index, (route, metrics) in enumerate(routes, start=1):
        start, end = route.junctions[0], route.junctions[-1]
        status = metrics.depot_status
        if status == "returned":
            status += f" at {metrics.work_time} s"
            if metrics.mandatory or metrics.optional:
                status += (f" | After last inferred cleaning {metrics.distance_after_last_cleaning} m, "
                           f"{metrics.time_after_last_cleaning} s")
        overtime = " (over limit)" if metrics.work_time > instance.max_time else ""
        lines.extend([
            "",
            f"Route {index} | Vehicle {route.vehicle_id} ({route.vehicle_type})",
            f"  Distance {metrics.distance} m | Work {metrics.work_time}/{instance.max_time} s{overtime}",
            f"  Cleaning {metrics.cleaning_time} s | Movement without cleaning {metrics.movement_time} s",
            f"  Mandatory cleaned ({len(metrics.mandatory)}) | {_street_ids(metrics.mandatory)}",
            f"  Optional cleaned ({len(metrics.optional)}) | {_street_ids(metrics.optional)}",
            f"  Depot | {start} -> {end} | {status}",
        ])
    return "\n".join(lines)
