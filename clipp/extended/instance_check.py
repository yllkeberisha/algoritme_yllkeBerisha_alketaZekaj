"""Check that an extended instance is consistent and can still be solved.

The format of the parameters is checked by clipp/extended/model.py. This
module checks them against the instance: indices exist, times fit in the
time limit T, and every mandatory street can still be cleaned by some
vehicle of the fleet under the new hard constraints (time windows,
vehicle-street compatibility, tank capacity). These are necessary
conditions only: passing them does not prove that a full solution exists.
"""

from heapq import heappop, heappush

from ..parser import Instance
from ..solver import VEHICLE_CAPACITIES
from .model import check_parameters, street_parameters

INF = float("inf")


def _dijkstra(instance: Instance, source: int, reverse: bool, allowed=None) -> list[float]:
    """Shortest travel times from `source` (or to it, when reverse)."""
    graph: list[list[tuple[int, int]]] = [[] for _ in range(instance.num_junctions)]
    for street in instance.streets:
        if allowed is not None and not allowed(street):
            continue
        a, b = (street.b, street.a) if reverse else (street.a, street.b)
        graph[a].append((b, street.time))
        if street.direction == 2:
            graph[b].append((a, street.time))
    distance = [INF] * instance.num_junctions
    distance[source] = 0
    queue = [(0, source)]
    while queue:
        elapsed, junction = heappop(queue)
        if elapsed != distance[junction]:
            continue
        for neighbour, time in graph[junction]:
            if elapsed + time < distance[neighbour]:
                distance[neighbour] = elapsed + time
                heappush(queue, (elapsed + time, neighbour))
    return distance


def travel_times(instance: Instance, allowed=None) -> tuple[list[float], list[float]]:
    """Shortest times from the depot to every junction and back to the depot."""
    return (_dijkstra(instance, instance.depot, False, allowed),
            _dijkstra(instance, instance.depot, True, allowed))


def orientations(street) -> list[tuple[int, int]]:
    """The (entry, exit) junction pairs in which a street can be traversed."""
    return [(street.a, street.b)] + ([(street.b, street.a)] if street.direction == 2 else [])


def cleaning_window(street, start_from: list[float], back: list[float], horizon: int,
                    window: list | None = None) -> bool:
    """Can a vehicle clean `street` inside `window` and still return by T?

    A vehicle cannot wait, but it can always take a detour, so a start later
    than the earliest arrival is possible as long as it fits.
    """
    earliest_start, latest_end = (window or [0, horizon])
    for entry, exit_ in orientations(street):
        start = max(earliest_start, start_from[entry])
        end = start + street.time
        if end <= latest_end and end + back[exit_] <= horizon:
            return True
    return False


def check_extended_instance(instance: Instance, parameters: dict) -> list[str]:
    """Return every problem found (empty if the extended instance is usable)."""
    errors = check_parameters(parameters)
    if errors:
        return errors
    horizon = instance.max_time
    streets = street_parameters(parameters)
    start_from, back = travel_times(instance)

    for junction in parameters.get("refill_nodes", []):
        if junction >= instance.num_junctions:
            errors.append(f"refill node {junction} does not exist")
        elif start_from[junction] + back[junction] > horizon:
            errors.append(f"refill node {junction} cannot be visited and left within T")
    if "quiet_hours" in parameters and parameters["quiet_hours"][1] > horizon:
        errors.append(f"quiet_hours end after T ({horizon})")

    for street_id, values in streets.items():
        if street_id >= instance.num_streets:
            errors.append(f"street {street_id} does not exist")
            continue
        street = instance.streets[street_id]
        for key in ("due_time", "preferred_time"):
            if key in values and values[key] > horizon:
                errors.append(f"street {street_id}: {key} {values[key]} is after T ({horizon})")
        window = values.get("time_window")
        if window is not None:
            if street.category == "C":
                errors.append(f"street {street_id}: a connector street has no time window")
            elif not cleaning_window(street, start_from, back, horizon, window):
                errors.append(f"street {street_id}: cannot be cleaned inside its time window {window}")

    errors.extend(_check_mandatory_streets(instance, parameters, streets))
    return errors


def _check_mandatory_streets(instance: Instance, parameters: dict, streets: dict[int, dict]) -> list[str]:
    """Every mandatory street needs a fleet vehicle type that can clean it."""
    vehicles = parameters.get("vehicle_types", {})
    horizon = instance.max_time
    reach = {}
    for vehicle_type in sorted(set(instance.vehicle_types)):
        minimum = vehicles.get(vehicle_type, {}).get("min_street_width", 0)

        def fits(street, minimum=minimum):
            return streets.get(street.id, {}).get("width", INF) >= minimum

        reach[vehicle_type] = (fits, *travel_times(instance, fits))

    errors = []
    for street in instance.streets:
        if street.category != "M":
            continue
        values = streets.get(street.id, {})
        reasons = []
        for vehicle_type, (fits, start_from, back) in reach.items():
            capacity = VEHICLE_CAPACITIES[vehicle_type]
            tank = vehicles.get(vehicle_type, {}).get("tank_liters", INF)
            if capacity < street.requirement:
                reasons.append(f"{vehicle_type}: capacity")
            elif not fits(street):
                reasons.append(f"{vehicle_type}: too narrow")
            elif capacity * street.length / 1000 > tank:
                reasons.append(f"{vehicle_type}: tank too small")
            elif not cleaning_window(street, start_from, back, horizon, values.get("time_window")):
                reasons.append(f"{vehicle_type}: not reachable in time")
            else:
                break
        else:
            errors.append(f"mandatory street {street.id} cannot be cleaned by the fleet ({', '.join(reasons)})")
    return errors
