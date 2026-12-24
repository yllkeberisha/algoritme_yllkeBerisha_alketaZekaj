"""Replay a saved route step by step: times, cleaning and water in the tank.

The solution format has no waiting: a vehicle starts at the depot at time 0
and each street takes its traversal time. A listed cleaned street is cleaned
on its first traversal by that vehicle (the rule of clipp/route_report.py).

Water: cleaning a street spends the vehicle's rate (10, 20 or 30 L/km for S,
M, L) times the street length, as in the original problem. The tank starts
full. Whenever the vehicle is at a refill node, the tank is filled again.
"""

from dataclasses import dataclass

from ..parser import Instance
from ..solver import VEHICLE_CAPACITIES, VehicleRoute

UNLIMITED = float("inf")


@dataclass(frozen=True)
class Step:
    street_id: int
    start: int            # time the vehicle enters the street (s)
    end: int              # time it leaves the street (s)
    entry: int            # junction where it enters
    exit: int             # junction where it leaves
    cleaned: bool
    water_needed: float   # litres needed to clean the street on this step
    water_before: float   # litres in the tank when the step starts
    water_after: float


@dataclass(frozen=True)
class RouteReplay:
    vehicle_id: int
    vehicle_type: str
    tank: float
    steps: list[Step]

    @property
    def shortfalls(self) -> list[Step]:
        """Cleaning steps that needed more water than was left in the tank."""
        return [step for step in self.steps if step.cleaned and step.water_needed > step.water_before + 1e-9]


def replay_route(instance: Instance, route: VehicleRoute, parameters: dict | None = None) -> RouteReplay:
    """Replay one route with the tank and refill nodes of the parameters."""
    parameters = parameters or {}
    rate = VEHICLE_CAPACITIES[route.vehicle_type]
    tank = parameters.get("vehicle_types", {}).get(route.vehicle_type, {}).get("tank_liters", UNLIMITED)
    refill = set(parameters.get("refill_nodes", []))
    remaining = set(route.cleaned_street_ids)

    steps = []
    clock = 0
    water = tank
    for index, street_id in enumerate(route.street_ids):
        street = instance.streets[street_id]
        entry, exit_ = route.junctions[index], route.junctions[index + 1]
        if entry in refill:
            water = tank
        cleaned = street_id in remaining
        needed = rate * street.length / 1000 if cleaned else 0.0
        if cleaned:
            remaining.remove(street_id)
        after = max(0.0, water - needed)
        steps.append(Step(street_id, clock, clock + street.time, entry, exit_, cleaned, needed, water, after))
        clock += street.time
        water = after

    if remaining:
        raise ValueError(f"Vehicle {route.vehicle_id}: cleans untraversed streets {sorted(remaining)}")
    return RouteReplay(route.vehicle_id, route.vehicle_type, tank, steps)
