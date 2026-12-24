"""Hard constraints of the extended problem.

A violation of any of them makes the solution infeasible:
    time_window    a street is cleaned only inside its time window
    compatibility  a vehicle only drives on streets at least as wide as it needs
    tank           a vehicle never cleans with less water than the street needs

Preferred cleaning times and noise in quiet hours are not constraints: they
are objectives 6 and 7 in clipp/extended/objectives.py.

Definitions and examples: docs/extended/constraints.md.
"""

from dataclasses import dataclass

from ..parser import Instance
from ..solver import Solution
from .model import street_parameters
from .simulate import replay_route

HARD = ("time_window", "compatibility", "tank")


@dataclass(frozen=True)
class ConstraintReport:
    violations: dict[str, list[str]]  # hard constraint -> one message per violation

    @property
    def violation_counts(self) -> dict[str, int]:
        return {name: len(messages) for name, messages in self.violations.items()}

    @property
    def feasible(self) -> bool:
        return not any(self.violations.values())


def check_constraints(instance: Instance, solution: Solution, parameters: dict | None = None) -> ConstraintReport:
    """Check the hard constraints of a solution."""
    parameters = parameters or {}
    streets = street_parameters(parameters)
    vehicles = parameters.get("vehicle_types", {})
    violations = {name: [] for name in HARD}

    for route in solution.routes:
        replay = replay_route(instance, route, parameters)
        minimum = vehicles.get(route.vehicle_type, {}).get("min_street_width", 0)
        name = f"Vehicle {route.vehicle_id} ({route.vehicle_type})"
        for step in replay.steps:
            values = streets.get(step.street_id, {})
            if values.get("width", minimum) < minimum:
                violations["compatibility"].append(
                    f"{name}: street {step.street_id} is {values['width']} m wide, needs {minimum} m")
            if not step.cleaned:
                continue
            window = values.get("time_window")
            if window and (step.start < window[0] or step.end > window[1]):
                violations["time_window"].append(
                    f"{name}: street {step.street_id} cleaned {step.start}-{step.end} s, window {window}")
            if step.water_needed > step.water_before + 1e-9:
                violations["tank"].append(
                    f"{name}: street {step.street_id} needs {step.water_needed:g} L, "
                    f"{step.water_before:g} L left")
    return ConstraintReport(violations)
