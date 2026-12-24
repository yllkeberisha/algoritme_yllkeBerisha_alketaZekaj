"""Read and check the extended parameters of an instance (<name>.ext.json).

The original instance file (.txt) is unchanged. The new parameters of the
extended problem are stored next to it in a JSON file; the format is
described in docs/extended/data-format.md. Every key is optional: a missing
value takes the default of the module that uses it.
"""

import json
from math import isfinite
from pathlib import Path

VEHICLE_TYPES = ("S", "M", "L")
VEHICLE_KEYS = {
    "fixed_cost", "cost_per_hour", "co2_clean_kg_per_hour", "co2_move_kg_per_hour",
    "tank_liters", "min_street_width",
}
STREET_KEYS = {"priority", "due_time", "time_window", "width", "preferred_time", "noise_sensitive"}
OBJECTIVE_KEYS = {"coverage", "efficiency", "cost", "co2", "priority", "balance", "delay",
                  "preference", "noise"}
TOP_LEVEL_KEYS = {
    "base_instance", "seed", "vehicle_types", "refill_nodes", "quiet_hours",
    "streets", "objective_weights",
}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _check_number(value, name: str, errors: list[str], minimum: float = 0.0) -> None:
    if not _is_number(value) or value < minimum:
        errors.append(f"{name} must be a number >= {minimum}, got {value!r}")


def _check_interval(value, name: str, errors: list[str]) -> None:
    if (not isinstance(value, list) or len(value) != 2
            or not all(_is_number(x) and x >= 0 for x in value) or value[0] >= value[1]):
        errors.append(f"{name} must be [start, end] with 0 <= start < end, got {value!r}")


def _check_weights(value, name: str, allowed: set[str], errors: list[str]) -> None:
    if not isinstance(value, dict):
        errors.append(f"{name} must be an object")
        return
    for key, weight in value.items():
        if key not in allowed:
            errors.append(f"{name}: unknown key {key!r}")
        else:
            _check_number(weight, f"{name}.{key}", errors)


def check_parameters(parameters: dict) -> list[str]:
    """Return the format errors of extended parameters (empty if valid)."""
    if not isinstance(parameters, dict):
        return ["the extended parameters must be a JSON object"]
    errors: list[str] = []
    for key in sorted(set(parameters) - TOP_LEVEL_KEYS):
        if key == "penalty_weights":
            errors.append("penalty_weights is no longer used: preference and noise are objectives, "
                          "give their weights in objective_weights")
        else:
            errors.append(f"unknown key {key!r}")

    vehicles = parameters.get("vehicle_types", {})
    if not isinstance(vehicles, dict):
        errors.append("vehicle_types must be an object")
        vehicles = {}
    for vehicle_type, values in vehicles.items():
        if vehicle_type not in VEHICLE_TYPES or not isinstance(values, dict):
            errors.append(f"vehicle_types: invalid entry {vehicle_type!r}")
            continue
        for key, value in values.items():
            if key not in VEHICLE_KEYS:
                errors.append(f"vehicle_types.{vehicle_type}: unknown key {key!r}")
            else:
                _check_number(value, f"vehicle_types.{vehicle_type}.{key}", errors)

    refill = parameters.get("refill_nodes", [])
    if not isinstance(refill, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                               for x in refill):
        errors.append(f"refill_nodes must be a list of junction indices, got {refill!r}")
    if "quiet_hours" in parameters:
        _check_interval(parameters["quiet_hours"], "quiet_hours", errors)

    streets = parameters.get("streets", {})
    if not isinstance(streets, dict):
        errors.append("streets must be an object")
        streets = {}
    for key, values in streets.items():
        if not key.isdigit() or not isinstance(values, dict):
            errors.append(f"streets: invalid entry {key!r}")
            continue
        for name, value in values.items():
            label = f"streets.{key}.{name}"
            if name not in STREET_KEYS:
                errors.append(f"streets.{key}: unknown key {name!r}")
            elif name == "time_window":
                _check_interval(value, label, errors)
            elif name == "noise_sensitive":
                if not isinstance(value, bool):
                    errors.append(f"{label} must be true or false, got {value!r}")
            elif name == "width":
                _check_number(value, label, errors, minimum=0.1)
            else:
                _check_number(value, label, errors)

    if "objective_weights" in parameters:
        _check_weights(parameters["objective_weights"], "objective_weights", OBJECTIVE_KEYS, errors)
    return errors


def load_extended_parameters(path: str | Path) -> dict:
    """Read an .ext.json file and check its format; raise ValueError if invalid."""
    with open(path, encoding="utf-8") as source:
        try:
            parameters = json.load(source)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    errors = check_parameters(parameters)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors[:10]))
    return parameters


def street_parameters(parameters: dict) -> dict[int, dict]:
    """The per-street parameters keyed by street index."""
    return {int(key): values for key, values in parameters.get("streets", {}).items()}


def save_extended_parameters(parameters: dict, path: str | Path) -> None:
    errors = check_parameters(parameters)
    if errors:
        raise ValueError("; ".join(errors[:10]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(parameters, indent=1) + "\n", encoding="utf-8")
