"""Hourly totals and investment cost for a plant of reversible modules."""

from collections.abc import Iterable, Mapping
from math import fsum, isfinite
from numbers import Real
from typing import Any


def _quantity(value: Real, name: str, *, signed: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not isfinite(value) or (not signed and value < 0):
        requirement = "finite" if signed else "finite and nonnegative"
        raise ValueError(f"{name} must be {requirement}")
    return value


def aggregate_modules(
    module_results: Iterable[Mapping[str, Any]], *, heating_load_W: float
) -> dict[str, Any]:
    """Combine the results of parallel modules at one time step.

    TANGO supplies the whole-plant heating demand in W and one result per
    module after allocating demand, brine and operating modes. Each result
    provides delivered_heat_W, net_electric_power_W (positive for export)
    and brine["used_flow_kg_s"]. Results may come from any model that
    provides these fields. Use a separate call for each hour.

    Return totals and the original module results in input order so callers
    can read each branch outlet and status. Unmet heat is the positive
    shortfall against whole-plant demand. An empty iterable supplies zero
    heat, power and brine flow.

    Missing fields raise KeyError. Non-numeric quantities raise TypeError.
    All quantities must be finite. Demand, delivered heat and used flow
    must be nonnegative. Invalid numeric values raise ValueError.
    """
    demand = _quantity(heating_load_W, "heating_load_W")
    if isinstance(module_results, (Mapping, str, bytes)):
        raise TypeError("module_results must be an iterable of module results")
    modules = list(module_results)
    heat = fsum(_quantity(m["delivered_heat_W"], "delivered_heat_W") for m in modules)
    power = fsum(
        _quantity(m["net_electric_power_W"], "net_electric_power_W", signed=True)
        for m in modules
    )
    flow = fsum(_quantity(m["brine"]["used_flow_kg_s"], "used_flow_kg_s") for m in modules)
    return {
        "heating_load_W": demand,
        "delivered_heat_W": heat,
        "net_electric_power_W": power,
        "used_flow_kg_s": flow,
        "unmet_heat_W": max(0.0, demand - heat),
        "module_results": modules,
    }


def plant_capex_eur(installed_hp_capacity_W: float) -> float:
    """Estimate reversible-module CAPEX in 2026 EUR from nominal HP capacity in W.

    Sum the rated heating capacities of all installed modules, including
    idle units. The 2026 quote basis is EUR 600,000 per MW of nominal HP
    heating capacity. The result is in quote-year euros.

    A non-numeric capacity raises TypeError. A negative or non-finite
    capacity raises ValueError.
    """
    capacity = _quantity(installed_hp_capacity_W, "installed_hp_capacity_W")
    return 600_000.0 * (capacity / 1_000_000.0)
