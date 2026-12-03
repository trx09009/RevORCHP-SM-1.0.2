"""Check one-hour plant totals and the installed-capacity cost basis."""
from math import inf, nan

import pytest

from cases import _hp_case, _orc_case
from revorchp_sm.api import predict_operating_point
from revorchp_sm.plant import aggregate_modules, plant_capex_eur


def test_three_modules_at_the_same_hour():
    hp = predict_operating_point("HP", **_hp_case(65, 18, 40, 8, 700_000, 25, 15))
    orc = predict_operating_point(
        "ORC", **_orc_case(9.7, 105, 18, 70, 6, design_expander_stage_count=1)
    )
    off = predict_operating_point("OFF")
    modules = [hp, orc, off]
    plant = aggregate_modules(iter(modules), heating_load_W=1_600_000)

    assert hp["net_electric_power_W"] < 0 < orc["net_electric_power_W"]
    assert plant["net_electric_power_W"] == pytest.approx(
        hp["net_electric_power_W"] + orc["net_electric_power_W"]
    )
    assert plant["delivered_heat_W"] == hp["delivered_heat_W"]
    assert plant["unmet_heat_W"] == pytest.approx(1_600_000 - hp["delivered_heat_W"])
    assert plant["used_flow_kg_s"] == pytest.approx(
        hp["brine"]["used_flow_kg_s"] + orc["brine"]["used_flow_kg_s"]
    )
    assert plant["module_results"] == modules  # Includes each branch outlet and status in order.


def test_aggregation_accepts_other_backends_and_counts_shortfall_once():
    module = {
        "delivered_heat_W": 700_000, "net_electric_power_W": -150_000,
        "brine": {"used_flow_kg_s": 5}, "unmet_heat_W": 600_000,
    }
    result = aggregate_modules([module, module], heating_load_W=1_600_000)
    assert result["delivered_heat_W"] == 1_400_000
    assert result["net_electric_power_W"] == -300_000
    assert result["used_flow_kg_s"] == 10
    assert result["unmet_heat_W"] == 200_000
    assert aggregate_modules([module], heating_load_W=500_000)["unmet_heat_W"] == 0


@pytest.mark.parametrize("modules", [[], [{"delivered_heat_W": 0, "net_electric_power_W": 0,
                                          "brine": {"used_flow_kg_s": 0}}]])
def test_with_no_output_all_plant_heat_remains_to_be_covered(modules):
    result = aggregate_modules(modules, heating_load_W=350_000)
    assert result["delivered_heat_W"] == result["used_flow_kg_s"] == result["net_electric_power_W"] == 0
    assert result["unmet_heat_W"] == 350_000


def test_cost_uses_installed_thermal_watts():
    assert plant_capex_eur(0) == 0
    assert plant_capex_eur(500_000) == 300_000
    assert plant_capex_eur(3_000_000) == 1_800_000


@pytest.mark.parametrize("bad", [-1, nan, inf])
def test_invalid_capacity_or_demand_is_rejected(bad):
    with pytest.raises(ValueError):
        plant_capex_eur(bad)
    with pytest.raises(ValueError):
        aggregate_modules([], heating_load_W=bad)


@pytest.mark.parametrize("heat, power, flow", [(-1, 0, 0), (0, inf, 0), (0, 0, -1)])
def test_invalid_module_measurement_is_rejected(heat, power, flow):
    module = {"delivered_heat_W": heat, "net_electric_power_W": power,
              "brine": {"used_flow_kg_s": flow}}
    with pytest.raises(ValueError):
        aggregate_modules([module], heating_load_W=0)
