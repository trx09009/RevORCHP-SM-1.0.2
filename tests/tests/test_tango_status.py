"""Verify the validity, operating status and brine quantities seen by TANGO."""
import json

import numpy as np
import pytest

from cases import _design_case, _design_module, _hp, _hp_case, _orc_case
from revorchp_sm import api


def test_design_has_five_input_ranges_and_fixed_nominal_flow():
    bounds = api.validity_bounds("design")
    assert set(bounds["declared_bounds"]) == set(_design_case(0, 0, 0, 0, 0))
    assert bounds["declared_bounds"]["T_brine_in_C"]["min"] == 95.0
    assert bounds["declared_bounds"]["T_brine_in_C"]["max"] == 115.0
    assert bounds["fixed_conditions"]["m_brine_max_kg_s"]["value"] == 10.0
    assert bounds["fixed_conditions"]["hp_brine_inlet_drop_K"]["value"] == 40.0
    assert bounds["fixed_conditions"]["hp_T_brine_out_min_C"]["value"] == 45.0
    json.dumps(bounds, allow_nan=False)


def test_design_wrapper_preserves_prediction_and_flags_extrapolation():
    inputs = _design_case(300_000, 10, 105, 18, 70)
    expected = _design_module(**inputs)
    result = api.predict_design_point(**inputs)
    assert result["status"]["within_declared_bounds"] is False
    assert result["status"]["extrapolated"] is True
    assert result["status"]["within_training_bounds"] is None
    assert result["status"]["source_limited_nominal"] == bool(expected["module_design"]["source_limited_nominal"])
    for key in expected:
        np.testing.assert_equal(result[key], expected[key])


@pytest.mark.parametrize("stage, declared_min", [(1, -11.9), (2, -15.2)])
def test_sizing_stage_selects_the_correct_operating_and_training_bounds(stage, declared_min):
    model = "orc_one_stage" if stage == 1 else "orc_two_stage"
    bounds = api.validity_bounds(model)
    assert bounds["declared_bounds"]["T_amb_C"]["min"] == declared_min
    assert bounds["training_bounds"]["T_amb_C"]["min"] == -15.2
    inputs = _orc_case(-13, 105, 18, 70, 6, design_expander_stage_count=stage)
    result = api.predict_operating_point("ORC", **inputs)
    status = result["status"]
    assert status["model"] == model
    assert status["within_declared_bounds"] is (stage == 2)
    assert status["within_training_bounds"] is True
    assert status["extrapolated"] is False
    assert result["prediction"]["derived_inputs"]["T_amb_C"] == -13
    assert result["brine"]["outlet_temperature_C"] == result["prediction"]["orc"]["orc_T_brine_out_C"]
    assert result["brine"]["used_flow_kg_s"] == result["prediction"]["orc"]["orc_m_brine_kg_s"]


def test_hp_fit_threshold_has_its_own_machine_readable_reason():
    inputs = _hp_case(65, 18, 40, 8, 100_000, 25, 15, return_all_variants=False)
    result = api.predict_operating_point("HP", **inputs)
    status = result["status"]
    assert status["within_declared_bounds"] is True
    assert status["extrapolated"] is True
    assert any(v["basis"] == "fit" and v["feature"] == "heating_load_W"
               and v["value"] == 100_000 and v["limit"] == 200_000
               for v in status["violations"])
    np.testing.assert_equal(result["prediction"], _hp(**inputs))


def test_partial_hp_heat_delivery_can_be_inside_the_domain():
    inputs = _hp_case(56, 15, 43, 6, 950_000, 27, 15, return_all_variants=False)
    result = api.predict_operating_point("HP", **inputs)
    status = result["status"]
    assert result["unmet_heat_W"] > 0
    assert status["operating_status"] == "partial_delivery"
    assert status["within_declared_bounds"] is status["within_training_bounds"] is True
    assert status["hp_pressure_state_supported"] is True
    assert status["extrapolated"] is False
    assert result["brine"]["inlet_temperature_C"] == 56
    assert result["brine"]["available_flow_kg_s"] == 6
    assert result["brine"]["used_flow_kg_s"] == result["prediction"]["hp"]["hp_m_brine_kg_s"]
    assert result["brine"]["outlet_temperature_C"] == result["prediction"]["hp"]["hp_T_brine_out_C"]


def test_unavailable_hp_pressure_diagnostic_is_reported():
    inputs = _hp_case(65, 18, 45, 12, 500_000, 45, 15, return_all_variants=False)
    result = api.predict_operating_point("HP", **inputs)
    assert result["status"]["hp_pressure_state_supported"] is False
    assert result["delivered_heat_W"] > 0


def test_inactive_orc_and_requested_off_are_distinguishable():
    inactive, off = api.predict_batch([
        {"requested_mode": "ORC", **_orc_case(9.7, 75, 18, 75, 5, design_expander_stage_count=1)},
        {"requested_mode": "OFF", "heating_load_W": 300_000},
    ])
    assert inactive["status"]["operating_status"] == "inactive"
    assert inactive["net_electric_power_W"] == 0
    assert off["status"]["operating_status"] == "off"
    assert off["status"]["extrapolated"] is None
    assert off["status"]["violations"] == []
    assert off["status"]["within_declared_bounds"] is None
    assert off["status"]["within_fit_limits"] is None
    assert off["brine"]["used_flow_kg_s"] == 0
    assert off["brine"]["outlet_temperature_C"] is None
    assert off["unmet_heat_W"] == 300_000


def test_dispatcher_supplied_off_hour_and_mode_switch_persist_across_batches():
    hp = {"requested_mode": "HP", **_hp_case(60, 15, 40, 8, 500_000, 30, 15)}
    off = {"requested_mode": "OFF", "heating_load_W": 500_000}
    orc = {"requested_mode": "ORC", **_orc_case(9.7, 105, 18, 70, 6, design_expander_stage_count=1)}
    hours = [hp, off, orc]
    whole_day = api.predict_batch(hours)
    split_day = api.predict_batch(hours[:1]) + api.predict_batch(hours[1:])
    np.testing.assert_equal(split_day, whole_day)
    assert [row["status"]["operating_status"] for row in whole_day] == ["active", "off", "active"]
    assert whole_day[1]["unmet_heat_W"] == off["heating_load_W"]
