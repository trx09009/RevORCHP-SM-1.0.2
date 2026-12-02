"""Check requested-mode routing and per-module heat and electricity outputs."""
from unittest.mock import patch

import pytest

from cases import (
    HP_MODEL, ORC_ONE_STAGE_MODEL, ORC_TWO_STAGE_MODEL,
    _hp, _hp_case, _orc_case, _orc_design, differences, normalise,
)
from revorchp_sm import api
from revorchp_sm import hp_offdesign_surrogate_1mw_filtered_variants_vopt6 as hp
from revorchp_sm import orc_offdesign_surrogate_filtered_variants_vopt6 as orc


def fail_on_unused_model(*args, **kwargs):
    pytest.fail("Requested-mode wrapper evaluated a model that was not requested")


def test_hp_preserves_native_prediction_and_reports_electrical_consumption(monkeypatch):
    inputs = _hp_case(65, 18, 45, 10, 800_000, 25, 15, return_all_variants=False)
    expected = _hp(**inputs)
    monkeypatch.setattr(api, "predict_orc_performance_for_design", fail_on_unused_model)
    with patch.object(hp, "load_bundle", wraps=hp.load_bundle) as load:
        result = api.predict_operating_point("HP", **inputs)

    load.assert_called_once()
    assert HP_MODEL.samefile(load.call_args.args[0])
    assert result["requested_mode"] == "HP"
    assert differences(normalise(expected), normalise(result["prediction"])) == []
    assert result["delivered_heat_W"] == expected["hp"]["hp_Q_delivered_W"]
    assert result["net_electric_power_W"] == -expected["hp"]["hp_W_comp_W"]
    assert result["unmet_heat_W"] == expected["hp"]["hp_unmet_load_W"]


@pytest.mark.parametrize(
    "hardware, model, demand",
    [({"design_expander_stage_count": 1}, ORC_ONE_STAGE_MODEL, None),
     ({"design_p_evap_bar": 20.0, "design_p_cond_bar": 2.0}, ORC_TWO_STAGE_MODEL, 400_000)],
)
def test_orc_uses_only_the_design_stage_bundle(monkeypatch, hardware, model, demand):
    inputs = _orc_case(9.7, 105, 18, 70, 6, **hardware)
    expected = _orc_design(**inputs)
    monkeypatch.setattr(api, "predict_1mw_hp_performance", fail_on_unused_model)
    with patch.object(orc, "load_bundle", wraps=orc.load_bundle) as load:
        result = api.predict_operating_point("ORC", heating_load_W=demand, **inputs)

    load.assert_called_once()
    assert model.samefile(load.call_args.args[0])
    assert result["requested_mode"] == "ORC"
    assert differences(normalise(expected), normalise(result["prediction"])) == []
    assert result["delivered_heat_W"] == 0.0
    assert result["net_electric_power_W"] == expected["orc"]["orc_P_net_W"]
    assert result["unmet_heat_W"] == demand


def test_requested_orc_can_return_inactive_operation():
    inputs = _orc_case(9.7, 75, 18, 75, 5, design_expander_stage_count=1)
    result = api.predict_operating_point("ORC", **inputs)
    assert result["requested_mode"] == "ORC"
    assert not result["prediction"]["orc"]["orc_prediction_active"]
    assert result["prediction"]["orc"]["orc_active_probability"] == 1.0
    assert result["net_electric_power_W"] == 0.0


@pytest.mark.parametrize("demand", [None, 0.0, 300_000.0])
def test_off_skips_both_predictors_and_leaves_demand_for_backup(monkeypatch, demand):
    monkeypatch.setattr(api, "predict_1mw_hp_performance", fail_on_unused_model)
    monkeypatch.setattr(api, "predict_orc_performance_for_design", fail_on_unused_model)
    result = api.predict_operating_point("OFF", heating_load_W=demand)
    assert result["requested_mode"] == "OFF"
    assert result["prediction"] is None
    assert result["net_electric_power_W"] == result["delivered_heat_W"] == 0.0
    assert result["unmet_heat_W"] == demand


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        api.predict_operating_point("AUTO")


def test_hp_requires_requested_heat():
    inputs = _hp_case(65, 18, 45, 10, 800_000, 25, 15)
    del inputs["heating_load_W"]
    with pytest.raises((TypeError, ValueError)):
        api.predict_operating_point("HP", **inputs)
