"""Check the design and off-design evaporation reconstructions using saved model metadata."""
import joblib
import numpy as np
import pytest

from cases import DESIGN_MODEL, HP_MODEL, _design_case, _hp_case
from revorchp_sm.design_ann_vopt6_predictor import DesignANNModule, saturation_pressure
from revorchp_sm.hp_offdesign_surrogate_1mw_filtered_variants_vopt6 import predict_1mw_hp_performance


def write_test_bundle(original_path, tmp_path, approach_K):
    bundle = joblib.load(original_path)
    if approach_K is None:
        bundle.pop("hp_evap_approach_K", None)
    else:
        bundle["hp_evap_approach_K"] = approach_K
    path = tmp_path / original_path.name
    joblib.dump(bundle, path)
    return path, bundle


@pytest.mark.parametrize("saved_K, expected_K", [(None, 5.0), (7.0, 7.0)])
def test_design_evaporation_approach(tmp_path, saved_K, expected_K):
    path, bundle = write_test_bundle(DESIGN_MODEL, tmp_path, saved_K)
    result = DesignANNModule(path).predict_one(**_design_case(800_000, 9.7, 105, 18, 70))
    design = result["module_design"]
    expected_temp = design["hp_T_brine_out_C"] - expected_K
    expected_pressure = saturation_pressure(bundle["saturation_pressure_approximation"], expected_temp)

    assert design["hp_T_evap_C"] == pytest.approx(expected_temp)
    assert design["hp_p_evap_bar"] == pytest.approx(float(expected_pressure))


@pytest.mark.parametrize("saved_K, expected_K", [(None, 5.0), (7.0, 7.0)])
def test_offdesign_evaporation_approach_for_all_variants(tmp_path, saved_K, expected_K):
    path, bundle = write_test_bundle(HP_MODEL, tmp_path, saved_K)
    inputs = _hp_case(65, 18, 45, 10, 800_000, 25, 15)
    result = predict_1mw_hp_performance(model_path=path, **inputs, return_all_variants=True)
    table = bundle["saturation_pressure_table"]

    assert set(result["variants"]) == set(bundle["variant_models"])
    for output in result["variants"].values():
        expected_temp = output["hp_T_brine_out_C"] - expected_K
        expected_pressure = np.interp(expected_temp, table["temperature_C"], table["pressure_bar"])
        assert output["hp_T_evap_C"] == pytest.approx(expected_temp)
        assert output["hp_p_evap_bar"] == pytest.approx(expected_pressure)
    assert result["hp"] == result["variants"][result["selected_variant"]]
