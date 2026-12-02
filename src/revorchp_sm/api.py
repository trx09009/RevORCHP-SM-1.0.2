"""Single-point off-design operation for the mode requested by a caller."""

from math import isfinite
from typing import Any, Literal

from . import bundled_model_path
from .hp_offdesign_surrogate_1mw_filtered_variants_vopt6 import predict_1mw_hp_performance
from .orc_offdesign_surrogate_filtered_variants_vopt6 import predict_orc_performance_for_design


def predict_operating_point(
    requested_mode: Literal["HP", "ORC", "OFF"],
    *,
    heating_load_W: float | None = None,
    **inputs: Any,
) -> dict[str, Any]:
    """Evaluate one module in the operating mode selected by TANGO.

    Pass the selected predictor's usual keyword arguments. Installed model
    files are used by default. HP requires a heating load in W. In ORC or
    OFF, supplying the load allows the caller to track unmet heat. OFF
    needs no boundary conditions and skips prediction entirely.

    Results include the requested mode, delivered heat (W), signed net
    electric power (W, positive for export), unmet heat (W, or None when
    demand is unknown), and the original predictor result under "prediction".
    That entry is None for OFF. This function evaluates a single request
    without tracking mode history or dispatching backup equipment.
    """
    if requested_mode not in ("HP", "ORC", "OFF"):
        raise ValueError("requested_mode must be 'HP', 'ORC' or 'OFF'")
    if heating_load_W is not None and (not isfinite(heating_load_W) or heating_load_W < 0):
        raise ValueError("heating_load_W must be finite and nonnegative")

    delivered_heat_W = 0.0
    net_electric_power_W = 0.0
    unmet_heat_W = heating_load_W
    prediction = None

    if requested_mode == "HP":
        if heating_load_W is None:
            raise ValueError("HP requires heating_load_W")
        if "model_path" not in inputs:
            inputs["model_path"] = bundled_model_path(
                "hp_synthetic_year_surrogate_1mw_filtered_variants_vopt6_hp55_75_out35_45_sourcebalanced.joblib"
            )
        prediction = predict_1mw_hp_performance(heating_load_W=heating_load_W, **inputs)
        hp = prediction["hp"]
        delivered_heat_W = hp["hp_Q_delivered_W"]
        net_electric_power_W = -hp["hp_W_comp_W"]
        unmet_heat_W = hp["hp_unmet_load_W"]
    elif requested_mode == "ORC":
        if "one_stage_model_path" not in inputs:
            inputs["one_stage_model_path"] = bundled_model_path(
                "orc_synthetic_year_surrogate_filtered_variants_vopt6.joblib"
            )
        if "two_stage_model_path" not in inputs:
            inputs["two_stage_model_path"] = bundled_model_path(
                "orc_synthetic_year_surrogate_filtered_variants_vopt6_two_stage.joblib"
            )
        prediction = predict_orc_performance_for_design(**inputs)
        net_electric_power_W = prediction["orc"]["orc_P_net_W"]

    return {
        "requested_mode": requested_mode,
        "delivered_heat_W": delivered_heat_W,
        "net_electric_power_W": net_electric_power_W,
        "unmet_heat_W": unmet_heat_W,
        "prediction": prediction,
    }
