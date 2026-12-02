"""Single-point and batch off-design predictions for caller-selected modes."""

from math import isfinite
from typing import Any, Literal

import pandas as pd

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


def predict_batch(hourly_inputs: list[dict[str, Any]] | pd.DataFrame) -> list[dict[str, Any]]:
    """Evaluate one module for each row, in the supplied order.

    Each row supplies the keyword arguments to `predict_operating_point`,
    including `requested_mode`. A DataFrame uses the same names as columns.
    Leave unused cells blank. Missing cells are treated as omitted arguments.
    Use dictionaries when an explicit None must be passed to a predictor.

    An empty batch returns an empty list. On an invalid row, the single-point
    exception propagates with its zero-based batch position in a note.
    """
    is_table = isinstance(hourly_inputs, pd.DataFrame)
    if is_table:
        if not hourly_inputs.columns.is_unique:
            raise ValueError("hourly_inputs must have unique column names")
        if len(hourly_inputs) and "requested_mode" not in hourly_inputs.columns:
            raise TypeError("predict_batch row 0 requires a requested_mode column")
        rows = hourly_inputs.to_dict(orient="records")
    elif isinstance(hourly_inputs, list):
        rows = hourly_inputs
    else:
        raise TypeError("hourly_inputs must be a list of dictionaries or a pandas DataFrame")

    results = []
    for position, row in enumerate(rows):
        try:
            if not isinstance(row, dict):
                raise TypeError("Each hourly input must be a dictionary")
            if is_table:
                row = {
                    key: value for key, value in row.items()
                    if not (pd.api.types.is_scalar(value) and pd.isna(value))
                }
            results.append(predict_operating_point(**row))
        except Exception as exc:
            exc.add_note(f"predict_batch row {position} (zero-based)")
            raise
    return results
