"""Design and hourly off-design predictions for TANGO."""

from math import isclose, isfinite
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from .bundle_io import Backend, resolve_model_path, validate_backend
from .design_ann_vopt6_predictor import DesignANNModule
from .domain import domain_status, validity_bounds
from .hp_offdesign_surrogate_1mw_filtered_variants_vopt6 import predict_1mw_hp_performance
from .orc_offdesign_surrogate_filtered_variants_vopt6 import predict_orc_performance_for_design


def predict_design_point(
    *,
    target_load_W: float,
    avg_T_amb_C: float,
    T_brine_in_C: float,
    p_brine_bar: float,
    T_brine_out_min_C: float,
    model_path: str | Path | None = None,
    backend: Backend = "joblib",
) -> dict[str, Any]:
    """Size one module and report its design-input domain and source limit.

    Inputs are the HP target load (W), mean ambient temperature (°C), design
    brine inlet temperature (°C), absolute brine pressure (bar), and minimum
    ORC brine outlet temperature (°C). The nominal HP inlet follows the
    mapping stored in the design bundle. Set backend="portable" to use the
    portable export. See `validity_bounds("design")` for its input limits.

    Returns the native `inputs`, `module_design` and `warnings` together
    with a `status` dictionary. Its `source_limited_nominal` flag is the
    design model's nominal HP source check. A missing model file raises
    FileNotFoundError. The design predictor's input and model errors propagate.
    """
    model_path = resolve_model_path("design", backend, model_path)
    result = DesignANNModule(model_path).predict_one(
        target_load_W=target_load_W,
        avg_T_amb_C=avg_T_amb_C,
        T_brine_in_C=T_brine_in_C,
        p_brine_bar=p_brine_bar,
        T_brine_out_min_C=T_brine_out_min_C,
    )
    result["status"] = domain_status("design", result["inputs"], model_path=model_path, backend=backend)
    result["status"]["source_limited_nominal"] = bool(result["module_design"]["source_limited_nominal"])
    return result


def predict_operating_point(
    requested_mode: Literal["HP", "ORC", "OFF"],
    *,
    heating_load_W: float | None = None,
    backend: Backend = "joblib",
    **inputs: Any,
) -> dict[str, Any]:
    """Evaluate one module in the operating mode selected by TANGO.

    Pass the selected predictor's usual keyword arguments. Installed model
    files are used by default. Set backend="portable" to use the exported
    models for the requested mode. HP requires a heating load in W. In ORC or
    OFF, supplying the load allows the caller to track unmet heat. OFF
    needs no boundary conditions and skips prediction entirely.

    Results include the requested mode, delivered heat (W), signed net
    electric power (W, positive for export), unmet heat (W, or None when
    demand is unknown), and the original predictor result under "prediction".
    That entry is None for OFF. `status` distinguishes input range, model
    diagnostics and the operating result. `brine` gives the module inlet
    temperature (°C), absolute inlet pressure (bar), available and used
    flows (kg/s) and the exchanger branch outlet temperature (°C).
    OFF reports zero used flow and None for unevaluated conditions.
    Each call is independent of mode history and backup dispatch.
    """
    validate_backend(backend)
    if requested_mode not in ("HP", "ORC", "OFF"):
        raise ValueError("requested_mode must be 'HP', 'ORC' or 'OFF'")
    if heating_load_W is not None and (not isfinite(heating_load_W) or heating_load_W < 0):
        raise ValueError("heating_load_W must be finite and nonnegative")

    delivered_heat_W = 0.0
    net_electric_power_W = 0.0
    unmet_heat_W = heating_load_W
    prediction = None
    branch_inputs = {}
    used_flow = 0.0
    outlet_temperature = None
    hp_physical = hp_pressure = orc_diagnostics = None

    if requested_mode == "HP":
        if heating_load_W is None:
            raise ValueError("HP requires heating_load_W")
        if "model_path" not in inputs or inputs["model_path"] is not None:
            inputs["model_path"] = resolve_model_path("hp", backend, inputs.get("model_path"))
        prediction = predict_1mw_hp_performance(heating_load_W=heating_load_W, **inputs)
        hp = prediction["hp"]
        delivered_heat_W = hp["hp_Q_delivered_W"]
        net_electric_power_W = -hp["hp_W_comp_W"]
        unmet_heat_W = hp["hp_unmet_load_W"]
        branch_inputs = prediction["inputs"]
        used_flow = hp["hp_m_brine_kg_s"]
        outlet_temperature = hp["hp_T_brine_out_C"]
        status = domain_status("hp", branch_inputs, model_path=inputs["model_path"], backend=backend)
        hp_physical = hp["hp_physical_status_supported"]
        hp_pressure = hp["hp_pressure_state_supported"]
        if delivered_heat_W <= 0:
            operating_status = "inactive"
        elif isclose(delivered_heat_W, heating_load_W, rel_tol=1e-12):
            operating_status = "active"
        else:
            operating_status = "partial_delivery"
    elif requested_mode == "ORC":
        for key, model in (("one_stage_model_path", "orc_one_stage"), ("two_stage_model_path", "orc_two_stage")):
            # An explicit None marks a stage bundle as unavailable.
            if key not in inputs or inputs[key] is not None:
                inputs[key] = resolve_model_path(model, backend, inputs.get(key))
        prediction = predict_orc_performance_for_design(**inputs)
        orc = prediction["orc"]
        net_electric_power_W = orc["orc_P_net_W"]
        branch_inputs = prediction["derived_inputs"]
        used_flow = orc["orc_m_brine_kg_s"]
        outlet_temperature = orc["orc_T_brine_out_C"]
        metadata = prediction["model_metadata"]
        model = "orc_one_stage" if metadata["expander_stage_count"] == 1 else "orc_two_stage"
        status = domain_status(model, branch_inputs, model_path=metadata["model_path"], backend=backend)
        orc_diagnostics = orc["orc_machine_diagnostics_valid"]
        operating_status = "active" if orc["orc_prediction_active"] else "inactive"
    else:
        status = {
            "model": None,
            "within_declared_bounds": None,
            "within_training_bounds": None,
            "within_fit_limits": None,
            "extrapolated": None,
            "violations": [],
        }
        operating_status = "off"

    return {
        "requested_mode": requested_mode,
        "delivered_heat_W": delivered_heat_W,
        "net_electric_power_W": net_electric_power_W,
        "unmet_heat_W": unmet_heat_W,
        "status": {
            **status,
            "operating_status": operating_status,
            "hp_physical_status_supported": hp_physical,
            "hp_pressure_state_supported": hp_pressure,
            "orc_machine_diagnostics_valid": orc_diagnostics,
        },
        "brine": {
            "inlet_temperature_C": branch_inputs.get("T_brine_in_C"),
            "inlet_pressure_bar": branch_inputs.get("p_brine_bar"),
            "available_flow_kg_s": branch_inputs.get("m_brine_max_kg_s"),
            "outlet_temperature_C": outlet_temperature,
            "used_flow_kg_s": used_flow,
        },
        "prediction": prediction,
    }


def predict_batch(
    hourly_inputs: list[dict[str, Any]] | pd.DataFrame, *, backend: Backend = "joblib"
) -> list[dict[str, Any]]:
    """Evaluate one module for each row, in the supplied order.

    Each row supplies the keyword arguments to `predict_operating_point`,
    including `requested_mode`. Select the backend once per batch using its
    keyword argument. A DataFrame uses the same names as columns.
    Leave unused cells blank. Missing cells are treated as omitted arguments.
    Use dictionaries when an explicit None must be passed to a predictor.

    An empty batch returns an empty list. On an invalid row, the single-point
    exception propagates with its zero-based batch position in a note.
    """
    validate_backend(backend)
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
            results.append(predict_operating_point(backend=backend, **row))
        except Exception as exc:
            exc.add_note(f"predict_batch row {position} (zero-based)")
            raise
    return results
