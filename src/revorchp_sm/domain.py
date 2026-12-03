"""Declared operating ranges, recorded training bounds and model fit limits."""
from math import isfinite
from pathlib import Path

from . import bundled_model_path
from .bundle_io import load_bundle
from .orc_offdesign_surrogate_filtered_variants_vopt6 import ONE_STAGE_MIN_SUPPORTED_AMBIENT_C


_FILES = {
    "design": "design_ann_vopt6_module.joblib",
    "hp": "hp_synthetic_year_surrogate_1mw_filtered_variants_vopt6_hp55_75_out35_45_sourcebalanced.joblib",
    "orc_one_stage": "orc_synthetic_year_surrogate_filtered_variants_vopt6.joblib",
    "orc_two_stage": "orc_synthetic_year_surrogate_filtered_variants_vopt6_two_stage.joblib",
}

# Round operating ranges declared for the nominal modules in the README.
# The off-design bundles separately store extrema of retained training cases.
_HP_DECLARED = {
    "T_brine_in_C": (55, 75), "p_brine_bar": (12, 24), "T_brine_out_min_C": (35, 45),
    "m_brine_max_kg_s": (5, 12), "heating_load_W": (50_000, 1_000_000),
    "T_sink_supply_C": (75, 100), "sink_deltaT_K": (10, 25),
}
_ORC_COMMON = {
    "T_brine_in_C": (95, 115), "p_brine_bar": (12, 24), "T_brine_out_min_C": (60, 75),
}


def _unit(name):
    for ending, unit in (("_kg_s", "kg/s"), ("_bar", "bar"), ("_C", "°C"), ("_K", "K"), ("_W", "W")):
        if name.endswith(ending):
            return unit
    if name in {"load_fraction_nominal", "sink_deltaT_over_source_deltaT"}:
        return "1"
    raise ValueError(f"No unit registered for model feature {name!r}")


def _range(field, lower, upper):
    return {"min": lower, "max": upper, "unit": _unit(field)}


def validity_bounds(model: str, *, model_path: str | Path | None = None) -> dict:
    """Return fresh dictionaries describing the ranges for one released module.

    Choose 'design', 'hp', 'orc_one_stage' or 'orc_two_stage'. Units are
    attached to each entry (absolute bar for pressure). Endpoints are
    inclusive. An empty section means no limits of that kind are recorded.
    For HP the fit limit applies to requested heat in W. For design the
    inlet offset (K), HP minimum outlet (°C) and nominal flow (kg/s) are
    fixed conditions. The one-stage declared ambient minimum is provisional.
    The declared off-design domain applies to this release's nominal hardware.
    An optional model_path locates a compatible copy of the selected bundle.

    Raises ValueError for an unknown model or mismatched bundle,
    FileNotFoundError for a missing bundle and KeyError for missing metadata.
    """
    if model not in _FILES:
        raise ValueError(f"Unknown model {model!r}. Choose from {', '.join(_FILES)}")
    bundle = load_bundle(model_path if model_path is not None else bundled_model_path(_FILES[model]))
    if model == "hp" and bundle.get("bundle_version") != "corrected_thermodynamic_reference_1.0.1":
        raise ValueError("The supplied bundle does not match the released HP model")
    fit, fixed, training = {}, {}, {}
    if model == "design":
        declared = {k: (v["min"], v["max"]) for k, v in bundle["input_bounds"].items()}
        fixed = {
            "m_brine_max_kg_s": {"value": float(bundle["nominal_module_brine_flow_kg_s"]), "unit": "kg/s"},
            "hp_brine_inlet_drop_K": {"value": float(bundle["hp_brine_inlet_drop_K"]), "unit": "K"},
            "hp_T_brine_out_min_C": {"value": float(bundle["hp_brine_out_min_C"]), "unit": "°C"},
        }
    else:
        training = {k: _range(k, v["min"], v["max"]) for k, v in bundle["input_bounds_filtered"].items()}
        if model == "hp":
            declared = _HP_DECLARED
            fit["heating_load_W"] = _range("heating_load_W", float(bundle.get("minimum_fit_load_W", 200_000)), None)
        else:
            one_stage = model == "orc_one_stage"
            if int(bundle["expander_stage_count"]) != (1 if one_stage else 2):
                raise ValueError(f"The supplied ORC bundle does not match {model}")
            declared = {
                **_ORC_COMMON,
                "T_amb_C": (ONE_STAGE_MIN_SUPPORTED_AMBIENT_C if one_stage else -15.2, 34.8),
                "m_brine_max_kg_s": (3, 8 if one_stage else 10),
            }
    return {
        "model": model,
        "declared_bounds": {k: _range(k, *limits) for k, limits in declared.items()},
        "training_bounds": training, "fit_limits": fit, "fixed_conditions": fixed,
    }


def domain_status(model: str, feature_values, *, model_path: str | Path | None = None) -> dict:
    """Compare native predictor inputs (with derived HP features) to all applicable ranges.

    Use the selected prediction's own feature values in their native units.
    The result includes a Boolean per available range set, or None when no
    bounds were recorded for that set. An excursion past recorded training
    bounds or a fit limit flags extrapolation. For design, only the declared
    domain is available for that check. Operating and physical checks are
    reported separately by the calling predictor. Raises KeyError for missing
    features and ValueError for nonfinite values or an unknown model.
    """
    limits = validity_bounds(model, model_path=model_path)
    violations = []
    status = {"model": model}
    for basis, section, flag in (
        ("declared", "declared_bounds", "within_declared_bounds"),
        ("training", "training_bounds", "within_training_bounds"),
        ("fit", "fit_limits", "within_fit_limits"),
    ):
        start = len(violations)
        for field, interval in limits[section].items():
            value = float(feature_values[field])
            if not isfinite(value):
                raise ValueError(f"Nonfinite domain feature {field!r}")
            lo, hi = interval["min"], interval["max"]
            if lo is not None and value < lo:
                direction, bound = "below", lo
            elif hi is not None and value > hi:
                direction, bound = "above", hi
            else:
                continue
            violations.append({"basis": basis, "feature": field, "value": value,
                               "direction": direction, "limit": bound})
        status[flag] = len(violations) == start if limits[section] else None
    supported = status["within_training_bounds"]
    if supported is None:
        supported = status["within_declared_bounds"]
    status["extrapolated"] = not supported or status["within_fit_limits"] is False
    status["violations"] = violations
    return status
