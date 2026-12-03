"""Portable inference against frozen reference results and the live joblib backend."""
import importlib
import importlib.util
import json
import shlex
import sys
from pathlib import Path

import pandas as pd
import pytest

import cases
from revorchp_sm import api, bundled_model_path


# Use the same input cases for both backends, changing only the artifact path.
REFERENCE_MODELS = {
    name: getattr(cases, name) for name in
    ("DESIGN_MODEL", "HP_MODEL", "ORC_ONE_STAGE_MODEL", "ORC_TWO_STAGE_MODEL")
}
PORTABLE_MODELS = {
    name: bundled_model_path(f"portable/{path.stem}.json")
    for name, path in REFERENCE_MODELS.items()
}
PORTABLE_TO_REFERENCE = {
    str(PORTABLE_MODELS[name].resolve()): f"models/{path.name}"
    for name, path in REFERENCE_MODELS.items()
}


def compare(expected, actual):
    """Compare every field, translating only the two artifact-path metadata fields."""
    expected = cases.normalise(expected)
    actual = cases.normalise(actual)
    # Native ORC results and wrapped ORC results have the same two provenance fields.
    prediction = actual.get("prediction", actual)
    if prediction is not None:
        for section, key in (("model_metadata", "model_path"),
                             ("expander_selection", "selected_model_path")):
            if key in prediction.get(section, {}):
                path = prediction[section][key]
                prediction[section][key] = PORTABLE_TO_REFERENCE[path]
    problems = cases.differences(expected, actual)
    assert not problems, "\n".join(problems[:20])


@pytest.mark.parametrize(
    "group,name", [(group, name) for group, entries in cases.FUNCTION_CASES.items() for name in entries]
)
def test_portable_frozen_function_case(group, name, monkeypatch):
    expected = json.loads((cases.DATA / f"{group}.json").read_text(encoding="utf-8"))[name]
    for constant, path in PORTABLE_MODELS.items():
        monkeypatch.setattr(cases, constant, path)
    actual = cases.run_function_case(group, name)
    compare(expected, actual)


CLI_REFERENCES = json.loads((cases.DATA / "readme_commands.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("command", CLI_REFERENCES)
def test_portable_readme_reference(command, monkeypatch, capsys):
    # Invoke the real CLI parser from the imported (source or installed) package.
    _, script, *args = shlex.split(command)
    filenames = {p.name: str(PORTABLE_MODELS[k]) for k, p in REFERENCE_MODELS.items()}
    args = [filenames[Path(arg).name] if arg.endswith(".joblib") else arg for arg in args]
    if "--model" not in args:
        args = ["--model", str(PORTABLE_MODELS["DESIGN_MODEL"]), *args]
    module = importlib.import_module(f"revorchp_sm.{Path(script).stem}")
    monkeypatch.setattr(sys, "argv", [script, *args])
    module.main()
    compare(CLI_REFERENCES[command], json.loads(capsys.readouterr().out))


def representative_day():
    hours = []
    for hour in range(24):
        if hour % 3 == 0:
            point = cases._hp_case(65, 18, 40, 8, 100_000 + 20_000 * hour, 25, 15)
            mode = "HP"
        elif hour % 3 == 1:
            stage = 1 if hour % 2 else 2
            point = cases._orc_case(-14 + hour, 105, 18, 70, 6, design_expander_stage_count=stage)
            mode = "ORC"
        else:
            point = {"heating_load_W": 50_000 * hour}
            mode = "OFF"
        hours.append({"requested_mode": mode, **point})
    return hours


def test_portable_batch_and_status_without_reference_backend():
    hours = representative_day()
    single = [api.predict_operating_point(backend="portable", **point) for point in hours]
    for inputs in (hours, pd.DataFrame(hours)):
        batch = api.predict_batch(inputs, backend="portable")
        assert len(batch) == len(hours)
        for expected, actual in zip(single, batch, strict=True):
            # Both calls use the same artifact, so its path must match exactly.
            assert not cases.differences(cases.normalise(expected), cases.normalise(actual))
    assert single[0]["status"]["extrapolated"] is True
    assert single[1]["status"]["within_declared_bounds"] is False
    assert single[1]["status"]["within_training_bounds"] is True
    assert single[2]["status"]["operating_status"] == "off"
    assert single[2]["unmet_heat_W"] == hours[2]["heating_load_W"]
    with pytest.raises(ValueError, match="requested_mode"):
        api.predict_batch([hours[2], {"requested_mode": "AUTO"}], backend="portable")


def test_portable_public_design_and_bounds_without_reference_backend():
    reference = json.loads((cases.DATA / "design.json").read_text(encoding="utf-8"))["module_3"]
    _, inputs = cases.FUNCTION_CASES["design"]["module_3"]
    result = api.predict_design_point(**inputs, backend="portable")
    status = result.pop("status")
    compare(reference, result)
    assert status["within_declared_bounds"] is True
    assert status["source_limited_nominal"] == bool(reference["module_design"]["source_limited_nominal"])
    for model in ("design", "hp", "orc_one_stage", "orc_two_stage"):
        bounds = api.validity_bounds(model, backend="portable")
        assert bounds["model"] == model
        assert bounds["declared_bounds"]["p_brine_bar"]["min"] == 12
        assert bounds["declared_bounds"]["p_brine_bar"]["max"] == 24


def test_portable_rejects_reference_paths_and_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        api.predict_batch([], backend="unknown")
    with pytest.raises(ValueError, match="backend"):
        api.predict_operating_point("OFF", backend="unknown")
    with pytest.raises(ValueError, match="manifest"):
        api.validity_bounds("orc_one_stage", backend="portable", model_path=REFERENCE_MODELS["ORC_ONE_STAGE_MODEL"])


requires_reference = pytest.mark.skipif(
    any(importlib.util.find_spec(pkg) is None for pkg in ("sklearn", "joblib")),
    reason="Live joblib comparison requires the reference backend; frozen references run independently.",
)


@requires_reference
def test_reference_backend_matches_portable_batch_status_and_outputs():
    hours = representative_day()
    expected = api.predict_batch(hours)
    actual = api.predict_batch(hours, backend="portable")
    for left, right in zip(expected, actual, strict=True):
        compare(left, right)


@requires_reference
@pytest.mark.parametrize("model", ["design", "hp", "orc_one_stage", "orc_two_stage"])
def test_reference_backend_matches_portable_bounds(model):
    assert api.validity_bounds(model) == api.validity_bounds(model, backend="portable")


@requires_reference
def test_reference_backend_matches_portable_design_status():
    params = cases._design_case(300_000, 25, 117, 18, 70)
    compare(api.predict_design_point(**params), api.predict_design_point(**params, backend="portable"))
