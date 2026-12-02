"""The public batch API must preserve each scalar result and its row position."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from cases import HP_MODEL, ORC_ONE_STAGE_MODEL, ORC_TWO_STAGE_MODEL, _hp_case, _orc_case
from revorchp_sm import api, bundle_io


def test_mixed_day_matches_24_individual_calls_and_reuses_models():
    hours = []
    for hour in range(24):
        if hour % 3 == 0:
            point = _hp_case(65, 18, 45, 10, 100_000 + 30_000 * hour, 25, 15,
                             return_all_variants=False)
            hours.append({"requested_mode": "HP", **point})
        elif hour % 3 == 1:
            point = _orc_case(-14 + hour, 105, 18, 70, 6,
                              design_expander_stage_count=1 if hour % 2 else 2)
            hours.append({"requested_mode": "ORC", **point})
        else:
            hours.append({"requested_mode": "OFF", "heating_load_W": 5000 * hour})

    reference = [api.predict_operating_point(**point) for point in hours]
    original = deepcopy(hours)
    # Non-unique, descending labels distinguish physical row order from index order.
    table = pd.DataFrame(hours, index=[(23 - hour) // 2 for hour in range(24)])
    table_before = table.copy(deep=True)
    bundle_io.clear_bundle_cache()
    with patch.object(bundle_io.joblib, "load", wraps=bundle_io.joblib.load) as load:
        for inputs in (hours, table):
            results = api.predict_batch(inputs)
            assert isinstance(results, list)
            assert len(results) == 24
            for result, expected in zip(results, reference, strict=True):
                np.testing.assert_equal(result, expected)

    paths = [Path(call.args[0]).resolve() for call in load.call_args_list]
    assert len(paths) == 3
    assert set(paths) == {HP_MODEL.resolve(), ORC_ONE_STAGE_MODEL.resolve(), ORC_TWO_STAGE_MODEL.resolve()}
    assert hours == original
    pd.testing.assert_frame_equal(table, table_before)


@pytest.mark.parametrize("inputs", [[], pd.DataFrame()])
def test_empty_batch_returns_empty_list(inputs):
    assert api.predict_batch(inputs) == []


def test_table_missing_cells_use_the_scalar_defaults():
    table = pd.DataFrame({
        "requested_mode": ["OFF", "OFF"],
        "heating_load_W": pd.array([pd.NA, 0], dtype="Float64"),
    })
    assert api.predict_batch(table) == [
        api.predict_operating_point("OFF"),
        api.predict_operating_point("OFF", heating_load_W=0),
    ]


@pytest.mark.parametrize("bad_hour", [
    {"requested_mode": "AUTO"},
    {"requested_mode": "HP"},
    {"requested_mode": "ORC", **_orc_case(10, 105, 18, 70, 6, design_expander_stage_count=2),
     "two_stage_model_path": None},
])
def test_invalid_list_row_preserves_the_scalar_error(bad_hour):
    with pytest.raises(ValueError) as scalar:
        api.predict_operating_point(**bad_hour)
    with pytest.raises(type(scalar.value)) as batch:
        api.predict_batch([{"requested_mode": "OFF"}, bad_hour])
    assert str(batch.value) == str(scalar.value)
    assert any("row 1" in note for note in batch.value.__notes__)


def test_missing_required_numeric_cell_raises():
    point = _orc_case(10, 105, 18, 70, 6, design_expander_stage_count=1)
    point["T_amb_C"] = pd.NA
    table = pd.DataFrame([{"requested_mode": "ORC", **point}])
    with pytest.raises(TypeError, match="T_amb_C"):
        api.predict_batch(table)


@pytest.mark.parametrize("inputs", [{"requested_mode": "OFF"}, ["OFF"]])
def test_rejects_invalid_container_or_row(inputs):
    with pytest.raises(TypeError):
        api.predict_batch(inputs)


def test_duplicate_table_column_is_ambiguous():
    table = pd.DataFrame([["HP", "OFF"]], columns=["requested_mode", "requested_mode"])
    with pytest.raises(ValueError):
        api.predict_batch(table)


def test_table_with_rows_but_no_columns_requires_a_mode():
    with pytest.raises(TypeError, match="requested_mode"):
        api.predict_batch(pd.DataFrame(index=[0, 1]))
