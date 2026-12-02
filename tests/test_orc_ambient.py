"""Ambient limits for each expander configuration in the ORC off-design model."""

import pytest

from cases import _orc_case, _orc_design, _orc_one


@pytest.mark.parametrize(
    "stages, ambient, support_warning, bundle_warning",
    [
        (1, -11.9, False, False),
        (1, -11.901, True, False),
        (1, -15.3, True, True),
        (2, -13.0, False, False),
        (2, -15.2, False, False),
        (2, -15.3, False, True),
    ],
)
def test_orc_ambient_warnings(stages, ambient, support_warning, bundle_warning):
    inputs = _orc_case(ambient, 105, 18, 70, 6, design_expander_stage_count=stages)
    result = _orc_design(**inputs)
    messages = [message for message in result["warnings"] if "T_amb_C" in message]

    assert any("supported" in message for message in messages) == support_warning
    assert any("supported" not in message for message in messages) == bundle_warning
    assert result["derived_inputs"]["T_amb_C"] == ambient


def test_one_stage_prediction_uses_requested_temperature_below_supported_limit():
    result = _orc_one(**_orc_case(-13.0, 105, 18, 70, 6))

    # The original release evaluates this point at -13 °C. Clipping the input
    # to -11.9 °C would instead yield about 91,887 W.
    assert result["orc"]["orc_P_net_W"] == pytest.approx(91918.50281427725, rel=1e-9)
    assert any("T_amb_C" in m and "supported" in m for m in result["warnings"])
