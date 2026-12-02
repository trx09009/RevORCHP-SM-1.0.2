"""Older off-design bundle formats should fail before inference."""

import joblib
import pytest

from cases import _hp_case, _orc_case
from revorchp_sm.hp_offdesign_surrogate_1mw_filtered_variants_vopt6 import predict_1mw_hp_performance
from revorchp_sm.orc_offdesign_surrogate_filtered_variants_vopt6 import predict_1mw_orc_performance


def test_hp_rejects_an_older_bundle(tmp_path):
    path = tmp_path / "old_hp.joblib"
    joblib.dump({"eta_poly": [1.0]}, path)
    with pytest.raises(ValueError, match="(?i)bundle"):
        predict_1mw_hp_performance(model_path=path, **_hp_case(65, 18, 45, 10, 800_000, 25, 15))


def test_orc_rejects_an_older_bundle(tmp_path):
    path = tmp_path / "old_orc.joblib"
    joblib.dump({"models": {}, "selected_variant": "direct_power"}, path)
    with pytest.raises(ValueError, match="(?i)bundle"):
        predict_1mw_orc_performance(model_path=path, **_orc_case(9.7, 105, 18, 70, 6))
