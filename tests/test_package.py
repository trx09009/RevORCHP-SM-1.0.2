"""Check that the package finds the model files it ships with.

After `pip install`, the models are copied into the installed package; this
checks that they are byte-for-byte the files in models/.
"""
from __future__ import annotations

from pathlib import Path

from cases import REPO
import revorchp_sm
from revorchp_sm import bundled_model_path


def test_bundled_models_are_the_repository_models():
    models = sorted((REPO / "models").glob("*.joblib"))
    package_dir = Path(revorchp_sm.__file__).resolve().parent
    expected_dir = REPO / "models"
    if package_dir != REPO / "src" / "revorchp_sm":
        expected_dir = package_dir / "models"

    assert len(models) == 4
    for path in models:
        bundled_path = bundled_model_path(path.name)
        assert bundled_path == expected_dir / path.name
        assert bundled_path.read_bytes() == path.read_bytes(), path.name
