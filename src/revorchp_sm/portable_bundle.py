"""Load the numeric model data used by the portable predictors."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class _Scaler:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values):
        return (values - self.mean) / self.scale

    def inverse_transform(self, values):
        return values * self.scale + self.mean


@dataclass
class _TanhNetwork:
    weights: list
    biases: list
    input_scaler: _Scaler | None
    output_scaler: _Scaler | None
    vector_output: bool

    def predict(self, values):
        x = np.asarray(values, dtype=float)
        if self.input_scaler is not None:
            x = self.input_scaler.transform(x)
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = x @ weight
            x += bias
            if layer < len(self.weights) - 1:
                np.tanh(x, out=x)
        if self.output_scaler is not None:
            x = self.output_scaler.inverse_transform(x)
        return x[:, 0] if self.vector_output else x


@dataclass
class _ConstantClassifier:
    classes_: np.ndarray
    constant: int

    def predict(self, values):
        return np.full(len(values), self.constant, dtype=self.classes_.dtype)

    def predict_proba(self, values):
        row = (self.classes_ == self.constant).astype(float)
        return np.tile(row, (len(values), 1))


def _restore(value, arrays, path):
    if isinstance(value, list):
        return [_restore(item, arrays, path) for item in value]
    if not isinstance(value, dict):
        return value
    if "$array" in value:
        return arrays[value["$array"]]
    if "$estimator" not in value:
        return {key: _restore(item, arrays, path) for key, item in value.items()}

    kind = value["$estimator"]
    if kind == "onnx":
        from .portable_onnx import OnnxOrcRegressor

        return OnnxOrcRegressor(path.with_suffix(".onnx"))
    constructors = {
        "standard_scaler": _Scaler,
        "tanh_mlp": _TanhNetwork,
        "constant_classifier": _ConstantClassifier,
    }
    if kind not in constructors:
        raise ValueError(f"Unknown portable estimator {kind!r}")
    return constructors[kind](**_restore(value["parameters"], arrays, path))


def load_portable_bundle(path: str | Path) -> dict:
    """Read one exported manifest and restore its scalers, models and lookup tables.

    Pass a .json manifest for design, HP or ORC. Numeric arrays are loaded
    from the matching .npz file with pickle disabled. The one-stage ORC
    predictor also uses the matching .onnx file.
    """
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != "revorchp-sm-portable-v1":
        raise ValueError(f"Unsupported portable model format in {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
        return _restore(manifest["bundle"], arrays, path)
