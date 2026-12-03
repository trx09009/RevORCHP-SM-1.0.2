"""Export the four trusted release bundles for inference without scikit-learn.

Run from the release checkout with the reference and export dependencies
installed: python tools/export_portable.py
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _network_parameters(model, input_scaler=None, output_scaler=None, vector_output=False):
    if (model.activation, model.out_activation_) != ("tanh", "identity"):
        raise ValueError("Only tanh networks with a linear output are supported")
    return {
        "weights": model.coefs_, "biases": model.intercepts_,
        "input_scaler": input_scaler, "output_scaler": output_scaler,
        "vector_output": vector_output,
    }


def _export_bundle(source, directory):
    bundle = joblib.load(source)
    arrays = {}

    def encode(value, key):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError(f"Object array in {key}")
            arrays[key] = value
            return {"$array": key}
        if isinstance(value, dict):
            if not all(isinstance(k, str) and not k.startswith("$") for k in value):
                raise ValueError(f"Unsupported manifest keys in {key}")
            return {k: encode(v, f"{key}/{k}") for k, v in value.items()}
        if isinstance(value, list):
            return [encode(item, f"{key}/{i}") for i, item in enumerate(value)]
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, StandardScaler):
            if not (value.with_mean and value.with_std):
                raise ValueError(f"Unexpected scaling configuration at {key}")
            kind = "standard_scaler"
            parameters = {"mean": value.mean_, "scale": value.scale_}
        elif isinstance(value, MLPRegressor):
            kind = "tanh_mlp"
            parameters = _network_parameters(value, vector_output=value.n_outputs_ == 1)
        elif isinstance(value, TransformedTargetRegressor):
            if isinstance(value.regressor_, MultiOutputRegressor):
                from onnx_export import export_orc_onnx

                export_orc_onnx(value, directory / f"{source.stem}.onnx")
                return {"$estimator": "onnx"}
            pipeline = value.regressor_
            if not isinstance(pipeline, Pipeline) or len(pipeline.steps) != 2:
                raise ValueError(f"Unexpected fitted pipeline at {key}")
            scaler, network = (step for _, step in pipeline.steps)
            if not (isinstance(scaler, StandardScaler) and isinstance(network, MLPRegressor)
                    and isinstance(value.transformer_, StandardScaler)):
                raise ValueError(f"Unexpected estimator in {key}")
            kind = "tanh_mlp"
            parameters = _network_parameters(network, scaler, value.transformer_, value._training_dim == 1)
        elif isinstance(value, DummyClassifier) and value.strategy == "constant":
            kind = "constant_classifier"
            parameters = {"classes_": value.classes_, "constant": int(value.constant)}
        else:
            raise TypeError(f"Unsupported {type(value).__name__} at {key}")
        return {"$estimator": kind, "parameters": encode(parameters, key)}

    manifest = {
        "format": "revorchp-sm-portable-v1",
        "reference_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "bundle": encode(bundle, "model"),
    }
    (directory / f"{source.stem}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(directory / f"{source.stem}.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models",
                        help="Directory containing the four trusted reference .joblib files")
    parser.add_argument("--output", type=Path, help="Output directory (default: models/portable)")
    args = parser.parse_args()
    output = args.output or args.models / "portable"
    sources = sorted(args.models.glob("*.joblib"))
    if len(sources) != 4:
        parser.error(f"Expected four reference bundles in {args.models}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        for source in sources:
            _export_bundle(source, staging)
        for artifact in sorted(staging.iterdir(), key=lambda p: p.suffix == ".json"):
            os.replace(artifact, output / artifact.name)


if __name__ == "__main__":
    main()
