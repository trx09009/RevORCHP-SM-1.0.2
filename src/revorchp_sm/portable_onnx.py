"""Inference adapter for the portable one-stage ORC boosted-tree model."""
from pathlib import Path

import numpy as np


class OnnxOrcRegressor:
    """Evaluate the exported double-precision regressor on the CPU."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def predict(self, X):
        """Return one row of physical regression outputs per feature row."""
        features = np.asarray(X, dtype=np.float64)
        return self.session.run(["Y"], {"X": features})[0]
