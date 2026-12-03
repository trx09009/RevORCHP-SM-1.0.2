"""Resolve model files and cache bundles for repeated local prediction calls."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from threadpoolctl import threadpool_limits

from . import bundled_model_path


Backend = Literal["joblib", "portable"]

_MODEL_STEMS = {
    "design": "design_ann_vopt6_module",
    "hp": "hp_synthetic_year_surrogate_1mw_filtered_variants_vopt6_hp55_75_out35_45_sourcebalanced",
    "orc_one_stage": "orc_synthetic_year_surrogate_filtered_variants_vopt6",
    "orc_two_stage": "orc_synthetic_year_surrogate_filtered_variants_vopt6_two_stage",
}


def validate_backend(backend: Backend) -> None:
    """Reject an unrecognised backend, including for empty batches and OFF."""
    if backend not in ("joblib", "portable"):
        raise ValueError("backend must be 'joblib' or 'portable'")


def resolve_model_path(model: str, backend: Backend, path: str | Path | None = None) -> Path:
    """Locate the model or validate an explicit path against the selected backend."""
    validate_backend(backend)
    if model not in _MODEL_STEMS:
        raise ValueError(f"Unknown model {model!r}. Choose from {', '.join(_MODEL_STEMS)}")
    if path is not None:
        resolved = Path(path).resolve()
        if (backend == "portable") != (resolved.suffix.lower() == ".json"):
            raise ValueError("Portable model paths must point to a .json manifest and use backend='portable'")
        return resolved
    stem = _MODEL_STEMS[model]
    filename = f"portable/{stem}.json" if backend == "portable" else f"{stem}.joblib"
    return bundled_model_path(filename)


def read_bundle(path: Path):
    """Load a portable JSON manifest or a trusted joblib reference bundle."""
    if path.suffix.lower() == ".json":
        from .portable_bundle import load_portable_bundle

        return load_portable_bundle(path)

    import joblib

    return joblib.load(path)


@lru_cache(maxsize=4)
def _load(path: Path, file_state: tuple):
    return read_bundle(path)


def load_bundle(path: str | Path):
    """Load a reference or portable bundle, reusing unchanged files.

    The four-entry cache uses the resolved path, modification time and size.
    For a portable manifest, its companion NPZ and ONNX files also take part
    in the cache key. A missing primary file raises FileNotFoundError.
    The cached dictionary and fitted models are shared between callers.
    """
    resolved = Path(path).resolve()
    files = [resolved]
    if resolved.suffix.lower() == ".json":
        for suffix in (".npz", ".onnx"):
            companion = resolved.with_suffix(suffix)
            if companion.exists():
                files.append(companion)
    state = []
    for file in files:
        info = file.stat()
        state.append((file.suffix, info.st_mtime_ns, info.st_size))
    return _load(resolved, tuple(state))


def clear_bundle_cache() -> None:
    """Forget all bundles cached by :func:`load_bundle`."""
    _load.cache_clear()


def predict_model(model, inputs):
    """Call ``model.predict(inputs)`` using a single native thread.

    Parameters
    ----------
    model : object
        A fitted model with a ``predict`` method.
    inputs : array-like
        Feature array of shape ``(n_samples, n_features)``.

    Returns
    -------
    object
        Prediction returned by the estimator.
    """
    with threadpool_limits(limits=1):
        return model.predict(inputs)
