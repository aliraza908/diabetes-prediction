"""Inference helpers shared by the web app and any batch/CLI use."""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from .config import FEATURE_META, FEATURES, MODEL_PATH


class ModelNotTrained(RuntimeError):
    """Raised when the serialised pipeline is missing."""


@lru_cache(maxsize=1)
def load_bundle(path=MODEL_PATH) -> dict:
    """Load the trained pipeline once and reuse it across requests."""
    if not path.exists():
        raise ModelNotTrained(
            f"No model at {path}. Train one first with: python -m src.train"
        )
    return joblib.load(path)


def validate(raw: dict) -> dict:
    """Coerce raw form/JSON values into floats and range-check them.

    Returns the cleaned feature dict. Raises ``ValueError`` with a message that is
    safe to show the user.
    """
    cleaned = {}
    for name in FEATURES:
        label, unit, low, high = FEATURE_META[name]
        if raw.get(name) in (None, ""):
            raise ValueError(f"{label} is required.")
        try:
            value = float(raw[name])
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number.") from None
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high} {unit}.")
        cleaned[name] = value
    return cleaned


def predict(raw: dict) -> dict:
    """Score one patient record.

    ``raw`` maps feature names to strings or numbers. The returned dict carries the
    label, the calibrated probability and the threshold used, so callers can show
    the user *why* a record was flagged rather than just a yes/no.
    """
    bundle = load_bundle()
    features = validate(raw)

    row = pd.DataFrame([features], columns=bundle["features"])
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    threshold = bundle["threshold"]
    is_positive = probability >= threshold

    return {
        "label": "Diabetic" if is_positive else "Not diabetic",
        "positive": is_positive,
        "probability": round(probability, 4),
        "threshold": round(threshold, 3),
        "model": bundle["model_name"],
    }
