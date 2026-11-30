from pathlib import Path

import joblib
import pandas as pd


MODEL_FILES = {
    "stress": "stress_level_model.pkl",
    "sleep": "sleep_quality_model.pkl",
    "academic": "academic_score_model.pkl",
}


def load_models(model_dir: Path):
    models = {}
    for name, filename in MODEL_FILES.items():
        path = model_dir / filename
        if path.exists():
            models[name] = joblib.load(path)
    return models


def load_dataset(path: Path):
    return pd.read_csv(path)


def predict_outcomes(models, input_values):
    predictions = {}
    for name in ("stress", "sleep", "academic"):
        if name not in models:
            continue
        bundle = models[name]
        model_input = pd.DataFrame([
            {feature: input_values.get(feature) for feature in bundle["features"]}
        ])
        predictions[name] = bundle["pipeline"].predict(model_input)[0]
    return predictions
