"""
Model Prediction Module.
The loaded artifact is a Pipeline (scaler + model), so the same preprocessing
used at training is applied automatically at inference -> no train-serve skew.
"""
import joblib
import pandas as pd
from pathlib import Path
from config import get_logger

logger = get_logger(__name__)

MODELS_DIR = Path(__file__).resolve().parent
FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def load_model(model_name):
    path = MODELS_DIR / f"{model_name}.joblib"
    if not path.exists():
        logger.error(f"Model not found: {path}")
        return None
    return joblib.load(path)


def predict(model, X_test):
    return model.predict(X_test)


def predict_proba(model, X_test):
    return model.predict_proba(X_test)


def _features_to_frame(features_dict):
    return pd.DataFrame([[features_dict[f] for f in FEATURE_ORDER]],
                        columns=FEATURE_ORDER)


def predict_diagnosis(model_name, features_dict):
    model = load_model(model_name)
    if model is None:
        return None
    X = _features_to_frame(features_dict)
    return int(model.predict(X)[0])


def predict_probability(model_name, features_dict):
    model = load_model(model_name)
    if model is None:
        return None
    X = _features_to_frame(features_dict)
    return float(model.predict_proba(X)[0][1])
