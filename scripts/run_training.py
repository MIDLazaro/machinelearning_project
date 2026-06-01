"""
treinar um modelo e ver as suas metricas
python scripts/run_training.py --model-type logistic
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from sklearn.model_selection import train_test_split
from models.train import (train_logistic_regression, train_xgboost,
                          train_random_forest, train_svm, save_model)
from evaluation.metrics import calculate_metrics

# mapping -> função de treino, para escolher pelo argumento --model-type {model_type_name}
TRAINERS = {"logistic": train_logistic_regression, "xgboost": train_xgboost,
            "random_forest": train_random_forest, "svm": train_svm}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data/processed/clean_data.csv")
    ap.add_argument("--model-type", default="logistic", choices=list(TRAINERS))
    ap.add_argument("--params", default="{}")   # hiperparâmetros em JSON, opcional
    args = ap.parse_args()
    df = pd.read_csv(args.data_path)
    X, y = df.drop("target", axis=1), df["target"]
    # mesmo split do notebook: 80/20, estratificado, seed fixa
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = TRAINERS[args.model_type](Xtr, ytr, json.loads(args.params))
    metrics = calculate_metrics(yte, model.predict(Xte), model.predict_proba(Xte)[:, 1])
    print(f"{args.model_type} metrics:", {k: round(v, 3) for k, v in metrics.items()})
    save_model(model, args.model_type)   # grava o modelo treinado
