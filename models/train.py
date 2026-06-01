"""
MODEL TRINNING:

design (importante): cada modelo é embrulhado numa pipeline do sklearn com um StandardScaler 
como primeiro passo. as arvores (RF, XGBoost) não precisam de escalamento, 
mas embrulhar tudo da mesma forma dá-me:
  1. um só artefacto por modelo (scaler + modelo juntos)
  2. exatamente o mesmo pré-processamento no treino e na inferência
  3. em cross-validation, o scaler é re-ajustado só no treino de cada fold
     -> é isto que evita o data leakage
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
import joblib
from pathlib import Path

from config import RANDOM_SEED, get_logger

logger = get_logger(__name__)

# os modelos são guardados na própria pasta models/
MODELS_DIR = Path(__file__).resolve().parent


def _wrap(estimator):
    """embrulha um modelo numa pipeline scaler+modelo"""  #ver docstring do módulo
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def train_logistic_regression(X_train, y_train, params=None):
    params = params or {}                       # se não vierem params, dict vazio
    # max_iter alto para garantir convergência; seed fixa para reprodutibilidade
    est = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, **params)
    pipe = _wrap(est)                           # mete o scaler à frente
    pipe.fit(X_train, y_train)                  # treina (scaler + modelo de uma vez)
    logger.info("Trained logistic regression")
    return pipe


def train_xgboost(X_train, y_train, params=None):
    params = params or {}
    # eval_metric='logloss' evita um aviso; o resto fica nos defaults do XGBoost
    est = XGBClassifier(eval_metric="logloss", random_state=RANDOM_SEED, **params)
    pipe = _wrap(est)
    pipe.fit(X_train, y_train)
    logger.info("Trained XGBoost")
    return pipe


def train_random_forest(X_train, y_train, params=None):
    params = params or {}
    est = RandomForestClassifier(random_state=RANDOM_SEED, **params)
    pipe = _wrap(est)
    pipe.fit(X_train, y_train)
    logger.info("Trained random forest")
    return pipe


def train_svm(X_train, y_train, params=None):
    params = params or {}
    # probability=True para o SVM conseguir devolver probabilidades 
    # é preciso para o ROC-AUC
    # por defeito o SVC só dá a classe
    est = SVC(probability=True, random_state=RANDOM_SEED, **params)
    pipe = _wrap(est)
    pipe.fit(X_train, y_train)
    logger.info("Trained SVM")
    return pipe


def train_all(X_train, y_train, params_dict=None):
    """treina os 4 modelos de uma vez e devolve um dict {nome: pipeline}"""
    params_dict = params_dict or {}
    trainers = {
        "logistic": train_logistic_regression,
        "random_forest": train_random_forest,
        "xgboost": train_xgboost,
        "svm": train_svm,
    }
    # params_dict.get(name, {}) -> usa os params daquele modelo, ou nenhum
    return {
        name: fn(X_train, y_train, params_dict.get(name, {}))
        for name, fn in trainers.items()
    }


def save_model(model, name):
    # grava a pipeline inteira (scaler + modelo) num ficheiro .joblib.
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(model, path)
    logger.info(f"Saved model to {path}")
    return path
