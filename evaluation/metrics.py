"""
METRICS CALCULATION:

a métrica-chave neste problema clínico é o RECALL na classe positiva (doença
presente): um falso negativo (dizer a um doente que está saudável) é o erro
mais caro. por isso seguimos o recall de perto, ao lado de accuracy, precision e F1
"""
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import cross_val_score
from config import get_logger

logger = get_logger(__name__)


def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    # as 4 métricas básicas de classificação, a partir dos acertos/erros
    # zero_division=0 evita um aviso/erro se não houver previsões positivas
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    # ROC-AUC só se passarmos as probabilidades (precisa delas, não das classes)
    if y_pred_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_pred_proba))
    return metrics


def calculate_cv_score(model, X, y, cv=5, scoring="recall"):
    """
    score em cross-validation. por defeito 'recall' (e não 'accuracy', como no breast case), pelo motivo clínico acima.
    """
    # treina/avalia o modelo em cv fatias e devolve o array com os cv scores
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return scores
