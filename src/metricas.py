"""Métricas usadas no mercado de crédito."""
import numpy as np
from sklearn.metrics import roc_auc_score


def ks(y_true, y_score) -> float:
    """Estatística KS: maior distância entre as distribuições de bons e maus pagadores."""
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    ordem = np.argsort(y_score)
    y = y_true[ordem]
    acum_maus = np.cumsum(y) / y.sum()
    acum_bons = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(acum_maus - acum_bons)))


def gini(y_true, y_score) -> float:
    """Gini = 2 * AUC - 1."""
    return float(2 * roc_auc_score(y_true, y_score) - 1)
