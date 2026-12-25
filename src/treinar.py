"""Treina e compara modelos de risco de crédito.

Modelos: Regressão Logística, Árvore de Decisão e Random Forest.
Avaliação: validação cruzada (5 folds) no treino + teste separado (25%),
com AUC, KS e Gini, as métricas mais usadas em crédito.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALVO, CATEGORICAS, NUMERICAS, criar_features
from metricas import gini, ks

RAIZ = Path(__file__).resolve().parents[1]
SEMENTE = 42


def montar_modelos() -> dict:
    preproc = ColumnTransformer([
        ("num", StandardScaler(), NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    ])
    return {
        "Regressão Logística": Pipeline([("prep", preproc),
                                          ("modelo", LogisticRegression(max_iter=1000))]),
        "Árvore de Decisão": Pipeline([("prep", preproc),
                                        ("modelo", DecisionTreeClassifier(max_depth=5, min_samples_leaf=50,
                                                                          class_weight="balanced", random_state=SEMENTE))]),
        "Random Forest": Pipeline([("prep", preproc),
                                    ("modelo", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=20,
                                                                      class_weight="balanced", random_state=SEMENTE,
                                                                      n_jobs=-1))]),
    }


def main():
    df = criar_features(pd.read_csv(RAIZ / "dados" / "clientes_simulados.csv"))
    X, y = df[NUMERICAS + CATEGORICAS], df[ALVO]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    resultados, modelos = {}, montar_modelos()
    plt.figure(figsize=(7, 6))

    for nome, pipe in modelos.items():
        auc_cv = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        resultados[nome] = {
            "AUC validação cruzada": round(auc_cv.mean(), 3),
            "AUC teste": round(roc_auc_score(y_te, p), 3),
            "KS teste": round(ks(y_te, p), 3),
            "Gini teste": round(gini(y_te, p), 3),
        }
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, label=f"{nome} (AUC {resultados[nome]['AUC teste']:.3f})")

    plt.plot([0, 1], [0, 1], "--", color="gray", label="Aleatório")
    plt.xlabel("Taxa de falsos positivos"); plt.ylabel("Taxa de verdadeiros positivos")
    plt.title("Curva ROC no conjunto de teste"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(RAIZ / "imagens" / "curva_roc.png", dpi=120); plt.close()

    tabela = pd.DataFrame(resultados).T
    print(tabela.to_string())
    (RAIZ / "modelos" / "resultados.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2))

    # Coeficientes da regressão logística: mostram o efeito de cada variável no risco
    log = modelos["Regressão Logística"]
    nomes = log.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(log.named_steps["modelo"].coef_[0], index=[n.split("__")[1] for n in nomes]).sort_values()
    plt.figure(figsize=(7, 6))
    coef.plot.barh(color=["#2e7d32" if c < 0 else "#c62828" for c in coef])
    plt.axvline(0, color="black", lw=0.8)
    plt.title("Regressão Logística: efeito de cada variável\n(vermelho aumenta o risco, verde reduz)")
    plt.xlabel("Coeficiente (variáveis padronizadas)"); plt.tight_layout()
    plt.savefig(RAIZ / "imagens" / "coeficientes_logistica.png", dpi=120); plt.close()

    # Faixas de score: taxa de inadimplência por faixa (o modelo ordena bem o risco?)
    p_log = log.predict_proba(X_te)[:, 1]
    score = ((1 - p_log) * 1000).round()
    faixas = pd.qcut(score, 5, labels=["E (mais risco)", "D", "C", "B", "A (menos risco)"])
    taxa = pd.Series(y_te.values).groupby(faixas, observed=True).mean()
    plt.figure(figsize=(7, 4.5))
    taxa.plot.bar(color="#1565c0")
    plt.ylabel("Taxa de inadimplência"); plt.title("Inadimplência por faixa de score (teste)")
    plt.xticks(rotation=0); plt.gca().yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    plt.tight_layout(); plt.savefig(RAIZ / "imagens" / "faixas_score.png", dpi=120); plt.close()
    print("\nInadimplência por faixa de score:\n" + taxa.map("{:.1%}".format).to_string())

    joblib.dump(log, RAIZ / "modelos" / "modelo_logistico.joblib")
    print("\nModelo salvo em modelos/modelo_logistico.joblib")


if __name__ == "__main__":
    main()
