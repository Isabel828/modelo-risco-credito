"""Criação de variáveis (feature engineering) usadas pelos modelos."""
import pandas as pd

NUMERICAS = ["idade", "renda_mensal", "tempo_emprego_anos", "valor_emprestimo", "prazo_meses",
             "uso_limite_cartao", "atrasos_12m", "consultas_6m", "possui_imovel",
             "comprometimento_renda", "parcela_mensal"]
CATEGORICAS = ["tipo_emprego"]
ALVO = "inadimplente"


def criar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["parcela_mensal"] = df["valor_emprestimo"] / df["prazo_meses"]
    df["comprometimento_renda"] = df["parcela_mensal"] / df["renda_mensal"]  # quanto da renda vai para a parcela
    return df
