"""Gera uma base SIMULADA de clientes de crédito (nenhum dado real).

As relações entre as variáveis imitam padrões comuns em crédito:
renda maior e mais tempo de emprego reduzem o risco; atrasos anteriores,
uso alto do limite e muitas consultas recentes aumentam o risco.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def gerar(n: int = 5000, semente: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(semente)

    idade = rng.integers(18, 70, n)
    renda = np.round(rng.lognormal(mean=8.0, sigma=0.55, size=n), 2)          # renda mensal (R$)
    tempo_emprego = np.clip(rng.exponential(4, n), 0, idade - 17).round(1)     # anos
    valor_emprestimo = np.round(renda * rng.uniform(0.5, 6, n), 2)
    prazo_meses = rng.choice([6, 12, 18, 24, 36, 48], n)
    uso_limite = np.clip(rng.beta(2, 3, n), 0, 1).round(3)                     # % do limite do cartão usado
    atrasos_12m = rng.poisson(0.4, n)
    consultas_6m = rng.poisson(1.2, n)
    possui_imovel = rng.binomial(1, 0.35, n)
    tipo_emprego = rng.choice(["CLT", "Autônomo", "Servidor", "Informal"], n, p=[0.45, 0.25, 0.10, 0.20])

    comprometimento = (valor_emprestimo / prazo_meses) / renda               # parcela / renda

    # Probabilidade "verdadeira" de inadimplência (logit)
    logit = (
        -3.0
        + 2.8 * comprometimento
        + 1.6 * uso_limite
        + 0.65 * atrasos_12m
        + 0.18 * consultas_6m
        - 0.06 * tempo_emprego
        - 0.35 * possui_imovel
        - 0.012 * (idade - 18)
        + np.select([tipo_emprego == "Informal", tipo_emprego == "Autônomo", tipo_emprego == "Servidor"],
                    [0.6, 0.25, -0.5], 0)
        + rng.normal(0, 0.5, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    inadimplente = rng.binomial(1, prob)

    return pd.DataFrame({
        "idade": idade, "renda_mensal": renda, "tempo_emprego_anos": tempo_emprego,
        "tipo_emprego": tipo_emprego, "possui_imovel": possui_imovel,
        "valor_emprestimo": valor_emprestimo, "prazo_meses": prazo_meses,
        "uso_limite_cartao": uso_limite, "atrasos_12m": atrasos_12m,
        "consultas_6m": consultas_6m, "inadimplente": inadimplente,
    })


if __name__ == "__main__":
    df = gerar()
    destino = Path(__file__).resolve().parents[1] / "dados" / "clientes_simulados.csv"
    df.to_csv(destino, index=False)
    print(f"{len(df)} clientes simulados salvos em {destino}")
    print(f"Taxa de inadimplência: {df.inadimplente.mean():.1%}")
