import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import criar_features  # noqa: E402
from gerar_dados import gerar  # noqa: E402
from metricas import gini, ks  # noqa: E402


def test_dados_gerados():
    df = gerar(n=1000, semente=1)
    assert len(df) == 1000
    assert df["inadimplente"].isin([0, 1]).all()
    assert 0.05 < df["inadimplente"].mean() < 0.4


def test_comprometimento():
    df = criar_features(pd.DataFrame([{"valor_emprestimo": 1200, "prazo_meses": 12, "renda_mensal": 1000}]))
    assert df["parcela_mensal"][0] == 100
    assert df["comprometimento_renda"][0] == 0.1


def test_metricas_modelo_perfeito():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.2, 0.8, 0.9])
    assert ks(y, s) == 1.0
    assert gini(y, s) == 1.0
