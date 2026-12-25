"""Simulador de score de crédito.  Rodar:  streamlit run src/app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import CATEGORICAS, NUMERICAS, criar_features

RAIZ = Path(__file__).resolve().parents[1]
modelo = joblib.load(RAIZ / "modelos" / "modelo_logistico.joblib")

st.set_page_config(page_title="Simulador de Score de Crédito", page_icon=":bar_chart:")
st.title("Simulador de Score de Crédito")
st.caption("Modelo de regressão logística treinado com dados simulados. Projeto de estudo.")

c1, c2 = st.columns(2)
idade = c1.slider("Idade", 18, 70, 30)
renda = c1.number_input("Renda mensal (R$)", 500.0, 50000.0, 3000.0, step=100.0)
tempo = c1.slider("Tempo de emprego (anos)", 0.0, 40.0, 3.0, step=0.5)
tipo = c1.selectbox("Tipo de emprego", ["CLT", "Autônomo", "Servidor", "Informal"])
imovel = c1.checkbox("Possui imóvel")
valor = c2.number_input("Valor do empréstimo (R$)", 500.0, 200000.0, 8000.0, step=500.0)
prazo = c2.selectbox("Prazo (meses)", [6, 12, 18, 24, 36, 48], index=3)
uso = c2.slider("Uso do limite do cartão (%)", 0, 100, 40) / 100
atrasos = c2.number_input("Atrasos nos últimos 12 meses", 0, 20, 0)
consultas = c2.number_input("Consultas de crédito nos últimos 6 meses", 0, 20, 1)

cliente = criar_features(pd.DataFrame([{
    "idade": idade, "renda_mensal": renda, "tempo_emprego_anos": tempo, "tipo_emprego": tipo,
    "possui_imovel": int(imovel), "valor_emprestimo": valor, "prazo_meses": prazo,
    "uso_limite_cartao": uso, "atrasos_12m": atrasos, "consultas_6m": consultas,
}]))
prob = modelo.predict_proba(cliente[NUMERICAS + CATEGORICAS])[0, 1]
score = int(round((1 - prob) * 1000))

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Score", f"{score} / 1000")
m2.metric("Probabilidade de inadimplência", f"{prob:.1%}")
m3.metric("Comprometimento da renda", f"{cliente['comprometimento_renda'][0]:.0%}")
if prob < 0.15:
    st.success("Risco baixo")
elif prob < 0.35:
    st.warning("Risco moderado")
else:
    st.error("Risco alto")
