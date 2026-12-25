## Modelo de Risco de Crédito

Projeto de ciência de dados aplicada a crédito. O modelo estima a probabilidade de inadimplência de um cliente e
gera um score de 0 a 1000. Foram comparados Regressão Logística, Árvore de Decisão e Random Forest com as métricas
usadas no mercado (AUC, KS e Gini). O projeto inclui um simulador de score em Streamlit.

**Sobre os dados:** a base é simulada (`src/gerar_dados.py`), com relações que reproduzem padrões típicos de crédito.
Nenhum dado pessoal real é utilizado. O mesmo pipeline pode ser aplicado a bases públicas, como a *German Credit* (UCI).

### Objetivo

Responder à pergunta central de uma área de crédito: qual a probabilidade de um cliente não pagar? E converter
essa estimativa em um score que ordene os clientes do menor para o maior risco.

### Metodologia

| Etapa | Descrição | Arquivo |
|---|---|---|
| Dados | Base com 5.000 clientes: renda, emprego, uso do cartão, atrasos e consultas | `gerar_dados.py` |
| Variáveis | Criação de parcela mensal e comprometimento da renda (parcela ÷ renda) | `features.py` |
| Modelagem | Três modelos em pipeline, com padronização e *one-hot encoding* | `treinar.py` |
| Validação | Validação cruzada estratificada (5 folds) e conjunto de teste separado (25%) | `treinar.py` |
| Métricas | AUC, KS e Gini | `metricas.py` |
| Score | Conversão da probabilidade em score (0–1000) e análise por faixa | `treinar.py` |
| Aplicação | Simulador web do score | `app.py` |

### Resultados

| Modelo | AUC (validação cruzada) | AUC (teste) | KS (teste) | Gini (teste) |
|---|---|---|---|---|
| **Regressão Logística** | **0,720** | **0,738** | **0,362** | **0,477** |
| Random Forest | 0,712 | 0,720 | 0,350 | 0,440 |
| Árvore de Decisão | 0,674 | 0,691 | 0,321 | 0,383 |

A Regressão Logística apresentou o melhor desempenho e é também a mais interpretável, característica relevante
em crédito, em que as decisões precisam ser justificáveis. Por isso, foi o modelo selecionado.

<img src="imagens/curva_roc.png" alt="Curva ROC" width="520">

#### Ordenação do risco

Com os clientes de teste divididos em cinco faixas de score, a inadimplência diminui de forma consistente:

| Faixa | Inadimplência |
|---|---|
| E (maior risco) | 45,8% |
| D | 20,5% |
| C | 14,3% |
| B | 9,9% |
| A (menor risco) | 6,9% |

A faixa E apresenta inadimplência mais de seis vezes maior que a faixa A.

<img src="imagens/faixas_score.png" alt="Inadimplência por faixa de score" width="520">

#### Variáveis mais relevantes

<img src="imagens/coeficientes_logistica.png" alt="Coeficientes da regressão logística" width="520">

- Aumentam o risco: comprometimento elevado da renda, atrasos recentes, vínculo informal e uso alto do limite do cartão.
- Reduzem o risco: maior tempo de emprego, vínculo de servidor ou CLT, posse de imóvel e maior idade.
- O efeito da renda é capturado principalmente pelo comprometimento da renda, que combina renda e parcela.

### Tecnologias

Python · pandas · NumPy · scikit-learn · Matplotlib · Streamlit · joblib · pytest

### Execução

```bash
pip install -r requirements.txt
cd src
python gerar_dados.py      # gera dados/clientes_simulados.csv
python treinar.py          # treina e compara os modelos e gera os gráficos
cd ..
streamlit run src/app.py   # simulador de score
```

Testes:

```bash
python -m pytest tests
```

### Estrutura

```
modelo-risco-credito/
├── src/
│   ├── gerar_dados.py   # base simulada
│   ├── features.py      # criação de variáveis
│   ├── metricas.py      # KS e Gini
│   ├── treinar.py       # treino, validação, gráficos e persistência do modelo
│   └── app.py           # simulador de score (Streamlit)
├── dados/
├── imagens/
├── modelos/
└── tests/
```

### Evoluções previstas

- Aplicação do pipeline à base pública German Credit (UCI)
- Testes com XGBoost/LightGBM e interpretação com SHAP
- Análise de safras e estabilidade do modelo ao longo do tempo
- Calibração das probabilidades e definição de política de corte (aprovar, revisar ou negar)

### Autora

Isabel Conceição Sousa · Engenharia da Computação (UFMA) · Especialização em Ciência de Dados e IA
[LinkedIn](https://www.linkedin.com/in/isabel-sousa-49b588197) · [GitHub](https://github.com/Isabel828)
