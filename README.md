# 💳 Modelo de Risco de Crédito

Projeto de **ciência de dados aplicada a crédito**: a partir de dados de clientes, o modelo estima a
**probabilidade de inadimplência** e gera um **score de 0 a 1000**. Compara **Regressão Logística, Árvore de Decisão
e Random Forest** com as métricas usadas no mercado (**AUC, KS e Gini**) e inclui um **simulador em Streamlit**.

> ⚠️ Os dados são **simulados** (gerados por `src/gerar_dados.py`), com relações que imitam padrões reais de crédito.
> Nenhum dado de pessoa real é usado. O mesmo código pode ser aplicado a bases públicas, como a *German Credit* (UCI).

---

## 🎯 Objetivo

Responder à pergunta central de qualquer área de crédito: **"qual a chance de este cliente não pagar?"**,
e transformar essa resposta em um **score** que ordene os clientes do menor para o maior risco.

## 🔎 Etapas do projeto

| Etapa | O que eu fiz | Arquivo |
|---|---|---|
| 1. Dados | Gerei uma base de 5.000 clientes com renda, emprego, uso do cartão, atrasos e consultas | `gerar_dados.py` |
| 2. Features | Criei a **parcela mensal** e o **comprometimento da renda** (parcela ÷ renda) | `features.py` |
| 3. Modelagem | Treinei 3 modelos com pré-processamento em *pipeline* (padronização + *one-hot encoding*) | `treinar.py` |
| 4. Validação | Usei **validação cruzada estratificada (5 folds)** e um **conjunto de teste separado (25%)** | `treinar.py` |
| 5. Métricas | Calculei **AUC, KS e Gini** | `metricas.py` |
| 6. Score | Converti a probabilidade em score (0–1000) e analisei a inadimplência por faixa | `treinar.py` |
| 7. Aplicação | Criei um simulador web para calcular o score de um cliente | `app.py` |

## 📊 Resultados

| Modelo | AUC (validação cruzada) | AUC (teste) | KS (teste) | Gini (teste) |
|---|---|---|---|---|
| **Regressão Logística** | **0,720** | **0,738** | **0,362** | **0,477** |
| Random Forest | 0,712 | 0,720 | 0,350 | 0,440 |
| Árvore de Decisão | 0,674 | 0,691 | 0,321 | 0,383 |

**A Regressão Logística teve o melhor desempenho** e também é a mais fácil de explicar, o que é importante em crédito,
porque a decisão precisa ser justificável para o cliente e para a regulação. Por isso, ela foi o modelo escolhido.

![Curva ROC](imagens/curva_roc.png)

### O score ordena bem o risco

Dividindo os clientes de teste em 5 faixas de score, a inadimplência cai de forma consistente da pior para a melhor faixa:

| Faixa | Inadimplência |
|---|---|
| E (mais risco) | 45,8% |
| D | 20,5% |
| C | 14,3% |
| B | 9,9% |
| A (menos risco) | 6,9% |

A faixa E tem **mais de 6 vezes** a inadimplência da faixa A.

![Faixas de score](imagens/faixas_score.png)

### O que mais pesa no risco

![Coeficientes](imagens/coeficientes_logistica.png)

- **Aumentam o risco:** comprometimento alto da renda, atrasos recentes, emprego informal e uso alto do limite do cartão.
- **Reduzem o risco:** mais tempo de emprego, ser servidor ou CLT, ter imóvel e mais idade.
- O efeito da renda aparece principalmente pelo **comprometimento da renda**, que já combina renda e parcela.

## 🛠️ Tecnologias

Python · pandas · NumPy · scikit-learn · Matplotlib · Streamlit · joblib · pytest

## ▶️ Como rodar

```bash
pip install -r requirements.txt
cd src
python gerar_dados.py      # cria dados/clientes_simulados.csv
python treinar.py          # treina, compara os modelos e gera os gráficos
cd ..
streamlit run src/app.py   # abre o simulador de score
```

Testes:

```bash
python -m pytest tests
```

## 📁 Estrutura

```
modelo-risco-credito/
├── src/
│   ├── gerar_dados.py   # base simulada de clientes
│   ├── features.py      # criação de variáveis
│   ├── metricas.py      # KS e Gini
│   ├── treinar.py       # treino, validação, gráficos e salvamento do modelo
│   └── app.py           # simulador de score (Streamlit)
├── dados/               # base gerada
├── imagens/             # gráficos dos resultados
├── modelos/             # modelo treinado e métricas
└── tests/
```

## 🚀 Próximos passos

- Aplicar o mesmo processo à base pública **German Credit (UCI)**
- Testar **XGBoost / LightGBM** e explicar as previsões com **SHAP**
- Analisar **safras** (inadimplência por mês de concessão) e a estabilidade do modelo ao longo do tempo
- Calibrar as probabilidades e definir uma **política de corte** (aprovar, revisar ou negar)

## 👩‍💻 Autora

**Isabel Conceição Sousa**: Engenharia da Computação (UFMA) · Especialização em Ciência de Dados e IA
[LinkedIn](https://www.linkedin.com/in/isabel-sousa-49b588197) · [GitHub](https://github.com/Isabel828)
