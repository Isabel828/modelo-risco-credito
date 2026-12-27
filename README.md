## Modelo de Risco de Crédito

**Previsão de inadimplência com comparação de modelos e simulador de score**

`Python 3.10+` · `scikit-learn 1.3+` · `pandas` · `matplotlib` · `Streamlit` · `3 testes automatizados aprovados`

[Instalação](#instalação-e-execução) · [Dados](#base-de-dados) · [Resultados](#resultados) · [Simulador](#simulador-de-score) · [Testes](#testes-automatizados)

<img src="imagens/simulador.png" alt="Simulador de score de crédito" width="760">

O projeto estima a probabilidade de um cliente não pagar um empréstimo. Três modelos são treinados e comparados com as métricas usadas no mercado de crédito (**AUC**, **KS** e **Gini**), com validação cruzada e conjunto de teste separado. O modelo escolhido é convertido em um **score de 0 a 1.000** e disponibilizado em um simulador interativo em Streamlit.

A base é **simulada**, com 5.000 clientes e relações entre as variáveis que imitam padrões reais de crédito. Nenhum dado pessoal é utilizado.

**Projeto autoral · Isabel Conceição Sousa**

### Sumário

- [Descrição do problema](#descrição-do-problema)
- [Objetivo do sistema](#objetivo-do-sistema)
- [Tecnologias](#tecnologias)
- [Estrutura de pastas](#estrutura-de-pastas)
- [Instalação e execução](#instalação-e-execução)
- [Base de dados](#base-de-dados)
- [Variáveis criadas](#variáveis-criadas)
- [Modelos e validação](#modelos-e-validação)
- [Métricas](#métricas)
- [Resultados](#resultados)
- [Interpretação do modelo](#interpretação-do-modelo)
- [Simulador de score](#simulador-de-score)
- [Decisões de projeto](#decisões-de-projeto)
- [Testes automatizados](#testes-automatizados)
- [Limitações e próximos passos](#limitações-e-próximos-passos)
- [Ética e privacidade](#ética-e-privacidade)

### Descrição do problema

Bancos, fintechs e varejistas precisam decidir a quem conceder crédito e em quais condições. Conceder a quem não vai pagar gera prejuízo; negar a bons pagadores significa perder clientes. A decisão precisa ser rápida, consistente e explicável, o que não é possível apenas com análise manual.

### Objetivo do sistema

- gerar uma base de clientes simulada com padrões realistas de risco;
- criar variáveis relevantes para o risco, como o comprometimento da renda;
- treinar e comparar três modelos de classificação;
- avaliar os modelos com AUC, KS e Gini, em validação cruzada e em teste;
- explicar o efeito de cada variável no risco;
- converter a probabilidade em score e faixas de risco;
- oferecer um simulador para testar perfis de clientes.

### Tecnologias

| Tecnologia | Versão / configuração |
|---|---|
| Python | 3.10 ou superior |
| scikit-learn | 1.3 ou superior: pipelines, modelos e validação cruzada |
| pandas | 2.0 ou superior |
| NumPy | 1.24 ou superior |
| matplotlib | 3.7 ou superior, para os gráficos |
| joblib | 1.3 ou superior, para salvar o modelo |
| Streamlit | 1.30 ou superior, para o simulador |
| pytest | 8.0 ou superior |

### Estrutura de pastas

```
modelo-risco-credito/
├── src/
│   ├── gerar_dados.py       # Geração da base simulada
│   ├── features.py          # Criação de variáveis
│   ├── metricas.py          # KS e Gini
│   ├── treinar.py           # Treino, comparação, gráficos e salvamento do modelo
│   └── app.py               # Simulador de score (Streamlit)
├── dados/
│   └── clientes_simulados.csv
├── imagens/                 # Curva ROC, coeficientes, faixas de score e simulador
├── modelos/                 # Modelo treinado e métricas (gerados pelo treino)
├── tests/
│   └── test_modelo.py
├── requirements.txt
└── README.md
```

### Instalação e execução

**Pré-requisitos:** Git e Python 3.10 ou superior.

1. Clonar o repositório

```bash
git clone https://github.com/Isabel828/modelo-risco-credito.git
cd modelo-risco-credito
```

2. Criar e ativar o ambiente virtual

Windows (PowerShell):

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Instalar as dependências

```bash
pip install -r requirements.txt
```

4. Gerar a base (opcional, já está no repositório) e treinar os modelos

```bash
cd src
python gerar_dados.py
python treinar.py
```

O treino imprime a tabela de métricas, salva os gráficos em `imagens/` e o modelo em `modelos/modelo_logistico.joblib`.

5. Abrir o simulador

```bash
streamlit run app.py
```

Acesse http://localhost:8501. O simulador precisa do modelo gerado no passo 4.

### Base de dados

Arquivo `dados/clientes_simulados.csv`: **5.000 clientes**, taxa de inadimplência de **19,5%**.

| Variável | Tipo | Descrição |
|---|---|---|
| `idade` | inteiro | De 18 a 69 anos |
| `renda_mensal` | decimal | Renda mensal em reais (distribuição log-normal) |
| `tempo_emprego_anos` | decimal | Tempo no emprego atual |
| `tipo_emprego` | categoria | CLT, Autônomo, Servidor ou Informal |
| `possui_imovel` | 0 ou 1 | Indica se o cliente possui imóvel |
| `valor_emprestimo` | decimal | Valor solicitado |
| `prazo_meses` | inteiro | 6, 12, 18, 24, 36 ou 48 meses |
| `uso_limite_cartao` | 0 a 1 | Percentual do limite do cartão em uso |
| `atrasos_12m` | inteiro | Atrasos de pagamento nos últimos 12 meses |
| `consultas_6m` | inteiro | Consultas de crédito nos últimos 6 meses |
| `inadimplente` | 0 ou 1 | **Variável alvo**: 1 indica que o cliente não pagou |

Na simulação, o risco aumenta com o comprometimento da renda, o uso do limite, os atrasos, as consultas recentes e o trabalho informal, e diminui com o tempo de emprego, a idade, a posse de imóvel e o vínculo como servidor. Um ruído aleatório é somado para que a relação não seja perfeita, como acontece com dados reais.

### Variáveis criadas

| Variável | Cálculo | Por que importa |
|---|---|---|
| `parcela_mensal` | valor do empréstimo ÷ prazo | Valor que o cliente pagará por mês |
| `comprometimento_renda` | parcela mensal ÷ renda mensal | Quanto da renda fica comprometida; principal indicador de capacidade de pagamento |

### Modelos e validação

| Etapa | Configuração |
|---|---|
| Divisão dos dados | 75% treino e 25% teste, estratificada pela variável alvo |
| Validação cruzada | 5 folds estratificados, apenas no conjunto de treino |
| Pré-processamento | Padronização das variáveis numéricas e one-hot encoding do tipo de emprego, dentro do pipeline |
| Regressão Logística | `max_iter=1000` |
| Árvore de Decisão | profundidade máxima 5, mínimo de 50 clientes por folha, classes balanceadas |
| Random Forest | 300 árvores, profundidade máxima 8, mínimo de 20 clientes por folha, classes balanceadas |
| Semente | 42, para resultados reproduzíveis |

### Métricas

| Métrica | O que mede | Leitura |
|---|---|---|
| AUC | Capacidade de ordenar maus pagadores acima dos bons | 0,5 é aleatório; 1,0 é perfeito |
| KS | Maior distância entre as distribuições acumuladas de bons e maus pagadores | Acima de 0,30 é considerado bom em crédito |
| Gini | 2 × AUC − 1 | Escala de 0 a 1 usada por bancos e birôs de crédito |

### Resultados

Resultados obtidos ao executar `python treinar.py`:

| Modelo | AUC validação cruzada | AUC teste | KS teste | Gini teste |
|---|---|---|---|---|
| **Regressão Logística** | **0,720** | **0,738** | **0,362** | **0,477** |
| Random Forest | 0,712 | 0,720 | 0,350 | 0,440 |
| Árvore de Decisão | 0,674 | 0,691 | 0,321 | 0,383 |

A **Regressão Logística** teve o melhor desempenho em todas as métricas e foi escolhida para o simulador. Além de ser mais precisa nesta base, ela é explicável: cada variável tem um coeficiente que mostra se aumenta ou reduz o risco, uma exigência comum em decisões de crédito.

<img src="imagens/curva_roc.png" alt="Curva ROC dos três modelos" width="520">

**Inadimplência por faixa de score** (conjunto de teste, faixas com a mesma quantidade de clientes):

| Faixa | Taxa de inadimplência |
|---|---|
| E (mais risco) | 45,8% |
| D | 20,5% |
| C | 14,3% |
| B | 9,9% |
| A (menos risco) | 6,9% |

A taxa cai de forma consistente da faixa E para a A: os clientes da faixa E têm **6,6 vezes** mais inadimplência que os da faixa A, o que mostra que o score ordena bem o risco.

<img src="imagens/faixas_score.png" alt="Inadimplência por faixa de score" width="520">

### Interpretação do modelo

Coeficientes da Regressão Logística (variáveis padronizadas):

| Variável | Coeficiente | Efeito no risco |
|---|---|---|
| comprometimento_renda | +0,69 | Aumenta (maior efeito) |
| atrasos_12m | +0,39 | Aumenta |
| tipo_emprego: Informal | +0,31 | Aumenta |
| uso_limite_cartao | +0,23 | Aumenta |
| tempo_emprego_anos | −0,26 | Reduz |
| tipo_emprego: Servidor | −0,24 | Reduz |
| idade | −0,20 | Reduz |
| possui_imovel | −0,11 | Reduz |

O modelo recuperou as relações da simulação: o comprometimento da renda e o histórico de atrasos são os fatores que mais aumentam o risco, enquanto estabilidade no emprego e idade o reduzem.

<img src="imagens/coeficientes_logistica.png" alt="Coeficientes da regressão logística" width="520">

### Simulador de score

O simulador recebe os dados de um cliente e mostra o **score** (0 a 1.000), a **probabilidade de inadimplência**, o **comprometimento da renda** e a classificação de risco.

| Probabilidade de inadimplência | Classificação |
|---|---|
| Menor que 15% | Risco baixo |
| De 15% a 35% | Risco moderado |
| A partir de 35% | Risco alto |

Exemplos calculados com o modelo treinado:

| Perfil | Score | Probabilidade | Classificação |
|---|---|---|---|
| 35 anos, CLT, renda de R$ 3.500, 5 anos de emprego, possui imóvel, R$ 8.000 em 24 meses, 30% do limite, sem atrasos | 933 | 6,7% | Risco baixo |
| 24 anos, informal, renda de R$ 1.800, 6 meses de emprego, R$ 9.000 em 12 meses, 90% do limite, 2 atrasos, 4 consultas | 179 | 82,1% | Risco alto |

### Decisões de projeto

| Decisão | Motivo |
|---|---|
| Base simulada | Permite publicar o projeto sem expor dados pessoais e controlar as relações entre as variáveis |
| Pipeline do scikit-learn | O pré-processamento é ajustado só no treino de cada fold, evitando vazamento de dados |
| Validação cruzada e teste separado | A validação cruzada escolhe o modelo; o teste confirma o desempenho em dados nunca vistos |
| AUC, KS e Gini | São as métricas usadas pelo mercado de crédito e não dependem de um ponto de corte |
| Regressão Logística sem balanceamento de classes | Mantém as probabilidades calibradas, necessárias para converter em score |
| Árvore e Random Forest com classes balanceadas | Compensa a menor quantidade de inadimplentes nesses modelos |
| Score = (1 − probabilidade) × 1.000 | Escala familiar, em que um valor maior indica menor risco |

### Testes automatizados

```bash
python -m pytest tests
```

Resultado da última execução: **3 testes, 3 aprovados, 0 falhas**.

Os testes rodam automaticamente no GitHub Actions a cada envio de código.

| Teste | O que verifica |
|---|---|
| `test_dados_gerados` | Tamanho da base, alvo binário e taxa de inadimplência entre 5% e 40% |
| `test_comprometimento` | Cálculo da parcela mensal e do comprometimento da renda |
| `test_metricas_modelo_perfeito` | KS e Gini iguais a 1 para um modelo perfeito |

### Limitações e próximos passos

**Limitações**

- Os dados são simulados; em uma base real, o desempenho e a importância das variáveis podem ser diferentes.
- Não há análise de estabilidade do modelo ao longo do tempo.
- O ponto de corte das classificações de risco é ilustrativo.

**Próximos passos**

- Testar o modelo em uma base pública real de crédito.
- Adicionar um modelo de gradient boosting (XGBoost ou LightGBM).
- Explicar previsões individuais com SHAP.
- Medir estabilidade com o PSI (Population Stability Index).
- Disponibilizar o modelo como API com FastAPI.

### Ética e privacidade

- Nenhum dado pessoal real é usado; todos os clientes são simulados.
- Variáveis sensíveis, como gênero, raça ou local de moradia, não fazem parte do modelo, para evitar discriminação.
- Em uso real, decisões de crédito devem ser explicáveis ao cliente e seguir a LGPD e as normas do Banco Central.

### Autora

Isabel Conceição Sousa · Engenharia da Computação (UFMA) · Especialização em Ciência de Dados e IA
[LinkedIn](https://www.linkedin.com/in/isabel-sousa-49b588197) · [GitHub](https://github.com/Isabel828)

### Licença

Distribuído sob a licença MIT. Veja o arquivo [LICENSE](LICENSE).
