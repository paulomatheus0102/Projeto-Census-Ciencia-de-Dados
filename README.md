# Trabalho Final - Ciência de Dados
# Classificação de Renda — Census

Projeto desenvolvido para a disciplina de **Ciência de Dados**, com o objetivo de analisar uma base de dados do censo e construir modelos de classificação capazes de prever a faixa de renda anual de um indivíduo.

## Objetivo

Investigar se é possível classificar uma pessoa como tendo renda anual:

- `<=50K`
- `>50K`

a partir de características demográficas, educacionais e profissionais presentes na base `census.csv`.

## Pergunta central

> Quais padrões e relações entre atributos demográficos, educacionais e profissionais explicam a distribuição de renda na base do censo, quais insights emergem dessa análise e com que eficácia modelos de classificação conseguem prever se a renda anual de um indivíduo é superior ou inferior a US$ 50.000?

## Base de dados

Arquivo `data_base/census.csv`: 32.561 registros, 14 atributos e a variável-alvo `income`.

A base contém informações como idade, setor de trabalho, escolaridade, estado civil, ocupação, relacionamento, raça, sexo, ganhos e perdas de capital, horas trabalhadas por semana e país de origem. A classe `>50K` representa 24,1% dos registros, então a base é desbalanceada.

## Metodologia

1. **Análise exploratória** (`ead.ipynb`)
   - Dimensão, tipos e estatísticas descritivas
   - Valores desconhecidos (`?`)
   - Relação da renda com idade, escolaridade, ocupação, horas trabalhadas, capital, estado civil e sexo
   - Correlação entre as variáveis numéricas

2. **Pré-processamento** (`pre_proc.ipynb`)
   - Substituição de `?` pela categoria `Not-provided`
   - Divisão treino/teste (85% / 15%) **antes** de qualquer transformação
   - `OneHotEncoder` nas variáveis categóricas e `StandardScaler`, ajustados só no treino
   - Geração de 6 bases:

     | Base | Arquivo |
     |---|---|
     | Completa (108 atributos) | `census.pkl` |
     | Seleção por importância do Random Forest | `census_selection.pkl` |
     | PCA com 90% da variância | `census_pca.pkl` |
     | Undersampling (Tomek Links) | `census_undersampling.pkl` |
     | Undersampling + Seleção | `census_undersampling_selection.pkl` |
     | Undersampling + PCA | `census_undersampling_pca.pkl` |

3. **Modelagem** (`modelos/`)
   - Regressão Logística
   - Árvore de Decisão
   - Random Forest
   - Aprendizagem Baseada em Instâncias (KNN)
   - Naive Bayes
   - SVM
   - Redes Neurais (MLP)

   Cada modelo é avaliado nas 6 bases com hiperparâmetros padrão. Em seguida, um GridSearchCV (5 folds estratificados, otimizando o F1-macro) é feito na base completa. O Naive Bayes não tem GridSearch.

4. **Avaliação**
   - Acurácia
   - Precision, Recall e F1-score da classe `>50K`
   - F1-macro
   - Matriz de confusão

5. **Interpretação e conclusões:** estão no relatório final, [`Relatório - Ciência de Dados.pdf`](Relat%C3%B3rio%20-%20Ci%C3%AAncia%20de%20Dados.pdf).

## Estrutura do projeto

```text
Projeto-Census---Ciencia-de-Dados/
│
├── data_base/
│   ├── census.csv                         # base original
│   ├── census.pkl                         # bases geradas pelo pre_proc.ipynb
│   ├── census_selection.pkl
│   ├── census_pca.pkl
│   ├── census_undersampling.pkl
│   ├── census_undersampling_selection.pkl
│   └── census_undersampling_pca.pkl
│
├── modelos/
│   ├── utils_modelos.py                   # funções compartilhadas: treino, avaliação, GridSearch e salvamento
│   ├── decision_tree.ipynb
│   ├── knn.ipynb
│   ├── logistic_regression.ipynb
│   ├── mlp.ipynb
│   ├── naive_bayes.ipynb
│   ├── random_forest.ipynb
│   └── svm.ipynb
│
├── resultados/
│   ├── gridsearch/<modelo>.json           # grid, melhores parâmetros, F1-macro da CV e tempo
│   └── metricas/
│       ├── <modelo>.csv                   # métricas do modelo nas 6 bases + GridSearch
│       └── todos_modelos.csv              # todas as métricas, ordenadas por F1-macro
│
├── ead.ipynb
├── pre_proc.ipynb
├── Relatório - Ciência de Dados.pdf       # relatório final
├── requirements.txt
└── README.md
```

## Como executar

Requer **Python 3.12**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Execute os notebooks nesta ordem:

1. `ead.ipynb`: análise exploratória (opcional para a modelagem).
2. `pre_proc.ipynb`: gera as 6 bases em `data_base/`. **É obrigatório executá-lo antes dos modelos.**
3. Qualquer notebook em `modelos/`. Eles são independentes entre si.

Também é possível executar tudo pelo terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace ead.ipynb pre_proc.ipynb
cd modelos && jupyter nbconvert --to notebook --execute --inplace *.ipynb
```

### GridSearch salvo

Os GridSearch são as etapas mais demoradas: cerca de 20 minutos no SVM e 45 minutos no MLP. Por isso, o resultado de cada busca fica salvo em `resultados/gridsearch/<modelo>.json`. Nas execuções seguintes, o notebook lê os melhores parâmetros desse arquivo e não refaz a busca, e todos os modelos rodam em poucos minutos. Para executar uma busca de novo, use `refazer=True` na chamada de `buscar_hiperparametros(...)` ou apague o `.json` correspondente.

> Se o pré-processamento ou o grid de parâmetros mudar, apague os arquivos de `resultados/gridsearch/` para que as buscas sejam refeitas.

## Tecnologias

- Python 3.12
- Pandas e NumPy
- Matplotlib, Seaborn e Plotly
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook
