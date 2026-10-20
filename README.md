# Trabalho Final - Ciência de Dados
# Classificação de Renda — Census

Projeto desenvolvido para a disciplina de **Ciência de Dados**, com o objetivo de analisar uma base de dados do censo e construir modelos de classificação capazes de prever a faixa de renda anual de um indivíduo.

## Objetivo

Investigar se é possível classificar uma pessoa como tendo renda anual:

* `<=50K`
* `>50K`

a partir de características demográficas, educacionais e profissionais presentes na base `census.csv`.

## Pergunta central

> É possível classificar se a renda anual de um indivíduo é superior ou inferior a US$ 50.000 utilizando os atributos disponíveis na base?

## Base de dados

Arquivo utilizado:

```text
census.csv
```

A base contém informações como:

* Idade
* Escolaridade
* Ocupação
* Estado civil
* Sexo
* Raça
* Horas trabalhadas por semana
* Ganhos de capital
* Perdas de capital
* País de origem
* Faixa de renda

A variável `income` será utilizada como **variável-alvo**.

## Metodologia

O projeto será desenvolvido nas seguintes etapas:

1. **Conhecimento da base**

   * Carregamento dos dados
   * Dimensão da base
   * Tipos das variáveis
   * Valores ausentes/desconhecidos
   * Estatísticas descritivas

2. **Análise exploratória**

   * Distribuição das classes de renda
   * Relação entre renda e idade
   * Relação entre renda e escolaridade
   * Relação entre renda e ocupação
   * Relação entre renda e horas trabalhadas
   * Análise de outras variáveis relevantes

3. **Pré-processamento**

   * Tratamento dos valores desconhecidos
   * Transformação das variáveis categóricas
   * Seleção/preparação dos atributos
   * Separação entre dados de treinamento e teste

4. **Modelagem**

   * Regressão Logística
   * Árvore de Decisão
   * Random Forest
   * Apredizagem Baseada em Instâncias (KNN)
   * Naive Bayes
   * SVM
   * Redes Neurais (MLP)

5. **Avaliação**

   * Accuracy
   * Precision
   * Recall
   * F1-score
   * Matriz de confusão

6. **Interpretação**

   * Comparação dos modelos
   * Identificação dos atributos mais relevantes
   * Análise dos principais erros de classificação

7. **Conclusão**

   * Principais resultados
   * Limitações
   * Possíveis trabalhos futuros

## Estrutura do projeto

```text
census-income-classification/
│
├── base de dados/
|   ├── census.csv
|   └── census.pkl
|
├── modelos/
|   ├── decision_tree.ipynb
|   ├── knn.ipynb
|   ├── logistic_regression.ipynb
|   ├── mlp.ipynb
|   ├── naive_bayes.ipynb
|   ├── random_forest.ipynb
|   └── svm.ipynb
|
├── resultados/
|   ├── graficos/
|   └── modelos/
|
├── ead.ipynb
├── modelos.ipynb
├── pre_proc.ipynb
├── README.md
└── Relatorio.md
```

## Tecnologias

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook
