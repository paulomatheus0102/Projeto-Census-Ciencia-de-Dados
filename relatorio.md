# Relatório — Classificação de Renda (Census)

Objetivo: prever se a renda anual de um indivíduo é `<=50K` ou `>50K` a partir de atributos demográficos, educacionais e profissionais da base `census.csv` (32.561 registros, 14 atributos + alvo).

---

## 1. Análise Exploratória (`ead1.ipynb`)

**Qualidade dos dados**
- Não há valores nulos, mas há valores desconhecidos codificados como `" ?"` em `workclass` (1.836), `occupation` (1.843) e `native-country` (583). Eles foram substituídos por `Not-provided` na EAD.
- `capital-gain` e `capital-loos` são muito assimétricos: a mediana é 0 e o máximo de ganho chega a 99.999.
- `final-weight` é um peso amostral do censo, sem relação direta com a renda (correlação próxima de 0 com as demais variáveis).

**Distribuição do alvo:** a base é **desbalanceada**, com 75,9% `<=50K` (24.720) e 24,1% `>50K` (7.841). Um classificador que sempre responde `<=50K` já acerta cerca de 76%. Por isso a acurácia sozinha engana, e precision, recall e F1 da classe `>50K` importam mais.

**Principais achados**

| Variável | Observação |
|---|---|
| Idade | Média de 36,8 anos (`<=50K`) contra 44,3 (`>50K`). Pessoas com renda alta são mais velhas. |
| Escolaridade (`education-num`) | A proporção de `>50K` cresce de forma monotônica com o nível de estudo. É um dos atributos mais discriminantes. |
| Ocupação | `Exec-managerial` (48,4%) e `Prof-specialty` (44,9%) concentram renda alta. `Priv-house-serv` (0,7%) e `Other-service` (4,2%) ficam no extremo oposto. |
| Horas/semana | Média de 38,8 h contra 45,5 h. A mediana é 40 h nas duas classes, então a diferença está na cauda superior. |
| Ganho/perda de capital | 21,4% do grupo `>50K` têm ganho de capital, contra 4,2% do grupo `<=50K`. Para perdas, 9,9% contra 3,0%. São indicadores fortes, mas raros. |
| Estado civil / relacionamento | `Married-civ-spouse` tem 44,7% de `>50K`. `Never-married` tem só 4,6%. `Husband`/`Wife` ficam em torno de 45%. |
| Sexo | 30,6% dos homens e 10,9% das mulheres estão em `>50K`. |

---

## 2. Pré-processamento (`pre_proc1.ipynb`)

Etapas comuns:
1. `LabelEncoder` no alvo (`<=50K` vira 0, `>50K` vira 1).
2. `OneHotEncoder` nas 8 variáveis categóricas, o que gera **108 colunas**.
3. Divisão treino/teste de **85% / 15%** (`random_state=0`): 27.676 registros de treino e 4.885 de teste. O teste tem 3.693 registros da classe 0 e 1.192 da classe 1.
4. `StandardScaler` ajustado só no treino.

Seis bases foram geradas:

| Base | Descrição |
|---|---|
| `census.pkl` | Base completa (108 atributos) |
| `census_selection.pkl` | Remove `education-num` (107 atributos) |
| `census_pca.pkl` | PCA com 6 componentes |
| `census_undersampling.pkl` | Tomek Links (classe majoritária) aplicado ao treino |
| `census_undersampling_selection.pkl` | Tomek Links + seleção |
| `census_undersampling_pca.pkl` | Tomek Links + PCA (6 componentes) |

**Observações críticas**
- **Seleção de atributos:** remover `education-num` tira só uma coluna que repete a informação de `education` (já codificada em one-hot). Por isso os resultados com e sem seleção são praticamente iguais em todos os modelos. Não houve uma seleção baseada em importância ou estatística.
- **PCA:** os 6 componentes explicam apenas **15,6% da variância**. A perda de informação é grande, e por isso quase todos os modelos pioram com PCA.
- **Tomek Links:** não balanceia a base de fato. Ele removeu 1.438 exemplos da classe majoritária (de 21.027 para 19.589), e a classe minoritária passou de 24,0% para 25,3% do treino. Mesmo assim, a limpeza da fronteira entre as classes aumentou o recall da classe `>50K` na maioria dos modelos.
- A substituição de `" ?"` por `Not-provided` é desfeita porque o CSV é recarregado logo depois. Na prática, `" ?"` continua como uma categoria própria, com efeito equivalente.
- Em `census.pkl` e `census_selection.pkl`, o one-hot é ajustado antes da divisão. O vazamento é mínimo (só o vocabulário das categorias). Nas demais bases, o ajuste já é feito só no treino.
- Em `census_selection.pkl`, o alvo não passa pelo `LabelEncoder` e fica como string (`" <=50K"`, `" >50K"`). Isso não altera as métricas.

---

## 3. Métricas utilizadas

- **Acurácia:** proporção total de acertos. É inflada pelo desbalanceamento (a referência trivial é cerca de 75,6% no teste).
- **Precision (`>50K`):** das pessoas que o modelo classificou como `>50K`, quantas realmente são.
- **Recall (`>50K`):** das pessoas que realmente são `>50K`, quantas o modelo encontrou. É a métrica mais sensível ao desbalanceamento.
- **F1-score:** média harmônica entre precision e recall. O **F1-macro** (média do F1 das duas classes) foi usado como `scoring` no GridSearch e é a métrica mais justa para comparar os modelos.
- **Matriz de confusão:** gerada com o Yellowbrick. Mostra a distribuição de VP, VN, FP e FN.
- **GridSearchCV:** validação cruzada com 5 folds (`StratifiedKFold` em LR, DT e KNN) otimizando F1-macro. Foi aplicado **somente na base completa**.

---

## 4. Resultados por modelo

Legenda: **Acc** = acurácia; **P1/R1/F1₁** = precision, recall e F1 da classe `>50K`; **F1-m** = F1-macro.

### 4.1 Regressão Logística

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 |
| GridSearch (C=1, saga, tol=1e-4) | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 |
| Seleção | 0,8495 | 0,73 | 0,61 | 0,66 | 0,78 |
| PCA | 0,8176 | 0,67 | 0,50 | 0,57 | 0,73 |
| Undersampling | 0,8438 | 0,68 | 0,67 | 0,68 | 0,79 |
| Under + Seleção | 0,8440 | 0,69 | 0,67 | 0,68 | 0,79 |
| Under + PCA | 0,8098 | 0,62 | 0,55 | 0,59 | 0,73 |

Modelo linear, estável e forte. O GridSearch (F1-macro de 0,783 na validação cruzada) não mudou nada: os parâmetros padrão já estavam praticamente no ótimo. Com undersampling, a acurácia cai 0,6 p.p., mas o recall de `>50K` sobe de 0,61 para 0,67. É um bom compromisso.

### 4.2 Árvore de Decisão

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (entropy) | 0,8111 | 0,61 | 0,62 | 0,61 | 0,74 |
| **GridSearch** (gini, min_samples_leaf=10) | **0,8430** | 0,71 | 0,61 | 0,65 | 0,78 |
| Seleção | 0,8100 | 0,61 | 0,61 | 0,61 | 0,74 |
| PCA | 0,7785 | 0,55 | 0,55 | 0,55 | 0,70 |
| Undersampling | 0,8080 | 0,60 | 0,65 | 0,62 | 0,75 |
| Under + Seleção | 0,8068 | 0,60 | 0,65 | 0,62 | 0,75 |
| Under + PCA | 0,7758 | 0,54 | 0,60 | 0,57 | 0,71 |

A árvore sem restrições sofre **overfitting**. O GridSearch trouxe o maior ganho entre todos os modelos (+3,2 p.p. de acurácia) ao exigir no mínimo 10 amostras por folha, o que funciona como uma poda. As variações de base foram testadas só com a árvore padrão, sem os hiperparâmetros otimizados. Por isso ficam abaixo da versão ajustada.

### 4.3 Random Forest

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (100 árvores, entropy) | 0,8510 | 0,73 | 0,62 | 0,67 | 0,79 |
| **GridSearch** (entropy, n=100, min_samples_split=10) | **0,8565** | **0,75** | 0,62 | **0,68** | **0,79** |
| Seleção | 0,8497 | 0,73 | 0,61 | 0,67 | 0,78 |
| PCA | 0,8209 | 0,66 | 0,55 | 0,60 | 0,74 |
| Undersampling | 0,8465 | 0,69 | **0,68** | **0,68** | **0,79** |
| Under + Seleção | 0,8477 | 0,69 | **0,68** | **0,68** | **0,79** |
| Under + PCA | 0,8213 | 0,63 | 0,63 | 0,63 | 0,76 |

**Melhor modelo do projeto**, com a maior acurácia (85,65%) e o maior F1-macro na validação cruzada (0,802). O ensemble corrige o overfitting da árvore isolada. Com undersampling, o recall de `>50K` sobe para 0,68 e a acurácia continua acima de 84,6%, o que deixa as duas classes mais equilibradas.

### 4.4 KNN

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (k=10) | 0,8287 | 0,70 | 0,51 | 0,59 | 0,74 |
| GridSearch (k=20, Manhattan, peso por distância) | 0,8299 | 0,68 | 0,57 | 0,62 | 0,76 |
| Seleção | 0,8280 | 0,70 | 0,51 | 0,59 | 0,74 |
| PCA | 0,8260 | 0,69 | 0,52 | 0,59 | 0,74 |
| Undersampling | 0,8285 | 0,67 | 0,60 | 0,63 | 0,76 |
| Under + Seleção | 0,8282 | 0,67 | 0,59 | 0,63 | 0,76 |
| Under + PCA | 0,8260 | 0,65 | 0,61 | 0,63 | 0,76 |

O KNN tem o recall mais baixo entre os modelos competitivos: com k=10, ele encontra só metade das pessoas `>50K`. Isso acontece porque os vizinhos tendem a ser da classe majoritária. O GridSearch (F1-macro de 0,755 na validação cruzada, o menor entre os ajustados) e o undersampling elevam o recall para cerca de 0,60. O KNN é o modelo menos afetado pelo PCA: com 108 dimensões one-hot, a distância euclidiana já perde poder discriminativo, então reduzir a dimensionalidade quase não prejudica.

### 4.5 Naive Bayes (Gaussiano)

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa | 0,4757 | 0,31 | 0,97 | 0,47 | 0,48 |
| Seleção | 0,4747 | 0,31 | 0,97 | 0,47 | 0,47 |
| **PCA** | **0,7707** | 0,52 | 0,68 | 0,59 | 0,72 |
| Undersampling | 0,4766 | 0,31 | 0,97 | 0,48 | 0,48 |
| Under + Seleção | 0,4755 | 0,31 | 0,97 | 0,47 | 0,48 |
| Under + PCA | 0,7664 | 0,52 | 0,71 | 0,60 | 0,72 |

É o pior modelo. Na base com one-hot, ele classifica quase todos como `>50K` (recall de 0,97 e precision de 0,31) e fica **abaixo do classificador trivial**. A causa é que o `GaussianNB` supõe atributos contínuos, normais e independentes, e as 100+ colunas binárias padronizadas violam essas três suposições. Com PCA, os componentes são contínuos e não correlacionados, e o desempenho sobe para cerca de 77%. Mesmo assim, fica abaixo dos demais modelos. Não houve GridSearch para este modelo. Um `CategoricalNB` ou `BernoulliNB` sobre os atributos categóricos seria mais adequado.

### 4.6 SVM

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (linear) | 0,8508 | 0,75 | 0,58 | 0,66 | 0,78 |
| GridSearch (linear, C=10) | 0,8512 | 0,75 | 0,59 | 0,66 | 0,78 |
| Seleção | 0,8510 | 0,75 | 0,58 | 0,66 | 0,78 |
| PCA | 0,8147 | 0,68 | 0,46 | 0,55 | 0,72 |
| Undersampling | 0,8438 | 0,69 | 0,66 | 0,67 | 0,78 |
| Under + Seleção | 0,8438 | 0,69 | 0,66 | 0,67 | 0,78 |
| Under + PCA | 0,8149 | 0,64 | 0,54 | 0,59 | 0,73 |

Os resultados são quase idênticos aos da Regressão Logística, o que é esperado para dois classificadores lineares. O GridSearch preferiu o kernel linear ao RBF. Este modelo tem a maior precision da classe `>50K` (0,75, empatado com o RF ajustado), mas um recall baixo (0,58). O pior recall de todo o projeto aparece com PCA (0,46). Treinar o SVM é o processo mais caro computacionalmente.

### 4.7 Rede Neural (MLP)

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (55, 55), ReLU/Adam | 0,8227 | 0,65 | 0,60 | 0,62 | 0,75 |
| **GridSearch** (1 camada de 55, logistic, SGD, batch=56) | **0,8479** | 0,72 | 0,61 | 0,66 | 0,78 |
| Seleção | 0,8203 | 0,64 | 0,60 | 0,62 | 0,75 |
| PCA | 0,8297 | 0,66 | 0,61 | 0,64 | 0,76 |
| Undersampling | 0,8160 | 0,61 | 0,67 | 0,64 | 0,76 |
| Under + Seleção | 0,8168 | 0,62 | 0,65 | 0,63 | 0,76 |
| Under + PCA | 0,8319 | 0,67 | 0,60 | 0,64 | 0,76 |

A rede padrão, com duas camadas, sofre overfitting. O GridSearch escolheu uma rede **mais simples** (uma camada, sigmoide, SGD) e ganhou 2,5 p.p. Este é o único modelo em que o **PCA melhora** o resultado, porque a redução de dimensionalidade age como regularização. As redes fora do GridSearch não fixam `random_state`, então os resultados variam a cada execução.

---

## 5. Comparação geral

Melhor configuração de cada modelo na base completa (após o GridSearch, quando houve):

| Modelo | Acc | P1 | R1 | F1₁ | F1-macro (teste) | F1-macro (CV) |
|---|---|---|---|---|---|---|
| **Random Forest** | **0,8565** | **0,75** | 0,62 | **0,68** | **0,79** | **0,802** |
| SVM | 0,8512 | 0,75 | 0,59 | 0,66 | 0,78 | 0,779 |
| Regressão Logística | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 | 0,783 |
| MLP | 0,8479 | 0,72 | 0,61 | 0,66 | 0,78 | 0,786 |
| Árvore de Decisão | 0,8430 | 0,71 | 0,61 | 0,65 | 0,78 | 0,774 |
| KNN | 0,8299 | 0,68 | 0,57 | 0,62 | 0,76 | 0,755 |
| Naive Bayes (PCA) | 0,7707 | 0,52 | 0,68 | 0,59 | 0,72 | — |
| *Referência trivial (sempre `<=50K`)* | *0,756* | — | *0* | — | *0,43* | — |

**Efeito das variações de base (tendência geral)**
- **Seleção:** efeito nulo em todos os modelos (variação de ±0,3 p.p.), já que só uma coluna redundante foi removida.
- **PCA (6 componentes):** piora de 3 a 4 p.p. em LR, DT, RF e SVM. Afeta pouco o KNN, melhora o MLP e é o que torna o Naive Bayes utilizável.
- **Undersampling (Tomek Links):** troca de 0,5 a 1 p.p. de acurácia por **+5 a 9 p.p. de recall** na classe `>50K` (LR: de 0,61 para 0,67; RF: de 0,62 para 0,68; SVM: de 0,58 para 0,66; KNN: de 0,51 para 0,60). O F1 da classe minoritária sobe ou se mantém.

---

## 6. Conclusões

1. **Sim, é possível classificar a renda** com cerca de 85% de acurácia e F1-macro em torno de 0,79, bem acima da referência trivial de 75,6%.
2. O **Random Forest com GridSearch** é o melhor modelo. Se o objetivo for encontrar mais pessoas `>50K`, a versão **Random Forest + Undersampling** tem o melhor equilíbrio (R1 = 0,68 e F1₁ = 0,68).
3. LR, SVM, MLP e a Árvore podada ficam muito próximos, com diferenças menores que 1 p.p. Com um conjunto de teste de cerca de 4.900 registros, o erro padrão da acurácia é de aproximadamente 0,5 p.p., então essas diferenças **não são estatisticamente conclusivas**.
4. O **ponto fraco de todos os modelos** é o recall da classe `>50K` (0,57 a 0,68): cerca de um terço das pessoas de renda alta é classificado como `<=50K`.
5. O Naive Bayes Gaussiano é inadequado para dados one-hot.

## 7. Limitações e sugestões

- O GridSearch foi feito só na base completa. Os modelos das bases com seleção, PCA e undersampling usam hiperparâmetros padrão, então a comparação entre as bases não é equivalente.
- A avaliação usa uma única divisão treino/teste. Seria melhor reportar médias e desvios de validação cruzada para todas as configurações.
- Para tratar o desbalanceamento de forma mais efetiva: `class_weight='balanced'`, SMOTE, `RandomUnderSampler` ou ajuste do limiar de decisão com a curva Precision-Recall. Também vale reportar ROC-AUC e PR-AUC.
- Para a seleção de atributos, usar a importância do Random Forest, `SelectKBest` (χ² ou informação mútua) ou RFE. Para o PCA, escolher o número de componentes que explique cerca de 90% da variância.
- Testar modelos de *gradient boosting* (XGBoost, LightGBM), que costumam ser os mais fortes nessa base.
- Fixar `random_state` no MLP e em todos os modelos estocásticos para garantir a reprodutibilidade. As saídas dos notebooks também parecem ter sido geradas em ambientes diferentes (aparecem caminhos de Windows), então vale reexecutar tudo em um único ambiente antes da entrega final.
