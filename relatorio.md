# Relatório — Classificação de Renda (Census)

Objetivo: prever se a renda anual de um indivíduo é `<=50K` ou `>50K` a partir de atributos demográficos, educacionais e profissionais da base `census.csv` (32.561 registros, 14 atributos + alvo).

---

## 1. Análise Exploratória (`ead1.ipynb`)

**Qualidade dos dados**
- Não há valores nulos, mas há valores desconhecidos codificados como `" ?"` em `workclass` (1.836), `occupation` (1.843) e `native-country` (583). Eles foram substituídos pela categoria `Not-provided`.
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

Pipeline comum, na ordem em que é aplicado:
1. Substituição de `" ?"` por `Not-provided` em `workclass`, `occupation` e `native-country`.
2. `LabelEncoder` no alvo (`<=50K` vira 0, `>50K` vira 1).
3. Divisão treino/teste de **85% / 15%** (`random_state=0`): 27.676 registros de treino e 4.885 de teste. O teste tem 3.693 registros da classe 0 e 1.192 da classe 1.
4. `OneHotEncoder(handle_unknown='ignore')` nas 8 variáveis categóricas, **ajustado só no treino**. Gera **108 colunas**.
5. `StandardScaler` ajustado só no treino.

Todas as transformações (encoder, scaler, seletor, PCA e Tomek Links) são ajustadas **apenas na base de treino**, então não há vazamento de informação do teste.

Seis bases foram geradas:

| Base | Descrição | Atributos |
|---|---|---|
| `census.pkl` | Base completa | 108 |
| `census_selection.pkl` | Seleção por importância do Random Forest | 16 |
| `census_pca.pkl` | PCA com 90% da variância explicada | 82 |
| `census_undersampling.pkl` | Tomek Links (classe majoritária) aplicado ao treino | 108 |
| `census_undersampling_selection.pkl` | Tomek Links + seleção por Random Forest | 19 |
| `census_undersampling_pca.pkl` | Tomek Links + PCA (90%) | 82 |

### 2.1 Seleção de atributos
A seleção usa `SelectFromModel` com um `RandomForestClassifier` (100 árvores) e `threshold='mean'`: ficam só os atributos com importância acima da média. Na base completa, **16 dos 108 atributos** foram mantidos:

- **Numéricos (todos os 6):** `age`, `final-weight`, `education-num`, `capital-gain`, `capital-loos`, `hour-per-week`.
- **Categóricos (10 colunas one-hot):** `workclass=Private`, `education=Bachelors`, `marital-status=Married-civ-spouse` / `Never-married`, `occupation=Exec-managerial` / `Prof-specialty`, `relationship=Husband` / `Not-in-family` / `Wife` e `sex=Female`.

Os atributos escolhidos batem com a EAD: estado civil, relacionamento, ocupação, escolaridade, idade e capital. Há um viés conhecido nessa técnica: a importância por impureza do Random Forest favorece variáveis contínuas com muitos valores distintos. Isso explica `final-weight` ter sido mantido, mesmo sem relação com a renda.

Na base com undersampling, o seletor manteve 19 atributos.

### 2.2 PCA
O número de componentes é escolhido para explicar **90% da variância** do treino, o que resultou em **82 componentes**. Com o one-hot padronizado, a variância fica espalhada entre muitas colunas binárias, então a redução de dimensão é modesta (108 → 82).

### 2.3 Undersampling (Tomek Links)
O Tomek Links não balanceia a base de fato. Ele removeu 1.438 exemplos da classe majoritária (de 21.027 para 19.589), e a classe minoritária passou de 24,0% para 25,3% do treino. Mesmo assim, a limpeza da fronteira entre as classes aumenta o recall da classe `>50K`.

---

## 3. Métricas utilizadas

- **Acurácia:** proporção total de acertos. É inflada pelo desbalanceamento (a referência trivial é cerca de 75,6% no teste).
- **Precision (`>50K`):** das pessoas que o modelo classificou como `>50K`, quantas realmente são.
- **Recall (`>50K`):** das pessoas que realmente são `>50K`, quantas o modelo encontrou. É a métrica mais sensível ao desbalanceamento.
- **F1-score:** média harmônica entre precision e recall. O **F1-macro** (média do F1 das duas classes) foi usado como `scoring` no GridSearch e é a métrica mais justa para comparar os modelos.
- **Matriz de confusão:** gerada com o Yellowbrick. Mostra a distribuição de VP, VN, FP e FN.
- **GridSearchCV:** validação cruzada com 5 folds estratificados e embaralhados (`StratifiedKFold`, `random_state=0`, igual para todos os modelos), otimizando F1-macro. Foi aplicado **somente na base completa**.

Todas as métricas, matrizes de confusão e resultados do GridSearch estão salvos em `resultados/` (veja `resultados/metricas/todos_modelos.csv`).

---

## 4. Resultados por modelo

Legenda: **Acc** = acurácia; **P1/R1/F1₁** = precision, recall e F1 da classe `>50K`; **F1-m** = F1-macro.

### 4.1 Regressão Logística

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 |
| GridSearch (C=1, saga, tol=1e-4) | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 |
| Seleção (16 atr.) | 0,8420 | 0,72 | 0,57 | 0,64 | 0,77 |
| PCA (82 comp.) | 0,8403 | 0,71 | 0,58 | 0,64 | 0,77 |
| Undersampling | 0,8438 | 0,68 | 0,67 | 0,68 | 0,79 |
| Under + Seleção (19 atr.) | 0,8438 | 0,70 | 0,63 | 0,66 | 0,78 |
| Under + PCA | 0,8393 | 0,68 | 0,64 | 0,66 | 0,78 |

Modelo linear, estável e forte. O GridSearch (F1-macro de 0,783 na validação cruzada) não mudou nada: os parâmetros padrão já estavam praticamente no ótimo. Com undersampling, a acurácia cai 0,6 p.p., mas o recall de `>50K` sobe de 0,61 para 0,67. Com apenas 16 atributos, a seleção perde menos de 1 p.p., o que mostra que a maior parte da informação está concentrada nesses atributos.

### 4.2 Árvore de Decisão

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (entropy) | 0,8113 | 0,61 | 0,62 | 0,61 | 0,74 |
| **GridSearch** (gini, min_samples_leaf=10) | **0,8432** | 0,71 | 0,61 | 0,65 | 0,78 |
| Seleção (16 atr.) | 0,8041 | 0,60 | 0,61 | 0,60 | 0,74 |
| PCA (82 comp.) | 0,7849 | 0,56 | 0,57 | 0,56 | 0,71 |
| Undersampling | 0,8121 | 0,61 | 0,66 | 0,63 | 0,75 |
| Under + Seleção (19 atr.) | 0,8045 | 0,59 | 0,64 | 0,62 | 0,74 |
| Under + PCA | 0,7873 | 0,56 | 0,64 | 0,59 | 0,72 |

A árvore sem restrições sofre **overfitting**. O GridSearch (F1-macro de 0,774 na validação cruzada) trouxe o maior ganho entre todos os modelos (+3,2 p.p. de acurácia) ao exigir no mínimo 10 amostras por folha, o que funciona como uma poda. As variações de base foram testadas só com a árvore padrão, por isso ficam abaixo da versão ajustada. A árvore é o modelo que mais perde com PCA (cerca de 2,6 p.p.): os componentes são combinações lineares de todos os atributos, e os cortes de uma árvore, que são paralelos aos eixos, se ajustam pior a eles.

### 4.3 Random Forest

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (100 árvores, entropy) | 0,8491 | 0,73 | 0,61 | 0,66 | 0,78 |
| **GridSearch** (entropy, n=100, min_samples_split=10) | **0,8557** | **0,75** | 0,61 | 0,67 | **0,79** |
| Seleção (16 atr.) | 0,8459 | 0,72 | 0,61 | 0,66 | 0,78 |
| PCA (82 comp.) | 0,8282 | 0,68 | 0,55 | 0,61 | 0,75 |
| Undersampling | 0,8485 | 0,69 | **0,68** | **0,69** | 0,79 |
| Under + Seleção (19 atr.) | 0,8422 | 0,68 | 0,67 | 0,67 | 0,78 |
| Under + PCA | 0,8280 | 0,65 | 0,62 | 0,64 | 0,76 |

**Melhor modelo do projeto.** A versão com GridSearch tem a maior acurácia (85,57%) e o maior F1-macro na validação cruzada (0,801). A versão com undersampling tem o **maior F1-macro no teste (0,794)** e o maior F1 da classe `>50K` (0,69), com recall de 0,68 e acurácia ainda perto de 85%. O ensemble corrige o overfitting da árvore isolada. Assim como a árvore, o Random Forest perde com PCA (cerca de 2 p.p.).

### 4.4 KNN

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (k=10) | 0,8287 | 0,70 | 0,51 | 0,59 | 0,74 |
| GridSearch (k=20, Manhattan, peso por distância) | 0,8299 | 0,68 | 0,57 | 0,62 | 0,76 |
| Seleção (16 atr.) | 0,8287 | 0,71 | 0,51 | 0,59 | 0,74 |
| PCA (82 comp.) | 0,8254 | 0,70 | 0,49 | 0,58 | 0,73 |
| Undersampling | 0,8285 | 0,67 | 0,60 | 0,63 | 0,76 |
| Under + Seleção (19 atr.) | 0,8309 | 0,67 | 0,60 | 0,63 | 0,76 |
| Under + PCA | 0,8282 | 0,67 | 0,59 | 0,63 | 0,76 |

O KNN tem o recall mais baixo entre os modelos competitivos: com k=10, ele encontra só metade das pessoas `>50K`. Isso acontece porque os vizinhos tendem a ser da classe majoritária. O GridSearch (F1-macro de 0,755 na validação cruzada, o menor entre os ajustados) e o undersampling elevam o recall para cerca de 0,60. O KNN é o modelo menos sensível às variações de base: com 16 atributos, ele tem o mesmo desempenho que com 108, e fica bem mais rápido de treinar.

### 4.5 Naive Bayes (Gaussiano)

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa | 0,4757 | 0,31 | 0,97 | 0,47 | 0,48 |
| **Seleção (16 atr.)** | **0,8252** | 0,64 | 0,67 | 0,65 | **0,77** |
| PCA (82 comp.) | 0,4991 | 0,31 | 0,87 | 0,46 | 0,50 |
| Undersampling | 0,4766 | 0,31 | 0,97 | 0,48 | 0,48 |
| Under + Seleção (19 atr.) | 0,8029 | 0,57 | **0,74** | 0,65 | 0,76 |
| Under + PCA | 0,4890 | 0,31 | 0,90 | 0,46 | 0,49 |

Este modelo é o que mais depende da base. Com 108 ou 82 atributos, ele classifica quase todos como `>50K` (recall de 0,87 a 0,97 e precision de 0,31) e fica **muito abaixo do classificador trivial**. O `GaussianNB` supõe atributos contínuos, normais e independentes, e as dezenas de colunas binárias do one-hot violam essas suposições. As probabilidades de cada coluna são multiplicadas, e os erros se acumulam.

Com a **seleção por Random Forest**, sobram 6 atributos numéricos e só 10 binários, e a acurácia **salta de 47,6% para 82,5%** (F1-macro de 0,48 para 0,77). Na base com undersampling e seleção, ele alcança o **maior recall de `>50K` do projeto (0,74)**, mas com precision baixa (0,57). Não houve GridSearch para este modelo. Um `CategoricalNB` ou `BernoulliNB` sobre os atributos categóricos continuaria sendo uma alternativa mais adequada.

### 4.6 SVM

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (linear) | 0,8508 | 0,75 | 0,58 | 0,66 | 0,78 |
| GridSearch (linear, C=0,1) | 0,8514 | 0,75 | 0,58 | 0,66 | 0,78 |
| Seleção (16 atr.) | 0,8446 | 0,74 | 0,56 | 0,64 | 0,77 |
| PCA (82 comp.) | 0,8377 | 0,72 | 0,54 | 0,62 | 0,76 |
| Undersampling | 0,8438 | 0,69 | 0,66 | 0,67 | 0,78 |
| Under + Seleção (19 atr.) | 0,8438 | 0,72 | 0,60 | 0,65 | 0,78 |
| Under + PCA | 0,8389 | 0,68 | 0,64 | 0,66 | 0,78 |

Os resultados são quase idênticos aos da Regressão Logística, o que é esperado para dois classificadores lineares. O GridSearch (F1-macro de 0,778 na validação cruzada) preferiu o kernel linear ao RBF, e o valor de `C` quase não altera o resultado. O SVM tem precision alta para `>50K` (0,75), mas recall baixo (0,58). É um dos modelos mais caros computacionalmente: o GridSearch levou cerca de 20 minutos.

### 4.7 Rede Neural (MLP)

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (55, 55), ReLU/Adam | 0,8149 | 0,62 | 0,62 | 0,62 | 0,75 |
| **GridSearch** (1 camada de 55, logistic, SGD, batch=56) | **0,8471** | 0,72 | 0,61 | 0,66 | 0,78 |
| Seleção (16 atr.) | 0,8305 | 0,66 | 0,64 | 0,65 | 0,77 |
| PCA (82 comp.) | 0,8170 | 0,63 | 0,59 | 0,61 | 0,75 |
| Undersampling | 0,8119 | 0,60 | 0,68 | 0,64 | 0,75 |
| Under + Seleção (19 atr.) | 0,8260 | 0,64 | 0,65 | 0,65 | 0,77 |
| Under + PCA | 0,8215 | 0,63 | 0,65 | 0,64 | 0,76 |

A rede padrão, com duas camadas, sofre overfitting. O GridSearch (F1-macro de 0,786 na validação cruzada, o segundo maior) escolheu uma rede **mais simples** (uma camada, sigmoide, SGD) e ganhou 3,2 p.p. A seleção de atributos **melhora** a rede padrão (+1,6 p.p.): com menos entradas, há menos parâmetros e menos overfitting. O GridSearch do MLP é o mais caro do projeto (cerca de 45 minutos).

---

## 5. Comparação geral

Melhor configuração de cada modelo:

| Modelo | Configuração | Acc | P1 | R1 | F1₁ | F1-macro (teste) | F1-macro (CV) |
|---|---|---|---|---|---|---|---|
| **Random Forest** | GridSearch | **0,8557** | **0,75** | 0,61 | 0,67 | **0,79** | **0,801** |
| **Random Forest** | Undersampling | 0,8485 | 0,69 | **0,68** | **0,69** | **0,79** | — |
| SVM | GridSearch | 0,8514 | 0,75 | 0,58 | 0,66 | 0,78 | 0,778 |
| Regressão Logística | GridSearch | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 | 0,783 |
| MLP | GridSearch | 0,8471 | 0,72 | 0,61 | 0,66 | 0,78 | 0,786 |
| Árvore de Decisão | GridSearch | 0,8432 | 0,71 | 0,61 | 0,65 | 0,78 | 0,774 |
| KNN | GridSearch | 0,8299 | 0,68 | 0,57 | 0,62 | 0,76 | 0,755 |
| Naive Bayes | Seleção | 0,8252 | 0,64 | 0,67 | 0,65 | 0,77 | — |
| *Referência trivial (sempre `<=50K`)* | — | *0,756* | — | *0* | — | *0,43* | — |

### 5.1 Acurácia por base (hiperparâmetros padrão)

| Modelo | Completa | Seleção | PCA | Under | Under + Sel. | Under + PCA |
|---|---|---|---|---|---|---|
| Regressão Logística | **0,8497** | 0,8420 | 0,8403 | 0,8438 | 0,8438 | 0,8393 |
| Árvore de Decisão | 0,8113 | 0,8041 | 0,7849 | **0,8121** | 0,8045 | 0,7873 |
| Random Forest | **0,8491** | 0,8459 | 0,8282 | 0,8485 | 0,8422 | 0,8280 |
| KNN | 0,8287 | 0,8287 | 0,8254 | 0,8285 | **0,8309** | 0,8282 |
| Naive Bayes | 0,4757 | **0,8252** | 0,4991 | 0,4766 | 0,8029 | 0,4890 |
| SVM | **0,8508** | 0,8446 | 0,8377 | 0,8438 | 0,8438 | 0,8389 |
| MLP | 0,8149 | **0,8305** | 0,8170 | 0,8119 | 0,8260 | 0,8215 |

### 5.2 Efeito das variações de base (tendência geral)
- **Seleção (108 → 16 atributos):** custa de 0,4 a 0,8 p.p. de acurácia nos modelos lineares e nos de árvore, que já lidavam bem com muitos atributos. Em troca, reduz em cerca de 85% o número de colunas. É **decisiva para o Naive Bayes** (+35 p.p.), melhora o MLP (+1,6 p.p.) e não altera o KNN.
- **PCA (90%, 82 componentes):** perda de 1 a 2,6 p.p. em relação à base completa. Os modelos lineares e o KNN são os menos afetados, e os de árvore os mais afetados. Nenhum modelo melhora com PCA, e o Naive Bayes continua inutilizável.
- **Undersampling (Tomek Links):** troca de 0 a 0,7 p.p. de acurácia por **+5 a 9 p.p. de recall** na classe `>50K` (LR: de 0,61 para 0,67; RF: de 0,61 para 0,68; SVM: de 0,58 para 0,66; KNN: de 0,51 para 0,60). O F1 da classe minoritária sobe ou se mantém.

---

## 6. Conclusões

1. **Sim, é possível classificar a renda** com cerca de 85% de acurácia e F1-macro em torno de 0,78 a 0,80, bem acima da referência trivial de 75,6%.
2. O **Random Forest** é o melhor modelo. A versão com GridSearch tem a maior acurácia (85,6%) e o melhor F1-macro na validação cruzada (0,801). A versão **Random Forest + Undersampling** tem o maior F1-macro no teste (0,794) e o melhor equilíbrio para encontrar pessoas `>50K` (R1 = 0,68 e F1₁ = 0,69).
3. LR, SVM, MLP e a Árvore podada ficam muito próximos, com diferenças de até 1 p.p. entre eles. Com um conjunto de teste de cerca de 4.900 registros, o erro padrão da acurácia é de aproximadamente 0,5 p.p., então essas diferenças **não são estatisticamente conclusivas**.
4. O **ponto fraco de todos os modelos** é o recall da classe `>50K` (0,57 a 0,68 nos modelos ajustados): cerca de um terço das pessoas de renda alta é classificado como `<=50K`.
5. A **seleção por Random Forest** mostrou que 16 atributos concentram quase toda a informação útil. É a única transformação que muda radicalmente um modelo: o Naive Bayes vai de 47,6% para 82,5%. O PCA não trouxe ganho em nenhum caso.

## 7. Limitações e sugestões

- O GridSearch foi feito só na base completa. Os modelos das bases com seleção, PCA e undersampling usam hiperparâmetros padrão, então a comparação entre as bases não é equivalente. Ajustar os modelos também na base com seleção pode render resultados semelhantes com bem menos atributos.
- A avaliação usa uma única divisão treino/teste. Seria melhor reportar médias e desvios de validação cruzada para todas as configurações.
- Para tratar o desbalanceamento de forma mais efetiva: `class_weight='balanced'`, SMOTE, `RandomUnderSampler` ou ajuste do limiar de decisão com a curva Precision-Recall. Também vale reportar ROC-AUC e PR-AUC.
- A importância por impureza do Random Forest favorece variáveis contínuas (por exemplo, `final-weight`). A importância por permutação ou a informação mútua dariam uma seleção menos enviesada.
- Aplicar o PCA só nas variáveis numéricas, ou usar uma técnica própria para dados categóricos (como MCA), tende a reduzir mais a dimensão do que o PCA sobre o one-hot.
- Testar modelos de *gradient boosting* (XGBoost, LightGBM), que costumam ser os mais fortes nessa base.
