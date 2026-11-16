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

Etapas comuns a todas as bases:
1. `LabelEncoder` no alvo (`<=50K` vira 0, `>50K` vira 1).
2. Divisão treino/teste de **85% / 15%** (`random_state=0`): 27.676 registros de treino e 4.885 de teste. O teste tem 3.693 registros da classe 0 e 1.192 da classe 1.
3. `OneHotEncoder(handle_unknown='ignore')` nas 8 variáveis categóricas, **ajustado só no treino**. Gera **108 colunas**.
4. `StandardScaler` ajustado só no treino.

Seis bases foram geradas:

| Base | Descrição | Atributos |
|---|---|---|
| `census.pkl` | Base completa | 108 |
| `census_selection.pkl` | Remove `education-num` | 107 |
| `census_pca.pkl` | PCA com 90% da variância explicada | 82 |
| `census_undersampling.pkl` | Tomek Links (classe majoritária) aplicado ao treino | 108 |
| `census_undersampling_selection.pkl` | Tomek Links + seleção | 107 |
| `census_undersampling_pca.pkl` | Tomek Links + PCA (90%) | 82 |

### 2.1 Correções aplicadas

| Problema | Antes | Depois |
|---|---|---|
| Vazamento treino/teste em `census.pkl` e `census_selection.pkl` | One-hot ajustado na base inteira, antes da divisão | Divisão primeiro; one-hot e scaler ajustados só no treino |
| Alvo de `census_selection.pkl` | Texto (`" <=50K"`, `" >50K"`) | Codificado como 0/1, igual às outras bases |
| PCA | `n_components=6` fixo, explicando só **15,6%** da variância | `n_components=0.90`: **82 componentes**, explicando **90,7%** |
| Categorias novas no teste | Erro possível no `transform` | `handle_unknown='ignore'` em todos os encoders |

As matrizes de `census.pkl` e `census_selection.pkl` geradas depois da correção do vazamento são **numericamente idênticas** às anteriores. Todas as categorias aparecem no treino e o scaler já era ajustado só no treino, então o vazamento era apenas metodológico. Por isso os resultados dessas bases não mudaram.

### 2.2 Observações que continuam válidas
- **Seleção de atributos:** remover `education-num` tira só uma coluna que repete a informação de `education` (já codificada em one-hot). Por isso os resultados com e sem seleção são praticamente iguais em todos os modelos.
- **PCA com one-hot padronizado:** a variância fica espalhada entre muitas colunas binárias. Para manter 90% da variância são necessários 82 de 108 componentes, então a redução de dimensão é modesta.
- **Tomek Links:** não balanceia a base de fato. Ele removeu cerca de 1.440 exemplos da classe majoritária (de 21.027 para cerca de 19.590), e a classe minoritária passou de 24,0% para 25,3% do treino. Mesmo assim, a limpeza da fronteira entre as classes aumenta o recall da classe `>50K`.
- A substituição de `" ?"` por `Not-provided` continua sendo desfeita porque o CSV é recarregado logo depois. Na prática, `" ?"` permanece como uma categoria própria, com efeito equivalente.

---

## 3. Métricas utilizadas

- **Acurácia:** proporção total de acertos. É inflada pelo desbalanceamento (a referência trivial é cerca de 75,6% no teste).
- **Precision (`>50K`):** das pessoas que o modelo classificou como `>50K`, quantas realmente são.
- **Recall (`>50K`):** das pessoas que realmente são `>50K`, quantas o modelo encontrou. É a métrica mais sensível ao desbalanceamento.
- **F1-score:** média harmônica entre precision e recall. O **F1-macro** (média do F1 das duas classes) foi usado como `scoring` no GridSearch e é a métrica mais justa para comparar os modelos.
- **Matriz de confusão:** gerada com o Yellowbrick. Mostra a distribuição de VP, VN, FP e FN.
- **GridSearchCV:** validação cruzada com 5 folds (`StratifiedKFold` em LR, DT e KNN) otimizando F1-macro. Foi aplicado **somente na base completa**.

> **Nota sobre a reexecução:** todos os notebooks de modelos foram executados de novo com as bases corrigidas. Nos notebooks do SVM e do MLP, o GridSearch e a avaliação do melhor modelo **não foram reexecutados** porque são muito custosos. As saídas mantidas foram geradas com a mesma `census.pkl` (numericamente idêntica) e com `random_state` fixo, então continuam válidas.

---

## 4. Resultados por modelo

Legenda: **Acc** = acurácia; **P1/R1/F1₁** = precision, recall e F1 da classe `>50K`; **F1-m** = F1-macro.

### 4.1 Regressão Logística

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 |
| GridSearch (C=1, saga, tol=1e-4) | 0,8497 | 0,73 | 0,61 | 0,66 | 0,78 |
| Seleção | 0,8495 | 0,73 | 0,61 | 0,66 | 0,78 |
| PCA (82 comp.) | 0,8403 | 0,71 | 0,58 | 0,64 | 0,77 |
| Undersampling | 0,8438 | 0,68 | 0,67 | 0,68 | 0,79 |
| Under + Seleção | 0,8440 | 0,69 | 0,67 | 0,68 | 0,79 |
| Under + PCA | 0,8393 | 0,68 | 0,64 | 0,66 | 0,78 |

Modelo linear, estável e forte. O GridSearch (F1-macro de 0,783 na validação cruzada) não mudou nada: os parâmetros padrão já estavam praticamente no ótimo. Com undersampling, a acurácia cai 0,6 p.p., mas o recall de `>50K` sobe de 0,61 para 0,67. Com o PCA corrigido, a perda caiu para cerca de 1 p.p. (antes eram 3,2 p.p.).

### 4.2 Árvore de Decisão

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (entropy) | 0,8111 | 0,61 | 0,62 | 0,61 | 0,74 |
| **GridSearch** (gini, min_samples_leaf=10) | **0,8430** | 0,71 | 0,61 | 0,65 | 0,78 |
| Seleção | 0,8100 | 0,61 | 0,61 | 0,61 | 0,74 |
| PCA (82 comp.) | 0,7849 | 0,56 | 0,57 | 0,56 | 0,71 |
| Undersampling | 0,8080 | 0,60 | 0,65 | 0,62 | 0,75 |
| Under + Seleção | 0,8068 | 0,60 | 0,65 | 0,62 | 0,75 |
| Under + PCA | 0,7873 | 0,56 | 0,64 | 0,59 | 0,72 |

A árvore sem restrições sofre **overfitting**. O GridSearch trouxe o maior ganho entre todos os modelos (+3,2 p.p. de acurácia) ao exigir no mínimo 10 amostras por folha, o que funciona como uma poda. As variações de base foram testadas só com a árvore padrão, por isso ficam abaixo da versão ajustada. A árvore é o modelo que mais perde com PCA (cerca de 2,6 p.p.): os componentes são combinações lineares de todos os atributos, e os cortes de uma árvore, que são paralelos aos eixos, se ajustam pior a eles.

### 4.3 Random Forest

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (100 árvores, entropy) | 0,8510 | 0,73 | 0,62 | 0,67 | 0,79 |
| **GridSearch** (entropy, n=100, min_samples_split=10) | **0,8565** | **0,75** | 0,62 | **0,68** | **0,79** |
| Seleção | 0,8497 | 0,73 | 0,61 | 0,67 | 0,78 |
| PCA (82 comp.) | 0,8282 | 0,68 | 0,55 | 0,61 | 0,75 |
| Undersampling | 0,8465 | 0,69 | **0,68** | **0,68** | **0,79** |
| Under + Seleção | 0,8477 | 0,69 | **0,68** | **0,68** | **0,79** |
| Under + PCA | 0,8280 | 0,65 | 0,62 | 0,64 | 0,76 |

**Melhor modelo do projeto**, com a maior acurácia (85,65%) e o maior F1-macro na validação cruzada (0,802). O ensemble corrige o overfitting da árvore isolada. Com undersampling, o recall de `>50K` sobe para 0,68 e a acurácia continua acima de 84,6%, o que deixa as duas classes mais equilibradas. Assim como a árvore, o Random Forest perde com PCA (cerca de 2,3 p.p.).

### 4.4 KNN

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (k=10) | 0,8287 | 0,70 | 0,51 | 0,59 | 0,74 |
| GridSearch (k=20, Manhattan, peso por distância) | 0,8299 | 0,68 | 0,57 | 0,62 | 0,76 |
| Seleção | 0,8280 | 0,70 | 0,51 | 0,59 | 0,74 |
| PCA (82 comp.) | 0,8254 | 0,70 | 0,49 | 0,58 | 0,73 |
| Undersampling | 0,8285 | 0,67 | 0,60 | 0,63 | 0,76 |
| Under + Seleção | 0,8282 | 0,67 | 0,59 | 0,63 | 0,76 |
| Under + PCA | 0,8282 | 0,67 | 0,59 | 0,63 | 0,76 |

O KNN tem o recall mais baixo entre os modelos competitivos: com k=10, ele encontra só metade das pessoas `>50K`. Isso acontece porque os vizinhos tendem a ser da classe majoritária. O GridSearch (F1-macro de 0,755 na validação cruzada, o menor entre os ajustados) e o undersampling elevam o recall para cerca de 0,60. O KNN é o modelo menos sensível ao PCA: a projeção mantém 90% da variância e preserva quase todas as distâncias entre os pontos.

### 4.5 Naive Bayes (Gaussiano)

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa | 0,4757 | 0,31 | 0,97 | 0,47 | 0,48 |
| Seleção | 0,4747 | 0,31 | 0,97 | 0,47 | 0,47 |
| PCA (82 comp.) | 0,4991 | 0,31 | 0,87 | 0,46 | 0,50 |
| Undersampling | 0,4766 | 0,31 | 0,97 | 0,48 | 0,48 |
| Under + Seleção | 0,4755 | 0,31 | 0,97 | 0,47 | 0,48 |
| Under + PCA | 0,4890 | 0,31 | 0,90 | 0,46 | 0,49 |

É o pior modelo. Ele classifica quase todos como `>50K` (recall de 0,87 a 0,97 e precision de 0,31) e fica **muito abaixo do classificador trivial** em todas as bases. A causa é que o `GaussianNB` supõe atributos contínuos, normais e independentes, e as colunas binárias padronizadas do one-hot violam essas três suposições.

Com o PCA antigo (6 componentes), o Naive Bayes chegava a cerca de 77%, porque poucos componentes contínuos e densos se aproximam melhor de uma gaussiana. Com 82 componentes, muitos deles carregam a estrutura binária de categorias raras, e o problema volta. Não houve GridSearch para este modelo. Um `CategoricalNB` ou `BernoulliNB` sobre os atributos categóricos seria mais adequado.

### 4.6 SVM

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (linear) | 0,8508 | 0,75 | 0,58 | 0,66 | 0,78 |
| GridSearch (linear, C=10)\* | 0,8512 | 0,75 | 0,59 | 0,66 | 0,78 |
| Seleção | 0,8510 | 0,75 | 0,58 | 0,66 | 0,78 |
| PCA (82 comp.) | 0,8377 | 0,72 | 0,54 | 0,62 | 0,76 |
| Undersampling | 0,8438 | 0,69 | 0,66 | 0,67 | 0,78 |
| Under + Seleção | 0,8438 | 0,69 | 0,66 | 0,67 | 0,78 |
| Under + PCA | 0,8389 | 0,68 | 0,64 | 0,66 | 0,78 |

\* Linha não reexecutada (veja a nota da seção 3).

Os resultados são quase idênticos aos da Regressão Logística, o que é esperado para dois classificadores lineares. O GridSearch preferiu o kernel linear ao RBF. Este modelo tem a maior precision da classe `>50K` (0,75, empatado com o RF ajustado), mas um recall baixo (0,58). Com o PCA corrigido, a perda caiu de 3,6 p.p. para 1,3 p.p.

### 4.7 Rede Neural (MLP)

| Base | Acc | P1 | R1 | F1₁ | F1-m |
|---|---|---|---|---|---|
| Completa (55, 55), ReLU/Adam | 0,8119 | 0,61 | 0,64 | 0,62 | 0,75 |
| **GridSearch** (1 camada de 55, logistic, SGD, batch=56)\* | **0,8479** | 0,72 | 0,61 | 0,66 | 0,78 |
| Seleção | 0,8135 | 0,62 | 0,60 | 0,61 | 0,74 |
| PCA (82 comp.) | 0,8160 | 0,63 | 0,61 | 0,62 | 0,75 |
| Undersampling | 0,8190 | 0,62 | 0,65 | 0,64 | 0,76 |
| Under + Seleção | 0,8166 | 0,61 | 0,67 | 0,64 | 0,76 |
| Under + PCA | 0,8096 | 0,60 | 0,65 | 0,63 | 0,75 |

\* Linha não reexecutada (veja a nota da seção 3).

A rede padrão, com duas camadas, sofre overfitting. O GridSearch escolheu uma rede **mais simples** (uma camada, sigmoide, SGD) e ganhou cerca de 3,6 p.p. As redes fora do GridSearch **não fixam `random_state`**, e isso aparece nos resultados: na base completa, que é idêntica à anterior, a acurácia passou de 0,8227 para 0,8119 entre uma execução e outra. Diferenças de cerca de 1 p.p. entre as variações do MLP são, portanto, ruído.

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
| Naive Bayes | 0,4757 | 0,31 | 0,97 | 0,47 | 0,48 | — |
| *Referência trivial (sempre `<=50K`)* | *0,756* | — | *0* | — | *0,43* | — |

### 5.1 Efeito da correção do PCA (acurácia)

| Modelo | PCA 6 comp. (15,6%) | PCA 82 comp. (90,7%) | Under + PCA 6 | Under + PCA 82 |
|---|---|---|---|---|
| Regressão Logística | 0,8176 | **0,8403** | 0,8098 | **0,8393** |
| Árvore de Decisão | 0,7785 | **0,7849** | 0,7758 | **0,7873** |
| Random Forest | 0,8209 | **0,8282** | 0,8213 | **0,8280** |
| KNN | 0,8260 | 0,8254 | 0,8260 | **0,8282** |
| Naive Bayes | **0,7707** | 0,4991 | **0,7664** | 0,4890 |
| SVM | 0,8147 | **0,8377** | 0,8149 | **0,8389** |
| MLP | **0,8297** | 0,8160 | **0,8319** | 0,8096 |

Os modelos lineares (LR e SVM) são os que mais ganham, com cerca de +2,5 p.p., e o recall de `>50K` deles sobe de cerca de 0,50 para cerca de 0,60. Mesmo corrigido, o PCA ainda fica **abaixo da base completa** em todos os modelos: ele descarta 10% da variância e reduz pouco a dimensão. O Naive Bayes e o MLP pioraram (veja as seções 4.5 e 4.7). No caso do MLP, parte da diferença é efeito da falta de `random_state`.

### 5.2 Efeito das variações de base (tendência geral)
- **Seleção:** efeito nulo em todos os modelos (variação de ±0,3 p.p.), já que só uma coluna redundante foi removida.
- **PCA (90%):** perda de 1 a 2,6 p.p. em relação à base completa. Os modelos lineares e o KNN são os menos afetados, e os modelos de árvore os mais afetados.
- **Undersampling (Tomek Links):** troca de 0,5 a 1 p.p. de acurácia por **+5 a 9 p.p. de recall** na classe `>50K` (LR: de 0,61 para 0,67; RF: de 0,62 para 0,68; SVM: de 0,58 para 0,66; KNN: de 0,51 para 0,60). O F1 da classe minoritária sobe ou se mantém.

---

## 6. Conclusões

1. **Sim, é possível classificar a renda** com cerca de 85% de acurácia e F1-macro em torno de 0,79, bem acima da referência trivial de 75,6%.
2. O **Random Forest com GridSearch** é o melhor modelo. Se o objetivo for encontrar mais pessoas `>50K`, a versão **Random Forest + Undersampling** tem o melhor equilíbrio (R1 = 0,68 e F1₁ = 0,68).
3. LR, SVM, MLP e a Árvore podada ficam muito próximos, com diferenças menores que 1 p.p. Com um conjunto de teste de cerca de 4.900 registros, o erro padrão da acurácia é de aproximadamente 0,5 p.p., então essas diferenças **não são estatisticamente conclusivas**.
4. O **ponto fraco de todos os modelos** é o recall da classe `>50K` (0,57 a 0,68): cerca de um terço das pessoas de renda alta é classificado como `<=50K`.
5. Depois da correção, o PCA ficou metodologicamente correto, mas **não traz ganho**: nenhuma configuração com PCA supera a base completa.
6. O Naive Bayes Gaussiano é inadequado para dados one-hot.

## 7. Limitações e sugestões

- O GridSearch foi feito só na base completa. Os modelos das bases com seleção, PCA e undersampling usam hiperparâmetros padrão, então a comparação entre as bases não é equivalente.
- A avaliação usa uma única divisão treino/teste. Seria melhor reportar médias e desvios de validação cruzada para todas as configurações.
- Para tratar o desbalanceamento de forma mais efetiva: `class_weight='balanced'`, SMOTE, `RandomUnderSampler` ou ajuste do limiar de decisão com a curva Precision-Recall. Também vale reportar ROC-AUC e PR-AUC.
- Para a seleção de atributos, usar a importância do Random Forest, `SelectKBest` (χ² ou informação mútua) ou RFE.
- Aplicar o PCA só nas variáveis numéricas, ou usar uma técnica própria para dados categóricos (como MCA), tende a reduzir mais a dimensão do que o PCA sobre o one-hot.
- Testar modelos de *gradient boosting* (XGBoost, LightGBM), que costumam ser os mais fortes nessa base.
- Fixar `random_state` no MLP para que os resultados sejam reprodutíveis. A variação de cerca de 1 p.p. observada entre execuções mostra que isso é necessário.
