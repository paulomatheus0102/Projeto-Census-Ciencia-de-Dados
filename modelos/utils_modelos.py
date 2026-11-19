"""Funções compartilhadas pelos notebooks de modelos.

Cada notebook só define o modelo e o grid de hiperparâmetros; o carregamento
das bases, o treino, a avaliação, a matriz de confusão e o salvamento das
saídas em ``resultados/`` ficam centralizados aqui.
"""

import json
import pickle
import re
import time
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / 'data_base'
PASTA_RESULTADOS = RAIZ / 'resultados'

ROTULOS = ['<=50K', '>50K']

# Nome exibido da base -> arquivo gerado pelo pre_proc1.ipynb
BASES = {
    'Completa': 'census.pkl',
    'Seleção': 'census_selection.pkl',
    'PCA': 'census_pca.pkl',
    'Undersampling': 'census_undersampling.pkl',
    'Under + Seleção': 'census_undersampling_selection.pkl',
    'Under + PCA': 'census_undersampling_pca.pkl',
}


def slug(texto):
    """'Under + Seleção' -> 'under_selecao' (nome seguro para arquivos)."""
    texto = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '_', texto.lower()).strip('_')


def carregar_base(nome_base):
    """Retorna (X_treino, y_treino, X_teste, y_teste) da base indicada."""
    with open(PASTA_DADOS / BASES[nome_base], 'rb') as f:
        return pickle.load(f)


def avaliar(modelo, nome_base, nome_modelo, configuracao='Padrão'):
    """Treina o modelo na base, exibe métricas e matriz de confusão e retorna as métricas.

    A matriz de confusão é gerada a partir das previsões já calculadas, sem
    treinar o modelo novamente.
    """
    X_treino, y_treino, X_teste, y_teste = carregar_base(nome_base)

    modelo = clone(modelo)
    inicio = time.perf_counter()
    modelo.fit(X_treino, y_treino)
    tempo_treino = time.perf_counter() - inicio
    previsoes = modelo.predict(X_teste)

    titulo = f'{nome_modelo} | {configuracao} | Base: {nome_base}'
    print(f'=== {titulo} ===')
    print(f'Atributos: {X_treino.shape[1]} | Treino: {X_treino.shape[0]} registros | '
          f'Tempo de treino: {tempo_treino:.1f}s')
    print(f'Taxa de Acurácia: {accuracy_score(y_teste, previsoes):.4f}\n')
    print(classification_report(y_teste, previsoes, target_names=ROTULOS))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_teste, previsoes, display_labels=ROTULOS, cmap='Blues', colorbar=False, ax=ax
    )
    ax.set_title(f'{nome_modelo}\n{configuracao} — {nome_base}', fontsize=10)
    pasta = PASTA_RESULTADOS / 'graficos' / slug(nome_modelo)
    pasta.mkdir(parents=True, exist_ok=True)
    fig.savefig(pasta / f'cm_{slug(configuracao)}_{slug(nome_base)}.png', dpi=120, bbox_inches='tight')
    plt.show()

    return {
        'modelo': nome_modelo,
        'configuracao': configuracao,
        'base': nome_base,
        'atributos': X_treino.shape[1],
        'acuracia': accuracy_score(y_teste, previsoes),
        'precision_>50K': precision_score(y_teste, previsoes),
        'recall_>50K': recall_score(y_teste, previsoes),
        'f1_>50K': f1_score(y_teste, previsoes),
        'f1_macro': f1_score(y_teste, previsoes, average='macro'),
        'tempo_treino_s': tempo_treino,
    }


def avaliar_todas_bases(modelo, nome_modelo, configuracao='Padrão'):
    """Avalia o mesmo modelo nas 6 bases e retorna a lista de métricas."""
    return [avaliar(modelo, nome_base, nome_modelo, configuracao) for nome_base in BASES]


def buscar_hiperparametros(nome_modelo, estimador, parametros, refazer=False):
    """GridSearchCV (5 folds estratificados, F1-macro) na base completa.

    O resultado é salvo em ``resultados/gridsearch/<modelo>.json``. Se o arquivo
    já existir e ``refazer=False``, os melhores parâmetros são lidos dele e a
    busca (que pode levar mais de uma hora no SVM e no MLP) não é repetida.

    Retorna o estimador configurado com os melhores parâmetros (ainda não treinado).
    """
    arquivo = PASTA_RESULTADOS / 'gridsearch' / f'{slug(nome_modelo)}.json'

    if arquivo.exists() and not refazer:
        info = json.loads(arquivo.read_text(encoding='utf-8'))
        print(f'GridSearch carregado de {arquivo.relative_to(RAIZ)} '
              '(use refazer=True para executar novamente)')
    else:
        X_treino, y_treino, _, _ = carregar_base('Completa')
        grid = GridSearchCV(
            estimator=estimador,
            param_grid=parametros,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
            scoring='f1_macro',
            n_jobs=-1,
            refit=False,  # o melhor modelo é treinado uma única vez, em avaliar()
        )
        inicio = time.perf_counter()
        grid.fit(X_treino, y_treino)
        info = {
            'modelo': nome_modelo,
            'grid': parametros,
            'melhores_parametros': grid.best_params_,
            'melhor_f1_macro_cv': grid.best_score_,
            'tempo_busca_s': time.perf_counter() - inicio,
        }
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        arquivo.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')

    # JSON não tem tuplas: hidden_layer_sizes volta de lista para tupla
    melhores = {k: tuple(v) if isinstance(v, list) else v
                for k, v in info['melhores_parametros'].items()}
    print('Melhores parâmetros:', melhores)
    print(f"Melhor F1-macro (validação cruzada): {info['melhor_f1_macro_cv']:.4f}")
    print(f"Tempo da busca: {info['tempo_busca_s'] / 60:.1f} min")
    return clone(estimador).set_params(**melhores)


def salvar_metricas(resultados, nome_modelo):
    """Salva as métricas do modelo e atualiza a tabela consolidada de todos os modelos."""
    pasta = PASTA_RESULTADOS / 'metricas'
    pasta.mkdir(parents=True, exist_ok=True)

    tabela = pd.DataFrame(resultados)
    tabela.to_csv(pasta / f'{slug(nome_modelo)}.csv', index=False)

    arquivos = [p for p in sorted(pasta.glob('*.csv')) if p.name != 'todos_modelos.csv']
    consolidada = pd.concat([pd.read_csv(p) for p in arquivos], ignore_index=True)
    consolidada.sort_values('f1_macro', ascending=False).to_csv(
        pasta / 'todos_modelos.csv', index=False
    )

    display(tabela.drop(columns='modelo').round(4))
    return tabela
