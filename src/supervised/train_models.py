"""
Ponto de entrada da Parte 1 (Aprendizado Supervisionado e Ensembles).

Executa, de forma reprodutível:
  1. Carregamento, limpeza e filtragem da base Spotify 114k Tracks (Kaggle).
  2. Análise Exploratória de Dados (EDA) em results/figures/.
  3. Preparo de dados em Pipeline sem vazamento (data leakage).
  4. Particionamento StratifiedGroupKFold por artista.
  5. Investigação de hiperparâmetros dos cinco modelos obrigatórios.
  6. Validação cruzada de 5 dobras no conjunto de desenvolvimento.
  7. Avaliação final no teste holdout independente (20%).
  8. Tabelas em results/tables/ e gráficos em results/figures/.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .evaluate import (
    build_holdout_split,
    evaluate_cross_validation,
    evaluate_holdout,
    export_decision_tree,
    plot_comparisons,
    plot_eda,
    plot_eda_categorical,
    plot_scaling_experiment,
    run_hyperparameter_search,
)
from .preprocess import (
    RANDOM_STATE,
    build_preprocessor,
    load_and_clean_data,
    prepare_features,
)

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / 'data' / 'raw' / 'dataset.csv'
RESULTS_DIR = ROOT_DIR / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures'
TABLES_DIR = RESULTS_DIR / 'tables'


def build_final_models() -> dict:
    """Modelos finais calibrados na investigação de hiperparâmetros."""
    return {
        'Baseline (mais frequente)': DummyClassifier(strategy='most_frequent'),
        'Baseline (aleatório)': DummyClassifier(strategy='stratified', random_state=RANDOM_STATE),
        'Árvore de Decisão': DecisionTreeClassifier(max_depth=10, criterion='entropy',
                                                    random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(n_neighbors=11, weights='distance'),
        'SVM': SVC(C=3.4, kernel='rbf', random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=25,
                                                random_state=RANDOM_STATE, n_jobs=-1),
        'AdaBoost': AdaBoostClassifier(n_estimators=100, learning_rate=0.5,
                                       random_state=RANDOM_STATE),
    }


def main() -> None:
    print("=" * 80)
    print("PARTE 1: APRENDIZADO SUPERVISIONADO E ENSEMBLES - SPOTIFY TRACKS")
    print("=" * 80)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 1. CARREGAMENTO E FILTRO DOS DADOS
    # ============================================================
    print("\n[1/7] Carregando e limpando o dataset...")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado em {DATA_PATH}")

    df = load_and_clean_data(str(DATA_PATH))

    # ============================================================
    # 2. DEFINIÇÃO DE FEATURES E TARGET
    # ============================================================
    X, y, groups = prepare_features(df)

    # ============================================================
    # 3. ANÁLISE EXPLORATÓRIA DE DADOS (EDA)
    # ============================================================
    print("\n[2/7] Gerando visualizações da Análise Exploratória (EDA)...")
    plot_eda(df, str(FIGURES_DIR))
    plot_eda_categorical(df, str(FIGURES_DIR), str(TABLES_DIR))

    # ============================================================
    # 4. PRÉ-PROCESSAMENTO E PREVENÇÃO DE VAZAMENTO
    # ============================================================
    print("\n[3/7] Configurando Pipeline e Particionamento por Artista...")
    preprocessor = build_preprocessor()
    split = build_holdout_split(X, y, groups)

    X_train, y_train = split['X_train'], split['y_train']
    groups_train = split['groups_train']
    X_test, y_test = split['X_test'], split['y_test']

    # ============================================================
    # 5. ESTUDO E ABLAÇÃO DE HIPERPARÂMETROS (CONFORME EDITAL)
    # ============================================================
    print("\n[4/7] Executando investigação de hiperparâmetros (requisitos Seção 3.4 do edital)...")
    df_estudo = run_hyperparameter_search(X_train, y_train, groups_train, preprocessor)
    df_estudo.to_csv(TABLES_DIR / 'hiperparametros_busca.csv', index=False)
    print("  * Estudo de hiperparâmetros salvo em results/tables/hiperparametros_busca.csv.")
    plot_scaling_experiment(df_estudo, str(FIGURES_DIR))

    # ============================================================
    # 6. MODELOS FINAIS: VALIDAÇÃO CRUZADA DE 5 DOBRAS
    # ============================================================
    print("\n[5/7] Avaliando os Modelos Finais em Validação Cruzada (5-Fold CV no Treino)...")
    modelos_finais = build_final_models()
    df_cv = evaluate_cross_validation(modelos_finais, X_train, y_train, groups_train, preprocessor)
    df_cv.to_csv(TABLES_DIR / 'resultados_cv.csv', index=False)
    print("  * Tabela de Validação Cruzada salva em results/tables/resultados_cv.csv.")

    # ============================================================
    # 7. AVALIAÇÃO FINAL NO CONJUNTO DE TESTE HOLDOUT
    # ============================================================
    print("\n[6/7] Treinando no Conjunto de Treino Completo e Avaliando no Teste Holdout...")
    classes_labels = sorted(y.unique())
    df_teste = evaluate_holdout(
        modelos_finais, X_train, y_train, X_test, y_test,
        preprocessor, classes_labels, str(FIGURES_DIR),
    )
    df_teste.to_csv(TABLES_DIR / 'resultados_teste.csv', index=False)
    print("  * Tabela de Teste salva em results/tables/resultados_teste.csv.")
    print("  * Matrizes de confusão salvas em results/figures/cm_*.png.")

    export_decision_tree(
        modelos_finais, X_train, y_train, preprocessor,
        str(FIGURES_DIR), str(TABLES_DIR),
    )

    # ============================================================
    # 8. GRÁFICOS COMPARATIVOS DE DESEMPENHO
    # ============================================================
    print("\n[7/7] Gerando gráficos comparativos de métricas...")
    plot_comparisons(df_cv, df_teste, str(FIGURES_DIR))

    print("\n" + "=" * 80)
    print("EXECUÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 80)


if __name__ == '__main__':
    main()
