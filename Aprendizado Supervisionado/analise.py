
"""
G05IART0.02 - Inteligência Artificial (CEFET-MG - Campus Divinópolis)
Trabalho 2: Aprendizado de Máquina e Computação Natural
Parte 1: Aprendizado Supervisionado e Ensembles

Autores:
  - Danniel Vieira Holanda
  - William Douglas Santos Branquinho Leão
Docente:
  - Prof. Tiago Alves de Oliveira

Descrição:
  Execução completa da Parte 1:
    1. Carregamento, limpeza e filtragem da base Spotify 114k Tracks Dataset (Kaggle).
    2. Análise Exploratória de Dados (EDA) e geração de figuras em figures/.
    3. Preparo de dados em Pipeline (StandardScaler, OneHotEncoder) sem vazamento (data leakage).
    4. Particionamento StratifiedGroupKFold por artista (isolamento estrito entre treino/teste).
    5. Investigação aprofundada de hiperparâmetros exigida no edital:
       - Árvore de Decisão: profundidade e critério de divisão (gini vs entropy).
       - KNN: múltiplos valores de k e impacto do escalonamento (StandardScaler on vs off).
       - SVM: kernel (RBF vs Linear) e regularização C.
       - Random Forest: número de estimadores e profundidade máxima (Bagging).
       - AdaBoost: número de estimadores e taxa de aprendizado (Boosting sequencial).
    6. Validação cruzada de 5 dobras (5-Fold CV) no conjunto de treino.
    7. Avaliação final no conjunto de teste holdout independente (20%).
    8. Geração e salvamento de matrizes de confusão, gráficos comparativos e tabelas CSV.
"""

import os
import sys
import warnings
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
OUTPUT_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(BASE_DIR, 'dataset.csv')

RANDOM_STATE = 42
TUNE = True


def slug(texto: str) -> str:
    """Converte um nome em um slug ASCII seguro para arquivos."""
    texto = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode('ascii')
    return texto.lower().replace(' ', '_')


def main():
    print("=" * 80)
    print("PARTE 1: APRENDIZADO SUPERVISIONADO E ENSEMBLES - SPOTIFY TRACKS")
    print("=" * 80)

    # ============================================================
    # 1. CARREGAMENTO E FILTRO DOS DADOS
    # ============================================================
    print("\n[1/7] Carregando e limpando o dataset...")
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Arquivo de dados não encontrado em {CSV_PATH}")

    df_raw = pd.read_csv(CSV_PATH)
    print(f"  * Dataset original: {df_raw.shape[0]} instâncias, {df_raw.shape[1]} colunas.")

    GENEROS = ['classical', 'hip-hop', 'heavy-metal', 'country', 'techno', 'sleep']
    disponiveis = set(df_raw['track_genre'].unique())
    faltando = [g for g in GENEROS if g not in disponiveis]
    if faltando:
        raise ValueError(f"Gêneros não encontrados no CSV: {faltando}")

    df = df_raw[df_raw['track_genre'].isin(GENEROS)].copy()
    df = df.dropna(subset=['artists', 'track_name'])

    # Remove faixas que aparecem com múltiplos gêneros (ambiguidade de rótulo)
    n_generos = df.groupby('track_id')['track_genre'].nunique()
    ambiguos = n_generos[n_generos > 1].index
    df = df[~df['track_id'].isin(ambiguos)]

    # Remove duplicidades de ID e pares (artista, nome da música)
    df = df.drop_duplicates(subset='track_id')
    df = df.drop_duplicates(subset=['artists', 'track_name'])
    df = df.reset_index(drop=True)

    print(f"  * Após filtragem dos 6 gêneros e desduplicação: {df.shape[0]} instâncias limpas.")
    print("  * Distribuição por gênero:")
    for genre, count in df['track_genre'].value_counts().items():
        pct = (count / len(df)) * 100
        print(f"      - {genre:<12}: {count:>4} faixas ({pct:.1f}%)")

    # ============================================================
    # 2. DEFINIÇÃO DE FEATURES E TARGET
    # ============================================================
    # Popularity descartada para evitar vazamento temporal/comercial
    num_cols = [
        'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
        'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms'
    ]
    cat_cols = ['key', 'time_signature']
    bin_cols = ['mode', 'explicit']
    feature_cols = num_cols + cat_cols + bin_cols
    target_col = 'track_genre'

    df['explicit'] = df['explicit'].map({'True': 1, 'False': 0, True: 1, False: 0}).astype(float)
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    groups = df['artists'].copy()

    # ============================================================
    # 3. ANÁLISE EXPLORATÓRIA DE DADOS (EDA)
    # ============================================================
    print("\n[2/7] Gerando visualizações da Análise Exploratória (EDA)...")

    # 3.1 Distribuição do Alvo
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts = df['track_genre'].value_counts()
    sns.barplot(x=counts.index, y=counts.values, palette='viridis', ax=ax)
    ax.set_title("Distribuição de Classes (Gêneros Musicais)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Gênero Musical", fontsize=11)
    ax.set_ylabel("Quantidade de Músicas", fontsize=11)
    for i, v in enumerate(counts.values):
        pct = (v / len(df)) * 100
        ax.text(i, v + 12, f"{v}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '01_target_distribuicao.png'), dpi=300)
    plt.close()

    # 3.2 Matriz de Correlação das Features Contínuas
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1,
                linewidths=0.5, cbar_kws={'label': 'Correlação de Pearson'}, ax=ax)
    ax.set_title("Matriz de Correlação de Pearson (Atributos Contínuos)", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '02_correlacao_heatmap.png'), dpi=300)
    plt.close()

    # 3.3 Boxplots Comparativos de Features Discriminantes
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    feat_destaque = ['acousticness', 'energy', 'loudness', 'danceability', 'instrumentalness', 'valence']
    for idx, feat in enumerate(feat_destaque):
        sns.boxplot(data=df, x='track_genre', y=feat, palette='Set2', ax=axes[idx])
        axes[idx].set_title(f"Distribuição de {feat}", fontsize=11, fontweight='bold')
        axes[idx].set_xlabel("")
        axes[idx].tick_params(axis='x', rotation=30)
    plt.suptitle("Assinaturas Sonoras dos 6 Gêneros Musicais", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '03_boxplot_caracteristicas_sonoras.png'), dpi=300)
    plt.close()

    # 3.4 Distribuições de Densidade (KDE) de Energy e Acousticness
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.kdeplot(data=df, x='energy', hue='track_genre', common_norm=False, palette='tab10', ax=axes[0])
    axes[0].set_title("Densidade de Energia por Gênero", fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Energy")
    sns.kdeplot(data=df, x='acousticness', hue='track_genre', common_norm=False, palette='tab10', ax=axes[1])
    axes[1].set_title("Densidade de Acústica por Gênero", fontsize=11, fontweight='bold')
    axes[1].set_xlabel("Acousticness")
    plt.suptitle("Separação de Gêneros por Densidade Acústica", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '04_distribuicoes_densidade_kde.png'), dpi=300)
    plt.close()

    print("  * Figuras de EDA salvas com sucesso em figures/.")

    # ============================================================
    # 4. PRÉ-PROCESSAMENTO E PREVENÇÃO DE VAZAMENTO
    # ============================================================
    print("\n[3/7] Configurando Pipeline e Particionamento por Artista...")

    # Preprocessador dentro do pipeline para evitar data leakage
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ('bin', 'passthrough', bin_cols)
    ])

    # Particionamento externo (Outer): 80% treino, 20% teste reservado
    # StratifiedGroupKFold garante que músicas do mesmo artista não cruzem entre treino e teste
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer_sgkf.split(X, y, groups))

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    groups_train = groups.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    print(f"  * Conjunto de Treino: {len(X_train)} instâncias ({len(groups_train.unique())} artistas)")
    print(f"  * Conjunto de Teste : {len(X_test)} instâncias ({len(groups.iloc[test_idx].unique())} artistas)")
    artistas_intersec = set(groups_train).intersection(set(groups.iloc[test_idx]))
    print(f"  * Interseção de artistas entre treino e teste: {len(artistas_intersec)} (Zero Data Leakage)")

    # ============================================================
    # 5. ESTUDO E ABLAÇÃO DE HIPERPARÂMETROS (CONFORME EDITAL)
    # ============================================================
    print("\n[4/7] Executando investigação de hiperparâmetros (requisitos Seção 3.4 do edital)...")
    estudo_registros = []
    inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 5.1 Árvore de Decisão: profundidade e critérios
    print("  * Investigando Árvore de Decisão (profundidades e critérios gini vs entropy)...")
    for crit in ['gini', 'entropy']:
        for depth in [3, 5, 8, 10, 15, None]:
            clf = DecisionTreeClassifier(max_depth=depth, criterion=crit, random_state=RANDOM_STATE)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'Árvore de Decisão',
                'configuracao': f"criterion={crit}, max_depth={depth}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean()
            })

    # 5.2 KNN: múltiplos valores de k e influência do escalonamento (StandardScaler on/off)
    print("  * Investigando KNN (valores de k e impacto com/sem escalonamento)...")
    for k in [3, 5, 7, 11, 15, 21]:
        # COM escalonamento
        pipe_scaled = Pipeline([('prep', preprocessor), ('clf', KNeighborsClassifier(n_neighbors=k))])
        res_scaled = cross_validate(pipe_scaled, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                    scoring=['accuracy', 'f1_macro'])
        estudo_registros.append({
            'modelo': 'KNN (Com Scaler)',
            'configuracao': f"k={k}, weights=uniform",
            'cv_acc_mean': res_scaled['test_accuracy'].mean(),
            'cv_f1_mean': res_scaled['test_f1_macro'].mean()
        })

    # KNN SEM escalonamento (para provar sensibilidade teórica e experimental)
    prep_no_scaler = ColumnTransformer(transformers=[
        ('num', 'passthrough', num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ('bin', 'passthrough', bin_cols)
    ])
    for k in [5, 11]:
        pipe_unscaled = Pipeline([('prep', prep_no_scaler), ('clf', KNeighborsClassifier(n_neighbors=k))])
        res_unscaled = cross_validate(pipe_unscaled, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                      scoring=['accuracy', 'f1_macro'])
        estudo_registros.append({
            'modelo': 'KNN (SEM Scaler)',
            'configuracao': f"k={k}, weights=uniform (raw features)",
            'cv_acc_mean': res_unscaled['test_accuracy'].mean(),
            'cv_f1_mean': res_unscaled['test_f1_macro'].mean()
        })

    # 5.3 SVM: comparação de kernels (RBF vs Linear) e regularização C
    print("  * Investigando SVM (Kernel RBF vs Linear e valores de C)...")
    for kernel in ['rbf', 'linear']:
        for C_val in [0.5, 1.0, 3.4]:
            clf = SVC(kernel=kernel, C=C_val, random_state=RANDOM_STATE)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'SVM',
                'configuracao': f"kernel={kernel}, C={C_val}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean()
            })

    # 5.4 Random Forest: n_estimators e complexidade (max_depth)
    print("  * Investigando Random Forest (número de árvores e profundidade máxima)...")
    for n_est in [50, 100, 200]:
        for md in [10, 25, None]:
            clf = RandomForestClassifier(n_estimators=n_est, max_depth=md, random_state=RANDOM_STATE, n_jobs=-1)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'Random Forest',
                'configuracao': f"n_estimators={n_est}, max_depth={md}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean()
            })

    # 5.5 AdaBoost: n_estimators e learning_rate
    print("  * Investigando AdaBoost (estimadores e taxa de aprendizado)...")
    for n_est in [50, 100, 150]:
        for lr in [0.3, 0.5, 1.0]:
            clf = AdaBoostClassifier(n_estimators=n_est, learning_rate=lr, random_state=RANDOM_STATE)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'AdaBoost',
                'configuracao': f"n_estimators={n_est}, lr={lr}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean()
            })

    df_estudo = pd.DataFrame(estudo_registros)
    df_estudo.to_csv(os.path.join(OUTPUT_DIR, 'hiperparametros_busca.csv'), index=False)
    print("  * Estudo de hiperparâmetros salvo em figures/hiperparametros_busca.csv.")

    # ============================================================
    # 6. MODELOS FINAIS: VALIDAÇÃO CRUZADA DE 5 DOBRAS
    # ============================================================
    print("\n[5/7] Avaliando os Modelos Finais em Validação Cruzada (5-Fold CV no Treino)...")

    # Modelos calibrados com base na investigação
    modelos_cv = {
        'Baseline (mais frequente)': DummyClassifier(strategy='most_frequent'),
        'Baseline (aleatório)': DummyClassifier(strategy='stratified', random_state=RANDOM_STATE),
        'Árvore de Decisão': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(),
        'SVM': SVC(random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        'AdaBoost': AdaBoostClassifier(random_state=RANDOM_STATE)
    }

    # Modelos ajustados para o teste final
    modelos_teste = {
        'Baseline (mais frequente)': DummyClassifier(strategy='most_frequent'),
        'Baseline (aleatório)': DummyClassifier(strategy='stratified', random_state=RANDOM_STATE),
        'Árvore de Decisão': DecisionTreeClassifier(max_depth=10, criterion='entropy', random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(n_neighbors=11, weights='distance'),
        'SVM': SVC(C=3.4, kernel='rbf', random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=25, random_state=RANDOM_STATE, n_jobs=-1),
        'AdaBoost': AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE)
    }

    scoring_cv = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    cv_registros = []

    for nome, clf in modelos_cv.items():
        pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
        scores = cross_validate(
            pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
            scoring=scoring_cv, n_jobs=-1 if 'Random Forest' not in nome else 1
        )
        cv_registros.append({
            'model': nome,
            'accuracy_mean': scores['test_accuracy'].mean(),
            'accuracy_std': scores['test_accuracy'].std(),
            'precision_mean': scores['test_precision_macro'].mean(),
            'precision_std': scores['test_precision_macro'].std(),
            'recall_mean': scores['test_recall_macro'].mean(),
            'recall_std': scores['test_recall_macro'].std(),
            'f1_mean': scores['test_f1_macro'].mean(),
            'f1_std': scores['test_f1_macro'].std()
        })
        print(f"  * {nome:<26} -> Acc: {scores['test_accuracy'].mean():.4f} (±{scores['test_accuracy'].std():.4f}) | F1-Macro: {scores['test_f1_macro'].mean():.4f}")

    df_cv = pd.DataFrame(cv_registros)
    df_cv.to_csv(os.path.join(OUTPUT_DIR, 'resultados_cv.csv'), index=False)
    print("  * Tabela de Validação Cruzada salva em figures/resultados_cv.csv.")

    # ============================================================
    # 7. AVALIAÇÃO FINAL NO CONJUNTO DE TESTE HOLDOUT
    # ============================================================
    print("\n[6/7] Treinando no Conjunto de Treino Completo e Avaliando no Teste Holdout...")

    teste_registros = []
    classes_labels = sorted(y.unique())

    for nome, clf in modelos_teste.items():
        pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

        teste_registros.append({
            'model': nome,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1
        })
        print(f"  * {nome:<26} -> Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

        # Gerar Matriz de Confusão
        cm = confusion_matrix(y_test, y_pred, labels=classes_labels)
        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes_labels)
        disp.plot(cmap='Blues', ax=ax, colorbar=False)
        ax.set_title(f"Matriz de Confusão - {nome}", fontsize=11, fontweight='bold')
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        nome_arquivo = f"cm_{slug(nome)}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, nome_arquivo), dpi=300)
        plt.close()

    df_teste = pd.DataFrame(teste_registros)
    df_teste.to_csv(os.path.join(OUTPUT_DIR, 'resultados_teste.csv'), index=False)
    print("  * Tabela de Teste salva em figures/resultados_teste.csv.")
    print("  * Matrizes de confusão salvas em figures/cm_*.png.")

    # ============================================================
    # 8. GRÁFICOS COMPARATIVOS DE DESEMPENHO
    # ============================================================
    print("\n[7/7] Gerando gráficos comparativos de métricas...")

    # 8.1 Comparativo na Validação Cruzada (F1-Macro com barra de erro)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    df_cv_modelos = df_cv[~df_cv['model'].str.contains('Baseline')].copy()
    ax.bar(df_cv_modelos['model'], df_cv_modelos['f1_mean'], yerr=df_cv_modelos['f1_std'],
           capsize=5, color=sns.color_palette('mako', len(df_cv_modelos)), edgecolor='black', alpha=0.85)
    ax.set_title("Desempenho dos Modelos em Validação Cruzada (5-Fold F1-Macro)", fontsize=12, fontweight='bold')
    ax.set_ylabel("F1-Score Macro Médio", fontsize=11)
    ax.set_ylim(0.5, 0.95)
    for i, row in enumerate(df_cv_modelos.itertuples()):
        ax.text(i, row.f1_mean + 0.015, f"{row.f1_mean:.3f}\n(±{row.f1_std:.3f})",
                ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '06_comparacao_modelos_cv.png'), dpi=300)
    plt.close()

    # 8.2 Comparativo no Teste Holdout (Todas as Métricas)
    fig, ax = plt.subplots(figsize=(10, 5))
    df_melt = pd.melt(
        df_teste[~df_teste['model'].str.contains('Baseline')],
        id_vars=['model'],
        value_vars=['accuracy', 'precision', 'recall', 'f1_score'],
        var_name='Métrica', value_name='Valor'
    )
    metric_map = {'accuracy': 'Acurácia', 'precision': 'Precisão Macro',
                  'recall': 'Revocação Macro', 'f1_score': 'F1 Macro'}
    df_melt['Métrica'] = df_melt['Métrica'].map(metric_map)

    sns.barplot(data=df_melt, x='model', y='Valor', hue='Métrica', palette='tab10', ax=ax)
    ax.set_title("Comparação Multimétrica no Conjunto de Teste Reservado (Holdout)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Pontuação (0.0 a 1.0)", fontsize=11)
    ax.set_xlabel("Modelo", fontsize=11)
    ax.set_ylim(0.6, 0.9)
    ax.legend(title="", bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '07_comparacao_modelos_teste.png'), dpi=300)
    plt.close()

    print("  * Gráficos comparativos salvos com sucesso.")
    print("\n" + "=" * 80)
    print("EXECUÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 80)


if __name__ == '__main__':
    main()
