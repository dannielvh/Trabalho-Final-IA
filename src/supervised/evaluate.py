"""
Módulo de avaliação e visualização da Parte 1 (Aprendizado Supervisionado).

Concentra a análise exploratória (EDA), a busca de hiperparâmetros, a
validação cruzada de 5 dobras, a avaliação no teste holdout e os gráficos
comparativos. Todas as funções recebem caminhos de saída explícitos para
evitar dependência de caminhos absolutos da máquina.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .preprocess import NUM_COLS, RANDOM_STATE, TARGET_COL, slug


def plot_eda(df: pd.DataFrame, output_dir: str) -> None:
    """Gera as quatro figuras da análise exploratória."""
    os.makedirs(output_dir, exist_ok=True)

    # 3.1 Distribuição do Alvo
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts = df[TARGET_COL].value_counts()
    sns.barplot(x=counts.index, y=counts.values, palette='viridis', ax=ax)
    ax.set_title("Distribuição de Classes (Gêneros Musicais)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Gênero Musical", fontsize=11)
    ax.set_ylabel("Quantidade de Músicas", fontsize=11)
    for i, v in enumerate(counts.values):
        pct = (v / len(df)) * 100
        ax.text(i, v + 12, f"{v}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_target_distribuicao.png'), dpi=300)
    plt.close()

    # 3.2 Matriz de Correlação das Features Contínuas
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df[NUM_COLS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1,
                linewidths=0.5, cbar_kws={'label': 'Correlação de Pearson'}, ax=ax)
    ax.set_title("Matriz de Correlação de Pearson (Atributos Contínuos)", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_correlacao_heatmap.png'), dpi=300)
    plt.close()

    # 3.3 Boxplots Comparativos de Features Discriminantes
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    feat_destaque = ['acousticness', 'energy', 'loudness', 'danceability', 'instrumentalness', 'valence']
    for idx, feat in enumerate(feat_destaque):
        sns.boxplot(data=df, x=TARGET_COL, y=feat, palette='Set2', ax=axes[idx])
        axes[idx].set_title(f"Distribuição de {feat}", fontsize=11, fontweight='bold')
        axes[idx].set_xlabel("")
        axes[idx].tick_params(axis='x', rotation=30)
    plt.suptitle("Assinaturas Sonoras dos 6 Gêneros Musicais", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_boxplot_caracteristicas_sonoras.png'), dpi=300)
    plt.close()

    # 3.4 Distribuições de Densidade (KDE) de Energy e Acousticness
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.kdeplot(data=df, x='energy', hue=TARGET_COL, common_norm=False, palette='tab10', ax=axes[0])
    axes[0].set_title("Densidade de Energia por Gênero", fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Energy")
    sns.kdeplot(data=df, x='acousticness', hue=TARGET_COL, common_norm=False, palette='tab10', ax=axes[1])
    axes[1].set_title("Densidade de Acústica por Gênero", fontsize=11, fontweight='bold')
    axes[1].set_xlabel("Acousticness")
    plt.suptitle("Separação de Gêneros por Densidade Acústica", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_distribuicoes_densidade_kde.png'), dpi=300)
    plt.close()

    print("  * Figuras de EDA salvas com sucesso em src/results/figures/.")


def build_holdout_split(X, y, groups, random_state: int = RANDOM_STATE) -> dict:
    """Separa 80% desenvolvimento / 20% teste holdout, agrupado por artista."""
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(outer_sgkf.split(X, y, groups))

    split = {
        'train_idx': train_idx,
        'test_idx': test_idx,
        'X_train': X.iloc[train_idx],
        'y_train': y.iloc[train_idx],
        'groups_train': groups.iloc[train_idx],
        'X_test': X.iloc[test_idx],
        'y_test': y.iloc[test_idx],
        'groups_test': groups.iloc[test_idx],
    }

    print(f"  * Conjunto de Treino: {len(split['X_train'])} instâncias "
          f"({split['groups_train'].nunique()} artistas)")
    print(f"  * Conjunto de Teste : {len(split['X_test'])} instâncias "
          f"({split['groups_test'].nunique()} artistas)")
    artistas_intersec = set(split['groups_train']).intersection(set(split['groups_test']))
    print(f"  * Interseção de artistas entre treino e teste: {len(artistas_intersec)} (Zero Data Leakage)")

    return split


def run_hyperparameter_search(
    X_train,
    y_train,
    groups_train,
    preprocessor,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Executa a investigação de hiperparâmetros exigida na Seção 3.4 do edital."""
    estudo_registros = []
    inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)

    # 5.1 Árvore de Decisão: profundidade e critérios
    print("  * Investigando Árvore de Decisão (profundidades e critérios gini vs entropy)...")
    for crit in ['gini', 'entropy']:
        for depth in [3, 5, 8, 10, 15, None]:
            clf = DecisionTreeClassifier(max_depth=depth, criterion=crit, random_state=random_state)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'Árvore de Decisão',
                'configuracao': f"criterion={crit}, max_depth={depth}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean(),
            })

    # 5.2 KNN: múltiplos valores de k e influência do escalonamento (StandardScaler on/off)
    print("  * Investigando KNN (valores de k e impacto com/sem escalonamento)...")
    for k in [3, 5, 7, 11, 15, 21]:
        pipe_scaled = Pipeline([('prep', preprocessor), ('clf', KNeighborsClassifier(n_neighbors=k))])
        res_scaled = cross_validate(pipe_scaled, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                    scoring=['accuracy', 'f1_macro'])
        estudo_registros.append({
            'modelo': 'KNN (Com Scaler)',
            'configuracao': f"k={k}, weights=uniform",
            'cv_acc_mean': res_scaled['test_accuracy'].mean(),
            'cv_f1_mean': res_scaled['test_f1_macro'].mean(),
        })

    # KNN SEM escalonamento (para provar sensibilidade teórica e experimental)
    from .preprocess import build_preprocessor
    prep_no_scaler = build_preprocessor(with_scaler=False)
    for k in [5, 11]:
        pipe_unscaled = Pipeline([('prep', prep_no_scaler), ('clf', KNeighborsClassifier(n_neighbors=k))])
        res_unscaled = cross_validate(pipe_unscaled, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                      scoring=['accuracy', 'f1_macro'])
        estudo_registros.append({
            'modelo': 'KNN (SEM Scaler)',
            'configuracao': f"k={k}, weights=uniform (raw features)",
            'cv_acc_mean': res_unscaled['test_accuracy'].mean(),
            'cv_f1_mean': res_unscaled['test_f1_macro'].mean(),
        })

    # 5.3 SVM: comparação de kernels (RBF vs Linear) e regularização C
    print("  * Investigando SVM (Kernel RBF vs Linear e valores de C)...")
    for kernel in ['rbf', 'linear']:
        for C_val in [0.5, 1.0, 3.4]:
            clf = SVC(kernel=kernel, C=C_val, random_state=random_state)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'SVM',
                'configuracao': f"kernel={kernel}, C={C_val}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean(),
            })

    # 5.4 Random Forest: n_estimators e complexidade (max_depth)
    print("  * Investigando Random Forest (número de árvores e profundidade máxima)...")
    for n_est in [50, 100, 200]:
        for md in [10, 25, None]:
            clf = RandomForestClassifier(n_estimators=n_est, max_depth=md,
                                         random_state=random_state, n_jobs=-1)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'Random Forest',
                'configuracao': f"n_estimators={n_est}, max_depth={md}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean(),
            })

    # 5.5 AdaBoost: n_estimators e learning_rate
    print("  * Investigando AdaBoost (estimadores e taxa de aprendizado)...")
    for n_est in [50, 100, 150]:
        for lr in [0.3, 0.5, 1.0]:
            clf = AdaBoostClassifier(n_estimators=n_est, learning_rate=lr, random_state=random_state)
            pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
            res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
                                 scoring=['accuracy', 'f1_macro'])
            estudo_registros.append({
                'modelo': 'AdaBoost',
                'configuracao': f"n_estimators={n_est}, lr={lr}",
                'cv_acc_mean': res['test_accuracy'].mean(),
                'cv_f1_mean': res['test_f1_macro'].mean(),
            })

    return pd.DataFrame(estudo_registros)


def evaluate_cross_validation(
    modelos_finais: dict,
    X_train,
    y_train,
    groups_train,
    preprocessor,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Avalia os modelos finais com validação cruzada de 5 dobras no treino."""
    inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring_cv = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    cv_registros = []

    for nome, clf in modelos_finais.items():
        pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
        scores = cross_validate(
            pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf,
            scoring=scoring_cv, n_jobs=-1 if 'Random Forest' not in nome else 1,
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
            'f1_std': scores['test_f1_macro'].std(),
        })
        print(f"  * {nome:<26} -> Acc: {scores['test_accuracy'].mean():.4f} "
              f"(±{scores['test_accuracy'].std():.4f}) | F1-Macro: {scores['test_f1_macro'].mean():.4f}")

    return pd.DataFrame(cv_registros)


def evaluate_holdout(
    modelos_finais: dict,
    X_train,
    y_train,
    X_test,
    y_test,
    preprocessor,
    classes_labels,
    output_dir: str,
) -> pd.DataFrame:
    """Treina no treino completo e avalia uma única vez no teste holdout."""
    os.makedirs(output_dir, exist_ok=True)
    teste_registros = []

    for nome, clf in modelos_finais.items():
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
            'f1_score': f1,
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
        plt.savefig(os.path.join(output_dir, nome_arquivo), dpi=300)
        plt.close()

    return pd.DataFrame(teste_registros)


def plot_comparisons(df_cv: pd.DataFrame, df_teste: pd.DataFrame, output_dir: str) -> None:
    """Gera os gráficos comparativos de métricas (CV e holdout)."""
    os.makedirs(output_dir, exist_ok=True)

    # Comparativo na Validação Cruzada (F1-Macro com barra de erro)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    df_cv_modelos = df_cv[~df_cv['model'].str.contains('Baseline')].copy()
    ax.bar(df_cv_modelos['model'], df_cv_modelos['f1_mean'], yerr=df_cv_modelos['f1_std'],
           capsize=5, color=sns.color_palette('mako', len(df_cv_modelos)), edgecolor='black', alpha=0.85)
    ax.set_title("Desempenho dos Modelos em Validação Cruzada (5-Fold F1-Macro)",
                 fontsize=12, fontweight='bold')
    ax.set_ylabel("F1-Score Macro Médio", fontsize=11)
    ax.set_ylim(0.5, 0.95)
    for i, row in enumerate(df_cv_modelos.itertuples()):
        ax.text(i, row.f1_mean + 0.015, f"{row.f1_mean:.3f}\n(±{row.f1_std:.3f})",
                ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_comparacao_modelos_cv.png'), dpi=300)
    plt.close()

    # Comparativo no Teste Holdout (Todas as Métricas)
    fig, ax = plt.subplots(figsize=(10, 5))
    df_melt = pd.melt(
        df_teste[~df_teste['model'].str.contains('Baseline')],
        id_vars=['model'],
        value_vars=['accuracy', 'precision', 'recall', 'f1_score'],
        var_name='Métrica', value_name='Valor',
    )
    metric_map = {'accuracy': 'Acurácia', 'precision': 'Precisão Macro',
                  'recall': 'Revocação Macro', 'f1_score': 'F1 Macro'}
    df_melt['Métrica'] = df_melt['Métrica'].map(metric_map)

    sns.barplot(data=df_melt, x='model', y='Valor', hue='Métrica', palette='tab10', ax=ax)
    ax.set_title("Comparação Multimétrica no Conjunto de Teste Reservado (Holdout)",
                 fontsize=12, fontweight='bold')
    ax.set_ylabel("Pontuação (0.0 a 1.0)", fontsize=11)
    ax.set_xlabel("Modelo", fontsize=11)
    ax.set_ylim(0.6, 0.9)
    ax.legend(title="", bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_comparacao_modelos_teste.png'), dpi=300)
    plt.close()

    print("  * Gráficos comparativos salvos com sucesso.")
