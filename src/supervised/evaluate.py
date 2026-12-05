"""
Módulo de avaliação e visualização da Parte 1 (Aprendizado Supervisionado).

Concentra a análise exploratória (EDA), a busca de hiperparâmetros, a
validação cruzada de 5 dobras, a avaliação no teste holdout e os gráficos
comparativos. Todas as funções recebem caminhos de saída explícitos para
evitar dependência de caminhos absolutos da máquina.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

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

    print("  * Figuras de EDA salvas com sucesso em results/figures/.")


def plot_eda_categorical(df: pd.DataFrame, output_dir: str, tables_dir: str) -> None:
    """EDA dos atributos categóricos/binários: figura interpretável + tabela CSV."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    df = df.copy()
    df['explicit_num'] = df['explicit'].map({'True': 1, 'False': 0, True: 1, False: 0}).astype(float)
    df['mode_num'] = df['mode'].astype(float)
    df['is_4_4'] = (df['time_signature'] == 4).astype(float)

    colunas = ['explicit', 'mode', 'time_signature', 'key']
    tabelas = {}
    for col in colunas:
        ct = pd.crosstab(df[TARGET_COL], df[col], normalize='index') * 100.0
        ct.index.name = TARGET_COL
        tabelas[col] = ct
    with open(os.path.join(tables_dir, 'eda_categorica.csv'), 'w', encoding='utf-8') as f:
        for col, ct in tabelas.items():
            f.write(f"# {col} (% dentro de cada gênero)\n")
            ct.to_csv(f, float_format='%.2f')
            f.write("\n")

    ordem = df[TARGET_COL].value_counts().index.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    dados = [
        ('explicit_num', '% faixas explícitas', '#e76f51'),
        ('mode_num', '% escala maior (mode=1)', '#2a9d8f'),
        ('is_4_4', '% compasso 4/4', '#264653'),
    ]
    for ax, (col, titulo, cor) in zip(axes, dados):
        medias = df.groupby(TARGET_COL)[col].mean().reindex(ordem) * 100.0
        sns.barplot(x=medias.index, y=medias.values, color=cor, ax=ax)
        for i, v in enumerate(medias.values):
            ax.text(i, v + 1.2, f"{v:.1f}%", ha='center', va='bottom', fontsize=8)
        ax.set_title(titulo, fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Percentual (%)')
        ax.tick_params(axis='x', rotation=35)
        ax.set_ylim(0, 105)

    plt.suptitle("Perfil dos Atributos Categóricos e Binários por Gênero",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_eda_categorica.png'), dpi=300)
    plt.close()
    print("  * EDA categórica salva em results/figures/05_eda_categorica.png e results/tables/eda_categorica.csv.")


def plot_scaling_experiment(df_estudo: pd.DataFrame, output_dir: str) -> None:
    """Gráfico comparando o F1-Macro do KNN com e sem StandardScaler em função de k."""
    os.makedirs(output_dir, exist_ok=True)
    df_knn = df_estudo[df_estudo['modelo'].str.contains('KNN', na=False)].copy()
    if df_knn.empty:
        return

    def extrair_k(config: str) -> float:
        match = re.search(r'k=(\d+)', str(config))
        return float(match.group(1)) if match else np.nan

    df_knn['k'] = df_knn['configuracao'].apply(extrair_k)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    estilos = {
        'KNN (Com Scaler)': ('#1f77b4', 'o', 'Com StandardScaler'),
        'KNN (SEM Scaler)': ('#d62728', 's', 'Sem StandardScaler'),
    }
    for modelo, (cor, marcador, rotulo) in estilos.items():
        sub = df_knn[df_knn['modelo'] == modelo].sort_values('k')
        if sub.empty:
            continue
        ax.plot(sub['k'], sub['cv_f1_mean'], marker=marcador, color=cor,
                linewidth=2, label=rotulo)
        for k, f1 in zip(sub['k'], sub['cv_f1_mean']):
            ax.annotate(f"{f1:.3f}", (k, f1), textcoords='offset points',
                        xytext=(0, 7), ha='center', fontsize=8, color=cor)

    ax.set_title("Impacto do Escalonamento no KNN (F1-Macro na Validação Cruzada)",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel("Número de vizinhos (k)")
    ax.set_ylabel("F1-Macro médio (5-Fold CV)")
    ax.legend(title='Configuração')
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '08_escalonamento_knn.png'), dpi=300)
    plt.close()
    print("  * Gráfico de escalonamento do KNN salvo em results/figures/08_escalonamento_knn.png.")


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


def _obter_scores(pipe, X):
    """Retorna escores por classe (probabilidade ou decisão) para o cálculo de ROC-AUC."""
    if hasattr(pipe, 'predict_proba'):
        return pipe.predict_proba(X)
    return pipe.decision_function(X)


def plot_roc_curves(y_test, scores_by_model: dict, classes, output_path: str) -> None:
    """Curvas ROC macro (one-vs-rest) para cada modelo no conjunto de teste."""
    y_bin = label_binarize(y_test, classes=list(classes))
    n_classes = y_bin.shape[1]
    if n_classes < 2:
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    for nome, scores in scores_by_model.items():
        scores = np.asarray(scores)
        if scores.ndim == 1:
            continue
        all_fpr = np.unique(np.concatenate([
            roc_curve(y_bin[:, i], scores[:, i])[0] for i in range(n_classes)
        ]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], scores[:, i])
            mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
        mean_tpr /= n_classes
        auc_macro = auc(all_fpr, mean_tpr)
        ax.plot(all_fpr, mean_tpr, linewidth=2,
                label=f"{nome} (AUC={auc_macro:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Aleatório (AUC=0.500)')
    ax.set_title("Curvas ROC Macro (One-vs-Rest) no Teste Reservado",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel("Taxa de Falsos Positivos")
    ax.set_ylabel("Taxa de Verdadeiros Positivos")
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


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
    scores_by_model = {}

    for nome, clf in modelos_finais.items():
        pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

        try:
            scores = _obter_scores(pipe, X_test)
            y_bin = label_binarize(y_test, classes=list(pipe.classes_))
            if np.asarray(scores).ndim == 2:
                roc_auc = roc_auc_score(y_bin, scores, average='macro', multi_class='ovr')
                scores_by_model[nome] = scores
            else:
                roc_auc = np.nan
        except (ValueError, AttributeError):
            roc_auc = np.nan

        teste_registros.append({
            'model': nome,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'roc_auc': roc_auc,
        })
        print(f"  * {nome:<26} -> Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} "
              f"| F1: {f1:.4f} | AUC: {roc_auc:.4f}")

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

    plot_roc_curves(y_test, scores_by_model, classes_labels,
                    os.path.join(output_dir, '09_curvas_roc.png'))
    print("  * Curvas ROC macro salvas em results/figures/09_curvas_roc.png.")

    return pd.DataFrame(teste_registros)


def export_decision_tree(
    modelos_finais: dict,
    X_train,
    y_train,
    preprocessor,
    figures_dir: str,
    tables_dir: str,
    max_depth: int = 3,
) -> None:
    """Treina a Árvore de Decisão final e exporta figura, regras e limiares (reprodutível)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    clf = modelos_finais['Árvore de Decisão']
    pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
    pipe.fit(X_train, y_train)

    arvore = pipe.named_steps['clf']
    prep = pipe.named_steps['prep']
    feature_names = list(prep.get_feature_names_out())
    nomes_limpos = [f.split('__', 1)[-1] for f in feature_names]

    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(
        arvore, max_depth=max_depth, feature_names=nomes_limpos,
        class_names=[str(c) for c in arvore.classes_], filled=True,
        rounded=True, fontsize=8, ax=ax,
    )
    ax.set_title("Árvore de Decisão (primeiros 3 níveis) — Gêneros Musicais",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, '10_arvore_decisao.png'), dpi=300)
    plt.close()

    regras = export_text(arvore, feature_names=nomes_limpos, max_depth=max_depth)
    with open(os.path.join(tables_dir, 'arvore_regras.txt'), 'w', encoding='utf-8') as f:
        f.write(regras)

    # Converte limiares padronizados de volta para a escala original das variáveis numéricas
    scaler = prep.named_transformers_.get('num')
    medias = getattr(scaler, 'mean_', None)
    escalas = getattr(scaler, 'scale_', None)
    mapa_original = {}
    if medias is not None and escalas is not None:
        for idx, col in enumerate(NUM_COLS):
            mapa_original[f'num__{col}'] = (float(medias[idx]), float(escalas[idx]))

    tree_ = arvore.tree_
    parent_map = {}
    for pid in range(tree_.node_count):
        for child in (tree_.children_left[pid], tree_.children_right[pid]):
            if child >= 0:
                parent_map[child] = pid

    registros = []
    for node_id in range(tree_.node_count):
        feat_idx = tree_.feature[node_id]
        if feat_idx < 0:
            continue
        profundidade = 0
        atual = node_id
        while atual in parent_map:
            atual = parent_map[atual]
            profundidade += 1
        if profundidade > max_depth:
            continue
        fname = feature_names[feat_idx]
        limiar = float(tree_.threshold[node_id])
        limiar_original = None
        if fname in mapa_original:
            mu, sigma = mapa_original[fname]
            limiar_original = mu + limiar * sigma
        registros.append({
            'node_id': node_id,
            'depth': profundidade,
            'feature': nomes_limpos[feat_idx],
            'threshold_padronizado': limiar,
            'threshold_original': limiar_original,
            'samples': int(tree_.n_node_samples[node_id]),
            'impurity': float(tree_.impurity[node_id]),
        })

    pd.DataFrame(registros).to_csv(
        os.path.join(tables_dir, 'arvore_limiares.csv'), index=False, encoding='utf-8'
    )
    print("  * Árvore reproduzível salva: 10_arvore_decisao.png, arvore_regras.txt, arvore_limiares.csv.")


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
