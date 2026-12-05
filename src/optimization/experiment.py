"""
Módulo Experimental Comparativo para o Problema 33 (Parte 2 e Parte 3 do Edital).

Executa os três algoritmos meta-heurísticos implementados do zero:
  1. Algoritmo Genético (AG) — src/optimization/genetic.py
  2. Binary PSO (Enxame)    — src/optimization/swarm.py
  3. CLONALG (Imune)        — src/optimization/immune.py

Protocolo experimental (Seção 5 e Apêndice B do Edital):
- Mesma instância controlada, mesma função objetivo, mesmo Pipeline (StandardScaler + KNN k=3)
  e mesmo conjunto de teste final reservado (holdout 80/20).
- Orçamento idêntico de avaliações da função objetivo para todos os métodos (padrão: 1000).
- Mínimo de 10 execuções independentes por algoritmo com sementes registradas.
- Comparação com dois baselines de referência (Todos os Genes e Solução Aleatória Viável).
- Geração automática de tabelas (CSV e Markdown) e gráficos (curvas de convergência por
  avaliações e boxplots comparativos) em results/tables/ e results/figures/.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

try:
    from .problem import GeneSelectionProblem
    from .genetic import GeneticAlgorithm
    from .swarm import BinaryPSO
    from .immune import CLONALG
except (ImportError, ValueError):
    import sys
    sys.path.append(str(Path(__file__).parent))
    from problem import GeneSelectionProblem
    from genetic import GeneticAlgorithm
    from swarm import BinaryPSO
    from immune import CLONALG


DEFAULT_SEEDS: List[int] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]

# Instâncias controladas para avaliar a robustez dos três métodos.
# A primeira é a instância principal reportada no relatório; as demais variam
# tamanho amostral, dimensionalidade, número de genes informativos e ruído.
INSTANCES: List[Dict[str, Any]] = [
    {
        "id": "I1",
        "label": "Principal (N=100, D=300)",
        "n_samples": 100, "n_features": 300,
        "n_informative": 15, "n_redundant": 10,
        "alpha": 0.05, "instance_seed": 42,
    },
    {
        "id": "I2",
        "label": "Amostra maior (N=200, D=300)",
        "n_samples": 200, "n_features": 300,
        "n_informative": 20, "n_redundant": 15,
        "alpha": 0.05, "instance_seed": 123,
    },
    {
        "id": "I3",
        "label": "Alta dimensionalidade (N=100, D=500)",
        "n_samples": 100, "n_features": 500,
        "n_informative": 10, "n_redundant": 20,
        "alpha": 0.05, "instance_seed": 7,
    },
]


def interpolate_convergence(
    history: List[Dict[str, Any]],
    eval_grid: np.ndarray,
) -> np.ndarray:
    """
    Interpola (por último valor observado - step function) a curva de melhor fitness
    em uma grade fixa de avaliações da função objetivo.
    """
    evals = np.array([entry["evaluations"] for entry in history], dtype=float)
    best_fits = np.array([entry["best_fitness"] for entry in history], dtype=float)

    interpolated = np.zeros(len(eval_grid), dtype=float)
    for idx, target_eval in enumerate(eval_grid):
        valid_mask = evals <= target_eval
        if np.any(valid_mask):
            interpolated[idx] = best_fits[valid_mask][-1]
        else:
            interpolated[idx] = best_fits[0]
    return interpolated


def get_best_solution_vector(method_name: str, result: Any) -> np.ndarray:
    """Extrai o vetor binário vencedor do objeto de resultado de cada método."""
    if method_name == "AG":
        return result.best_chromosome
    if method_name == "Binary PSO":
        return result.best_position
    if method_name == "CLONALG":
        return result.best_antibody
    raise ValueError(f"Método desconhecido: {method_name}")


def run_single_method(
    method_name: str,
    problem: GeneSelectionProblem,
    seeds: List[int],
    max_evaluations: int,
    eval_grid: np.ndarray,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Executa um meta-heurístico sobre todas as sementes registradas e coleta métricas.
    """
    rows: List[Dict[str, Any]] = []
    curves: List[np.ndarray] = []

    for run_idx, seed in enumerate(seeds, start=1):
        if method_name == "AG":
            optimizer = GeneticAlgorithm(
                problem=problem,
                pop_size=40,
                max_evaluations=max_evaluations,
                seed=seed,
            )
        elif method_name == "Binary PSO":
            optimizer = BinaryPSO(
                problem=problem,
                n_particles=30,
                max_evaluations=max_evaluations,
                seed=seed,
            )
        elif method_name == "CLONALG":
            optimizer = CLONALG(
                problem=problem,
                pop_size=20,
                n_select=10,
                max_evaluations=max_evaluations,
                seed=seed,
            )
        else:
            raise ValueError(f"Método não suportado: {method_name}")

        res = optimizer.run()
        best_vec = get_best_solution_vector(method_name, res)
        test_res = problem.evaluate_on_test(best_vec, auto_repair=True)

        rows.append({
            "metodo": method_name,
            "execucao": run_idx,
            "seed": seed,
            "best_fitness_cv": float(res.best_fitness),
            "best_f1_cv": float(res.best_f1_score),
            "test_f1_score": float(test_res["test_f1_score"]),
            "test_accuracy": float(test_res["test_accuracy"]),
            "genes_selecionados": int(res.best_num_selected),
            "reducao_pct": float((1.0 - res.best_num_selected / problem.n_features) * 100.0),
            "viavel": bool(res.is_valid),
            "avaliacoes": int(res.total_evaluations),
            "tempo_seg": float(res.execution_time_sec),
        })

        curves.append(interpolate_convergence(res.history, eval_grid))

    return rows, np.vstack(curves)


def compute_baselines(problem: GeneSelectionProblem, seeds: List[int]) -> List[Dict[str, Any]]:
    """
    Avalia os dois baselines de referência na mesma instância (CV em dev + holdout em teste).
    """
    # Baseline 1: Todos os genes
    all_ones = np.ones(problem.n_features, dtype=np.int8)
    b_all_cv = problem.evaluate_baseline_all_features()
    b_all_test = problem.evaluate_on_test(all_ones, auto_repair=False)

    # Baseline 2: Média de soluções aleatórias viáveis nas mesmas sementes
    rnd_fits, rnd_f1s, rnd_test_f1s, rnd_test_accs, rnd_genes = [], [], [], [], []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        mask = (rng.rand(problem.n_features) < 0.1).astype(np.int8)
        if np.sum(mask) == 0:
            mask = problem.repair(mask)
        res_cv = problem.evaluate(mask, auto_repair=True)
        res_te = problem.evaluate_on_test(mask, auto_repair=True)
        rnd_fits.append(res_cv["fitness"])
        rnd_f1s.append(res_cv["f1_score"])
        rnd_test_f1s.append(res_te["test_f1_score"])
        rnd_test_accs.append(res_te["test_accuracy"])
        rnd_genes.append(res_cv["num_selected"])
    problem.reset_evaluation_count()

    return [
        {
            "metodo": "Baseline (Todos os Genes)",
            "melhor_fitness": float(b_all_cv["fitness"]),
            "media_fitness": float(b_all_cv["fitness"]),
            "desvio_fitness": 0.0,
            "mediana_fitness": float(b_all_cv["fitness"]),
            "iqr_fitness": 0.0,
            "media_f1_cv": float(b_all_cv["f1_score"]),
            "media_test_f1": float(b_all_test["test_f1_score"]),
            "media_test_acc": float(b_all_test["test_accuracy"]),
            "media_genes": float(b_all_cv["num_selected"]),
            "viabilidade_pct": 100.0,
            "media_avaliacoes": 1.0,
            "media_tempo_seg": 0.0,
        },
        {
            "metodo": "Baseline (Aleatório Viável)",
            "melhor_fitness": float(np.max(rnd_fits)),
            "media_fitness": float(np.mean(rnd_fits)),
            "desvio_fitness": float(np.std(rnd_fits, ddof=1)) if len(rnd_fits) > 1 else 0.0,
            "mediana_fitness": float(np.median(rnd_fits)),
            "iqr_fitness": float(np.percentile(rnd_fits, 75) - np.percentile(rnd_fits, 25)),
            "media_f1_cv": float(np.mean(rnd_f1s)),
            "media_test_f1": float(np.mean(rnd_test_f1s)),
            "media_test_acc": float(np.mean(rnd_test_accs)),
            "media_genes": float(np.mean(rnd_genes)),
            "viabilidade_pct": 100.0,
            "media_avaliacoes": 1.0,
            "media_tempo_seg": 0.0,
        },
    ]


def build_summary_table(
    df_runs: pd.DataFrame,
    baselines: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Consolida métricas estatísticas (média, desvio, mediana, IQR) por método."""
    summary_rows: List[Dict[str, Any]] = []

    if "instancia" in df_runs.columns:
        grupos = list(df_runs.groupby(["instancia", "metodo"], sort=False))
        chaves = [(inst, met) for (inst, met), _ in grupos]
    else:
        grupos = list(df_runs.groupby("metodo", sort=False))
        chaves = [(None, met) for met, _ in grupos]

    for (instancia, metodo), (_, grp) in zip(chaves, grupos):
        fits = grp["best_fitness_cv"].values
        q75, q25 = np.percentile(fits, [75, 25])
        linha = {
            "metodo": metodo,
            "melhor_fitness": float(np.max(fits)),
            "media_fitness": float(np.mean(fits)),
            "desvio_fitness": float(np.std(fits, ddof=1)) if len(fits) > 1 else 0.0,
            "mediana_fitness": float(np.median(fits)),
            "iqr_fitness": float(q75 - q25),
            "media_f1_cv": float(grp["best_f1_cv"].mean()),
            "media_test_f1": float(grp["test_f1_score"].mean()),
            "media_test_acc": float(grp["test_accuracy"].mean()),
            "media_genes": float(grp["genes_selecionados"].mean()),
            "viabilidade_pct": float(grp["viavel"].mean() * 100.0),
            "media_avaliacoes": float(grp["avaliacoes"].mean()),
            "media_tempo_seg": float(grp["tempo_seg"].mean()),
        }
        if instancia is not None:
            linha["instancia"] = instancia
        summary_rows.append(linha)

    summary_rows.extend(baselines)
    return pd.DataFrame(summary_rows)


def compute_statistical_tests(df_runs: pd.DataFrame) -> pd.DataFrame:
    """
    Teste de Mann-Whitney bilateral entre cada par de métodos, por instância,
    sobre o melhor fitness da CV das execuções independentes.
    """
    registros: List[Dict[str, Any]] = []
    if "instancia" in df_runs.columns:
        blocos = df_runs.groupby("instancia", sort=False)
    else:
        blocos = [("unica", df_runs)]

    for instancia, grp in blocos:
        metodos = [m for m in ["AG", "Binary PSO", "CLONALG"] if m in set(grp["metodo"])]
        for i, metodo_a in enumerate(metodos):
            for metodo_b in metodos[i + 1:]:
                amostra_a = grp.loc[grp["metodo"] == metodo_a, "best_fitness_cv"].values
                amostra_b = grp.loc[grp["metodo"] == metodo_b, "best_fitness_cv"].values
                if len(amostra_a) < 2 or len(amostra_b) < 2:
                    continue
                stat, p_valor = mannwhitneyu(amostra_a, amostra_b, alternative="two-sided")
                registros.append({
                    "instancia": instancia,
                    "metodo_a": metodo_a,
                    "metodo_b": metodo_b,
                    "u_stat": float(stat),
                    "p_value": float(p_valor),
                    "significativo_5pct": bool(p_valor < 0.05),
                    "melhor_media": metodo_a if np.mean(amostra_a) >= np.mean(amostra_b) else metodo_b,
                })
    return pd.DataFrame(registros)


def plot_instance_robustness(df_summary: pd.DataFrame, output_path: Path) -> None:
    """Barras agrupadas do fitness médio por instância e método."""
    if "instancia" not in df_summary.columns:
        return
    metodos = ["AG", "Binary PSO", "CLONALG"]
    instancias = [i for i in df_summary["instancia"].dropna().unique()]
    cores = {"AG": "#1f77b4", "Binary PSO": "#ff7f0e", "CLONALG": "#2ca02c"}

    fig, ax = plt.subplots(figsize=(9, 5))
    largura = 0.8 / max(1, len(metodos))
    x = np.arange(len(instancias))
    for idx, metodo in enumerate(metodos):
        vals = []
        for inst in instancias:
            linha = df_summary[(df_summary["instancia"] == inst) & (df_summary["metodo"] == metodo)]
            vals.append(float(linha["media_fitness"].iloc[0]) if not linha.empty else np.nan)
        ax.bar(x + idx * largura - 0.4 + largura / 2, vals, width=largura,
               label=metodo, color=cores[metodo], edgecolor="black", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(instancias)
    ax.set_ylabel("Fitness médio na CV (Desenvolvimento)")
    ax.set_xlabel("Instância")
    ax.set_title("Robustez dos Métodos em Múltiplas Instâncias", fontsize=12, fontweight="bold")
    ax.legend(title="Método")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_convergence(
    eval_grid: np.ndarray,
    curves_by_method: Dict[str, np.ndarray],
    baseline_all_fitness: float,
    output_path: Path,
) -> None:
    """
    Gera o gráfico de curvas de convergência (Fitness vs. Avaliações da Função Objetivo)
    mostrando média e faixa de +/- 1 desvio-padrão das execuções independentes.
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.grid(True, linestyle="--", alpha=0.4)

    colors = {"AG": "#1f77b4", "Binary PSO": "#ff7f0e", "CLONALG": "#2ca02c"}

    for method_name, mat in curves_by_method.items():
        mean_curve = np.mean(mat, axis=0)
        std_curve = np.std(mat, axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean_curve)
        color = colors.get(method_name, None)

        ax.plot(eval_grid, mean_curve, label=f"{method_name} (média)", linewidth=2.2, color=color)
        ax.fill_between(
            eval_grid,
            mean_curve - std_curve,
            mean_curve + std_curve,
            alpha=0.18,
            color=color,
        )

    ax.axhline(
        baseline_all_fitness,
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline Todos os Genes ({baseline_all_fitness:.4f})",
    )

    ax.set_title("Curva de Convergência — Problema 33 (Seleção de Genes)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Número de Avaliações da Função Objetivo", fontsize=11)
    ax.set_ylabel("Melhor Fitness f(x) na CV (Desenvolvimento)", fontsize=11)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_boxplots(df_runs: pd.DataFrame, output_path: Path) -> None:
    """
    Gera boxplots comparativos entre AG, Binary PSO e CLONALG para:
      1. Melhor Fitness f(x) na CV
      2. Quantidade de Genes Selecionados
      3. F1-Score no Conjunto de Teste Reservado (Holdout)
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    methods = list(df_runs["metodo"].unique())
    box_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    metrics = [
        ("best_fitness_cv", "Fitness Final f(x) (CV Dev)", "Fitness f(x)"),
        ("genes_selecionados", "Genes Selecionados", "Quantidade de Genes (de D)"),
        ("test_f1_score", "F1-Macro no Teste Reservado", "F1-Macro (Holdout)"),
    ]

    for ax, (col, title, ylabel) in zip(axes, metrics):
        data = [df_runs.loc[df_runs["metodo"] == m, col].values for m in methods]
        bp = ax.boxplot(data, tick_labels=methods, patch_artist=True)
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for idx, vals in enumerate(data, start=1):
            ax.scatter(np.full(len(vals), idx), vals, color="black", s=18, alpha=0.65, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Algoritmo")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Comparação Experimental — Problema 33 (Execuções Independentes)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_experiment(
    n_samples: int = 100,
    n_features: int = 300,
    n_informative: int = 15,
    n_redundant: int = 10,
    alpha: float = 0.05,
    instance_seed: int = 42,
    max_evaluations: int = 1000,
    seeds: Optional[List[int]] = None,
    output_dir: Optional[Path] = None,
    instances: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Executa o protocolo experimental completo e salva tabelas e figuras.

    Se ``instances`` não for fornecido, roda apenas uma instância construída a
    partir dos parâmetros escalares (compatibilidade retroativa). Caso contrário,
    avalia todos os métodos em cada instância e agrega os resultados.
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS

    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[2] / "results"

    if instances is None:
        instances = [{
            "id": "I1",
            "label": "Principal",
            "n_samples": n_samples,
            "n_features": n_features,
            "n_informative": n_informative,
            "n_redundant": n_redundant,
            "alpha": alpha,
            "instance_seed": instance_seed,
        }]

    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    summary_frames: List[pd.DataFrame] = []
    per_instance: List[Dict[str, Any]] = []

    for inst in instances:
        inst_id = inst["id"]
        print(f"\n=== Instância {inst_id}: {inst.get('label', '')} ===")
        problem = GeneSelectionProblem(
            n_samples=inst.get("n_samples", n_samples),
            n_features=inst.get("n_features", n_features),
            n_informative=inst.get("n_informative", n_informative),
            n_redundant=inst.get("n_redundant", n_redundant),
            alpha=inst.get("alpha", alpha),
            seed=inst.get("instance_seed", instance_seed),
        )

        baselines = compute_baselines(problem, seeds)
        for baseline in baselines:
            baseline["instancia"] = inst_id

        eval_grid = np.linspace(1, max_evaluations, 50)
        rows_inst: List[Dict[str, Any]] = []
        curves_by_method: Dict[str, np.ndarray] = {}

        for method_name in ["AG", "Binary PSO", "CLONALG"]:
            print(f"Executando {method_name} ({len(seeds)} sementes, "
                  f"orçamento={max_evaluations} avaliações)...")
            rows, curves = run_single_method(
                method_name=method_name,
                problem=problem,
                seeds=seeds,
                max_evaluations=max_evaluations,
                eval_grid=eval_grid,
            )
            for row in rows:
                row["instancia"] = inst_id
            rows_inst.extend(rows)
            curves_by_method[method_name] = curves

        df_runs_inst = pd.DataFrame(rows_inst)
        df_summary_inst = build_summary_table(df_runs_inst, baselines)

        all_rows.extend(rows_inst)
        summary_frames.append(df_summary_inst)
        per_instance.append({
            "inst": inst,
            "df_runs": df_runs_inst,
            "curves": curves_by_method,
            "baselines": baselines,
            "eval_grid": eval_grid,
        })

    df_runs = pd.DataFrame(all_rows)
    df_summary = pd.concat(summary_frames, ignore_index=True)

    # Ordena colunas deixando a instância em primeiro lugar
    cols_runs = ["instancia"] + [c for c in df_runs.columns if c != "instancia"]
    cols_summary = ["instancia"] + [c for c in df_summary.columns if c != "instancia"]
    df_runs = df_runs[cols_runs]
    df_summary = df_summary[cols_summary]

    # Salva tabelas em CSV
    df_runs.to_csv(tables_dir / "runs_detalhados.csv", index=False)
    df_summary.to_csv(tables_dir / "resumo_comparativo.csv", index=False)

    # Markdown com uma seção por instância
    with open(tables_dir / "resumo_comparativo.md", "w", encoding="utf-8") as f:
        f.write("# Resumo Comparativo — Problema 33 (Seleção de Genes)\n\n")
        f.write(f"- **Orçamento:** {max_evaluations} avaliações por execução\n")
        f.write(f"- **Sementes ({len(seeds)}):** {seeds}\n")
        f.write(f"- **Instâncias ({len(instances)}):** "
                + "; ".join(f"{i['id']} ({i.get('label', '')})" for i in instances) + "\n\n")
        for inst in instances:
            sub = df_summary[df_summary["instancia"] == inst["id"]].drop(columns=["instancia"])
            f.write(f"## Instância {inst['id']} — {inst.get('label', '')}\n\n")
            f.write(f"- N={inst.get('n_samples', n_samples)} amostras (80% dev / 20% teste), "
                    f"D={inst.get('n_features', n_features)} genes, "
                    f"alpha={inst.get('alpha', alpha)}, seed={inst.get('instance_seed', instance_seed)}\n\n")
            f.write(sub.to_markdown(index=False, floatfmt=".4f") + "\n\n")

    # Figuras canônicas usam a instância principal (primeira)
    primaria = per_instance[0]
    plot_convergence(
        eval_grid=primaria["eval_grid"],
        curves_by_method=primaria["curves"],
        baseline_all_fitness=primaria["baselines"][0]["media_fitness"],
        output_path=figures_dir / "curva_convergencia.png",
    )
    plot_boxplots(df_runs=primaria["df_runs"], output_path=figures_dir / "boxplot_fitness_e_genes.png")

    # Figuras adicionais por instância (quando houver mais de uma)
    if len(per_instance) > 1:
        for item in per_instance[1:]:
            inst_id = item["inst"]["id"].lower()
            plot_convergence(
                eval_grid=item["eval_grid"],
                curves_by_method=item["curves"],
                baseline_all_fitness=item["baselines"][0]["media_fitness"],
                output_path=figures_dir / f"curva_convergencia_{inst_id}.png",
            )
            plot_boxplots(df_runs=item["df_runs"],
                          output_path=figures_dir / f"boxplot_{inst_id}.png")
        plot_instance_robustness(df_summary, figures_dir / "robustez_instancias.png")

    # Testes estatísticos de Mann-Whitney por instância
    df_stats = compute_statistical_tests(df_runs)
    if not df_stats.empty:
        df_stats.to_csv(tables_dir / "testes_estatisticos.csv", index=False)

    return df_runs, df_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Protocolo experimental comparativo do Problema 33.")
    parser.add_argument("--max-evals", type=int, default=1000, help="Orçamento de avaliações por execução.")
    parser.add_argument("--n-seeds", type=int, default=10, help="Quantidade de sementes independentes.")
    parser.add_argument("--single-instance", action="store_true",
                        help="Roda apenas a instância principal (padrão: todas as três).")
    args = parser.parse_args()

    selected_seeds = DEFAULT_SEEDS[: args.n_seeds] if args.n_seeds <= len(DEFAULT_SEEDS) else [
        101 + i for i in range(args.n_seeds)
    ]

    selected_instances = INSTANCES[:1] if args.single_instance else INSTANCES
    _, summary = run_experiment(
        max_evaluations=args.max_evals,
        seeds=selected_seeds,
        instances=selected_instances,
    )
    print("\n" + "=" * 75)
    print("RESUMO COMPARATIVO CONSOLIDADO:")
    print("=" * 75)
    print(summary.to_string(index=False))
