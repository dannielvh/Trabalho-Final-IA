"""
Teste de validação (smoke test) para o módulo experimental comparativo (experiment.py).
Verifica se as execuções, geração de tabelas (CSV/MD) e gráficos (PNG) funcionam
corretamente em uma instância reduzida.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.optimization.experiment import run_experiment


def test_experiment_pipeline_smoke():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        df_runs, df_summary = run_experiment(
            n_samples=50,
            n_features=30,
            n_informative=5,
            n_redundant=3,
            max_evaluations=45,
            seeds=[101, 102],
            output_dir=out_dir,
        )

        # 3 métodos x 2 sementes = 6 linhas de execução
        assert len(df_runs) == 6
        assert set(df_runs["metodo"].unique()) == {"AG", "Binary PSO", "CLONALG"}
        assert bool(df_runs["viavel"].all()) is True

        # 3 métodos + 2 baselines = 5 linhas no resumo
        assert len(df_summary) == 5

        # Verifica arquivos gerados
        assert (out_dir / "tables" / "runs_detalhados.csv").exists()
        assert (out_dir / "tables" / "resumo_comparativo.csv").exists()
        assert (out_dir / "tables" / "resumo_comparativo.md").exists()
        assert (out_dir / "figures" / "curva_convergencia.png").exists()
        assert (out_dir / "figures" / "boxplot_fitness_e_genes.png").exists()

        print("[OK] test_experiment_pipeline_smoke: tabelas e gráficos gerados com sucesso!")


if __name__ == "__main__":
    test_experiment_pipeline_smoke()
    print("\nTodos os testes do experiment.py passaram com sucesso!")
