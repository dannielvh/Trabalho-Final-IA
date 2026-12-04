"""
Testes unitários e de integração para o CLONALG (Problema 33).
Verifica:
- Criação e inicialização do repertório de anticorpos (viabilidade)
- Clonagem proporcional ao ranking de afinidade
- Hipermutação inversamente proporcional à afinidade e preservação de viabilidade
- Respeito ao orçamento de avaliações (max_evaluations)
- Monotonicidade da melhor afinidade e determinismo com semente fixa
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.optimization.problem import GeneSelectionProblem
from src.optimization.immune import CLONALG, CLONALGResult


def test_immune_initialization():
    prob = GeneSelectionProblem(n_samples=40, n_features=30, n_informative=5, seed=42)
    algo = CLONALG(problem=prob, pop_size=15, max_evaluations=100, seed=123)

    pop = algo.initialize_population()
    assert pop.shape == (15, 30)
    assert pop.dtype == np.int8
    for ab in pop:
        assert np.sum(ab) >= 1
    print("[OK] test_immune_initialization")


def test_cloning_and_hypermutation():
    prob = GeneSelectionProblem(n_samples=40, n_features=30, n_informative=5, seed=42)
    algo = CLONALG(problem=prob, pop_size=20, beta=0.5, rho=2.0, min_mutation_rate=0.02, max_mutation_rate=0.2, seed=42)

    # Ranking 1 deve gerar mais clones que ranking 5
    assert algo.clone_count(1) >= algo.clone_count(5) >= 1

    # Afinidade maior deve ter taxa de mutação menor
    rate_best = algo.compute_mutation_rate(1.0)
    rate_worst = algo.compute_mutation_rate(0.0)
    assert rate_best < rate_worst

    # Hipermutação em vetor quase zerado deve manter viabilidade
    ab = np.zeros(30, dtype=np.int8)
    ab[0] = 1
    mut = algo.hypermutate(ab, mutation_rate=0.1)
    assert mut.shape == (30,)
    assert np.sum(mut) >= 1
    print("[OK] test_cloning_and_hypermutation")


def test_clonalg_budget_and_execution():
    prob = GeneSelectionProblem(n_samples=50, n_features=40, n_informative=6, seed=42)
    budget = 75
    algo = CLONALG(
        problem=prob,
        pop_size=12,
        n_select=6,
        max_evaluations=budget,
        seed=123,
    )

    res = algo.run()

    assert isinstance(res, CLONALGResult)
    assert res.total_evaluations <= budget
    assert res.is_valid is True
    assert res.best_num_selected >= 1
    assert 0.0 <= res.best_fitness <= 1.0
    assert 0.0 <= res.best_f1_score <= 1.0
    assert len(res.history) > 0
    assert res.execution_time_sec > 0.0

    best_hist = [entry["best_fitness"] for entry in res.history]
    for i in range(1, len(best_hist)):
        assert best_hist[i] >= best_hist[i - 1] - 1e-9

    print(
        f"[OK] test_clonalg_budget_and_execution: Total Evals={res.total_evaluations}, "
        f"Gerações={res.total_generations}, Best Fit={res.best_fitness:.4f}, "
        f"Genes={res.best_num_selected}/{prob.n_features}"
    )


def test_clonalg_determinism():
    prob1 = GeneSelectionProblem(n_samples=50, n_features=30, n_informative=5, seed=42)
    algo1 = CLONALG(problem=prob1, pop_size=10, n_select=5, max_evaluations=60, seed=777)
    res1 = algo1.run()

    prob2 = GeneSelectionProblem(n_samples=50, n_features=30, n_informative=5, seed=42)
    algo2 = CLONALG(problem=prob2, pop_size=10, n_select=5, max_evaluations=60, seed=777)
    res2 = algo2.run()

    assert np.array_equal(res1.best_antibody, res2.best_antibody)
    assert res1.best_fitness == res2.best_fitness
    assert res1.total_evaluations == res2.total_evaluations
    print("[OK] test_clonalg_determinism: Reprodutibilidade estrita verificada com sucesso!")


if __name__ == "__main__":
    test_immune_initialization()
    test_cloning_and_hypermutation()
    test_clonalg_budget_and_execution()
    test_clonalg_determinism()
    print("\nTodos os testes unitarios do immune.py passaram com sucesso!")
