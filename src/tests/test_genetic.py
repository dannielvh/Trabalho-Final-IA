"""
Testes unitários e de integração para o Algoritmo Genético (Problema 33).
Verifica:
- Inicialização da população e viabilidade inicial
- Operadores de crossover e mutação
- Respeito ao orçamento de avaliações (max_evaluations)
- Determinismo com semente fixa
- Estrutura completa do resultado e histórico de convergência
"""

import sys
import os
import numpy as np

# Adiciona o diretório raiz ao path para importar src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.optimization.problem import GeneSelectionProblem
from src.optimization.genetic import GeneticAlgorithm, GAResult


def test_ga_initialization():
    prob = GeneSelectionProblem(n_samples=50, n_features=30, n_informative=5, seed=42)
    ga = GeneticAlgorithm(problem=prob, pop_size=20, max_evaluations=100, seed=123)

    pop = ga.initialize_population()
    assert pop.shape == (20, 30)
    assert pop.dtype == np.int8

    # Nenhum indivíduo pode ser vazio (todos zeros)
    for ind in pop:
        assert np.sum(ind) >= 1
    print("[OK] test_ga_initialization")


def test_crossover_operators():
    prob = GeneSelectionProblem(n_samples=50, n_features=20, n_informative=5, seed=42)

    # Teste de Crossover Uniforme com p_c = 1.0
    ga_uni = GeneticAlgorithm(problem=prob, crossover_prob=1.0, crossover_type="uniform", seed=99)
    p1 = np.ones(20, dtype=np.int8)
    p2 = np.zeros(20, dtype=np.int8)
    c1, c2 = ga_uni.crossover(p1, p2)
    assert len(c1) == 20 and len(c2) == 20
    assert not np.array_equal(c1, p1) or not np.array_equal(c2, p2)

    # Teste de Crossover Dois Pontos com p_c = 1.0
    ga_2pt = GeneticAlgorithm(problem=prob, crossover_prob=1.0, crossover_type="two_point", seed=99)
    c3, c4 = ga_2pt.crossover(p1, p2)
    assert len(c3) == 20 and len(c4) == 20
    print("[OK] test_crossover_operators")


def test_mutation_operator():
    prob = GeneSelectionProblem(n_samples=50, n_features=20, n_informative=5, seed=42)
    ga = GeneticAlgorithm(problem=prob, mutation_prob=1.0, seed=42)

    # Vetor com um único bit ativo no índice 0
    ind = np.zeros(20, dtype=np.int8)
    ind[0] = 1

    # Com mutation_prob=1.0, todos os bits invertem
    mut = ga.mutate(ind)
    assert mut[0] == 0
    assert np.all(mut[1:] == 1)

    # Teste do reparo caso mutação resulte em vetor nulo
    ga_zero = GeneticAlgorithm(problem=prob, mutation_prob=0.0, seed=42)
    # Força mutação em vetor zerado
    repaired_mut = ga_zero.mutate(np.zeros(20, dtype=np.int8))
    assert np.sum(repaired_mut) >= 1
    print("[OK] test_mutation_operator")


def test_ga_budget_and_execution():
    prob = GeneSelectionProblem(n_samples=50, n_features=40, n_informative=6, seed=42)
    budget = 80
    ga = GeneticAlgorithm(
        problem=prob,
        pop_size=20,
        max_evaluations=budget,
        tournament_size=3,
        elitism_count=2,
        seed=123,
    )

    res = ga.run()

    # Validações estruturais do resultado
    assert isinstance(res, GAResult)
    assert res.total_evaluations <= budget
    assert res.is_valid is True
    assert res.best_num_selected >= 1
    assert 0.0 <= res.best_fitness <= 1.0
    assert 0.0 <= res.best_f1_score <= 1.0
    assert len(res.history) > 0
    assert res.execution_time_sec > 0.0

    # Verifica que o fitness nunca decresce na melhor solução ao longo das gerações (graças ao elitismo)
    best_fitness_history = [entry["best_fitness"] for entry in res.history]
    for i in range(1, len(best_fitness_history)):
        assert best_fitness_history[i] >= best_fitness_history[i - 1] - 1e-9

    print(
        f"[OK] test_ga_budget_and_execution: Total Evals={res.total_evaluations}, "
        f"Gerações={res.total_generations}, Best Fit={res.best_fitness:.4f}, "
        f"Genes={res.best_num_selected}/{prob.n_features}"
    )


def test_ga_determinism():
    prob1 = GeneSelectionProblem(n_samples=50, n_features=30, n_informative=5, seed=42)
    ga1 = GeneticAlgorithm(problem=prob1, pop_size=15, max_evaluations=60, seed=777)
    res1 = ga1.run()

    prob2 = GeneSelectionProblem(n_samples=50, n_features=30, n_informative=5, seed=42)
    ga2 = GeneticAlgorithm(problem=prob2, pop_size=15, max_evaluations=60, seed=777)
    res2 = ga2.run()

    assert np.array_equal(res1.best_chromosome, res2.best_chromosome)
    assert res1.best_fitness == res2.best_fitness
    assert res1.total_evaluations == res2.total_evaluations
    print("[OK] test_ga_determinism: Reprodutibilidade estrita verificada com sucesso!")


if __name__ == "__main__":
    test_ga_initialization()
    test_crossover_operators()
    test_mutation_operator()
    test_ga_budget_and_execution()
    test_ga_determinism()
    print("\nTodos os testes unitarios do genetic.py passaram com sucesso!")

