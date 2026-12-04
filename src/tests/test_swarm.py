"""
Testes unitários e de integração para o Binary PSO (Problema 33).
Verifica:
- Função de transferência sigmoide (valores esperados e assíntotas)
- Criação e inicialização de partículas
- Atualização de velocidade e posição binária
- Respeito ao orçamento de avaliações (max_evaluations)
- Monotonicidade do gbest histórico ao longo das iterações
- Determinismo com semente fixa
"""

import sys
import os
import numpy as np

# Adiciona o diretório raiz ao path para importar src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.optimization.problem import GeneSelectionProblem
from src.optimization.swarm import BinaryPSO, Particle, PSOResult


def test_sigmoid_transfer_function():
    # S(0) = 0.5
    assert np.isclose(BinaryPSO.sigmoid(np.array([0.0]))[0], 0.5)

    # Assíntotas
    assert BinaryPSO.sigmoid(np.array([10.0]))[0] > 0.99
    assert BinaryPSO.sigmoid(np.array([-10.0]))[0] < 0.01

    # Proteção contra overflow com valores extremos
    extreme_v = np.array([-1000.0, 1000.0])
    sig = BinaryPSO.sigmoid(extreme_v)
    assert not np.isnan(sig).any()
    assert not np.isinf(sig).any()
    print("[OK] test_sigmoid_transfer_function")


def test_particle_creation():
    prob = GeneSelectionProblem(n_samples=40, n_features=25, n_informative=5, seed=42)
    pso = BinaryPSO(problem=prob, n_particles=10, v_max=6.0, initial_prob_ones=0.2, seed=123)

    p = pso.create_particle()
    assert isinstance(p, Particle)
    assert p.position.shape == (25,)
    assert p.velocity.shape == (25,)
    assert np.all(np.abs(p.velocity) <= pso.v_max)
    # A posição deve ser válida (pelo menos 1 gene ativo)
    assert np.sum(p.position) >= 1
    print("[OK] test_particle_creation")


def test_swarm_initialization():
    prob = GeneSelectionProblem(n_samples=40, n_features=20, n_informative=4, seed=42)
    pso = BinaryPSO(problem=prob, n_particles=8, max_evaluations=50, seed=42)

    pso.initialize_swarm()
    assert len(pso.particles) == 8
    assert pso.gbest_position is not None
    assert pso.gbest_fitness > -np.inf
    assert prob.evaluations_count == 8

    # Confere se o gbest é realmente o melhor entre os pbests
    pbests = [p.pbest_fitness for p in pso.particles]
    assert np.isclose(pso.gbest_fitness, max(pbests))
    print(f"[OK] test_swarm_initialization: {len(pso.particles)} partículas, gbest_fit={pso.gbest_fitness:.4f}")


def test_update_particle():
    prob = GeneSelectionProblem(n_samples=40, n_features=15, n_informative=3, seed=42)
    pso = BinaryPSO(problem=prob, n_particles=5, v_max=5.0, seed=42)
    pso.initialize_swarm()

    p = pso.particles[0]
    old_velocity = p.velocity.copy()

    pso.update_particle(p)

    # Verifica se a velocidade foi modificada e respeita limites
    assert not np.array_equal(p.velocity, old_velocity)
    assert np.all(np.abs(p.velocity) <= pso.v_max)

    # Verifica se a nova posição é binária e viável
    assert set(np.unique(p.position)).issubset({0, 1})
    assert np.sum(p.position) >= 1
    print("[OK] test_update_particle")


def test_pso_budget_and_execution():
    prob = GeneSelectionProblem(n_samples=50, n_features=40, n_informative=6, seed=42)
    budget = 75
    pso = BinaryPSO(
        problem=prob,
        n_particles=15,
        max_evaluations=budget,
        seed=123,
    )

    res = pso.run()

    # Validações estruturais do resultado
    assert isinstance(res, PSOResult)
    assert res.total_evaluations <= budget
    assert res.is_valid is True
    assert res.best_num_selected >= 1
    assert 0.0 <= res.best_fitness <= 1.0
    assert 0.0 <= res.best_f1_score <= 1.0
    assert len(res.history) > 0
    assert res.execution_time_sec > 0.0

    # Verifica que o fitness global nunca decresce ao longo das iterações
    gbest_history = [entry["best_fitness"] for entry in res.history]
    for i in range(1, len(gbest_history)):
        assert gbest_history[i] >= gbest_history[i - 1] - 1e-9

    print(
        f"[OK] test_pso_budget_and_execution: Total Evals={res.total_evaluations}, "
        f"Iterações={res.total_iterations}, Best Fit={res.best_fitness:.4f}, "
        f"Genes={res.best_num_selected}/{prob.n_features}"
    )


def test_pso_determinism():
    prob1 = GeneSelectionProblem(n_samples=50, n_features=30, n_informative=5, seed=42)
    pso1 = BinaryPSO(problem=prob1, n_particles=10, max_evaluations=50, seed=999)
    res1 = pso1.run()

    prob2 = GeneSelectionProblem(n_samples=50, n_features=30, n_informative=5, seed=42)
    pso2 = BinaryPSO(problem=prob2, n_particles=10, max_evaluations=50, seed=999)
    res2 = pso2.run()

    assert np.array_equal(res1.best_position, res2.best_position)
    assert res1.best_fitness == res2.best_fitness
    assert res1.total_evaluations == res2.total_evaluations
    print("[OK] test_pso_determinism: Reprodutibilidade estrita verificada com sucesso!")


if __name__ == "__main__":
    test_sigmoid_transfer_function()
    test_particle_creation()
    test_swarm_initialization()
    test_update_particle()
    test_pso_budget_and_execution()
    test_pso_determinism()
    print("\nTodos os testes unitários do swarm.py passaram com sucesso!")
