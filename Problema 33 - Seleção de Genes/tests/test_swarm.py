"""
Testes iniciais do módulo de Inteligência de Enxame (Binary PSO).
Verifica:
- Criação e inicialização de partículas
- Função de transferência sigmoide (valores esperados e proteção contra overflow)
- Inicialização do enxame e identificação do gbest inicial
- Respeito à viabilidade da solução
"""

import sys
import os
import numpy as np

# Adiciona o diretório raiz ao path para importar src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.problem import GeneSelectionProblem
from src.swarm import BinaryPSO, Particle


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


if __name__ == "__main__":
    test_sigmoid_transfer_function()
    test_particle_creation()
    test_swarm_initialization()
    print("\nTodos os testes iniciais do swarm.py passaram com sucesso!")

