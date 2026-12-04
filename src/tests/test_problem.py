"""
Testes unitários e de validação mínima do problema conforme Apêndice B do edital:
- Solução conhecida
- Solução inválida
- Solução reparada
- Reexecução com semente registrada e checagem de restrições
"""

import sys
import os
import numpy as np

# Adiciona o diretório raiz ao path para importar src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.optimization.problem import GeneSelectionProblem


def test_problem_initialization():
    prob = GeneSelectionProblem(n_samples=50, n_features=100, n_informative=10, seed=42, test_size=0.2)
    assert prob.X.shape == (50, 100)
    assert len(prob.y) == 50
    assert prob.X_dev.shape == (40, 100)
    assert prob.X_test.shape == (10, 100)
    assert len(prob.y_dev) == 40
    assert len(prob.y_test) == 10
    assert prob.evaluations_count == 0
    print("[OK] test_problem_initialization")


def test_decode():
    prob = GeneSelectionProblem(n_samples=50, n_features=5, n_informative=2, n_redundant=1, seed=42)
    # Lista de inteiros
    m1 = prob.decode([1, 0, 1, 0, 0])
    assert np.array_equal(m1, np.array([1, 0, 1, 0, 0], dtype=np.int8))
    # Floats contínuos (como posições do PSO)
    m2 = prob.decode(np.array([0.7, 0.2, 0.9, 0.49, 0.5]))
    assert np.array_equal(m2, np.array([1, 0, 1, 0, 1], dtype=np.int8))
    print("[OK] test_decode")


def test_viability_and_repair():
    prob = GeneSelectionProblem(n_samples=50, n_features=10, n_informative=3, n_redundant=2, seed=42)
    # Solução válida
    sol_valida = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    is_valid, viol = prob.check_viability(sol_valida)
    assert is_valid is True
    assert len(viol) == 0

    # Solução inválida (todos 0)
    sol_invalida = np.zeros(10, dtype=np.int8)
    is_valid, viol = prob.check_viability(sol_invalida)
    assert is_valid is False
    assert "empty_selection" in viol

    # Reparo
    sol_reparada = prob.repair(sol_invalida)
    is_valid_rep, viol_rep = prob.check_viability(sol_reparada)
    assert is_valid_rep is True
    assert sol_reparada[0] == 1
    print("[OK] test_viability_and_repair")


def test_evaluation_numerical():
    prob = GeneSelectionProblem(n_samples=60, n_features=50, n_informative=5, seed=42)
    
    # Avalia solução válida com apenas os 5 genes informativos
    sol = np.zeros(50, dtype=np.int8)
    sol[:5] = 1
    
    res1 = prob.evaluate(sol)
    assert res1["is_valid"] is True
    assert res1["num_selected"] == 5
    assert 0.0 <= res1["f1_score"] <= 1.0
    assert 0.0 <= res1["fitness"] <= 1.0
    assert prob.evaluations_count == 1

    # Testa determinismo (mesma semente / dados gera idêntico resultado)
    res2 = prob.evaluate(sol)
    assert res1["fitness"] == res2["fitness"]
    assert prob.evaluations_count == 2
    print(f"[OK] test_evaluation_numerical: Fitness={res1['fitness']:.4f}, F1={res1['f1_score']:.4f}, Genes={res1['num_selected']}")


def test_baselines():
    prob = GeneSelectionProblem(n_samples=60, n_features=50, n_informative=5, seed=42)
    res_all = prob.evaluate_baseline_all_features()
    res_rand = prob.evaluate_baseline_random(seed=123)
    
    print(f"[OK] Baseline All Features: Fitness={res_all['fitness']:.4f}, F1={res_all['f1_score']:.4f}, Genes={res_all['num_selected']}")
    print(f"[OK] Baseline Random:       Fitness={res_rand['fitness']:.4f}, F1={res_rand['f1_score']:.4f}, Genes={res_rand['num_selected']}")


def test_holdout_evaluation():
    prob = GeneSelectionProblem(n_samples=100, n_features=50, n_informative=5, seed=42, test_size=0.2)
    sol = np.zeros(50, dtype=np.int8)
    sol[:5] = 1

    count_before = prob.evaluations_count
    res_test = prob.evaluate_on_test(sol)
    assert prob.evaluations_count == count_before  # Não consome orçamento de busca
    assert res_test["is_valid"] is True
    assert res_test["num_selected"] == 5
    assert 0.0 <= res_test["test_f1_score"] <= 1.0
    assert 0.0 <= res_test["test_accuracy"] <= 1.0
    print(
        f"[OK] test_holdout_evaluation: TestF1={res_test['test_f1_score']:.4f}, "
        f"TestAcc={res_test['test_accuracy']:.4f}, Genes={res_test['num_selected']}"
    )


def test_preprocessing_pipeline():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier

    prob = GeneSelectionProblem(n_samples=60, n_features=30, n_informative=5, seed=42)
    assert isinstance(prob.estimator, Pipeline)
    assert isinstance(prob.estimator.named_steps["scaler"], StandardScaler)
    assert isinstance(prob.estimator.named_steps["knn"], KNeighborsClassifier)
    print("[OK] test_preprocessing_pipeline")


if __name__ == "__main__":
    test_problem_initialization()
    test_decode()
    test_viability_and_repair()
    test_evaluation_numerical()
    test_baselines()
    test_holdout_evaluation()
    test_preprocessing_pipeline()
    print("\nTodos os testes unitarios do problem.py passaram com sucesso!")
    sys.exit(0)
