"""
Implementação própria do Sistema Imunológico Artificial (CLONALG) para o Problema 33:
Seleção de Genes/Variáveis em Bioinformática para Classificação.

Baseado no algoritmo de Seleção Clonal (CLONALG) de De Castro & Von Zuben (2002),
adaptado para otimização combinatória em espaço binário {0, 1}^D:
- Anticorpos: máscaras binárias de genes selecionados x in {0, 1}^D.
- Afinidade: valor da função objetivo f(x) = F1_macro(CV) - alpha * (|S| / D).
- Seleção: escolha dos n melhores anticorpos por afinidade.
- Clonagem: número de clones proporcional ao ranking de afinidade do anticorpo.
- Hipermutação somática: taxa de inversão de bits (bit-flip) inversamente proporcional
  à afinidade normalizada (melhores anticorpos sofrem mutações mais suaves/locais).
- Edição de receptor (diversidade): substituição dos d piores anticorpos por novos
  indivíduos aleatórios viáveis.
- Controle estrito do orçamento de avaliações (max_evaluations) e reparo de viabilidade.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional
import numpy as np

try:
    from .problem import GeneSelectionProblem
except (ImportError, ValueError):
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    from problem import GeneSelectionProblem


@dataclass
class CLONALGResult:
    """Estrutura com os resultados consolidados da execução do CLONALG."""
    best_antibody: np.ndarray
    best_fitness: float
    best_f1_score: float
    best_num_selected: int
    is_valid: bool
    total_evaluations: int
    total_generations: int
    execution_time_sec: float
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converte o resultado em dicionário para persistência e relatórios."""
        return {
            "best_fitness": self.best_fitness,
            "best_f1_score": self.best_f1_score,
            "best_num_selected": self.best_num_selected,
            "is_valid": self.is_valid,
            "total_evaluations": self.total_evaluations,
            "total_generations": self.total_generations,
            "execution_time_sec": self.execution_time_sec,
            "best_antibody": self.best_antibody.tolist(),
        }


class CLONALG:
    """
    Algoritmo de Seleção Clonal (CLONALG) implementado 'do zero' para seleção de genes.
    """

    def __init__(
        self,
        problem: GeneSelectionProblem,
        pop_size: int = 20,
        max_evaluations: int = 1500,
        n_select: int = 10,
        beta: float = 0.4,
        rho: float = 2.0,
        min_mutation_rate: Optional[float] = None,
        max_mutation_rate: float = 0.05,
        n_random_replace: int = 2,
        initial_prob_ones: float = 0.1,
        seed: Optional[int] = None,
    ):
        """
        Inicializa o algoritmo CLONALG.

        Parâmetros:
            problem: Instância de GeneSelectionProblem com avaliador e reparo.
            pop_size: Tamanho do repertório de anticorpos (N).
            max_evaluations: Limite rigoroso de avaliações da função objetivo.
            n_select: Quantidade de melhores anticorpos selecionados para clonagem (n <= pop_size).
            beta: Fator multiplicador de clonagem (define quantidade de clones por rank).
            rho: Fator de decaimento exponencial da hipermutação somática.
            min_mutation_rate: Taxa mínima de mutação por bit (para o melhor anticorpo).
                               Se None, usa 1 / D.
            max_mutation_rate: Taxa máxima de mutação por bit (para anticorpos de menor afinidade).
            n_random_replace: Quantidade d de piores anticorpos substituídos aleatoriamente por geração.
            initial_prob_ones: Probabilidade de ativação inicial de cada gene (induz parcimônia).
            seed: Semente pseudoaleatória para reprodutibilidade.
        """
        self.problem = problem
        self.pop_size = pop_size
        self.max_evaluations = max_evaluations
        self.n_select = max(1, min(n_select, pop_size))
        self.beta = beta
        self.rho = rho
        self.min_mutation_rate = (
            min_mutation_rate if min_mutation_rate is not None else (1.0 / self.problem.n_features)
        )
        self.max_mutation_rate = max_mutation_rate
        self.n_random_replace = max(0, min(n_random_replace, pop_size - 1))
        self.initial_prob_ones = initial_prob_ones
        self.seed = seed

        self.rng = np.random.RandomState(seed)

    def create_antibody(self) -> np.ndarray:
        """
        Gera um único anticorpo binário esparso e garante sua viabilidade via reparo.
        """
        ab = (self.rng.rand(self.problem.n_features) < self.initial_prob_ones).astype(np.int8)
        if np.sum(ab) == 0:
            ab = self.problem.repair(ab)
        return ab

    def initialize_population(self) -> np.ndarray:
        """
        Gera a população inicial de anticorpos de formato (pop_size, n_features).
        """
        return np.array([self.create_antibody() for _ in range(self.pop_size)], dtype=np.int8)

    def clone_count(self, rank: int) -> int:
        """
        Calcula o número de clones proporcional ao ranking (1-indexado) do anticorpo:
        N_c(i) = round((beta * N) / i), com mínimo de 1 clone.
        """
        return max(1, int(round((self.beta * self.pop_size) / rank)))

    def compute_mutation_rate(self, normalized_affinity: float) -> float:
        """
        Calcula a taxa de hipermutação inversamente proporcional à afinidade normalizada [0, 1]:
        p_mut = p_min + (p_max - p_min) * exp(-rho * aff_norm)
        """
        aff = float(np.clip(normalized_affinity, 0.0, 1.0))
        return self.min_mutation_rate + (self.max_mutation_rate - self.min_mutation_rate) * np.exp(
            -self.rho * aff
        )

    def hypermutate(self, antibody: np.ndarray, mutation_rate: float) -> np.ndarray:
        """
        Aplica hipermutação somática (bit-flip) ao clone com probabilidade mutation_rate
        e garante que ao menos 1 gene permaneça selecionado.
        """
        mutated = antibody.copy()
        flip_mask = self.rng.rand(self.problem.n_features) < mutation_rate
        # Garante que ao menos 1 bit mude caso nenhum tenha sido sorteado
        if not np.any(flip_mask):
            idx = self.rng.randint(0, self.problem.n_features)
            flip_mask[idx] = True

        mutated[flip_mask] = 1 - mutated[flip_mask]

        if np.sum(mutated) == 0:
            mutated = self.problem.repair(mutated)

        return mutated

    def run(self) -> CLONALGResult:
        """
        Executa o ciclo evolutivo do CLONALG até esgotar o orçamento de avaliações.

        Retorna:
            CLONALGResult contendo o melhor anticorpo, métricas e histórico de convergência.
        """
        start_time = time.time()
        self.problem.reset_evaluation_count()

        # 1. Inicialização do repertório de anticorpos
        population = self.initialize_population()
        affinities = np.full(self.pop_size, -np.inf, dtype=float)

        best_fitness = -np.inf
        best_antibody: Optional[np.ndarray] = None
        best_f1 = 0.0
        best_num_selected = 0
        history: List[Dict[str, Any]] = []

        # 2. Avaliação inicial da população
        for i in range(self.pop_size):
            if self.problem.evaluations_count >= self.max_evaluations:
                break
            eval_res = self.problem.evaluate(population[i], auto_repair=True)
            aff = eval_res["fitness"]
            affinities[i] = aff

            if aff > best_fitness:
                best_fitness = aff
                best_antibody = population[i].copy()
                best_f1 = eval_res["f1_score"]
                best_num_selected = eval_res["num_selected"]

        generation = 0
        valid_affs = affinities[affinities > -np.inf]
        history.append({
            "generation": generation,
            "evaluations": self.problem.evaluations_count,
            "best_fitness": float(best_fitness),
            "mean_fitness": float(np.mean(valid_affs)) if len(valid_affs) > 0 else float(best_fitness),
            "best_f1_score": float(best_f1),
            "best_num_selected": int(best_num_selected),
        })

        # 3. Ciclo de Seleção Clonal e Hipermutação
        while self.problem.evaluations_count < self.max_evaluations:
            generation += 1

            # 3.1 Seleção dos n_select melhores anticorpos por afinidade
            sorted_indices = np.argsort(affinities)[::-1]
            selected_indices = sorted_indices[: self.n_select]
            selected_affs = affinities[selected_indices]

            aff_min = float(np.min(selected_affs))
            aff_max = float(np.max(selected_affs))
            aff_span = aff_max - aff_min

            # 3.2 Clonagem proporcional e hipermutação inversamente proporcional à afinidade
            matured_clones: List[np.ndarray] = []
            matured_affinities: List[float] = []

            for rank_idx, pop_idx in enumerate(selected_indices, start=1):
                if self.problem.evaluations_count >= self.max_evaluations:
                    break

                parent_ab = population[pop_idx]
                parent_aff = affinities[pop_idx]
                norm_aff = (parent_aff - aff_min) / aff_span if aff_span > 1e-12 else 1.0

                n_clones = self.clone_count(rank_idx)
                mut_rate = self.compute_mutation_rate(norm_aff)

                for _ in range(n_clones):
                    if self.problem.evaluations_count >= self.max_evaluations:
                        break

                    clone = self.hypermutate(parent_ab, mut_rate)
                    eval_res = self.problem.evaluate(clone, auto_repair=True)
                    clone_aff = eval_res["fitness"]

                    matured_clones.append(clone)
                    matured_affinities.append(clone_aff)

                    if clone_aff > best_fitness:
                        best_fitness = clone_aff
                        best_antibody = clone.copy()
                        best_f1 = eval_res["f1_score"]
                        best_num_selected = eval_res["num_selected"]

            # 3.3 Seleção combinada (repertório atual + clones maturados) mantendo os pop_size melhores
            if len(matured_clones) > 0:
                combined_pop = np.vstack([population, np.array(matured_clones, dtype=np.int8)])
                combined_affs = np.concatenate([affinities, np.array(matured_affinities, dtype=float)])
                top_indices = np.argsort(combined_affs)[::-1][: self.pop_size]
                population = combined_pop[top_indices]
                affinities = combined_affs[top_indices]

            # 3.4 Edição de receptor: substitui os d piores por novos anticorpos aleatórios
            if self.n_random_replace > 0 and self.problem.evaluations_count < self.max_evaluations:
                worst_indices = np.argsort(affinities)[: self.n_random_replace]
                for w_idx in worst_indices:
                    if self.problem.evaluations_count >= self.max_evaluations:
                        break
                    new_ab = self.create_antibody()
                    eval_res = self.problem.evaluate(new_ab, auto_repair=True)
                    new_aff = eval_res["fitness"]
                    population[w_idx] = new_ab
                    affinities[w_idx] = new_aff

                    if new_aff > best_fitness:
                        best_fitness = new_aff
                        best_antibody = new_ab.copy()
                        best_f1 = eval_res["f1_score"]
                        best_num_selected = eval_res["num_selected"]

            valid_affs = affinities[affinities > -np.inf]
            history.append({
                "generation": generation,
                "evaluations": self.problem.evaluations_count,
                "best_fitness": float(best_fitness),
                "mean_fitness": float(np.mean(valid_affs)) if len(valid_affs) > 0 else float(best_fitness),
                "best_f1_score": float(best_f1),
                "best_num_selected": int(best_num_selected),
            })

        execution_time = time.time() - start_time
        is_valid, _ = self.problem.check_viability(best_antibody)

        return CLONALGResult(
            best_antibody=best_antibody,
            best_fitness=best_fitness,
            best_f1_score=best_f1,
            best_num_selected=best_num_selected,
            is_valid=is_valid,
            total_evaluations=self.problem.evaluations_count,
            total_generations=generation,
            execution_time_sec=execution_time,
            history=history,
        )


if __name__ == "__main__":
    print("=" * 65)
    print("DEMONSTRAÇÃO DO CLONALG (SISTEMA IMUNOLÓGICO) - PROBLEMA 33")
    print("=" * 65)
    prob = GeneSelectionProblem(n_samples=100, n_features=300, n_informative=15, n_redundant=10, seed=42)

    base_all = prob.evaluate_baseline_all_features()
    base_rnd = prob.evaluate_baseline_random(seed=123)
    print(f"[Baseline 1] Todos os 300 genes: Fitness={base_all['fitness']:.4f} | F1={base_all['f1_score']:.4f} | Genes={base_all['num_selected']}/{prob.n_features}")
    print(f"[Baseline 2] Solução Aleatória:  Fitness={base_rnd['fitness']:.4f} | F1={base_rnd['f1_score']:.4f} | Genes={base_rnd['num_selected']}/{prob.n_features}")

    print("\nExecutando CLONALG (Pop=20, Select=10, MaxEvals=1000, Seed=42)...")
    clonalg = CLONALG(problem=prob, pop_size=20, n_select=10, max_evaluations=1000, seed=42)
    res = clonalg.run()

    print("\n" + "=" * 65)
    print("RESULTADOS OBTIDOS PELO CLONALG:")
    print("=" * 65)
    print(f"Melhor Fitness:       {res.best_fitness:.4f}")
    print(f"F1-Score (CV):        {res.best_f1_score:.4f}")
    test_res = prob.evaluate_on_test(res.best_antibody)
    print(f"F1-Score (Teste Final): {test_res['test_f1_score']:.4f} | Acurácia (Teste): {test_res['test_accuracy']:.4f}")
    print(f"Genes Selecionados:   {res.best_num_selected} de {prob.n_features} ({res.best_num_selected / prob.n_features * 100:.1f}%)")
    print(f"Solução Viável:       {res.is_valid}")
    print(f"Total de Avaliações:  {res.total_evaluations}")
    print(f"Total de Gerações:    {res.total_generations}")
    print(f"Tempo de Execução:    {res.execution_time_sec:.2f}s")
    print("=" * 65)
