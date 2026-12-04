"""
Implementação própria do Algoritmo Genético (AG) para o Problema 33.
Seleção de Genes/Variáveis em Bioinformática para Melhorar Classificação.

Conforme exigências do edital (Seções 4.3 e 4.6):
- Implementação 'do zero' sem bibliotecas prontas de otimização (apenas NumPy e Python padrão).
- Operadores modulares: inicialização, avaliação, seleção por torneio, cruzamento (uniforme ou dois pontos),
  mutação bit-flip, elitismo geracional e operador de reparo integrado.
- Controle estrito de orçamento de avaliações (max_evaluations).
- Rastreamento completo de histórico de convergência.
- Reprodutibilidade garantida por semente pseudoaleatória (seed).
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

try:
    from .problem import GeneSelectionProblem
except (ImportError, ValueError):
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    from problem import GeneSelectionProblem


@dataclass
class GAResult:
    """Estrutura com os resultados consolidados da execução do Algoritmo Genético."""
    best_chromosome: np.ndarray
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
            "best_chromosome": self.best_chromosome.tolist(),
        }


class GeneticAlgorithm:
    """
    Algoritmo Genético Clássico com codificação binária e elitismo.
    """

    def __init__(
        self,
        problem: GeneSelectionProblem,
        pop_size: int = 40,
        max_evaluations: int = 1500,
        crossover_prob: float = 0.8,
        mutation_prob: Optional[float] = None,
        tournament_size: int = 3,
        elitism_count: int = 2,
        crossover_type: str = "uniform",
        initial_prob_ones: float = 0.1,
        seed: Optional[int] = None,
    ):
        """
        Inicializa o Algoritmo Genético.

        Parâmetros:
            problem: Instância de GeneSelectionProblem contendo a função objetivo e restrições.
            pop_size: Tamanho da população (N_pop).
            max_evaluations: Limite rigoroso de avaliações da função objetivo (orçamento computacional).
            crossover_prob: Probabilidade de aplicar recombinação entre dois genitores (p_c).
            mutation_prob: Probabilidade de mutação bit-flip por gene (p_m).
                           Se None, adota a heurística padrão da literatura: 1 / D.
            tournament_size: Número de indivíduos participantes do torneio de seleção (k_t).
            elitism_count: Quantidade dos melhores indivíduos preservados diretamente para a próxima geração.
            crossover_type: Tipo de recombinação ('uniform' para uniforme ou 'two_point' para dois pontos).
            initial_prob_ones: Probabilidade de ativação inicial de cada gene (induz esparsidade inicial).
            seed: Semente do gerador pseudoaleatório para reprodutibilidade.
        """
        self.problem = problem
        self.pop_size = pop_size
        self.max_evaluations = max_evaluations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob if mutation_prob is not None else (1.0 / self.problem.n_features)
        self.tournament_size = tournament_size
        self.elitism_count = max(0, min(elitism_count, pop_size))
        self.crossover_type = crossover_type
        self.initial_prob_ones = initial_prob_ones
        self.seed = seed

        # Gerador pseudoaleatório local isolado
        self.rng = np.random.RandomState(seed)

    def initialize_population(self) -> np.ndarray:
        """
        Gera a população inicial binária de formato (pop_size, n_features).
        Garante que nenhum indivíduo inicial viole a restrição de ao menos 1 gene selecionado.
        """
        # Cria matriz com base na probabilidade de ativação inicial
        pop = (self.rng.rand(self.pop_size, self.problem.n_features) < self.initial_prob_ones).astype(np.int8)

        # Repara indivíduos que porventura tenham sido gerados com todos os genes em zero
        for i in range(self.pop_size):
            if np.sum(pop[i]) == 0:
                pop[i] = self.problem.repair(pop[i])

        return pop

    def select_parent_tournament(self, population: np.ndarray, fitnesses: np.ndarray) -> np.ndarray:
        """
        Seleção por torneio determinístico entre tournament_size indivíduos sorteados.
        Retorna uma cópia do cromossomo do vencedor.
        """
        indices = self.rng.choice(self.pop_size, size=self.tournament_size, replace=False)
        best_idx = indices[np.argmax(fitnesses[indices])]
        return population[best_idx].copy()

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aplica o operador de recombinação selecionado (uniforme ou dois pontos).
        Se a probabilidade não for atingida, retorna cópias exatas dos pais.
        """
        if self.rng.rand() > self.crossover_prob:
            return parent1.copy(), parent2.copy()

        n_features = self.problem.n_features
        child1 = parent1.copy()
        child2 = parent2.copy()

        if self.crossover_type == "two_point" and n_features >= 3:
            pts = np.sort(self.rng.choice(n_features - 1, size=2, replace=False)) + 1
            pt1, pt2 = pts[0], pts[1]
            child1[pt1:pt2] = parent2[pt1:pt2]
            child2[pt1:pt2] = parent1[pt1:pt2]
        else:
            # Crossover uniforme: cada gene tem 50% de chance de troca
            mask = self.rng.rand(n_features) < 0.5
            child1[mask] = parent2[mask]
            child2[mask] = parent1[mask]

        return child1, child2

    def mutate(self, chromosome: np.ndarray) -> np.ndarray:
        """
        Aplica mutação bit-flip independente em cada gene com probabilidade mutation_prob.
        Em seguida, repara a solução caso todos os bits tenham sido desligados.
        """
        mutated = chromosome.copy()
        flip_mask = self.rng.rand(self.problem.n_features) < self.mutation_prob
        mutated[flip_mask] = 1 - mutated[flip_mask]

        # Garante a viabilidade da solução após a mutação
        if np.sum(mutated) == 0:
            mutated = self.problem.repair(mutated)

        return mutated

    def run(self) -> GAResult:
        """
        Executa o ciclo geracional do Algoritmo Genético até esgotar o orçamento de avaliações.

        Retorna:
            GAResult contendo a melhor solução encontrada, estatísticas e histórico de convergência.
        """
        start_time = time.time()

        # Reinicia o contador da instância do problema para medição precisa do orçamento
        self.problem.reset_evaluation_count()

        # 1. Inicialização da População
        population = self.initialize_population()
        fitnesses = np.zeros(self.pop_size, dtype=float)
        f1_scores = np.zeros(self.pop_size, dtype=float)
        num_selected_arr = np.zeros(self.pop_size, dtype=int)

        # 2. Avaliação da População Inicial
        best_fitness = -np.inf
        best_chromosome = None
        best_f1 = 0.0
        best_num_selected = 0
        history: List[Dict[str, Any]] = []

        for i in range(self.pop_size):
            if self.problem.evaluations_count >= self.max_evaluations:
                break
            eval_res = self.problem.evaluate(population[i], auto_repair=True)
            fit = eval_res["fitness"]
            fitnesses[i] = fit
            f1_scores[i] = eval_res["f1_score"]
            num_selected_arr[i] = eval_res["num_selected"]

            if fit > best_fitness:
                best_fitness = fit
                best_chromosome = population[i].copy()
                best_f1 = eval_res["f1_score"]
                best_num_selected = eval_res["num_selected"]

        generation = 0
        history.append({
            "generation": generation,
            "evaluations": self.problem.evaluations_count,
            "best_fitness": float(best_fitness),
            "mean_fitness": float(np.mean(fitnesses)),
            "best_f1_score": float(best_f1),
            "best_num_selected": int(best_num_selected),
        })

        # 3. Ciclo Geracional
        while self.problem.evaluations_count < self.max_evaluations:
            generation += 1
            new_population = []

            # 3.1 Elitismo: Preserva os top 'elitism_count' indivíduos
            if self.elitism_count > 0:
                elite_indices = np.argsort(fitnesses)[::-1][: self.elitism_count]
                for idx in elite_indices:
                    new_population.append(population[idx].copy())

            # 3.2 Reprodução (Seleção, Crossover e Mutação)
            while len(new_population) < self.pop_size:
                p1 = self.select_parent_tournament(population, fitnesses)
                p2 = self.select_parent_tournament(population, fitnesses)

                c1, c2 = self.crossover(p1, p2)

                m1 = self.mutate(c1)
                new_population.append(m1)

                if len(new_population) < self.pop_size:
                    m2 = self.mutate(c2)
                    new_population.append(m2)

            population = np.array(new_population, dtype=np.int8)

            # 3.3 Avaliação da Nova População (respeitando o teto de avaliações)
            for i in range(self.pop_size):
                if self.problem.evaluations_count >= self.max_evaluations:
                    # Preenche os restantes com a melhor avaliação conhecida para evitar distorção
                    break

                eval_res = self.problem.evaluate(population[i], auto_repair=True)
                fit = eval_res["fitness"]
                fitnesses[i] = fit
                f1_scores[i] = eval_res["f1_score"]
                num_selected_arr[i] = eval_res["num_selected"]

                if fit > best_fitness:
                    best_fitness = fit
                    best_chromosome = population[i].copy()
                    best_f1 = eval_res["f1_score"]
                    best_num_selected = eval_res["num_selected"]

            # Registro do histórico da geração
            history.append({
                "generation": generation,
                "evaluations": self.problem.evaluations_count,
                "best_fitness": float(best_fitness),
                "mean_fitness": float(np.mean(fitnesses)),
                "best_f1_score": float(best_f1),
                "best_num_selected": int(best_num_selected),
            })

        execution_time = time.time() - start_time

        is_valid, _ = self.problem.check_viability(best_chromosome)

        return GAResult(
            best_chromosome=best_chromosome,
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
    print("DEMONSTRAÇÃO DO ALGORITMO GENÉTICO - PROBLEMA 33")
    print("=" * 65)
    prob = GeneSelectionProblem(n_samples=100, n_features=300, n_informative=15, n_redundant=10, seed=42)

    # Baselines
    base_all = prob.evaluate_baseline_all_features()
    base_rnd = prob.evaluate_baseline_random(seed=123)
    print(f"[Baseline 1] Todos os 300 genes: Fitness={base_all['fitness']:.4f} | F1={base_all['f1_score']:.4f} | Genes={base_all['num_selected']}/{prob.n_features}")
    print(f"[Baseline 2] Solução Aleatória:  Fitness={base_rnd['fitness']:.4f} | F1={base_rnd['f1_score']:.4f} | Genes={base_rnd['num_selected']}/{prob.n_features}")

    print("\nExecutando Algoritmo Genético (Pop=40, MaxEvals=1000, Seed=42)...")
    ga = GeneticAlgorithm(problem=prob, pop_size=40, max_evaluations=1000, seed=42)
    res = ga.run()

    print("\n" + "=" * 65)
    print("RESULTADOS OBTIDOS PELO AG:")
    print("=" * 65)
    print(f"Melhor Fitness:       {res.best_fitness:.4f}")
    print(f"F1-Score (CV):        {res.best_f1_score:.4f}")
    test_res = prob.evaluate_on_test(res.best_chromosome)
    print(f"F1-Score (Teste Final): {test_res['test_f1_score']:.4f} | Acurácia (Teste): {test_res['test_accuracy']:.4f}")
    print(f"Genes Selecionados:   {res.best_num_selected} de {prob.n_features} ({res.best_num_selected / prob.n_features * 100:.1f}%)")
    print(f"Solução Viável:       {res.is_valid}")
    print(f"Total de Avaliações:  {res.total_evaluations}")
    print(f"Total de Gerações:    {res.total_generations}")
    print(f"Tempo de Execução:    {res.execution_time_sec:.2f}s")
    print("=" * 65)
