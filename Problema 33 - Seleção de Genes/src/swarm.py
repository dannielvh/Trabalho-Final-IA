"""
Módulo de Inteligência de Enxame para o Problema 33:
Seleção de Genes/Variáveis em Bioinformática para Classificação.

Implementação do Binary Particle Swarm Optimization (BPSO) baseada no modelo
canônico de Kennedy e Eberhart (1997) adaptado para seleção de atributos (feature selection).

Fundamentação Matemática:
1. Posições e Velocidades:
   - Cada partícula i possui uma posição binária x_i = (x_{i1}, ..., x_{iD}) em {0, 1}^D.
   - Cada partícula i possui uma velocidade contínua v_i = (v_{i1}, ..., v_{iD}) em [-V_max, V_max]^D.
2. Atualização de Velocidade:
   v_{id}(t+1) = w * v_{id}(t) + c_1 * r_1 * (p_{id} - x_{id}(t)) + c_2 * r_2 * (g_d - x_{id}(t))
   onde:
     - w: fator de inércia.
     - c_1: coeficiente cognitivo (atração pelo melhor individual pbest).
     - c_2: coeficiente social (atração pelo melhor global gbest).
     - r_1, r_2 ~ U(0, 1): números aleatórios uniformes independentes.
     - V_max: limite para evitar saturação da sigmoide (ex.: 6.0).
3. Função de Transferência Sigmoide:
   S(v_{id}) = 1 / (1 + exp(-v_{id}))
4. Atualização de Posição Binária:
   x_{id}(t+1) = 1 se r_3 < S(v_{id}(t+1)), senão 0 (onde r_3 ~ U(0, 1)).
5. Restrição e Viabilidade:
   Caso uma partícula resulte em todos os bits 0 (nenhum gene selecionado),
   o operador de reparo da instância ativa deterministicamente o gene 0.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    from .problem import GeneSelectionProblem
except (ImportError, ValueError):
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    from problem import GeneSelectionProblem


@dataclass
class Particle:
    """
    Representação de uma partícula individual no enxame binário.
    """
    position: np.ndarray            # Posição binária atual x_i in {0, 1}^D
    velocity: np.ndarray            # Velocidade contínua atual v_i in R^D
    pbest_position: np.ndarray      # Melhor posição histórica pessoal p_i
    pbest_fitness: float            # Fitness associado a p_i
    pbest_f1_score: float           # F1-score associado a p_i
    pbest_num_selected: int         # Número de genes selecionados em p_i


@dataclass
class PSOResult:
    """Estrutura com os resultados consolidados da execução do Binary PSO."""
    best_position: np.ndarray
    best_fitness: float
    best_f1_score: float
    best_num_selected: int
    is_valid: bool
    total_evaluations: int
    total_iterations: int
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
            "total_iterations": self.total_iterations,
            "execution_time_sec": self.execution_time_sec,
            "best_position": self.best_position.tolist(),
        }


class BinaryPSO:
    """
    Otimizador por Enxame de Partículas Binário (Binary PSO) 'do zero'.
    """

    def __init__(
        self,
        problem: GeneSelectionProblem,
        n_particles: int = 30,
        max_evaluations: int = 1500,
        w: float = 0.729,             # Inércia canônica (Clerc & Kennedy)
        c1: float = 1.49445,          # Coeficiente cognitivo
        c2: float = 1.49445,          # Coeficiente social
        v_max: float = 6.0,           # Limite de velocidade para evitar saturação da sigmoide
        initial_prob_ones: float = 0.1,  # Probabilidade inicial de ativação de gene (parcimônia)
        seed: Optional[int] = None,
    ):
        """
        Inicializa a configuração do Binary PSO.

        Parâmetros:
            problem: Instância de GeneSelectionProblem com avaliador e reparo.
            n_particles: Número de partículas no enxame.
            max_evaluations: Limite rigoroso de avaliações da função objetivo.
            w: Peso de inércia.
            c1: Coeficiente de aceleração cognitivo (pbest).
            c2: Coeficiente de aceleração social (gbest).
            v_max: Limite máximo absoluto de velocidade (evita saturação em 0 ou 1 na sigmoide).
            initial_prob_ones: Probabilidade de ativação inicial de cada bit de gene.
            seed: Semente pseudoaleatória para reprodutibilidade.
        """
        self.problem = problem
        self.n_particles = n_particles
        self.max_evaluations = max_evaluations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max = abs(v_max)
        self.initial_prob_ones = initial_prob_ones
        self.seed = seed

        # Gerador pseudoaleatório local
        self.rng = np.random.RandomState(seed)

        # Estado do enxame
        self.particles: List[Particle] = []
        self.gbest_position: Optional[np.ndarray] = None
        self.gbest_fitness: float = -np.inf
        self.gbest_f1_score: float = 0.0
        self.gbest_num_selected: int = 0

    @staticmethod
    def sigmoid(v: np.ndarray) -> np.ndarray:
        """
        Função de transferência sigmoide com proteção contra overflow numérico:
        S(v) = 1 / (1 + exp(-v))
        """
        # Para v muito negativo, exp(-v) pode dar overflow em float64; clip protege o cálculo
        v_clipped = np.clip(v, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-v_clipped))

    def create_particle(self) -> Particle:
        """
        Cria uma única partícula inicializada com:
        - Posição binária esparsa (respeitando initial_prob_ones) e reparada se nula.
        - Velocidade contínua inicial uniforme em [-v_max / 2, v_max / 2].
        - Pbest inicial apontando para a posição criada (será avaliada em initialize_swarm).
        """
        d = self.problem.n_features
        # Posição binária inicial
        pos = (self.rng.rand(d) < self.initial_prob_ones).astype(np.int8)
        if np.sum(pos) == 0:
            pos = self.problem.repair(pos)

        # Velocidade contínua inicial com pequena dispersão
        vel = self.rng.uniform(-self.v_max / 2.0, self.v_max / 2.0, size=d)

        return Particle(
            position=pos,
            velocity=vel,
            pbest_position=pos.copy(),
            pbest_fitness=-np.inf,
            pbest_f1_score=0.0,
            pbest_num_selected=int(np.sum(pos)),
        )

    def initialize_swarm(self) -> None:
        """
        Inicializa o conjunto de partículas e realiza a primeira rodada de avaliação
        para estabelecer os pbests individuais e o gbest inicial do enxame.
        """
        self.particles = []
        self.gbest_position = None
        self.gbest_fitness = -np.inf
        self.gbest_f1_score = 0.0
        self.gbest_num_selected = 0

        for _ in range(self.n_particles):
            if self.problem.evaluations_count >= self.max_evaluations:
                break

            p = self.create_particle()
            eval_res = self.problem.evaluate(p.position, auto_repair=True)

            fit = eval_res["fitness"]
            p.pbest_fitness = fit
            p.pbest_f1_score = eval_res["f1_score"]
            p.pbest_num_selected = eval_res["num_selected"]

            if fit > self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = p.position.copy()
                self.gbest_f1_score = eval_res["f1_score"]
                self.gbest_num_selected = eval_res["num_selected"]

            self.particles.append(p)

    def update_particle(self, particle: Particle) -> None:
        """
        Atualiza a velocidade e a posição de uma partícula segundo as equações do Binary PSO:
        1. v_{id}(t+1) = w * v_{id}(t) + c_1 * r_1 * (p_{id} - x_{id}(t)) + c_2 * r_2 * (g_d - x_{id}(t))
        2. Clamping: v_{id}(t+1) in [-V_max, V_max]
        3. Probabilidade S(v_{id}(t+1))
        4. x_{id}(t+1) = 1 se r_3 < S(v_{id}(t+1)), senão 0
        5. Reparo de viabilidade caso todos os genes fiquem desligados.
        """
        d = self.problem.n_features
        r1 = self.rng.rand(d)
        r2 = self.rng.rand(d)

        # 1. Atualização da velocidade com inércia, termo cognitivo e termo social
        cognitive = self.c1 * r1 * (particle.pbest_position - particle.position)
        social = self.c2 * r2 * (self.gbest_position - particle.position)
        new_velocity = self.w * particle.velocity + cognitive + social

        # 2. Clamping da velocidade dentro dos limites seguros [-v_max, v_max]
        new_velocity = np.clip(new_velocity, -self.v_max, self.v_max)

        # 3. Cálculo da probabilidade de ativação via sigmoide
        probs = self.sigmoid(new_velocity)

        # 4. Atualização da posição binária
        r3 = self.rng.rand(d)
        new_position = (r3 < probs).astype(np.int8)

        # 5. Garantia de viabilidade: repara máscara se todos os bits forem zero
        if np.sum(new_position) == 0:
            new_position = self.problem.repair(new_position)

        particle.velocity = new_velocity
        particle.position = new_position

    def run(self) -> PSOResult:
        """
        Executa o laço iterativo do Binary PSO até esgotar o orçamento de avaliações.

        Retorna:
            PSOResult contendo a melhor posição global, métricas e histórico de convergência.
        """
        start_time = time.time()

        # Reinicia o contador da instância do problema para controle de orçamento
        self.problem.reset_evaluation_count()

        # 1. Inicialização do enxame e avaliação da iteração 0
        self.initialize_swarm()

        iteration = 0
        history: List[Dict[str, Any]] = []

        current_pbests = [p.pbest_fitness for p in self.particles]
        history.append({
            "iteration": iteration,
            "evaluations": self.problem.evaluations_count,
            "best_fitness": float(self.gbest_fitness),
            "mean_fitness": float(np.mean(current_pbests)),
            "best_f1_score": float(self.gbest_f1_score),
            "best_num_selected": int(self.gbest_num_selected),
        })

        # 2. Ciclo de iterações do enxame
        while self.problem.evaluations_count < self.max_evaluations:
            iteration += 1

            for particle in self.particles:
                if self.problem.evaluations_count >= self.max_evaluations:
                    break

                # 2.1 Atualiza velocidade e posição binária
                self.update_particle(particle)

                # 2.2 Avalia a nova posição na função objetivo
                eval_res = self.problem.evaluate(particle.position, auto_repair=True)
                fit = eval_res["fitness"]

                # 2.3 Atualiza o melhor pessoal (pbest)
                if fit > particle.pbest_fitness:
                    particle.pbest_fitness = fit
                    particle.pbest_position = particle.position.copy()
                    particle.pbest_f1_score = eval_res["f1_score"]
                    particle.pbest_num_selected = eval_res["num_selected"]

                # 2.4 Atualiza o melhor global do enxame (gbest)
                if fit > self.gbest_fitness:
                    self.gbest_fitness = fit
                    self.gbest_position = particle.position.copy()
                    self.gbest_f1_score = eval_res["f1_score"]
                    self.gbest_num_selected = eval_res["num_selected"]

            # Registro do histórico da iteração
            current_pbests = [p.pbest_fitness for p in self.particles]
            history.append({
                "iteration": iteration,
                "evaluations": self.problem.evaluations_count,
                "best_fitness": float(self.gbest_fitness),
                "mean_fitness": float(np.mean(current_pbests)),
                "best_f1_score": float(self.gbest_f1_score),
                "best_num_selected": int(self.gbest_num_selected),
            })

        execution_time = time.time() - start_time
        is_valid, _ = self.problem.check_viability(self.gbest_position)

        return PSOResult(
            best_position=self.gbest_position,
            best_fitness=self.gbest_fitness,
            best_f1_score=self.gbest_f1_score,
            best_num_selected=self.gbest_num_selected,
            is_valid=is_valid,
            total_evaluations=self.problem.evaluations_count,
            total_iterations=iteration,
            execution_time_sec=execution_time,
            history=history,
        )


if __name__ == "__main__":
    print("=" * 65)
    print("DEMONSTRAÇÃO DO BINARY PSO (ENXAME) - PROBLEMA 33")
    print("=" * 65)
    prob = GeneSelectionProblem(n_samples=100, n_features=300, n_informative=15, n_redundant=10, seed=42)

    # Baselines de referência
    base_all = prob.evaluate_baseline_all_features()
    base_rnd = prob.evaluate_baseline_random(seed=123)
    print(f"[Baseline 1] Todos os 300 genes: Fitness={base_all['fitness']:.4f} | F1={base_all['f1_score']:.4f} | Genes={base_all['num_selected']}/{prob.n_features}")
    print(f"[Baseline 2] Solução Aleatória:  Fitness={base_rnd['fitness']:.4f} | F1={base_rnd['f1_score']:.4f} | Genes={base_rnd['num_selected']}/{prob.n_features}")

    print("\nExecutando Binary PSO (Partículas=30, MaxEvals=1000, Seed=42)...")
    pso = BinaryPSO(problem=prob, n_particles=30, max_evaluations=1000, seed=42)
    res = pso.run()

    print("\n" + "=" * 65)
    print("RESULTADOS OBTIDOS PELO BINARY PSO:")
    print("=" * 65)
    print(f"Melhor Fitness:       {res.best_fitness:.4f}")
    print(f"F1-Score (CV):        {res.best_f1_score:.4f}")
    test_res = prob.evaluate_on_test(res.best_position)
    print(f"F1-Score (Teste Final): {test_res['test_f1_score']:.4f} | Acurácia (Teste): {test_res['test_accuracy']:.4f}")
    print(f"Genes Selecionados:   {res.best_num_selected} de {prob.n_features} ({res.best_num_selected / prob.n_features * 100:.1f}%)")
    print(f"Solução Viável:       {res.is_valid}")
    print(f"Total de Avaliações:  {res.total_evaluations}")
    print(f"Total de Iterações:   {res.total_iterations}")
    print(f"Tempo de Execução:    {res.execution_time_sec:.2f}s")
    print("=" * 65)
