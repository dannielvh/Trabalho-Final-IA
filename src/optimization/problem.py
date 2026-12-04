"""
Módulo do Problema 33: Seleção de Genes/Variáveis em Bioinformática para Classificação.

Formulação Matemática:
- Variáveis de Decisão: x = (x_1, x_2, ..., x_D) em {0, 1}^D
  onde D é o total de genes/features.
  x_i = 1 indica gene selecionado, x_i = 0 indica gene descartado.
- Restrição de Viabilidade: sum(x_i) >= 1 (ao menos 1 gene deve ser selecionado).
- Função Objetivo: Maximizar f(x) = F1_macro(CV) - alpha * (|S| / D)
  onde:
    * F1_macro(CV): F1-score médio obtido via validação cruzada estratificada (5-fold)
      utilizando um classificador base (KNN com k=3).
    * |S| = sum(x_i): número de genes selecionados.
    * D: total de genes da instância.
    * alpha: peso da penalidade de dimensionalidade (ex.: 0.05).
"""
 
from typing import Any, Dict, Tuple, Union
import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class GeneSelectionProblem:
    """
    Avaliador unificado para o Problema de Seleção de Genes.
    Segue a interface definida no Apêndice B do edital:
      - decode(candidate)
      - repair(solution)
      - evaluate(solution)
    """

    def __init__(
        self,
        n_samples: int = 100,
        n_features: int = 300,
        n_informative: int = 15,
        n_redundant: int = 10,
        alpha: float = 0.05,
        seed: int = 42,
        cv_folds: int = 5,
        test_size: float = 0.2,
    ):
        """
        Inicializa a instância sintética controlada do problema.

        Parâmetros:
            n_samples: Número de amostras (pacientes). Típico de bioinformática (ex.: 100).
            n_features: Número total de genes/atributos (D) (ex.: 300).
            n_informative: Quantidade de genes que realmente possuem sinal biológico (ex.: 15).
            n_redundant: Genes redundantes/correlacionados com os informativos (ex.: 10).
            alpha: Peso da penalidade de dimensionalidade na função objetivo.
            seed: Semente para reprodutibilidade estrita da geração dos dados.
            cv_folds: Número de dobras para validação cruzada estratificada.
            test_size: Proporção de amostras reservadas para o conjunto de teste final (holdout).
        """
        self.n_samples = n_samples
        self.n_features = n_features
        # Garante que n_informative + n_redundant < n_features (exigência do make_classification)
        if n_informative + n_redundant >= n_features:
            self.n_informative = max(1, int(n_features * 0.4))
            self.n_redundant = max(0, min(int(n_features * 0.2), n_features - self.n_informative - 1))
        else:
            self.n_informative = n_informative
            self.n_redundant = n_redundant

        self.alpha = alpha
        self.seed = seed
        self.cv_folds = cv_folds
        self.test_size = test_size

        # Contador de avaliações da função objetivo (para controle de orçamento)
        self.evaluations_count = 0

        # Gerador da instância sintética com ground-truth conhecido
        # shuffle=False garante que os primeiros 'n_informative' atributos sejam os informativos
        self.X, self.y = make_classification(
            n_samples=self.n_samples,
            n_features=self.n_features,
            n_informative=self.n_informative,
            n_redundant=self.n_redundant,
            n_classes=2,
            weights=[0.5, 0.5],
            random_state=self.seed,
            shuffle=False,
        )

        # Separação prévia do conjunto de teste final (holdout), que NÃO participa da seleção
        self.X_dev, self.X_test, self.y_dev, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            stratify=self.y,
            random_state=self.seed,
        )

        # Configuração da validação cruzada fixa sobre o conjunto de desenvolvimento
        # O pré-processamento (StandardScaler) fica dentro do Pipeline para ser ajustado
        # estritamente em cada dobra de treino da CV, evitando vazamento de dados (data leakage)
        self.cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        self._cv_splits = list(self.cv.split(self.X_dev, self.y_dev))
        self.estimator = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=3)),
        ])

    def reset_evaluation_count(self) -> None:
        """Reinicia o contador de avaliações."""
        self.evaluations_count = 0

    def decode(self, candidate: Any) -> np.ndarray:
        """
        Decodifica uma representação interna de candidato em máscara binária padronizada.
        Aceita: vetores numpy (bool, int, float), listas de 0s e 1s, etc.
        Retorna: np.ndarray 1D de inteiros (0 ou 1) com tamanho n_features.
        """
        arr = np.asarray(candidate)
        # Se for float (ex.: probabilidades ou valores contínuos do PSO), binariza com threshold 0.5
        if arr.dtype.kind == "f":
            mask = (arr >= 0.5).astype(np.int8)
        else:
            mask = (arr != 0).astype(np.int8)

        if mask.shape[0] != self.n_features:
            raise ValueError(
                f"Tamanho do candidato ({mask.shape[0]}) incompatível com n_features ({self.n_features})."
            )
        return mask

    def check_viability(self, solution: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """
        Verifica restrições de viabilidade da solução.
        Restrição: Ao menos 1 gene deve estar selecionado.
        """
        num_selected = int(np.sum(solution))
        violations = {}

        if num_selected == 0:
            violations["empty_selection"] = "Nenhum gene selecionado (máscara zerada)."
            return False, violations

        return True, violations

    def repair(self, solution: np.ndarray) -> np.ndarray:
        """
        Operador de reparo:
        Se nenhum gene estiver selecionado, ativa deterministicamente o gene 0
        (ou seja, garante viabilidade com o menor subconjunto possível).
        """
        repaired = solution.copy()
        if np.sum(repaired) == 0:
            # Ativa o primeiro gene (que no gerador é sabidamente informativo)
            repaired[0] = 1
        return repaired

    def evaluate(self, candidate: Any, auto_repair: bool = True) -> Dict[str, Any]:
        """
        Avaliador unificado da função objetivo.
        Incrementa o contador de avaliações a cada chamada.

        Parâmetros:
            candidate: Solução candidata (binária ou decodificável).
            auto_repair: Se True, aplica a função repair antes da avaliação caso inválido.

        Retorna:
            Dicionário com:
              - fitness: Valor da função objetivo f(x)
              - f1_score: F1-macro médio da validação cruzada
              - num_selected: Quantidade de genes selecionados
              - penalty: Penalidade de dimensionalidade aplicada
              - is_valid: Booleano indicando se a solução avaliada é viável
              - violations: Violações encontradas
        """
        self.evaluations_count += 1
        mask = self.decode(candidate)

        is_valid, violations = self.check_viability(mask)

        if not is_valid:
            if auto_repair:
                mask = self.repair(mask)
                is_valid = True
                violations = {}
            else:
                # Solução inválida sem reparo: penalidade severa (fitness nulo)
                return {
                    "fitness": 0.0,
                    "f1_score": 0.0,
                    "num_selected": 0,
                    "penalty": 1.0,
                    "is_valid": False,
                    "violations": violations,
                }

        # Extração das colunas dos genes selecionados (apenas no conjunto de desenvolvimento)
        selected_indices = np.where(mask == 1)[0]
        num_selected = len(selected_indices)
        X_selected = self.X_dev[:, selected_indices]

        # Avaliação com validação cruzada estratificada (F1 macro) sobre desenvolvimento
        # Execução vetorizada equivalente ao Pipeline(StandardScaler + KNN k=3) em cada dobra
        fold_f1_scores = 0.0
        for tr_idx, va_idx in self._cv_splits:
            X_tr = X_selected[tr_idx]
            X_va = X_selected[va_idx]
            y_tr = self.y_dev[tr_idx]
            y_va = self.y_dev[va_idx]

            mu = X_tr.mean(axis=0)
            sd = X_tr.std(axis=0)
            sd[sd == 0.0] = 1.0
            X_tr_scaled = (X_tr - mu) / sd
            X_va_scaled = (X_va - mu) / sd

            dists = np.sum((X_va_scaled[:, None, :] - X_tr_scaled[None, :, :]) ** 2, axis=2)
            nn_idx = np.argpartition(dists, 3, axis=1)[:, :3]
            y_pred = (y_tr[nn_idx].sum(axis=1) >= 2).astype(int)

            tp1 = int(np.sum((y_va == 1) & (y_pred == 1)))
            fp1 = int(np.sum((y_va == 0) & (y_pred == 1)))
            fn1 = int(np.sum((y_va == 1) & (y_pred == 0)))
            f1_1 = (2.0 * tp1) / (2.0 * tp1 + fp1 + fn1) if (2 * tp1 + fp1 + fn1) > 0 else 0.0

            tp0 = int(np.sum((y_va == 0) & (y_pred == 0)))
            fp0 = int(np.sum((y_va == 1) & (y_pred == 0)))
            fn0 = int(np.sum((y_va == 0) & (y_pred == 1)))
            f1_0 = (2.0 * tp0) / (2.0 * tp0 + fp0 + fn0) if (2 * tp0 + fp0 + fn0) > 0 else 0.0

            fold_f1_scores += 0.5 * (f1_1 + f1_0)

        f1_macro = float(fold_f1_scores / self.cv_folds)

        # Penalidade por dimensionalidade: alpha * (|S| / D)
        penalty = self.alpha * (num_selected / self.n_features)

        # Função objetivo: Maximizar f(x)
        fitness = f1_macro - penalty

        return {
            "fitness": float(fitness),
            "f1_score": float(f1_macro),
            "num_selected": int(num_selected),
            "penalty": float(penalty),
            "is_valid": True,
            "violations": violations,
        }

    def evaluate_on_test(self, candidate: Any, auto_repair: bool = True) -> Dict[str, Any]:
        """
        Avaliação final da máscara escolhida no conjunto de teste reservado (holdout).
        Treina o classificador no conjunto de desenvolvimento completo (apenas com os genes
        selecionados) e avalia em X_test/y_test, sem incrementar evaluations_count.
        """
        mask = self.decode(candidate)
        is_valid, violations = self.check_viability(mask)

        if not is_valid:
            if auto_repair:
                mask = self.repair(mask)
                is_valid = True
                violations = {}
            else:
                return {
                    "test_fitness": 0.0,
                    "test_f1_score": 0.0,
                    "test_accuracy": 0.0,
                    "num_selected": 0,
                    "penalty": 1.0,
                    "is_valid": False,
                    "violations": violations,
                }

        selected_indices = np.where(mask == 1)[0]
        num_selected = len(selected_indices)

        clf = clone(self.estimator)
        clf.fit(self.X_dev[:, selected_indices], self.y_dev)
        y_pred = clf.predict(self.X_test[:, selected_indices])

        test_f1 = float(f1_score(self.y_test, y_pred, average="macro"))
        test_acc = float(accuracy_score(self.y_test, y_pred))
        penalty = self.alpha * (num_selected / self.n_features)
        test_fitness = test_f1 - penalty

        return {
            "test_fitness": float(test_fitness),
            "test_f1_score": test_f1,
            "test_accuracy": test_acc,
            "num_selected": int(num_selected),
            "penalty": float(penalty),
            "is_valid": True,
            "violations": violations,
        }

    def evaluate_baseline_all_features(self) -> Dict[str, Any]:
        """
        Referência de Linha de Base (Baseline 1):
        Avalia o modelo utilizando 100% dos genes (sem nenhuma seleção).
        """
        all_ones = np.ones(self.n_features, dtype=np.int8)
        # Salva o contador atual para não impactar o orçamento dos algoritmos
        current_count = self.evaluations_count
        res = self.evaluate(all_ones, auto_repair=False)
        self.evaluations_count = current_count
        return res

    def evaluate_baseline_random(self, seed: int = 123) -> Dict[str, Any]:
        """
        Referência de Linha de Base (Baseline 2):
        Avalia uma solução aleatória viável.
        """
        rng = np.random.RandomState(seed)
        # Gera uma máscara com probabilidade 0.1 de cada gene estar ativo
        rand_mask = (rng.rand(self.n_features) < 0.1).astype(np.int8)
        current_count = self.evaluations_count
        res = self.evaluate(rand_mask, auto_repair=True)
        self.evaluations_count = current_count
        return res
