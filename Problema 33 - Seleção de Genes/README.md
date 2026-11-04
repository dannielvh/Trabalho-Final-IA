# Problema 33: Seleção de Genes/Variáveis em Bioinformática

Este subdiretório contém toda a formulação, implementação dos três algoritmos de computação natural (Algoritmo Genético, Binary PSO e CLONALG) e o protocolo de experimentação comparativa referentes à **Parte 2** do Trabalho 2 de Inteligência Artificial (CEFET-MG).

---

## 1. Formulação Matemática

* **Variáveis de Decisão**:
  $$x = (x_1, x_2, \dots, x_D) \in \{0, 1\}^D$$
  onde $D$ é a quantidade total de genes/features da base de dados.
  * $x_i = 1$: o gene $i$ é selecionado.
  * $x_i = 0$: o gene $i$ é descartado.

* **Restrição de Viabilidade**:
  $$\sum_{i=1}^{D} x_i \ge 1$$
  Ao menos um gene deve ser selecionado para formar uma matriz de dados válida para o classificador.
  * **Operador de Reparo (`repair`)**: Se uma máscara contiver apenas zeros, ativa-se o gene 0 deterministicamente.

* **Função Objetivo (Maximizar)**:
  $$f(x) = \text{F1}_{\text{macro}}(\text{CV}) - \alpha \cdot \left(\frac{\sum_{i=1}^D x_i}{D}\right)$$
  onde:
  * $\text{F1}_{\text{macro}}(\text{CV})$ é o F1-score obtido por validação cruzada estratificada de 5 dobras (*5-Fold Stratified CV*) com classificador KNN ($k=3$).
  * $\alpha = 0.05$ é o coeficiente de penalidade de dimensionalidade (promove parcimônia).

---

## 2. Instância (Gerador Sintético Controlado)

* **Parâmetros da Instância Principal**:
  * Amostras ($N$): 100
  * Total de Genes ($D$): 300
  * Genes Informativos Reais: 15
  * Genes Redundantes: 10
  * Genes de Ruído: 275
  * Semente: `seed=42` (reprodutibilidade estrita)

---

## 3. Estrutura de Diretórios

```text
Problema 33 - Seleção de Genes/
├── src/
│   ├── __init__.py
│   ├── problem.py          # Gerador, avaliador e reparo (avaliador unificado)
│   ├── genetic.py          # Algoritmo Genético (AG)
│   ├── swarm.py            # Inteligência de Enxame (Binary PSO)
│   ├── immune.py           # Sistema Imunológico Artificial (CLONALG)
│   └── experiment.py       # Experimento comparativo (10 sementes, gráficos e tabelas)
├── tests/
│   └── test_problem.py     # Testes unitários e de validação mínima
├── results/
│   ├── figures/            # Curvas de convergência salvas
│   └── tables/             # Tabelas com médias, desvios e tempos
└── README.md
```

---

## 4. Como Executar os Testes

Sem criar arquivos `__pycache__`:
```bash
python -B "Problema 33 - Seleção de Genes/tests/test_problem.py"
```

