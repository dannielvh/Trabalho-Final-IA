# Trabalho 2: Aprendizado de Máquina e Computação Natural

**Instituição:** CEFET-MG – Campus Divinópolis  
**Departamento:** Departamento de Computação – Engenharia de Computação (2026/2)  
**Disciplina:** Inteligência Artificial
**Docente:** Prof. Tiago Alves de Oliveira  

---

## Integrantes do Grupo

* *Danniel Vieira Holanda*
* *William Douglas Santos Branquinho Leão*

---

## Visão Geral do Trabalho

Este projeto divide-se em duas investigações computacionais complementares:
1. **Parte 1 – Aprendizado Supervisionado e Ensembles:** Comparação de cinco modelos de classificação supervisionada (Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost) sobre uma base de dados real do UCI ou Kaggle, sob protocolo unificado sem vazamento de dados (*data leakage*).
2. **Parte 2 – Computação Natural (Problema 33):** Formulação e implementação própria ("do zero") de três meta-heurísticas bioinspiradas — **Algoritmo Genético (AG)**, **Inteligência de Enxame (Binary PSO)** e **Sistema Imunológico Artificial (CLONALG)** — para resolver o mesmo problema de otimização combinatória: **Seleção de Genes/Variáveis em Bioinformática para Melhorar Classificação**.

---

## Parte 1 – Aprendizado Supervisionado e Ensembles

> *Seção reservada para a documentação da Parte 1 do trabalho.*

* **Base de Dados:** *(Nome, link UCI/Kaggle, número de instâncias, atributos e classe alvo)*
* **Análise Exploratória (EDA):** Distribuição do alvo, valores ausentes, correlações e visualizações.
* **Preparo dos Dados:** Divisão treino/teste estratificada, validação cruzada (5-fold) e prevenção de vazamento de dados via `Pipeline`.
* **Modelos Avaliados:**
  1. Árvore de Decisão (`DecisionTreeClassifier`)
  2. K-Vizinhos Mais Próximos (`KNeighborsClassifier`)
  3. Máquina de Vetores de Suporte (`SVC`)
  4. Floresta Aleatória (`RandomForestClassifier`)
  5. AdaBoost (`AdaBoostClassifier`)
* **Métricas Reportadas:** Acurácia, Precisão Macro, Revocação Macro, F1 Macro e Matriz de Confusão.

---

## Parte 2 – Computação Natural: Problema 33

### 1. Identificação do Problema
* **Número na Lista Oficial:** Problema 33
* **Nome Oficial:** *Seleção de genes/variáveis em bioinformática para melhorar classificação*
* **Domínio:** Bioinformática e Aprendizado de Máquina (Feature Selection Wrapper)
* **Objetivo Geral:** Selecionar um subconjunto reduzido de genes que maximize a capacidade preditiva de um classificador, reduzindo a complexidade do modelo e eliminando genes de ruído/redundância.

### 2. Formulação Matemática Comum
* **Variáveis de Decisão e Domínio:**
  $$x = (x_1, x_2, \dots, x_D) \in \{0, 1\}^D$$
  onde $D$ é a quantidade total de genes/atributos da instância.
  * $x_i = 1$: o gene $i$ é selecionado para compor o subconjunto.
  * $x_i = 0$: o gene $i$ é descartado.

* **Restrição de Viabilidade:**
  $$\sum_{i=1}^D x_i \ge 1$$
  Ao menos 1 gene deve ser selecionado. A solução de vetor nulo ($x = \mathbf{0}$) é inválida.

* **Operador de Reparo (`repair`):**
  Caso um operador genético, mutação ou partícula gere uma máscara inteiramente zerada, o operador de reparo ativa deterministicamente o gene 0, restaurando a viabilidade de forma verificável.

* **Função Objetivo (Avaliador Unificado):**
  $$\text{Maximizar: } f(x) = \text{F1}_{\text{macro}}(\text{CV}) - \alpha \cdot \left(\frac{\sum_{i=1}^D x_i}{D}\right)$$
  onde:
  * $\text{F1}_{\text{macro}}(\text{CV})$: F1-Score médio obtido por validação cruzada estratificada de 5 dobras (*5-Fold Stratified CV*) utilizando um classificador base (KNN com $k=3$).
  * $\frac{\sum x_i}{D}$: taxa de genes selecionados em relação ao total.
  * $\alpha = 0.05$: coeficiente de penalidade de dimensionalidade (induz parcimônia).

### 3. Instância do Problema (Gerador Sintético Controlado)
Conforme autorizado pelo Apêndice A e B do edital (*"instâncias sintéticas pequenas / gerador ou dados reprodutíveis"*), a instância é sintetizada diretamente em código com características reais de microarrays de bioinformática ($N \ll D$):
* **Amostras ($N$):** 100
* **Total de Genes ($D$):** 300
* **Genes Informativos ($n_{\text{informative}}$):** 15 genes com sinal preditivo real (*ground truth*)
* **Genes Redundantes ($n_{\text{redundant}}$):** 10 genes correlacionados
* **Genes de Ruído:** 275 genes aleatórios
* **Semente fixa da instância:** `seed=42`

### 4. Meta-heurísticas Implementadas (Todas "do zero")
1. **Algoritmo Genético (AG):** População binária, seleção por torneio, cruzamento uniforme/dois pontos, mutação *bit-flip*, elitismo e substituição geracional.
2. **Inteligência de Enxame (Binary PSO):** Posições binárias, velocidades contínuas com inércia ($w$), termos cognitivo ($c_1$) e social ($c_2$), atualizadas via função sigmoide:
   $$S(v_{id}) = \frac{1}{1 + e^{-v_{id}}}$$
3. **Sistema Imunológico Artificial (CLONALG):** População de anticorpos binários, cálculo de afinidade via função objetivo, seleção dos melhores, clonagem proporcional à afinidade, hipermutação inversamente proporcional à afinidade e inserção de novos anticorpos para diversidade.

### 5. Protocolo Experimental e Comparação
* **Orçamento Comum de Avaliações:** Cada método possui um teto rigoroso de avaliações da função objetivo (ex.: 1.500 avaliações de fitness por execução).
* **Repetições Independentes:** 10 execuções por método com sementes pseudoaleatórias registradas (`seed_1, ..., seed_10`).
* **Métricas Coletadas:** Melhor fitness, média, desvio-padrão, mediana, intervalo interquartil (IQR), quantidade média de genes selecionados, F1-Score final e tempo de execução.
* **Baselines de Referência:**
  1. *Todos os genes:* classificação usando todos os 300 genes (sem seleção).
  2. *Solução aleatória viável.*

---

## Estrutura do Repositório

```text
Trabalho-Final-IA/
├── README.md                                # Documentação unificada do projeto
├── .gitignore                               # Arquivos ignorados pelo Git
├── EC_IA_Trabalho_02_2026_FINAL (1).pdf     # Enunciado oficial
│
├── Problema 33 - Seleção de Genes/          # Parte 2: Computação Natural
│   ├── src/
│   │   ├── __init__.py
│   │   ├── problem.py                       # Instância sintética, avaliador e reparo
│   │   ├── genetic.py                       # Algoritmo Genético do zero
│   │   ├── swarm.py                         # Binary PSO do zero
│   │   ├── immune.py                        # CLONALG do zero
│   │   └── experiment.py                    # Comparação das 10 sementes e métricas
│   ├── tests/
│   │   └── test_problem.py                  # Testes unitários do avaliador
│   └── results/
│       ├── figures/                         # Curvas de convergência geradas
│       └── tables/                          # Tabelas comparativas em CSV/Markdown
│
└── [Arquivos da Parte 1]/                   # Parte 1 (Supervisionado e Ensembles)
```

---

## Como Executar

### Pré-requisitos
Instalar as dependências necessárias:
```bash
pip install numpy scikit-learn matplotlib
```

### Executar os Testes do Problema 33
Para rodar os testes unitários sem gerar pastas de cache `__pycache__`:
```bash
python -B "Problema 33 - Seleção de Genes/tests/test_problem.py"
```
