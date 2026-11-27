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

A implementação está em `Aprendizado Supervisionado/analise.py`. O script executa, em sequência, as etapas descritas abaixo e salva todas as figuras em `Aprendizado Supervisionado/figures/`.

### 1. Base de Dados

* **Nome:** *Billboard Hot 100 – Spotify Audio Features (enriched)*
* **Arquivo:** `Aprendizado Supervisionado/billboard_hot_100_spotify_audio_features_enriched.csv`
* **Instâncias:** 32.503 músicas (32.366 `song_id` únicos)
* **Atributos:** 33 colunas (metadados textuais, features de áudio do Spotify e rótulos derivados da parada)
* **Classe alvo:** `chart_success_tier` – problema de **classificação multiclasse** com 4 níveis de sucesso na parada:

  | Classe | Significado | Instâncias |
  |---|---|---|
  | `hot_100_entry` | Entrou no Hot 100 | 16.466 |
  | `top_forty_hit` | Alcançou o Top 40 | 9.601 |
  | `top_ten_smash` | Alcançou o Top 10 | 5.108 |
  | `historic_number_one` | Chegou ao 1º lugar | 1.328 |

* **Observação sobre vazamento de dados (*data leakage*):** as colunas `peak_position`, `weeks_on_chart`, `evidence_span`, `cot_rationale`, `confidence_score`, `hit_longevity_profile`, `acoustic_mood_cluster` e `musical_era` foram **descartadas** dos preditores, pois derivam direta ou indiretamente da própria posição na parada (o alvo) e causariam vazamento.

### 2. Análise Exploratória (EDA)

Executada antes de qualquer transformação, gerando as seguintes figuras com **seaborn**:

* `figures/01_target_distribuicao.png` – `countplot` + gráfico de pizza da distribuição do alvo (evidencia o forte desbalanceamento: 50,7% `hot_100_entry` vs. 4,1% `historic_number_one`).
* `figures/02_valores_ausentes.png` – `barplot` da quantidade de valores ausentes por feature (14 features de áudio possuem 5.169 nulos).
* `figures/03_correlacao_heatmap.png` – `heatmap` da matriz de correlação entre as features numéricas.
* `figures/04_boxplots_top_features.png` – `boxplot` das 6 features com maior associação com o alvo, comparando as 4 classes.
* `figures/05_pairplot_top_features.png` – `pairplot` (com KDE na diagonal) das 4 features mais relevantes por classe.

### 3. Preparo dos Dados

* **Features utilizadas (14):** `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `time_signature`, `spotify_track_duration_ms` e `spotify_track_explicit`.
* **Codificação do alvo:** `LabelEncoder` (4 classes → 0..3).
* **Divisão treino/teste:** `StratifiedShuffleSplit` 80/20 com `random_state=42` (26.002 treino / 6.501 teste), preservando a proporção das classes.
* **Prevenção de vazamento via `Pipeline`:** a imputação (`SimpleImputer`, mediana) e a padronização (`StandardScaler`) ficam **dentro** do pipeline, sendo ajustadas apenas em cada dobra de treino. Assim, estatísticas do teste nunca contaminam o treino.
* **Validação cruzada:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sobre o conjunto de treino.

### 4. Modelos Avaliados

Todos avaliados no mesmo protocolo (mesmo pipeline, mesmas dobras e mesmas métricas):

1. **Árvore de Decisão** – `DecisionTreeClassifier`
2. **K-Vizinhos Mais Próximos** – `KNeighborsClassifier`
3. **Máquina de Vetores de Suporte** – `SVC` (kernel RBF)
4. **Floresta Aleatória** – `RandomForestClassifier`
5. **AdaBoost** – `AdaBoostClassifier`

### 5. Métricas Reportadas

Acurácia, Precisão Macro, Revocação Macro, F1 Macro (média entre as 4 classes) e Matriz de Confusão.

### 6. Resultados

**Validação Cruzada (5-Fold, média ± desvio):**

| Modelo | Acurácia | Precisão Macro | Revocação Macro | F1 Macro |
|---|---|---|---|---|
| Árvore de Decisão | 0,4272 ± 0,0049 | 0,2923 ± 0,0037 | 0,2919 ± 0,0035 | **0,2916 ± 0,0035** |
| KNN | 0,3991 ± 0,0026 | 0,2741 ± 0,0065 | 0,2508 ± 0,0018 | 0,2464 ± 0,0026 |
| SVM | 0,5224 ± 0,0010 | 0,3196 ± 0,0185 | 0,2693 ± 0,0014 | 0,2146 ± 0,0028 |
| Random Forest | **0,5244 ± 0,0054** | **0,4970 ± 0,0902** | 0,2886 ± 0,0039 | 0,2600 ± 0,0050 |
| AdaBoost | 0,5192 ± 0,0057 | 0,3075 ± 0,0153 | 0,2825 ± 0,0043 | 0,2475 ± 0,0070 |

**Conjunto de Teste (holdout 20%):**

| Modelo | Acurácia | Precisão Macro | Revocação Macro | F1 Macro |
|---|---|---|---|---|
| Árvore de Decisão | 0,4246 | 0,2925 | 0,2918 | **0,2918** |
| KNN | 0,3975 | 0,2724 | 0,2498 | 0,2460 |
| SVM | 0,5247 | 0,3565 | 0,2709 | 0,2163 |
| Random Forest | **0,5287** | **0,4676** | **0,2965** | 0,2734 |
| AdaBoost | 0,5130 | 0,3076 | 0,2774 | 0,2432 |

**Figuras de avaliação:**

* `figures/06_comparacao_modelos_cv.png` – `barplot` agrupado comparando as 4 métricas na validação cruzada.
* `figures/07_comparacao_modelos_teste.png` – barras agrupadas no conjunto de teste.
* `figures/cm_<modelo>.png` – `heatmap` da matriz de confusão de cada um dos 5 modelos.

**Discussão:** os ensembles baseados em árvores (Random Forest e AdaBoost) e o SVM obtêm as maiores acurácias (~0,52), superando Árvore de Decisão e KNN. Entretanto, o desempenho **macro** é modesto para todos, reflexo do forte desbalanceamento: os modelos tendem a favorecer a classe majoritária `hot_100_entry`. A Árvore de Decisão apresenta o melhor F1 Macro no teste, por distribuir melhor os acertos entre as classes raras, enquanto o Random Forest atinge a melhor precisão macro. Em suma, as features de áudio isoladas têm poder preditivo limitado para distinguir os quatro níveis de sucesso na parada.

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
  * $\text{F1}_{\text{macro}}(\text{CV})$: F1-Score médio obtido por validação cruzada estratificada de 5 dobras (*5-Fold Stratified CV*) sobre o **conjunto de desenvolvimento** (80% das amostras), utilizando um `Pipeline` (`StandardScaler` + `KNeighborsClassifier` com $k=3$).
  * $\frac{\sum x_i}{D}$: taxa de genes selecionados em relação ao total.
  * $\alpha = 0.05$: coeficiente de penalidade de dimensionalidade (induz parcimônia).

* **Separação Desenvolvimento / Teste Final (Holdout) e Prevenção de Vazamento (*Data Leakage*):**
  Antes de qualquer etapa de seleção de genes, a instância é dividida de forma estratificada (`test_size=0.20`, `random_state=42`) em **conjunto de desenvolvimento** (80 amostras, usado na validação cruzada da função objetivo) e **conjunto de teste final reservado** (20 amostras). O pré-processamento (`StandardScaler`) é encapsulado dentro do `Pipeline` para que média e desvio-padrão sejam ajustados estritamente em cada dobra de treino durante a CV (e apenas no conjunto de desenvolvimento ao avaliar no teste final via `evaluate_on_test()`).

### 3. Instância do Problema (Gerador Sintético Controlado)
Conforme autorizado pelo Apêndice A e B do edital (*"instâncias sintéticas pequenas / gerador ou dados reprodutíveis"*), a instância é sintetizada diretamente em código com características reais de microarrays de bioinformática ($N \ll D$):
* **Amostras ($N$):** 100 (divididas em 80 de desenvolvimento para CV e 20 de teste final reservado)
* **Total de Genes ($D$):** 300
* **Genes Informativos ($n_{\text{informative}}$):** 15 genes com sinal preditivo real (*ground truth*)
* **Genes Redundantes ($n_{\text{redundant}}$):** 10 genes correlacionados
* **Genes de Ruído:** 275 genes aleatórios
* **Semente fixa da instância:** `seed=42`

### 4. Meta-heurísticas Implementadas (Todas "do zero")
1. **Algoritmo Genético (AG) — (`src/genetic.py`):**
   * **Codificação:** Vetores binários $x \in \{0, 1\}^D$ onde $D = 300$.
   * **Inicialização:** População de $N_{\text{pop}} = 40$ indivíduos com probabilidade controlada de ativação inicial ($p_{\text{ones}} = 0.10$), induzindo parcimônia inicial e aplicando reparo caso algum indivíduo seja nulo.
   * **Seleção:** Torneio determinístico com tamanho $k_t = 3$.
   * **Recombinação (Crossover):** Cruzamento Uniforme (ou 2 Pontos configurável) com taxa $p_c = 0.80$.
   * **Mutação:** *Bit-flip* independente por gene com taxa adaptada à dimensionalidade $p_m = 1/D \approx 0.0033$, seguido de garantia de viabilidade via operador de reparo.
   * **Elitismo e Substituição:** Substituição geracional preservando diretamente os $k_{\text{elite}} = 2$ melhores indivíduos para a próxima geração.
   * **Controle de Orçamento:** Interrupção estrita assim que o número de avaliações atinge `max_evaluations` (ex.: 1.000 a 1.500 chamadas).
   * **Rastreamento:** Armazena histórico completo de convergência por geração (avaliações, melhor fitness, média populacional, F1-score e quantidade de genes selecionados) encapsulado na classe `GAResult`.
2. **Inteligência de Enxame — Binary PSO (`src/swarm.py`):**
   * **Codificação:** Cada partícula $i$ possui posição binária $x_i \in \{0, 1\}^D$ e velocidade contínua $v_i \in [-V_{\max}, V_{\max}]^D$, onde $D = 300$.
   * **Inicialização:** Enxame de $N_{\text{partículas}} = 30$ partículas com velocidades uniformes em $[-V_{\max}/2, V_{\max}/2]$ e posições binárias esparsas ($p_{\text{ones}} = 0.10$), reparadas caso nulas.
   * **Equação de Velocidade:**
     $$v_{id}(t+1) = w \cdot v_{id}(t) + c_1 \cdot r_1 \cdot (p_{id} - x_{id}(t)) + c_2 \cdot r_2 \cdot (g_d - x_{id}(t))$$
     com inércia canônica $w = 0.729$, coeficiente cognitivo $c_1 = 1.49445$ e coeficiente social $c_2 = 1.49445$ (Clerc & Kennedy), onde $r_1, r_2 \sim \mathcal{U}(0, 1)$.
   * **Clamping de Velocidade:** $v_{id} \in [-V_{\max}, V_{\max}]$ com $V_{\max} = 6.0$, prevenindo a saturação matemática da função de transferência sigmoide.
   * **Função de Transferência Sigmoide:**
     $$S(v_{id}(t+1)) = \frac{1}{1 + e^{-v_{id}(t+1)}}$$
   * **Atualização de Posição Binária:** Amostragem estocástica com $x_{id}(t+1) = 1$ se $r_3 < S(v_{id}(t+1))$, senão $0$, para $r_3 \sim \mathcal{U}(0, 1)$.
   * **Garantia de Viabilidade:** Integração com o operador `repair` determinístico caso uma partícula desligue todos os bits.
   * **Memória e Elitismo do Enxame:** Atualização contínua do melhor histórico individual ($\mathbf{p}_{\text{best}}$) e do melhor global do enxame ($\mathbf{g}_{\text{best}}$).
   * **Controle de Orçamento:** Interrupção estrita assim que o número de avaliações atinge `max_evaluations` (ex.: 1.000 avaliações).
   * **Rastreamento:** Armazena histórico completo de convergência por iteração (avaliações, fitness do gbest, média de pbests, F1-score e número de genes selecionados) encapsulado na classe `PSOResult`.
3. **Sistema Imunológico Artificial — CLONALG (`src/immune.py`):**
   * **Codificação:** Repertório de $N = 20$ anticorpos binários $x \in \{0, 1\}^D$ ($D = 300$) com inicialização esparsa ($p_{\text{ones}} = 0.10$) e reparo automático.
   * **Afinidade:** Calculada diretamente pela função objetivo unificada $f(x)$.
   * **Seleção e Clonagem Proporcional:** Seleção dos $n = 10$ melhores anticorpos e geração de clones proporcional ao ranking $i$: $N_c(i) = \max\left(1, \text{round}\left(\frac{\beta \cdot N}{i}\right)\right)$ com $\beta = 0.4$.
   * **Hipermutação Somática:** Mutação *bit-flip* com taxa inversamente proporcional à afinidade normalizada ($p_{\text{mut}} = p_{\min} + (p_{\max} - p_{\min}) \cdot e^{-\rho \cdot \text{aff}_{\text{norm}}}$, com $p_{\min} = 1/D$, $p_{\max} = 0.05$, $\rho = 2.0$), preservando viabilidade via `repair()`.
   * **Edição de Receptor (Diversidade):** Substituição dos $d = 2$ piores anticorpos por novos indivíduos aleatórios viáveis a cada geração.
   * **Controle de Orçamento e Rastreamento:** Respeito estrito a `max_evaluations` e retorno estruturado via `CLONALGResult`.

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
├── Aprendizado Supervisionado/              # Parte 1: Supervisionado e Ensembles
│   ├── analise.py                           # EDA + preparo + 5 modelos + gráficos
│   ├── billboard_hot_100_spotify_audio_features_enriched.csv  # Base de dados
│   └── figures/                             # Gráficos gerados (seaborn)
│       ├── 01_target_distribuicao.png
│       ├── 02_valores_ausentes.png
│       ├── 03_correlacao_heatmap.png
│       ├── 04_boxplots_top_features.png
│       ├── 05_pairplot_top_features.png
│       ├── 06_comparacao_modelos_cv.png
│       ├── 07_comparacao_modelos_teste.png
│       └── cm_*.png                         # Matrizes de confusão dos 5 modelos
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
│   │   ├── test_problem.py                  # Testes unitários do avaliador
│   │   ├── test_genetic.py                  # Testes unitários do Algoritmo Genético
│   │   ├── test_swarm.py                    # Testes unitários do Binary PSO
│   │   ├── test_immune.py                   # Testes unitários do CLONALG
│   │   └── test_experiment.py               # Teste de integração do módulo experimental
│   └── results/
│       ├── figures/                         # Curvas de convergência geradas
│       └── tables/                          # Tabelas comparativas em CSV/Markdown
```

---

## Como Executar

### Pré-requisitos
Instalar as dependências necessárias:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Executar a Parte 1 (Aprendizado Supervisionado)
Roda a EDA, o preparo dos dados, a validação cruzada e a avaliação dos 5 modelos, salvando os gráficos em `Aprendizado Supervisionado/figures/`:
```bash
python "Aprendizado Supervisionado/analise.py"
```

### Executar as Demonstrações do Problema 33
Executa cada algoritmo na instância oficial de 300 genes, comparando o resultado obtido contra os baselines de referência:
```bash
# Algoritmo Genético (AG):
python -B "Problema 33 - Seleção de Genes/src/genetic.py"

# Binary PSO (Inteligência de Enxame):
python -B "Problema 33 - Seleção de Genes/src/swarm.py"

# CLONALG (Sistema Imunológico Artificial):
python -B "Problema 33 - Seleção de Genes/src/immune.py"
```

### Executar o Protocolo Experimental Completo (10 Sementes)
Roda AG, Binary PSO e CLONALG com 10 sementes registradas (`101..110`) e orçamento comum de 1.000 avaliações, salvando tabelas (`.csv`/`.md`) e gráficos (`.png`) em `Problema 33 - Seleção de Genes/results/`:
```bash
python -B "Problema 33 - Seleção de Genes/src/experiment.py" --max-evals 1000 --n-seeds 10
```

### Executar os Testes Unitários do Problema 33
Para rodar os testes unitários sem gerar pastas de cache `__pycache__`:
```bash
python -B "Problema 33 - Seleção de Genes/tests/test_problem.py"
python -B "Problema 33 - Seleção de Genes/tests/test_genetic.py"
python -B "Problema 33 - Seleção de Genes/tests/test_swarm.py"
python -B "Problema 33 - Seleção de Genes/tests/test_immune.py"
python -B "Problema 33 - Seleção de Genes/tests/test_experiment.py"
```
