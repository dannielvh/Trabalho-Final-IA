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

A implementação completa está em `src/supervised/` (`preprocess.py`, `evaluate.py` e `train_models.py`). O script `train_models.py` executa de forma reprodutível todas as etapas de exploração, pré-processamento, validação cruzada, avaliação em teste reservado e exportação de resultados, salvando os gráficos em `src/results/figures/` e as tabelas em `src/results/tables/`.

### 1. Base de Dados

* **Nome:** *Spotify Tracks Dataset (114k Tracks)*
* **Origem:** Kaggle (`maharshipandya/spotify-tracks-dataset`)
* **Licença:** CC0: Public Domain
* **Domínio:** Classificação de Áudio Musical e Mineração de Dados Acústicos
* **Arquivo:** `data/raw/dataset.csv`
* **Instâncias Originais:** 114.000 faixas (1.000 por gênero em 114 gêneros)
* **Gêneros Selecionados (6 classes contrastantes):**
  * `classical`: Música clássica / orquestral com elevada acústica e baixo loudness.
  * `hip-hop`: Batidas rítmicas e percussivas, vocal falado (*speechiness*) e alta dançabilidade.
  * `heavy-metal`: Guitarras elétricas distorcidas, altíssima energia e loudness elevado.
  * `country`: Instrumentação acústica e melódica tradicional com vocais orgânicos.
  * `techno`: Música eletrônica sintética, tempo marcado e alta dançabilidade.
  * `sleep`: Paisagens sonoras relaxantes e ruído ambiente de baixíssima energia.
* **Limpeza e Filtragem:**
  * Remoção de registros com metadados ausentes (`artists`, `track_name`).
  * Remoção de faixas com rótulo ambíguo (mesmo `track_id` associado a múltiplos gêneros).
  * Remoção de duplicatas de `track_id` e duplicatas de pares `(artists, track_name)`.
  * **Total limpo resultante:** 5.045 faixas musicais.
* **Prevenção de Vazamento de Artista (*Artist Leakage*):**
  * As faixas são agrupadas por artista (`artists`). Utiliza-se `StratifiedGroupKFold`: músicas do mesmo artista **nunca** aparecem simultaneamente no treino e no teste (interseção zero), forçando o classificador a aprender características reais dos gêneros em vez da equalização ou timbre específico de um artista.
* **Descarte de `popularity`:**
  * O atributo de popularidade reflete métricas de audiência recentes da plataforma Spotify, não constituindo propriedade acústica da faixa, sendo descartado para evitar viés de popularidade e vazamento temporal.

### 2. Análise Exploratória (EDA)

Executada previamente à modelagem, gerando figuras em `src/results/figures/`:
* `src/results/figures/01_target_distribuicao.png`: Gráfico de barras com a distribuição das 6 classes (heavy-metal: 19,5%, techno: 18,9%, sleep: 18,8%, classical: 16,2%, hip-hop: 14,5%, country: 12,0%).
* `src/results/figures/02_correlacao_heatmap.png`: Matriz de correlação de Pearson entre as 10 variáveis contínuas (destacando correlação positiva entre `energy` e `loudness` de +0,81 e correlação negativa entre `energy` e `acousticness` de -0,79).
* `src/results/figures/03_boxplot_caracteristicas_sonoras.png`: Boxplots das 6 principais características sonoras por gênero.
* `src/results/figures/04_distribuicoes_densidade_kde.png`: Curvas de densidade de probabilidade (KDE) evidenciando a discriminação entre classes polares (ex.: `sleep`/`classical` vs `heavy-metal`/`techno`).

### 3. Preparo dos Dados e Protocolo de Validação

* **Atributos Utilizados (14 features):**
  * *Numéricos contínuos (10):* `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms`.
  * *Categóricos nominais/ordinais (2):* `key` (tom musical, 0..11) e `time_signature` (compasso; 5 valores presentes: 0, 1, 3, 4 e 5).
  * *Binários (2):* `mode` (escala maior/menor) e `explicit` (conteúdo explícito).
* **Pipeline e ColumnTransformer (Zero Data Leakage):**
  * `StandardScaler` aplicado aos atributos numéricos.
  * `OneHotEncoder(handle_unknown='ignore')` aplicado a `key` e `time_signature`.
  * `passthrough` para variáveis binárias já normalizadas.
  * Todo o pré-processamento é encapsulado em `Pipeline` e ajustado **exclusivamente** dentro das dobras de treino do `StratifiedGroupKFold`.
* **Particionamento:**
  * **Divisão Holdout:** 80% treino (4.036 faixas, 1.762 artistas) / 20% teste reservado (1.009 faixas, 440 artistas), agrupada por artista e estratificada por classe com semente fixa (`random_state=42`).
  * **Validação Cruzada Interna:** 5-Fold Stratified Group K-Fold sobre o conjunto de treino.

### 4. Modelos Obrigatórios e Investigação de Hiperparâmetros

1. **Árvore de Decisão (`DecisionTreeClassifier`):**
   * Avaliação de profundidades máximas (`max_depth`: 3, 5, 8, 10, 15, None) e critérios de divisão (`gini` vs `entropy`).
   * Configuração ótima: `criterion='entropy', max_depth=10`.
2. **KNN (`KNeighborsClassifier`):**
   * Investigação de valores de $k \in \{3, 5, 7, 11, 15, 21\}$ e influência do escalonamento de features.
   * *Demonstração empírica da sensibilidade ao escalonamento:* sem `StandardScaler`, a acurácia do KNN ($k=11$) cai de **77,08% para 35,36%**, pois atributos com escalas altas como `duration_ms` distorcem a métrica de distância euclidiana.
   * Configuração ótima: $k=11$, ponderação por distância (`weights='distance'`).
3. **SVM (`SVC`):**
   * Investigação de kernel (RBF vs Linear) e regularização $C \in \{0.5, 1.0, 3.4\}$.
   * Configuração ótima: `kernel='rbf', C=3.4`.
4. **Random Forest (`RandomForestClassifier`):**
   * Investigação de número de árvores ($n\_estimators \in \{50, 100, 200\}$) e profundidade máxima (`max_depth`: 10, 25, None).
   * Redução de variância por *bagging* (amostragem bootstrap e seleção aleatória de $\sqrt{D}$ features por nó).
   * Configuração ótima: `n_estimators=100, max_depth=25`.
5. **AdaBoost (`AdaBoostClassifier`):**
   * Investigação de número de estimadores fracos ($n\_estimators \in \{50, 100, 150\}$) e taxa de aprendizado ($learning\_rate \in \{0.3, 0.5, 1.0\}$).
   * Treinamento sequencial (*boosting*) reponderando amostras com maior erro de classificação.
   * Configuração ótima: `n_estimators=100, learning_rate=0.5`.
6. **Baselines de Referência:**
   * `Baseline (mais frequente)`: predição determinística da classe majoritária.
   * `Baseline (aleatório)`: predição estratificada estocástica.

### 5. Resultados Experimentais

**Validação Cruzada (5-Fold Stratified Group CV no Treino, com as mesmas configurações finais do teste, média ± desvio padrão):**

| Modelo | Acurácia | Precisão Macro | Revocação Macro | F1 Macro |
|---|---|---|---|---|
| Baseline (mais frequente) | 0,1952 ± 0,0006 | 0,0325 ± 0,0001 | 0,1667 ± 0,0000 | 0,0544 ± 0,0001 |
| Baseline (aleatório) | 0,1737 ± 0,0004 | 0,1686 ± 0,0004 | 0,1689 ± 0,0004 | 0,1687 ± 0,0004 |
| Árvore de Decisão | 0,7651 ± 0,0275 | 0,7602 ± 0,0272 | 0,7581 ± 0,0263 | 0,7550 ± 0,0272 |
| KNN | 0,7758 ± 0,0181 | 0,7763 ± 0,0161 | 0,7679 ± 0,0169 | 0,7666 ± 0,0157 |
| SVM (Kernel RBF) | 0,8290 ± 0,0112 | 0,8236 ± 0,0106 | 0,8220 ± 0,0108 | 0,8203 ± 0,0108 |
| **Random Forest** | **0,8462 ± 0,0240** | **0,8421 ± 0,0219** | **0,8412 ± 0,0200** | **0,8386 ± 0,0218** |
| AdaBoost | 0,7701 ± 0,0202 | 0,7615 ± 0,0212 | 0,7533 ± 0,0185 | 0,7527 ± 0,0189 |

**Avaliação Final no Conjunto de Teste Reservado (Holdout 20%):**

| Modelo | Acurácia | Precisão Macro | Revocação Macro | F1 Macro |
|---|---|---|---|---|
| Baseline (mais frequente) | 0,1962 | 0,0327 | 0,1667 | 0,0547 |
| Baseline (aleatório) | 0,1734 | 0,1675 | 0,1675 | 0,1674 |
| Árvore de Decisão | 0,7334 | 0,7278 | 0,7265 | 0,7233 |
| KNN | 0,7493 | 0,7510 | 0,7463 | 0,7420 |
| SVM (Kernel RBF) | 0,7939 | 0,7836 | 0,7875 | 0,7833 |
| **Random Forest** | **0,8186** | **0,8118** | **0,8167** | **0,8105** |
| AdaBoost | 0,7294 | 0,7178 | 0,7159 | 0,7113 |

**Figuras de Avaliação Geradas:**
* `src/results/figures/06_comparacao_modelos_cv.png`: Gráfico de barras com barras de erro do F1-Macro na validação cruzada.
* `src/results/figures/07_comparacao_modelos_teste.png`: Gráfico comparativo de todas as métricas no teste final.
* `src/results/figures/cm_arvore_de_decisao.png`, `src/results/figures/cm_knn.png`, `src/results/figures/cm_svm.png`, `src/results/figures/cm_random_forest.png`, `src/results/figures/cm_adaboost.png`: Matrizes de confusão normalizadas para cada classificador.
* `src/results/tables/hiperparametros_busca.csv`: Registro completo do grid search de parâmetros.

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
1. **Algoritmo Genético (AG) — (`src/optimization/genetic.py`):**
   * **Codificação:** Vetores binários $x \in \{0, 1\}^D$ onde $D = 300$.
   * **Inicialização:** População de $N_{\text{pop}} = 40$ indivíduos com probabilidade controlada de ativação inicial ($p_{\text{ones}} = 0.10$), induzindo parcimônia inicial e aplicando reparo caso algum indivíduo seja nulo.
   * **Seleção:** Torneio determinístico com tamanho $k_t = 3$.
   * **Recombinação (Crossover):** Cruzamento Uniforme (ou 2 Pontos configurável) com taxa $p_c = 0.80$.
   * **Mutação:** *Bit-flip* independente por gene com taxa adaptada à dimensionalidade $p_m = 1/D \approx 0.0033$, seguido de garantia de viabilidade via operador de reparo.
   * **Elitismo e Substituição:** Substituição geracional preservando diretamente os $k_{\text{elite}} = 2$ melhores indivíduos para a próxima geração.
   * **Controle de Orçamento:** Interrupção estrita assim que o número de avaliações atinge `max_evaluations` (1.000 chamadas nas execuções reportadas).
   * **Rastreamento:** Armazena histórico completo de convergência por geração (avaliações, melhor fitness, média populacional, F1-score e quantidade de genes selecionados) encapsulado na classe `GAResult`.
2. **Inteligência de Enxame — Binary PSO (`src/optimization/swarm.py`):**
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
3. **Sistema Imunológico Artificial — CLONALG (`src/optimization/immune.py`):**
   * **Codificação:** Repertório de $N = 20$ anticorpos binários $x \in \{0, 1\}^D$ ($D = 300$) com inicialização esparsa ($p_{\text{ones}} = 0.10$) e reparo automático.
   * **Afinidade:** Calculada diretamente pela função objetivo unificada $f(x)$.
   * **Seleção e Clonagem Proporcional:** Seleção dos $n = 10$ melhores anticorpos e geração de clones proporcional ao ranking $i$: $N_c(i) = \max\left(1, \text{round}\left(\frac{\beta \cdot N}{i}\right)\right)$ com $\beta = 0.4$.
   * **Hipermutação Somática:** Mutação *bit-flip* com taxa inversamente proporcional à afinidade normalizada ($p_{\text{mut}} = p_{\min} + (p_{\max} - p_{\min}) \cdot e^{-\rho \cdot \text{aff}_{\text{norm}}}$, com $p_{\min} = 1/D$, $p_{\max} = 0.05$, $\rho = 2.0$), preservando viabilidade via `repair()`.
   * **Edição de Receptor (Diversidade):** Substituição dos $d = 2$ piores anticorpos por novos indivíduos aleatórios viáveis a cada geração.
   * **Controle de Orçamento e Rastreamento:** Respeito estrito a `max_evaluations` e retorno estruturado via `CLONALGResult`.

### 5. Protocolo Experimental e Comparação
* **Orçamento Comum de Avaliações:** Cada método possui um teto rigoroso de 1.000 avaliações da função objetivo por execução.
* **Repetições Independentes:** 10 execuções por método com sementes pseudoaleatórias registradas (`101, ..., 110`).
* **Métricas Coletadas:** Melhor fitness, média, desvio-padrão, mediana, intervalo interquartil (IQR), quantidade média de genes selecionados, F1-Score final e tempo de execução.
* **Baselines de Referência:**
  1. *Todos os genes:* classificação usando todos os 300 genes (sem seleção).
  2. *Solução aleatória viável.*

---

## Estrutura do Repositório

```text
Trabalho-Final-IA/
├── README.md                                # Documentação unificada do projeto
├── requirements.txt                         # Dependências do projeto Python
├── Makefile                                 # Atalhos de execução (Parte 1, Parte 2, testes)
├── setup.sh                                 # Script de configuração automática do ambiente
├── .gitignore                               # Arquivos ignorados pelo Git
│
├── docs/
│   └── enunciado_trabalho_2.pdf             # Enunciado oficial do trabalho
│
├── data/
│   ├── README.md                            # Origem, licença e instruções da base
│   ├── raw/
│   │   └── dataset.csv                      # Spotify Tracks Dataset (114k faixas)
│   └── processed/                           # Dados processados (se necessário)
│
├── notebooks/
│   ├── eda.ipynb                            # EDA opcional (reproduz as figuras da Parte 1)
│   └── README.md                            # Nota sobre a EDA (executada via src/supervised)
│
├── src/
│   ├── supervised/                          # Parte 1: Supervisionado e Ensembles
│   │   ├── __init__.py
│   │   ├── preprocess.py                    # Carregamento, limpeza e ColumnTransformer
│   │   ├── evaluate.py                      # EDA, CV, holdout, métricas e gráficos
│   │   └── train_models.py                  # Ponto de entrada da Parte 1
│   │
│   ├── optimization/                        # Parte 2: Computação Natural (Problema 33)
│   │   ├── __init__.py
│   │   ├── problem.py                       # Instância sintética, avaliador e reparo
│   │   ├── genetic.py                       # Algoritmo Genético do zero
│   │   ├── swarm.py                         # Binary PSO do zero
│   │   ├── immune.py                        # CLONALG do zero
│   │   └── experiment.py                    # Comparação das 10 sementes e métricas
│   │
│   ├── results/
│   │   ├── figures/                         # Gráficos gerados (Partes 1 e 2)
│   │   │   ├── 01_target_distribuicao.png
│   │   │   ├── 02_correlacao_heatmap.png
│   │   │   ├── 03_boxplot_caracteristicas_sonoras.png
│   │   │   ├── 04_distribuicoes_densidade_kde.png
│   │   │   ├── 06_comparacao_modelos_cv.png
│   │   │   ├── 07_comparacao_modelos_teste.png
│   │   │   ├── 10_arvore_decisao.png        # Visualização da árvore (níveis 1..3)
│   │   │   ├── cm_*.png                     # Matrizes de confusão dos modelos
│   │   │   ├── curva_convergencia.png       # Convergência das meta-heurísticas
│   │   │   └── boxplot_fitness_e_genes.png  # Comparação de fitness e genes
│   │   └── tables/                          # Tabelas em CSV/Markdown
│   │       ├── resultados_cv.csv            # Métricas médias e desvios do 5-Fold CV
│   │       ├── resultados_teste.csv         # Métricas no conjunto de teste holdout
│   │       ├── hiperparametros_busca.csv    # Estudo paramétrico e ablação
│   │       ├── runs_detalhados.csv          # Execuções individuais do Problema 33
│   │       ├── resumo_comparativo.csv       # Resumo comparativo dos métodos
│   │       └── resumo_comparativo.md        # Resumo comparativo em Markdown
│   │
│   ├── tests/
│   │   ├── test_problem.py                  # Testes unitários do avaliador
│   │   ├── test_genetic.py                  # Testes unitários do Algoritmo Genético
│   │   ├── test_swarm.py                    # Testes unitários do Binary PSO
│   │   ├── test_immune.py                   # Testes unitários do CLONALG
│   │   └── test_experiment.py               # Teste de integração do módulo experimental
│   │
│   └── reports/                             # Relatório Técnico (LaTeX e PDF)
│       ├── relatorio.tex                    # Código-fonte LaTeX (Partes 1 e 2)
│       ├── relatorio.pdf                    # Relatório técnico compilado
│       └── figures/                         # Figuras em alta resolução do relatório
```

---

## Como Configurar e Executar

### Requisitos
- Python 3.10+ (testado com Python 3.14.3)
- Dependências Python em `requirements.txt` (NumPy, pandas, scikit-learn, Matplotlib, seaborn, SciPy e tabulate)
- Para compilar o relatório: MiKTeX/TeX Live (`pdflatex`) ou Tectonic

### Configuração Automática do Ambiente
Execute o script `setup.sh` para criar o ambiente virtual (`.venv`) e instalar todas as dependências automaticamente:
```bash
chmod +x setup.sh
./setup.sh
```

Ou configure manualmente via pip:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Executar a Parte 1 (Aprendizado Supervisionado)
Roda a EDA, o preparo dos dados sem vazamento, a validação cruzada (5-fold) e a avaliação dos 5 modelos no teste holdout, salvando os gráficos em `src/results/figures/` e as tabelas em `src/results/tables/`:
```bash
source .venv/bin/activate
python -m src.supervised.train_models
```
O mesmo comando está disponível via `make part1`.

### Compilar o Relatório Técnico em LaTeX
O relatório completo (Partes 1 e 2) está em `src/reports/`. Em Windows com MiKTeX/TeX Live, rode duas passadas para resolver referências e citações:
```bash
cd src/reports
pdflatex relatorio.tex
pdflatex relatorio.tex
```
Alternativamente, com Tectonic: `tectonic relatorio.tex`. O documento resultante será gerado em `src/reports/relatorio.pdf`.

### Executar as Demonstrações do Problema 33
Executa cada algoritmo na instância oficial de 300 genes, comparando o resultado obtido contra os baselines de referência:
```bash
# Algoritmo Genético (AG):
python -B src/optimization/genetic.py

# Binary PSO (Inteligência de Enxame):
python -B src/optimization/swarm.py

# CLONALG (Sistema Imunológico Artificial):
python -B src/optimization/immune.py
```

### Executar o Protocolo Experimental Completo (10 Sementes)
Roda AG, Binary PSO e CLONALG com 10 sementes registradas (`101..110`) e orçamento comum de 1.000 avaliações, salvando tabelas (`.csv`/`.md`) em `src/results/tables/` e gráficos (`.png`) em `src/results/figures/`:
```bash
python -B src/optimization/experiment.py --max-evals 1000 --n-seeds 10
```
O mesmo comando está disponível via `make part2`.

### Executar os Testes Unitários do Problema 33
Para rodar os testes unitários sem gerar pastas de cache `__pycache__`:
```bash
python -B src/tests/test_problem.py
python -B src/tests/test_genetic.py
python -B src/tests/test_swarm.py
python -B src/tests/test_immune.py
python -B src/tests/test_experiment.py
```
Todos os testes podem ser executados de uma vez com `make test`.

### Como recriar tabelas e figuras
- `python -m src.supervised.train_models` recria as figuras `src/results/figures/01..07`, `10_arvore_decisao.png` e `cm_*.png`, além das tabelas `src/results/tables/resultados_cv.csv`, `resultados_teste.csv` e `hiperparametros_busca.csv`.
- `python -B src/optimization/experiment.py --max-evals 1000 --n-seeds 10` recria `src/results/figures/curva_convergencia.png`, `src/results/figures/boxplot_fitness_e_genes.png`, `src/results/tables/runs_detalhados.csv`, `resumo_comparativo.csv` e `resumo_comparativo.md`.
- `cd src/reports && pdflatex relatorio.tex` (duas vezes) recria `src/reports/relatorio.pdf`.
