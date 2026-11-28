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

A implementação completa está em `Aprendizado Supervisionado/analise.py`. O script executa de forma reprodutível todas as etapas de exploração, pré-processamento, validação cruzada, avaliação em teste reservado e exportação de resultados, salvando os gráficos e tabelas em `Aprendizado Supervisionado/figures/`.

### 1. Base de Dados

* **Nome:** *Spotify Tracks Dataset (114k Tracks)*
* **Origem:** Kaggle (`maharshipandya/spotify-tracks-dataset`)
* **Licença:** CC0: Public Domain
* **Domínio:** Classificação de Áudio Musical e Mineração de Dados Acústicos
* **Arquivo:** `Aprendizado Supervisionado/dataset.csv`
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

Executada previamente à modelagem, gerando figuras em `Aprendizado Supervisionado/figures/`:
* `figures/01_target_distribuicao.png`: Gráfico de barras com a distribuição das 6 classes (heavy-metal: 19,5%, techno: 18,9%, sleep: 18,8%, classical: 16,2%, hip-hop: 14,5%, country: 12,0%).
* `figures/02_correlacao_heatmap.png`: Matriz de correlação de Pearson entre as 10 variáveis contínuas (destacando correlação positiva entre `energy` e `loudness` de +0,81 e correlação negativa entre `energy` e `acousticness` de -0,79).
* `figures/03_boxplot_caracteristicas_sonoras.png`: Boxplots das 6 principais características sonoras por gênero.
* `figures/04_distribuicoes_densidade_kde.png`: Curvas de densidade de probabilidade (KDE) evidenciando a discriminação entre classes polares (ex.: `sleep`/`classical` vs `heavy-metal`/`techno`).

### 3. Preparo dos Dados e Protocolo de Validação

* **Atributos Utilizados (14 features):**
  * *Numéricos contínuos (10):* `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms`.
  * *Categóricos nominais/ordinais (2):* `key` (tom musical, 0..11) e `time_signature` (compasso, 3..7).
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
   * *Demonstração empírica da sensibilidade ao escalonamento:* sem `StandardScaler`, a acurácia do KNN cai de **75,7% para 31,9%**, pois atributos com escalas altas como `duration_ms` distorcem a métrica de distância euclidiana.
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

**Validação Cruzada (5-Fold Stratified Group CV no Treino, média ± desvio padrão):**

| Modelo | Acurácia | Precisão Macro | Revocação Macro | F1 Macro |
|---|---|---|---|---|
| Baseline (mais frequente) | 0,1952 ± 0,0006 | 0,0325 ± 0,0001 | 0,1667 ± 0,0000 | 0,0544 ± 0,0001 |
| Baseline (aleatório) | 0,1737 ± 0,0004 | 0,1686 ± 0,0004 | 0,1689 ± 0,0004 | 0,1687 ± 0,0004 |
| Árvore de Decisão | 0,7428 ± 0,0182 | 0,7350 ± 0,0149 | 0,7322 ± 0,0158 | 0,7303 ± 0,0149 |
| KNN | 0,7574 ± 0,0192 | 0,7599 ± 0,0189 | 0,7498 ± 0,0174 | 0,7487 ± 0,0172 |
| SVM (Kernel RBF) | 0,8268 ± 0,0114 | 0,8229 ± 0,0086 | 0,8199 ± 0,0101 | 0,8181 ± 0,0102 |
| **Random Forest** | **0,8466 ± 0,0229** | **0,8424 ± 0,0209** | **0,8417 ± 0,0189** | **0,8389 ± 0,0207** |
| AdaBoost | 0,7292 ± 0,0208 | 0,7269 ± 0,0157 | 0,7154 ± 0,0137 | 0,7126 ± 0,0153 |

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
* `figures/06_comparacao_modelos_cv.png`: Gráfico de barras com barras de erro do F1-Macro na validação cruzada.
* `figures/07_comparacao_modelos_teste.png`: Gráfico comparativo de todas as métricas no teste final.
* `figures/cm_arvore_de_decisao.png`, `figures/cm_knn.png`, `figures/cm_svm.png`, `figures/cm_random_forest.png`, `figures/cm_adaboost.png`: Matrizes de confusão normalizadas para cada classificador.
* `figures/hiperparametros_busca.csv`: Registro completo do grid search de parâmetros.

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
├── requirements.txt                         # Dependências do projeto Python
├── setup.sh                                 # Script de configuração automática do ambiente
├── .gitignore                               # Arquivos ignorados pelo Git
├── EC_IA_Trabalho_02_2026_FINAL (1).pdf     # Enunciado oficial
│
├── Aprendizado Supervisionado/              # Parte 1: Supervisionado e Ensembles
│   ├── analise.py                           # EDA + preparo + 5 modelos + gráficos
│   ├── dataset.csv                          # Base de dados (Spotify 114k Tracks)
│   └── figures/                             # Gráficos gerados (seaborn/matplotlib)
│       ├── 01_target_distribuicao.png
│       ├── 02_correlacao_heatmap.png
│       ├── 03_boxplot_caracteristicas_sonoras.png
│       ├── 04_distribuicoes_densidade_kde.png
│       ├── 06_comparacao_modelos_cv.png
│       ├── 07_comparacao_modelos_teste.png
│       ├── 10_arvore_decisao.png            # Visualização da árvore (níveis 1..3)
│       ├── cm_*.png                         # Matrizes de confusão dos modelos
│       ├── resultados_cv.csv                # Métricas médias e desvios do 5-Fold CV
│       ├── resultados_teste.csv             # Métricas no conjunto de teste holdout
│       └── hiperparametros_busca.csv        # Estudo paramétrico e ablação
│
├── reports/                                 # Relatórios Técnicos em LaTeX e PDF
│   ├── relatorio_supervisionado.tex         # Código-fonte LaTeX da Parte 1
│   ├── relatorio_supervisionado.pdf         # Relatório técnico compilado (5 páginas)
│   └── figures/                             # Figuras em alta resolução do relatório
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

## Como Configurar e Executar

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
Roda a EDA, o preparo dos dados sem vazamento, a validação cruzada (5-fold) e a avaliação dos 5 modelos no teste holdout, salvando os gráficos e tabelas em `Aprendizado Supervisionado/figures/`:
```bash
source .venv/bin/activate
python "Aprendizado Supervisionado/analise.py"
```

### Compilar o Relatório Técnico em LaTeX (Parte 1)
O relatório técnico detalhado da Parte 1 está pronto para compilação em `reports/`:
```bash
cd reports
# Utilizando o compilador Tectonic (já instalado):
~/.local/bin/tectonic relatorio_supervisionado.tex

# Ou alternativamente com pdflatex (TeX Live):
# pdflatex relatorio_supervisionado.tex
```
O documento resultante será gerado em `reports/relatorio_supervisionado.pdf`.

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
