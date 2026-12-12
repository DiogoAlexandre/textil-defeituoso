# Textil Insight

Ambiente de exploração, diagnóstico e simulação de **artigo defeituoso** para a indústria têxtil (trabalho de grupo).

## Estrutura

### Pastas

| Pasta | Conteúdo |
|---|---|
| [data/](data/README.md) | Base de dados original (`textil.txt`, 160 546 lotes) e dicionário de variáveis. |
| [src/](src/README.md) | Código de preparação de dados, modelo preditivo e treino/avaliação. |
| [app/](app/README.md) | Aplicação Streamlit (resumo, exploração, causas, análise estatística, simulador, modelo). |
| [artifacts/](artifacts/README.md) | Resultados gerados pelo treino: modelo, previsões por lote, métricas, importâncias. |
| [docs/](docs/relatorio.md) | Relatório com a narrativa para a administração e plano de acção, e [guia de leitura](docs/guia_leitura.md) da app e dos resultados, e [passos para Power BI](docs/powerbi.md). |

### Árvore

```
textil-defeituoso/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   └── textil.txt
├── src/
│   ├── README.md
│   ├── prepare.py
│   ├── model.py
│   ├── train.py
│   └── estatistica.py
├── app/
│   ├── README.md
│   └── app.py
├── artifacts/
│   ├── README.md
│   ├── modelo.joblib
│   ├── lotes.parquet
│   ├── metricas.csv
│   ├── metricas.json
│   ├── gains.csv
│   ├── decis_teste.csv
│   ├── importancia.csv
│   └── contrib_sample.parquet
└── docs/
    ├── relatorio.md
    ├── guia_leitura.md
    └── powerbi.md
```

### O que faz cada ficheiro

| Ficheiro | Para que serve |
|---|---|
| `README.md` | Este documento: visão geral, estrutura e como executar. |
| `requirements.txt` | Dependências Python com versões fixas (pandas, scikit-learn, LightGBM, Plotly, Streamlit, etc.). |
| `.gitignore` | Exclui do Git o ambiente virtual `.venv/` e os `__pycache__/`. |
| `data/textil.txt` | Base de dados original: 160 546 lotes, 73 colunas, separador `\|`, com a coluna `amostra` (treino/teste). |
| `src/prepare.py` | Lê `textil.txt`, define as listas de variáveis, exclui as que têm fuga de informação e cria as novas (rota de produção, nº de etapas, peso do 3.º turno, combinações material × centros). Também recalcula as variáveis derivadas para o simulador. |
| `src/model.py` | Classe `DefectModel`: LightGBM sobre a % de defeituoso, com *target encoding* fora-da-amostra para Material, Família, Rota e Centros. Prevê a % de defeituoso de um lote. |
| `src/train.py` | Treina o modelo só na amostra de treino, avalia em treino e teste (contra duas referências simples), calcula ganhos, calibração por decil e importâncias, e grava tudo em `artifacts/`. |
| `src/estatistica.py` | Inferência clássica (matéria de ADBI) usada na página *Análise estatística*: testes de pressupostos (Shapiro-Wilk/Kolmogorov-Smirnov, Levene, TLC), ANOVA/Welch/Brown-Forsythe/Kruskal-Wallis, Tukey/Games-Howell/Dunn, qui-quadrado, intervalos de confiança, KMO/Bartlett, ACP com varimax e perfil de materiais para clusters. |
| `app/app.py` | Aplicação Streamlit com seis páginas: Resumo executivo, Explorar produção, Causas do defeituoso, Análise estatística, Simulador de lote e Modelo preditivo. Lê apenas `artifacts/`. |
| `artifacts/modelo.joblib` | Modelo treinado e lista de variáveis de planeamento; é o que o simulador usa. |
| `artifacts/lotes.parquet` | Todos os lotes com variáveis de entrada, valor real e previsão (`pred`); alimenta a exploração e é a base natural para o Power BI. |
| `artifacts/metricas.csv` / `metricas.json` | Métricas em treino, teste e referências (R², MAE, AUC, erro de volume, precisão/recall). |
| `artifacts/gains.csv` | Curva de ganhos: % do defeituoso apanhado ao acompanhar os lotes de maior risco. |
| `artifacts/decis_teste.csv` | Calibração: % previsto vs. real por decil de risco, na amostra de teste. |
| `artifacts/importancia.csv` | Importância de cada variável (contributo médio absoluto, escala logit). |
| `artifacts/contrib_sample.parquet` | Contribuição de cada variável para a previsão numa amostra de 30 000 lotes; usada na página Causas. |
| `docs/relatorio.md` | Relatório: resumo para a administração, preparação dos dados, causas, resultados treino/teste, plano de acção, limitações e dicionário de variáveis. |
| `docs/guia_leitura.md` | Como interpretar cada página da app e as métricas, com os resultados da amostra, e roteiro para apresentar. |
| `docs/powerbi.md` | Passos para construir o dashboard de gestão em Power BI: dados, modelo, medidas DAX, páginas e pontos de atenção. |

Cada pasta tem ainda um `README.md` próprio com mais detalhe.

### Dependências (`requirements.txt`)

| Pacote | Para que serve |
|---|---|
| `pandas` | Leitura do `textil.txt`, limpeza, agregações e engenharia de variáveis. |
| `numpy` | Cálculo numérico (médias ponderadas, quantis, logaritmos). |
| `scikit-learn` | Métricas (R², MAE, AUC, precisão/recall), divisão de dados por grupos (ordem de produção) na validação, e K-Means/silhueta na análise de clusters. |
| `scipy` | Testes estatísticos (Shapiro-Wilk, Levene, ANOVA, Kruskal-Wallis, qui-quadrado), distribuições t/F/χ²/normal e agregação hierárquica (Ward). |
| `lightgbm` | Algoritmo do modelo preditivo e cálculo das contribuições de cada variável para a previsão. |
| `plotly` | Gráficos interactivos da app. |
| `streamlit` | Interface web da app (páginas, filtros, simulador). |
| `pyarrow` | Leitura e escrita dos ficheiros `.parquet` (`lotes.parquet`, `contrib_sample.parquet`). |
| `joblib` | Gravar e carregar o modelo treinado (`modelo.joblib`). |

## Como foi pensado: do dado à app

```mermaid
flowchart LR
    A[data/textil.txt] --> B[Leitura e auditoria<br/>pandas]
    B --> C[Escolha de variáveis<br/>sem fuga de informação]
    C --> D[Engenharia de variáveis<br/>prepare.py]
    D --> E[Treino só na amostra de treino<br/>model.py / train.py]
    E --> F[Avaliação treino vs teste]
    E --> G[Explicação das causas]
    F --> H[(artifacts/)]
    G --> H
    H --> I[App Streamlit<br/>app/app.py]
    H --> J[Power BI<br/>docs/powerbi.md]
```

**Objectivo:** reduzir o artigo defeituoso. Isso pede três coisas: ver onde o defeituoso está, perceber o que se lhe associa e prever o risco de um lote *antes* de o produzir. Cada passo abaixo serve uma delas.

| # | Passo | O que se fez e porquê | Onde |
|---|---|---|---|
| 1 | **Leitura dos dados** | `pandas.read_csv` com separador `\|`. A última linha é um rodapé (`rows affected`) sem amostra e é removida. Resultado: 160 546 lotes únicos, 73 colunas, tipos corrigidos (ano e mês inteiros). | `src/prepare.py` (`load_raw`) |
| 2 | **Auditoria e exploração** | Contagem de nulos, distribuição de cada coluna, totais por amostra, relação entre colunas. Descobertas que mudaram o desenho: o alvo `PERC_DEF` é bimodal (71 % dos lotes ≤ 10 %, 11 % ≥ 80 %); `T10` é igual ao alvo; `T09` e `T14` são duplicadas; os centros de `IMPREGNAR` e `LAVAR_A_SECO` estão vazios. | relatório §2 e §3 |
| 3 | **Escolha de variáveis** | Para prever *antes* de produzir, só entram variáveis conhecidas no planeamento. Ficam de fora os resultados de inspecção (`T09`, `T10`, `T14`, `T15`) e o retrabalho (operações acrescentadas, `T16`). Testou-se acrescentá-los: o teste não melhorou (R² 0,36 contra 0,38), por isso não compensa. `cod_ano` também sai, por não ser extrapolável. | `src/prepare.py` (`MONITOR_COLS`, `plan_features`) |
| 4 | **Engenharia de variáveis** | Rota de produção (sequência de etapas), nº de etapas, nº de turnos e de passagens, peso do 3.º turno, e combinações Material × Centros e Família × Centros. Valores vazios de centro passam a `-`. A função `add_derived` recalcula tudo isto e é reutilizada no simulador. | `src/prepare.py` (`build_features`, `add_derived`) |
| 5 | **Alta cardinalidade** | Material (9 688), Família (652) e as combinações têm demasiados níveis para *one-hot*. Usa-se *target encoding* suavizado calculado **fora-da-amostra** (5 partições agrupadas por ordem de produção), para o modelo não "ver" o próprio alvo. | `src/model.py` |
| 6 | **Modelo** | LightGBM com objectivo *cross-entropy*, porque o alvo está entre 0 e 1 e a saída tem de ficar nesse intervalo. Escolhido contra duas referências simples (média global e média por segmentos). Testadas variantes (pesos por volume, mais folhas, sem variáveis de tempo); mantida a que dava melhor teste. | `src/model.py` |
| 7 | **Treino sem fuga** | Treino só na amostra `1_treino`. O número de árvores decide-se com 15 % do treino reservado, separado **por ordem de produção** (lotes da mesma ordem nunca ficam dos dois lados). Depois reajusta-se em todo o treino. A amostra `2_teste` só é usada para avaliar. | `src/train.py` |
| 8 | **Avaliação** | Métricas em treino e teste (R², MAE, AUC para lote ≥ 30 %, precisão e recall, erro de volume), curva de ganhos e calibração por decil. Compara-se sempre com as referências. | `src/train.py`, `artifacts/metricas.csv`, `gains.csv`, `decis_teste.csv` |
| 9 | **Explicação das causas** | Contribuições de cada variável por previsão (`pred_contrib` do LightGBM) numa amostra de 30 000 lotes, agrupadas por tema. Na app, o "efeito isolado" avalia cada variável com o resto fixo, para separar o efeito do mix de artigos. | `artifacts/importancia.csv`, `contrib_sample.parquet`, `app/app.py` |
| 9b | **Validação estatística** | Inferência clássica para confirmar as causas: como a % por lote é bimodal (sem normalidade nem variâncias iguais), segue-se o fluxo dos slides de ADBI e chega-se ao Kruskal-Wallis + Dunn, com ANOVA/Welch/Brown-Forsythe e Tukey/Games-Howell para comparação, qui-quadrado e intervalos de confiança. Reporta-se sempre o tamanho do efeito, porque com 160 mil lotes quase tudo é significativo. ACP (KMO/Bartlett, Kaiser, varimax) resume as variáveis de processo e os clusters de materiais (Ward + K-Means) mostram que o perfil de processo identifica artigos de risco. | `src/estatistica.py`, `app/app.py`, relatório §4.1 |
| 10 | **Artefactos** | O treino grava o modelo, todos os lotes com a previsão, as métricas e as importâncias. A app e o Power BI só lêem estes ficheiros e não repetem cálculos. | `artifacts/` |
| 11 | **Simulador** | Parte do lote mais recente do material ou família escolhidos, aplica as alterações do utilizador, recalcula as variáveis derivadas e prevê. O intervalo típico e a probabilidade de lote crítico vêm de lotes de teste com previsão semelhante. As recomendações testam, um passo de cada vez, alternativas de centro de trabalho (só combinações já vistas no histórico) e de tempos. | `app/app.py` |
| 12 | **Dashboard de gestão** | Power BI sobre `lotes.parquet`: a visão de gestão fica nele e a exploração livre e a simulação ficam na app. | `docs/powerbi.md` |

**Princípios que guiaram as decisões**
- **Prever só com o que se sabe antes de produzir.** Qualquer variável conhecida depois (inspecção, retrabalho) é fuga de informação, mesmo que melhore a métrica.
- **O teste só serve para avaliar.** Nenhuma escolha de modelo, número de árvores ou variável foi feita a olhar para o teste como se fosse treino. Os números reportados são os do teste.
- **Comparar sempre com uma referência simples.** Um R² de 0,39 só tem significado ao lado do 0,07 de uma média por segmentos.
- **Volume e percentagem juntos.** As percentagens agregadas são ponderadas por quantidade; nunca se faz a média de `PERC_DEF`.
- **Honestidade sobre os limites.** O alvo é bimodal, por isso o modelo ordena bem o risco mas subestima os lotes extremos. As recomendações são associações do histórico e devem ser validadas num piloto.

Os detalhes e os números de cada passo estão em [docs/relatorio.md](docs/relatorio.md); a leitura de cada página da app em [docs/guia_leitura.md](docs/guia_leitura.md).

## Como executar

Requer Python 3.11 ou superior (testado com 3.12). A aplicação não precisa do `data/textil.txt`: os resultados do treino já estão em `artifacts/`.

```powershell
# Windows (PowerShell)
# 1. ambiente (uma vez)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. treinar e gerar artefactos (opcional: já estão incluídos; precisa de data\textil.txt)
.\.venv\Scripts\python.exe src\train.py

# 3. abrir a aplicação
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

```bash
# macOS / Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/train.py                 # opcional
.venv/bin/python -m streamlit run app/app.py
```

A aplicação abre em http://localhost:8501.
