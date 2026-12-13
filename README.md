# RiuPéle Textil

## Sobre o projeto

O **RiuPéle Textil** é um projeto académico desenvolvido no âmbito da unidade curricular de Análise de Dados para Business Intelligence (ISCTE, 2026/2027). Trata-se de uma aplicação web em Python e Streamlit para analisar dados de produção têxtil, identificar padrões associados à ocorrência de artigo defeituoso e apoiar decisões de planeamento e controlo de qualidade.

**Problema de negócio.** Uma grande indústria têxtil nacional produz tecido para três grupos de clientes (HB, I e Outros). Entre 2020 e 2024 foram produzidas cerca de 24,0 milhões de unidades em 160 546 lotes, das quais 15,6 % saíram defeituosas. A empresa pretende reduzir o artigo defeituoso.

**Objetivos da análise**

1. Analisar a quantidade produzida, a quantidade defeituosa e a percentagem de defeituoso por dimensões e segmentos da produção.
2. Identificar os fatores associados ao defeituoso.
3. Prever o risco de novos lotes em função dos parâmetros de produção e simular cenários.
4. Pôr tudo isto numa ferramenta interativa para as equipas de produção.

**Como funciona.** A base original (`data/textil.txt`) é preparada em `src/prepare.py`; `src/train.py` estima um modelo LightGBM apenas na amostra de treino e avalia-o nas amostras de treino e de teste; os resultados são gravados em `artifacts/`, que é tudo o que a aplicação lê. O método completo, os resultados e as recomendações estão no relatório ([docs/relatorio.md](docs/relatorio.md) e [docs/Relatorio_Textil_Insight.pdf](docs/Relatorio_Textil_Insight.pdf)) e a leitura de cada página da aplicação no [guia de leitura](docs/guia_leitura.md).

## Aplicação online

https://textil-defeituoso.streamlit.app/

## Funcionalidades

A aplicação tem seis áreas, selecionadas no menu lateral:

| Área | O que permite |
|---|---|
| **Resumo executivo** | Totais de produção e de defeituoso, % de defeituoso por ano e por cliente, concentração do defeituoso por segmento e cliente, resultados do modelo no teste e simulação do potencial de poupança. |
| **Explorar produção** | Filtros por ano, cliente, tecido, composição, dimensão do lote e amostra; análise por qualquer dimensão ou centro de trabalho, cruzamento de duas dimensões, evolução mensal e famílias e materiais com maior impacto. |
| **Causas do defeituoso** | Peso de cada grupo de fatores na previsão, efeito isolado de uma variável, comparação entre etapas e centros de trabalho, turnos e tempos. |
| **Análise estatística** | Testes de hipóteses sobre a % de defeituoso (pressupostos, ANOVA, Welch, Brown-Forsythe, Kruskal-Wallis e comparações múltiplas, qui-quadrado), intervalos de confiança, correlações e análise de componentes principais, e clusters de materiais. |
| **Simulador de lote** | Previsão da % de defeituoso de um lote a partir de um artigo de partida e de parâmetros ajustáveis (quantidade, mês, cliente, tecido, composição, tempos, etapas, centros e turnos), com nível de risco, intervalo típico, fatores de risco e até três recomendações. |
| **Modelo preditivo** | Métricas do modelo em treino e teste face a referências simples, curva de ganhos, calibração por decil de risco e previsto vs. real. |

## Tecnologias utilizadas

| Tecnologia | Utilização |
|---|---|
| Python | Linguagem do projeto. |
| Streamlit | Interface web. |
| pandas e NumPy | Leitura, preparação e agregação dos dados. |
| SciPy | Testes estatísticos, distribuições e agrupamento hierárquico. |
| scikit-learn | Métricas do modelo, validação por grupos e K-Means. |
| LightGBM | Modelo preditivo do defeituoso. |
| Plotly | Gráficos interativos. |
| PyArrow | Leitura e escrita de ficheiros Parquet. |
| joblib | Gravar e carregar o modelo treinado. |

## Requisitos

- **Python 3.12 ou superior.** O projeto foi desenvolvido e testado com Python 3.12.8; o NumPy 2.5 e o SciPy 1.18 usados exigem pelo menos o 3.12.
- **Dependências** em [requirements.txt](requirements.txt), com versões fixas: pandas, numpy, scikit-learn, scipy, lightgbm, plotly, streamlit, pyarrow e joblib.
- **Ficheiros indispensáveis à execução da aplicação:**
  - `app/app.py` (ficheiro principal);
  - `src/estatistica.py`, `src/model.py` e `src/prepare.py` (a aplicação importa-os e o modelo guardado referencia-os);
  - `artifacts/`: `modelo.joblib`, `lotes.parquet`, `metricas.csv`, `gains.csv`, `decis_teste.csv`, `importancia.csv` e `contrib_sample.parquet`;
  - `requirements.txt`.
- O ficheiro original `data/textil.txt` **não é necessário** para usar a aplicação (os resultados do treino já estão em `artifacts/`). Só é preciso para voltar a treinar o modelo e não está incluído no repositório (ver [data/README.md](data/README.md)).

## Instalação e execução local

1. **Clonar o repositório**

   ```bash
   git clone https://github.com/DiogoAlexandre/textil-defeituoso.git
   cd textil-defeituoso
   ```

2. **Criar um ambiente virtual** (com Python 3.12 ou superior)

   ```bash
   python -m venv .venv
   ```

   Em macOS e Linux, se o comando `python` não existir, usar `python3 -m venv .venv`.

3. **Ativar o ambiente virtual em Windows**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   Se o PowerShell bloquear a execução de scripts, correr primeiro `Set-ExecutionPolicy -Scope Process Bypass`. Na linha de comandos clássica (cmd): `.venv\Scripts\activate.bat`.

4. **Ativar o ambiente virtual em macOS/Linux**

   ```bash
   source .venv/bin/activate
   ```

5. **Instalar as dependências** (demora alguns minutos)

   ```bash
   python -m pip install -r requirements.txt
   ```

6. **Executar a aplicação Streamlit** (ficheiro principal: `app/app.py`)

   ```bash
   streamlit run app/app.py
   ```

   A aplicação abre no browser em http://localhost:8501.

Para repetir o treino do modelo (opcional; precisa de `data/textil.txt` e substitui os ficheiros de `artifacts/`): `python src/train.py`.

## Estrutura do projeto

```
textil-defeituoso/
├── README.md
├── requirements.txt
├── .streamlit/
│   └── config.toml          # configuração da interface Streamlit
├── app/
│   ├── app.py               # aplicação Streamlit (ficheiro principal)
│   └── README.md
├── src/
│   ├── prepare.py           # leitura e preparação dos dados, variáveis novas
│   ├── model.py             # modelo preditivo (LightGBM)
│   ├── train.py             # treino, avaliação e gravação dos artefactos
│   ├── estatistica.py       # testes estatísticos, ACP e clusters usados na aplicação
│   └── README.md
├── artifacts/               # resultados do treino lidos pela aplicação
│   ├── modelo.joblib
│   ├── lotes.parquet
│   ├── contrib_sample.parquet
│   ├── metricas.csv / metricas.json
│   ├── gains.csv
│   ├── decis_teste.csv
│   ├── importancia.csv
│   └── README.md
├── data/
│   └── README.md            # textil.txt não está incluído no repositório
└── docs/
    ├── relatorio.md                    # relatório em Markdown
    ├── guia_leitura.md                 # como ler cada página da aplicação
    ├── powerbi.md                      # guia opcional para um dashboard em Power BI
    ├── Relatorio_Textil_Insight.docx   # relatório do trabalho de grupo (Word)
    └── Relatorio_Textil_Insight.pdf    # relatório do trabalho de grupo (PDF)
```

Os ficheiros do relatório mantêm o nome `Relatorio_Textil_Insight` por ser o nome original dos ficheiros; o seu conteúdo usa o nome RiuPéle Textil.

## Limitações das previsões

O modelo aprende com dados históricos de produção (2020–2024) e, por isso, as previsões e as simulações **não representam resultados garantidos**:

- Explica apenas parte da variação entre lotes: na amostra de teste, R² de 0,39 e AUC de 0,86. O seu valor está em **ordenar o risco** dos lotes, não em acertar a percentagem exata de cada um.
- Como o defeituoso é “tudo ou nada” (lotes bons ou quase perdidos), o modelo subestima os lotes mais extremos.
- Para materiais novos, sem lotes no treino, a previsão é menos fiável.
- Os padrões e as recomendações do simulador são **associações observadas no histórico**, não prova de causalidade. Devem ser validados num piloto antes de serem generalizados.

## Contexto académico

- **Instituição:** ISCTE – Instituto Universitário de Lisboa
- **Curso:** Mestrado em Gestão de Sistemas de Informação
- **Unidade curricular:** Análise de Dados para Business Intelligence
- **Ano letivo:** 2026/2027
