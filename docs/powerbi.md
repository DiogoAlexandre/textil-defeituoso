# Passar para um dashboard em Power BI

Proposta de divisão: **Power BI para a visão de gestão** (KPIs, segmentos, centros, risco previsto) e **a app Streamlit para explorar e simular**. O Power BI não corre o modelo; consome as previsões já calculadas em `artifacts/lotes.parquet`.

## 1. Dados de entrada

| Ficheiro | Uso no Power BI |
|---|---|
| `artifacts/lotes.parquet` | **Tabela de factos** (160 546 linhas, uma por lote), com valor real e previsão (`pred`). |
| `artifacts/metricas.csv` | Métricas treino/teste, para uma página "Modelo". |
| `artifacts/gains.csv` | Curva de ganhos. |
| `artifacts/decis_teste.csv` | Calibração por decil (teste). |
| `artifacts/importancia.csv` | Importância das variáveis. |

## 2. Passos

1. **Ligar aos dados.** *Obter dados → Parquet* para `lotes.parquet` e *Texto/CSV* para os restantes. Se o conector Parquet não estiver disponível, converter para CSV com `pandas.read_parquet(...).to_csv(...)`.
2. **Parametrizar o caminho.** Em *Transformar dados → Gerir parâmetros*, criar `CaminhoRepo` e construir os caminhos a partir dele, para o relatório funcionar noutra máquina e para actualizar os dados ao substituir os ficheiros.
3. **Preparar no Power Query** (tabela `Lotes`):
   - Criar `Data` = primeiro dia do mês a partir de `cod_ano` e `cod_mes`: `#date([cod_ano], [cod_mes], 1)`.
   - Remover as colunas de uso técnico: `Ordem_producao`, `Material_Rota`, `Familia_Centros`, `Centros`, `log_qtd`, `tem_fio_teia_ft`, `usa_tingimento`.
   - **Não usar como explicação** `T09_*`, `T15_*`, `Nr_Op_Acrescentada_Ultimacao`, `Nr_Operacoes_Ultimacao`, `T16_*`: são resultados de inspecção ou retrabalho conhecidos só depois da produção (ver anexo do relatório). Remover ou esconder.
   - Tipos: `Quantidade_*` e `pred` como decimal; `Material`, `Familia`, `ct_*` como texto.
4. **Modelo de dados.**
   - Criar uma tabela `Calendario` (`CALENDARAUTO()` ou a partir de `Data`) e relacioná-la com `Lotes[Data]` (1:N).
   - Opcional: dimensões `Material` e `Familia` (valores únicos) para filtros mais rápidos.
   - **Centros de trabalho:** para analisar por etapa e centro, criar uma consulta separada que repete `Lotes` e faz *Anular dinamização de colunas* sobre `ct_ABRIR … ct_TINGIR` (atributo = etapa, valor = centro), filtrando `"-"`. Relacionar por `Lote`. Atenção: um lote aparece em várias etapas, por isso **nunca somar quantidades sobre esta tabela sem filtrar uma etapa**, senão o volume duplica.
5. **Medidas DAX** (ver secção 3). Criar uma tabela vazia `_Medidas` para as arrumar.
6. **Ordenar categorias.** Colunas como `T20_SEGMENTO_TEMPO_OPERACAO` ou `T19_...` têm "Sem Info": criar uma coluna de ordenação e usar *Ordenar por coluna* para o "Sem Info" ficar no fim.
7. **Construir as páginas** (secção 4) e configurar interacções, formatação condicional e sincronização de segmentadores.
8. **Validar contra a app** (secção 5) antes de partilhar.
9. **Publicar** no serviço Power BI (área de trabalho), definir actualização agendada se os ficheiros estiverem numa localização partilhada (pode exigir gateway) e definir permissões.

## 3. Medidas DAX

```DAX
Produzido = SUM ( Lotes[Quantidade_Real_Produzida] )
Defeituoso = SUM ( Lotes[Quantidade_Defeituoso_Produzido] )
Lotes N = COUNTROWS ( Lotes )

% Defeituoso = DIVIDE ( [Defeituoso], [Produzido] )

% Previsto =
DIVIDE (
    SUMX ( Lotes, Lotes[pred] * Lotes[Quantidade_Real_Produzida] ),
    [Produzido]
)

Defeituoso Previsto =
SUMX ( Lotes, Lotes[pred] * Lotes[Quantidade_Real_Produzida] )

% Defeituoso Média Empresa =
CALCULATE ( [% Defeituoso], ALL ( Lotes ) )

Excesso vs Média = [Defeituoso] - [Produzido] * [% Defeituoso Média Empresa]

Lotes Graves (>=50%) =
CALCULATE ( [Lotes N], Lotes[PERC_DEF] >= 0.5 )

% Lotes Graves = DIVIDE ( [Lotes Graves (>=50%)], [Lotes N] )

% Defeituoso em Lotes Graves =
DIVIDE (
    CALCULATE ( [Defeituoso], Lotes[PERC_DEF] >= 0.5 ),
    [Defeituoso]
)

Defeituoso Evitável =
CALCULATE ( [Defeituoso], Lotes[pred] >= 0.3 ) * 'Reducao'[Reducao Value]
```

- `Reducao` é um **parâmetro "E se"** (0–50 %, passo 5 %), equivalente ao cursor de poupança da app.
- Coluna calculada de risco em `Lotes`:

```DAX
Risco =
SWITCH ( TRUE (), Lotes[pred] < 0.1, "Baixo", Lotes[pred] < 0.3, "Médio", "Alto" )
```

## 4. Páginas sugeridas

| Página | Conteúdo |
|---|---|
| **Visão geral** | Cartões (Produzido, Defeituoso, % Defeituoso, % Lotes Graves, % Defeituoso em Lotes Graves); colunas + linha por ano/mês; % por cliente (HB, I, Outros); segmentadores de ano, cliente e tecido. |
| **Segmentos** | Matriz tipo de tecido × cliente com formatação condicional na `% Defeituoso`; barras do `Excesso vs Média`; dimensão do lote; composição; tonalidade. |
| **Centros e processo** | Etapa com/sem; `% Defeituoso` por centro de trabalho (tabela da anulação de dinamização, com segmentador de etapa obrigatório); tempos de operação e decisão. Boa opção: **Árvore de decomposição** sobre `Defeituoso`. |
| **Risco previsto** | `% Previsto` vs `% Defeituoso` por decil ou segmento; lotes por `Risco`; dispersão `pred` vs `PERC_DEF`; tabela dos lotes de risco alto; cursor do `Defeituoso Evitável`. |
| **Famílias e materiais** | Top por `Defeituoso` e por `Excesso vs Média`, com mínimo de lotes. |
| **Modelo** | `metricas.csv` (treino vs teste), curva de ganhos (`gains.csv`), calibração (`decis_teste.csv`), importância (`importancia.csv`). |

## 5. Pontos a ter em consideração

- **Nunca fazer média de `PERC_DEF`.** Usar sempre a razão de somas (`% Defeituoso`), senão lotes pequenos distorcem o resultado.
- **Treino vs. teste.** A coluna `amostra` separa as duas. As páginas de gestão usam todos os lotes; as de **avaliação do modelo** têm de mostrar teste (e treino em comparação). Numa página de previsão, pôr um segmentador de `amostra` visível e, por omissão, `2_teste`. Previsões no treino são optimistas.
- **Previsão não é diagnóstico.** `pred` é a % esperada, com um intervalo largo por o alvo ser bimodal (lotes bons ou quase perdidos). Mostrar sempre `Risco` e o real ao lado.
- **Volume e %.** Acompanhar cada percentagem das unidades. Pôr um filtro de nível de página com mínimo de lotes (por exemplo ≥ 20) em famílias, materiais e centros.
- **Duplicação de volume** nas consultas de centros (ver passo 4).
- **Valores especiais:** `-` = etapa sem centro, `NA` = sem informação. Tratar nos filtros e nos rótulos.
- **Fuga de informação.** Não expor as colunas de inspecção (`T09`, `T10`, `T14`, `T15`) como causas; a `T10` é igual ao alvo.
- **Associação, não causalidade.** Rotular os visuais de causas como "associado a".
- **Sem simulador.** O simulador de lote só existe na app Streamlit. No Power BI pode-se acrescentar um botão com ligação para a app, se esta estiver alojada.
- **Actualização.** Ao voltar a treinar (`python src/train.py`), os ficheiros em `artifacts/` mudam; basta *Actualizar* no Power BI. Se as colunas mudarem, rever o Power Query.
- **Desempenho.** A base é pequena (≈ 160 mil linhas), mas remover colunas não usadas e esconder as técnicas melhora a experiência.
- **Acessibilidade e consistência.** Usar a mesma escala de cor da app (verde → laranja → vermelho para % defeituoso) e títulos com as unidades.

## 6. Validação com a app

Os totais do Power BI devem coincidir com os da página "Resumo executivo" da app:

| Indicador | Valor esperado |
|---|---|
| Lotes | 160 546 |
| Produzido | ≈ 24 028 603 un. |
| Defeituoso | ≈ 3 746 945 un. |
| % Defeituoso | 15,6 % |
| Lotes ≥ 50 % defeituoso | 12,6 % dos lotes, 64,7 % do defeituoso |
| % por cliente | HB 19,3 %; Outros 17,2 %; I 9,6 % |
