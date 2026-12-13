"""RiuPéle Textil - ambiente de exploracao, causas e simulacao de artigo defeituoso."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # o modelo guardado referencia os modulos de src/

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from estatistica import (ASSIMETRIA_FORTE, POSTHOC, VARS_ACP, acp, grupos, ic_por_grupo, kmo_bartlett, kmo_classe,
                         magnitude, matriz_acp, perfil_materiais, qui_quadrado, testes_fator)
from model import base_name
from prepare import CENTROS, PROCESSOS, QTY, TARGET, add_derived

ART = ROOT / "artifacts"
PALETA = {"azul": "#0F4C81", "verde": "#2E9E83", "laranja": "#F2A541", "vermelho": "#D64545", "cinza": "#8A94A6"}
ESCALA = [[0, "#2E9E83"], [0.5, "#F2A541"], [1, "#D64545"]]

st.set_page_config(page_title="RiuPéle Textil", page_icon=":thread:", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.5rem;}
div[data-testid="stMetric"] {background:#F4F7FB; border-left:6px solid #0F4C81; padding:10px 14px; border-radius:8px;}
.rec {background:#EAF6F2; border-left:6px solid #2E9E83; padding:10px 14px; border-radius:8px; margin-bottom:8px;}
.alerta {background:#FDECEC; border-left:6px solid #D64545; padding:10px 14px; border-radius:8px; margin-bottom:8px;}
</style>""", unsafe_allow_html=True)

DIMS = {
    "Cliente / prioridade": "T02_SEGMENTO_PRIORIDADE", "Segmento de tecido": "T01_SEGMENTO_TECIDO",
    "Dimensão do lote": "T03_SEGMENTO_DIMENSAO_LOTE", "Composição": "T04_SEGMENTO_COMPOSICAO",
    "Tonalidade": "T06_SEGMENTO_TONALIDADE", "Intensidade": "T07_SEGMENTO_INTENSIDADE",
    "Tipo de tecido": "Tipo_tecido", "Ponto base": "Ponto_base", "Família": "Familia",
    "Antiguidade do artigo": "T17_SEGMENTO_ANTIGUIDADE_1", "Tempo em stock": "T19_SEGMENTO_TEMPO_STOCK",
    "Tempo de operação": "T20_SEGMENTO_TEMPO_OPERACAO", "Tempo de decisão": "T21_SEGMENTO_TEMPO_DECISAO",
    "Rota de produção": "Rota", "Ano": "cod_ano", "Mês": "cod_mes", "Nº de etapas": "n_etapas",
    "Tipo de tela": "T12_SEGMENTO_TIPO_TELA", "Segmento ordens de produção": "T11_SEGMENTO_ORDENS_PRODUCAO",
    **{f"Centro: {p.title().replace('_', ' ')}": f"ct_{p}" for p in CENTROS},
}
LEVEL_ORDER_LAST = {"-", "NA", "Sem Info"}


def tema(col: str) -> str:
    if col in ("Material", "Familia", "Material_Rota", "Familia_Centros"):
        return "Histórico do artigo (material/família)"
    if col in ("T02_SEGMENTO_PRIORIDADE",):
        return "Cliente"
    if col in ("T03_SEGMENTO_DIMENSAO_LOTE", QTY, "log_qtd"):
        return "Dimensão do lote"
    if col.startswith("proc_") or col in ("n_etapas", "Rota", "usa_tingimento"):
        return "Etapas do processo"
    if col.startswith("ct_") or col == "Centros":
        return "Centros de trabalho"
    if col.startswith("Turno") or col in ("n_turnos", "n_passagens", "frac_turno3"):
        return "Turnos"
    if col[:3] in ("T19", "T20", "T21"):
        return "Tempos (stock / operação / decisão)"
    if col[:3] in ("T17", "T18"):
        return "Antiguidade do artigo"
    if col == "cod_mes":
        return "Sazonalidade (mês)"
    if col.startswith("T08") or col.startswith("T13"):
        return "Subcontratação / Olicor"
    return "Características do artigo (cor, fio, composição)"


@st.cache_data(show_spinner="A carregar dados...")
def carregar():
    lotes = pd.read_parquet(ART / "lotes.parquet")
    return {
        "lotes": lotes,
        "metricas": pd.read_csv(ART / "metricas.csv"),
        "gains": pd.read_csv(ART / "gains.csv"),
        "decis": pd.read_csv(ART / "decis_teste.csv"),
        "imp": pd.read_csv(ART / "importancia.csv", index_col=0)["mean_abs_logit"],
        "contrib": pd.read_parquet(ART / "contrib_sample.parquet"),
    }


@st.cache_resource(show_spinner="A carregar modelo...")
def carregar_modelo():
    return joblib.load(ART / "modelo.joblib")


def agg(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True).agg(lotes=(TARGET, "size"), produzido=(QTY, "sum"),
                                         defeituoso=("Quantidade_Defeituoso_Produzido", "sum"))
    g["pct_def"] = 100 * g["defeituoso"] / g["produzido"]
    return g.reset_index()


def ordenar(g: pd.DataFrame, col: str, by="produzido") -> pd.DataFrame:
    g = g.copy()
    g["_ult"] = g[col].astype(str).isin(LEVEL_ORDER_LAST)
    return g.sort_values(["_ult", by], ascending=[True, False]).drop(columns="_ult")


def fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


INFO = {
    "resumo": """
**Para que serve:** visão de gestão da produção (2020–2024).

- **KPIs:** totais da base. A % é defeituoso ÷ produzido, ponderada por volume.
- **Lotes com ≥50%:** poucos lotes quase perdidos concentram a maior parte do defeituoso.
- **% por ano / cliente:** comparar com a média da empresa. Variações pequenas entre anos não chegam para concluir.
- **Excesso vs. média:** unidades defeituosas acima do que a média da empresa daria para esse volume. Barras altas = maior oportunidade; a cor é a %.
- **O que o modelo permite:** resultados na amostra de teste, que não foi usada no treino.
- **Potencial de poupança:** aplica a redução escolhida ao defeituoso dos lotes com previsão ≥30% (todos os lotes, treino incluído). É uma ordem de grandeza, não uma promessa.
""",
    "explorar": """
**Para que serve:** explorar livremente a produção por qualquer dimensão.

- **Filtros (barra lateral):** os KPIs e gráficos recalculam-se. Filtrar a amostra `2_teste` para ver só dados de teste.
- **Por dimensão:** barras claras = unidades produzidas, laranja = unidades defeituosas (eixo direito), linha vermelha = % defeituoso (eixo esquerdo), tracejado = média do filtro. Categorias com menos de 20 lotes são omitidas.
- **Cruzamento:** mapa de calor da % defeituoso; procurar células vermelhas com volume relevante.
- **Evolução:** % mensal; ver sazonalidade.
- **Famílias e materiais:** ordenados por unidades defeituosas (impacto absoluto), não por %.

**Atenção:** uma % alta com pouco volume pesa pouco; ler sempre a % e as unidades em conjunto.
""",
    "causas": """
**Para que serve:** perceber o que está associado ao defeituoso.

- **O que mais pesa:** quanto cada tema ajuda a prever. Não diz se aumenta ou reduz o defeituoso. O histórico do artigo domina, mas não é uma alavanca de produção.
- **Efeito isolado:** barra clara = % observada; vermelha = previsão do modelo se todos os lotes tivessem esse nível, com o resto igual. Se a vermelha for menor, parte do efeito observado vinha do mix de artigos.
- **Etapas e centros:** diferença em p.p. entre lotes com e sem a etapa (observada, não ajustada) e % por centro de trabalho (≥100 lotes).
- **Turnos e tempos:** % por peso do 3.º turno, tempo de operação e nº de turnos.

**Atenção:** são associações no histórico, não causalidade. Validar num piloto.
""",
    "estatistica": """
**Para que serve:** confirmar com inferência estatística o que as outras páginas mostram (matéria de ADBI).

- **Testes de hipóteses:** H0 diz que a % de defeituoso é igual em todos os níveis do factor. Segue o fluxo dos slides:
  1. Normalidade: Shapiro-Wilk se n ≤ 50, Kolmogorov-Smirnov (Lilliefors) se n > 50. Se for rejeitada, verifica-se se o TLC se pode invocar. Homogeneidade: Levene.
  2. Pressupostos cumpridos → **ANOVA + Tukey**. Variâncias diferentes → **Welch / Brown-Forsythe + Games-Howell**. Sem normalidade nem TLC → **Kruskal-Wallis + Dunn**. O teste recomendado aparece com ★ e os outros ficam para comparação.
  3. O **qui-quadrado** testa a independência entre o factor e o "lote crítico" (≥30%).
- **Violino + boxplot:** o violino mostra a forma da distribuição. O boxplot no centro mostra os quartis, a mediana e os bigodes.
- **Tamanho do efeito:** com 160 mil lotes quase tudo dá p < 0,05. Ler sempre η², ε² e o V de Cramér (desprezável / pequeno / médio / grande). Reduzir a amostra mostra como o p-valor depende de n.
- **Intervalos de confiança:** média da % por lote (t-Student) e proporção de lotes críticos (aproximação normal). Um nível é diferente da média global quando o intervalo não a cruza.
- **Correlação e ACP:** variáveis de processo conhecidas no planeamento. KMO e Bartlett validam a adequação. O nº de componentes compara três critérios: Kaiser (valor próprio > 1), ≥70% da variância acumulada e o scree plot. A rotação varimax facilita a interpretação.
- **Clusters:** materiais (≥10 lotes) agrupados pelo perfil de processo. O Ward (dendrograma) e o cotovelo/silhueta sugerem o nº de grupos, e o K-Means faz a partição final. O defeituoso não entra na formação dos grupos; serve só para os caracterizar.

**Atenção:** os lotes da mesma ordem de produção não são totalmente independentes, por isso os p-valores são optimistas.
""",
    "simulador": """
**Para que serve:** prever o defeituoso de um lote antes de o produzir.

1. Escolha o material (ou família). Os parâmetros vêm do lote mais recente desse artigo; o valor inicial é o material mais frequente, que é genérico.
2. Altere o que quiser e carregue em **Simular**.

- **Indicador:** % esperada. Verde <10% (risco baixo), amarelo 10–30% (médio), vermelho ≥30% (alto).
- **Intervalo típico (80%):** resultado real de lotes do teste com previsão semelhante. É largo porque o defeituoso é bimodal (lotes bons ou quase perdidos).
- **Prob. de lote crítico:** fração desses lotes que acabaram com ≥50% de defeituoso.
- **Factores de risco:** barras vermelhas aumentam o risco face à média, verdes reduzem (escala logit).
- **Recomendações:** até 3 alterações (centro ou tempos) que mais reduzem o risco, só com combinações já vistas no histórico e quedas >1 p.p. Se não aparecerem, não há alternativa suportada pelos dados.
""",
    "modelo": """
**Para que serve:** avaliar a qualidade do modelo. **Reportar os números do teste.**

- **R²:** parte da variação entre lotes explicada pelo modelo.
- **MAE (p.p.):** erro médio por lote, em pontos percentuais.
- **AUC (lote ≥30%):** probabilidade de um lote mau ter risco superior ao de um bom; 0,5 = acaso.
- **Precisão / recall:** em 100 alertas (previsto ≥25%), quantos são lotes ≥30% e que fração desses lotes o alerta apanha.
- **Treino vs. teste:** uma descida moderada indica algum sobreajuste, sem colapso.
- **Curva de ganhos:** quanto mais acima da diagonal, melhor.
- **Calibração por decil:** barras = real, linha = previsto; o modelo é conservador nos lotes extremos.
- **Previsto vs. real:** as duas nuvens de pontos mostram a bimodalidade; o valor está em ordenar o risco.
""",
}


def cabecalho(titulo: str, chave: str) -> None:
    st.title(titulo)
    with st.popover("Como ler esta página", icon=":material/info:", type="primary"):
        st.markdown(INFO[chave])


try:
    D = carregar()
    PM = carregar_modelo()
except FileNotFoundError:
    st.error("Artefactos não encontrados. Execute primeiro `python src/train.py`.")
    st.stop()
L: pd.DataFrame = D["lotes"]
MODEL = PM["model"]

st.sidebar.title("RiuPéle Textil")
st.sidebar.caption("Menos defeituoso, mais margem.")
pagina = st.sidebar.radio("Navegação", ["Resumo executivo", "Explorar produção", "Causas do defeituoso",
                                          "Análise estatística", "Simulador de lote", "Modelo preditivo"])


# =============================================================== RESUMO
def pg_resumo():
    cabecalho("Resumo executivo", "resumo")
    tot_q, tot_d = L[QTY].sum(), L["Quantidade_Defeituoso_Produzido"].sum()
    c = st.columns(4)
    c[0].metric("Produzido", f"{fmt(tot_q)} un.", help="Soma da quantidade real produzida em todos os lotes.")
    c[1].metric("Defeituoso", f"{fmt(tot_d)} un.", help="Soma da quantidade defeituosa em todos os lotes.")
    c[2].metric("% defeituoso", f"{100 * tot_d / tot_q:.1f}%", help="Defeituoso ÷ produzido, ponderado por volume.")
    graves = (L[TARGET] >= 0.5)
    c[3].metric("Lotes com ≥50% defeituoso", f"{100 * graves.mean():.1f}% dos lotes",
                f"{100 * (L.loc[graves, TARGET] * L.loc[graves, QTY]).sum() / tot_d:.0f}% do defeituoso",
                help="Lotes quase perdidos: são poucos, mas concentram a maior parte do defeituoso.")

    a = agg(L, "cod_ano")
    b = agg(L, "T02_SEGMENTO_PRIORIDADE")
    c1, c2 = st.columns(2)
    f = px.bar(a, x="cod_ano", y="pct_def", text=a["pct_def"].round(1), title="% defeituoso por ano",
               color_discrete_sequence=[PALETA["azul"]])
    f.update_layout(xaxis_type="category", yaxis_title="% defeituoso", xaxis_title=None)
    c1.plotly_chart(f, use_container_width=True)
    f = px.bar(b, x="T02_SEGMENTO_PRIORIDADE", y="pct_def", text=b["pct_def"].round(1),
               title="% defeituoso por cliente (HB, I, Outros)", color_discrete_sequence=[PALETA["verde"]])
    f.update_layout(yaxis_title="% defeituoso", xaxis_title=None)
    c2.plotly_chart(f, use_container_width=True)

    st.subheader("Onde está o dinheiro: concentração do defeituoso")
    seg = agg(L, ["T01_SEGMENTO_TECIDO", "T02_SEGMENTO_PRIORIDADE"])
    seg["excesso"] = seg["defeituoso"] - seg["produzido"] * tot_d / tot_q
    seg["segmento"] = seg["T01_SEGMENTO_TECIDO"] + " | " + seg["T02_SEGMENTO_PRIORIDADE"]
    seg = seg.sort_values("excesso", ascending=False)
    f = px.bar(seg, x="segmento", y="excesso", color="pct_def", color_continuous_scale=ESCALA,
               title="Defeituoso acima da média da empresa (un.) por segmento × cliente",
               labels={"excesso": "Excesso vs. média (un.)", "pct_def": "% defeituoso"})
    f.update_layout(xaxis_title=None)
    st.plotly_chart(f, use_container_width=True)

    g = D["gains"]
    gt = g[g.amostra == "teste"]
    top20 = float(np.interp(0.2, gt.pct_lotes, gt.pct_def)) * 100
    mt = D["metricas"].set_index("amostra")
    st.subheader("O que o modelo permite")
    st.markdown(
        f"- **{top20:.0f}%** do defeituoso concentra-se nos 20% de lotes que o modelo classifica como mais arriscados "
        f"(amostra de teste).\n"
        f"- O modelo identifica lotes com ≥30% de defeituoso com **AUC {mt.loc['teste', 'AUC_lote_30pct']:.2f}** "
        f"(baseline por segmentos: {mt.loc['teste_baseline_segmentos', 'AUC_lote_30pct']:.2f}).\n"
        f"- Erro de volume agregado no teste: **{mt.loc['teste', 'erro_volume_pct']:+.1f}%**.")
    st.subheader("Potencial de poupança")
    red = st.slider("Redução do % de defeituoso nos lotes de risco elevado (previsto ≥ 30%)", 0, 50, 15, step=5,
                    format="%d%%", help="Percentagem do defeituoso destes lotes que se conseguiria evitar. Cenário, não previsão.")
    alto = L[L.pred >= 0.30]
    poup = (alto[TARGET] * alto[QTY]).sum() * red / 100
    st.success(f"Reduzir {red}% do defeituoso dos lotes de risco elevado evita **{fmt(poup)} un.** "
               f"({100 * poup / tot_d:.1f}% do defeituoso total; {100 * poup / tot_q:.2f} p.p. do produzido).")


# =============================================================== EXPLORAR
def pg_explorar():
    cabecalho("Explorar produção", "explorar")
    with st.sidebar.expander("Filtros", expanded=True):
        anos = st.multiselect("Ano", sorted(L.cod_ano.unique()), default=sorted(L.cod_ano.unique()))
        cli = st.multiselect("Cliente", sorted(L.T02_SEGMENTO_PRIORIDADE.unique()),
                             default=sorted(L.T02_SEGMENTO_PRIORIDADE.unique()))
        tec = st.multiselect("Segmento de tecido", sorted(L.T01_SEGMENTO_TECIDO.unique()))
        comp = st.multiselect("Composição", sorted(L.T04_SEGMENTO_COMPOSICAO.unique()))
        dim = st.multiselect("Dimensão do lote", sorted(L.T03_SEGMENTO_DIMENSAO_LOTE.unique()))
        amostra = st.selectbox("Amostra", ["Todas", "1_treino", "2_teste"])
    F = L[L.cod_ano.isin(anos) & L.T02_SEGMENTO_PRIORIDADE.isin(cli)]
    if tec:
        F = F[F.T01_SEGMENTO_TECIDO.isin(tec)]
    if comp:
        F = F[F.T04_SEGMENTO_COMPOSICAO.isin(comp)]
    if dim:
        F = F[F.T03_SEGMENTO_DIMENSAO_LOTE.isin(dim)]
    if amostra != "Todas":
        F = F[F.amostra == amostra]
    if F.empty:
        st.warning("Sem dados para os filtros escolhidos.")
        return
    q, d = F[QTY].sum(), F["Quantidade_Defeituoso_Produzido"].sum()
    c = st.columns(4)
    c[0].metric("Lotes", fmt(len(F)), help="Número de lotes que cumprem os filtros.")
    c[1].metric("Produzido", f"{fmt(q)} un.")
    c[2].metric("Defeituoso", f"{fmt(d)} un.")
    c[3].metric("% defeituoso", f"{100 * d / q:.1f}%", help="Defeituoso ÷ produzido, para os lotes filtrados.")

    t1, t2, t3 = st.tabs(["Por dimensão", "Cruzamento de 2 dimensões", "Evolução no tempo"])
    with t1:
        c1, c2 = st.columns([2, 1])
        nome = c1.selectbox("Dimensão", list(DIMS), index=0)
        top = c2.slider("Nº máx. de categorias", 5, 40, 15)
        col = DIMS[nome]
        g = agg(F, col)
        g = ordenar(g[g.lotes >= 20], col).head(top) if col not in ("cod_ano", "cod_mes", "n_etapas") else g.sort_values(col)
        g[col] = g[col].astype(str)
        f = go.Figure()
        f.add_bar(x=g[col], y=g["produzido"], name="Produzido (un.)", marker_color="#C9D6E8", yaxis="y2", opacity=0.8)
        f.add_bar(x=g[col], y=g["defeituoso"], name="Defeituoso (un.)", marker_color="#F2A541", yaxis="y2")
        f.add_scatter(x=g[col], y=g["pct_def"], name="% defeituoso", mode="lines+markers",
                      line=dict(color=PALETA["vermelho"], width=3))
        f.add_hline(y=100 * d / q, line_dash="dot", line_color=PALETA["cinza"], annotation_text="média filtrada")
        f.update_layout(barmode="overlay", yaxis=dict(title="% defeituoso", rangemode="tozero"),
                        yaxis2=dict(overlaying="y", side="right", title="Unidades", showgrid=False),
                        legend=dict(orientation="h", y=1.12), xaxis_title=None, height=480)
        st.plotly_chart(f, use_container_width=True)
        st.caption("Categorias com menos de 20 lotes omitidas. % = defeituoso / produzido (ponderado por volume).")
        st.dataframe(g.assign(pct_def=g.pct_def.round(2), produzido=g.produzido.round(0), defeituoso=g.defeituoso.round(0)),
                     use_container_width=True, hide_index=True)
    with t2:
        c1, c2 = st.columns(2)
        n1 = c1.selectbox("Linhas", list(DIMS), index=1)
        n2 = c2.selectbox("Colunas", list(DIMS), index=2)
        if n1 != n2:
            g = agg(F, [DIMS[n1], DIMS[n2]])
            g = g[g.lotes >= 20]
            pv = g.pivot(index=DIMS[n1], columns=DIMS[n2], values="pct_def")
            f = px.imshow(pv.round(1), text_auto=True, color_continuous_scale=ESCALA, aspect="auto",
                          labels=dict(color="% defeituoso"))
            st.plotly_chart(f, use_container_width=True)
        else:
            st.info("Escolha duas dimensões diferentes.")
    with t3:
        F2 = F.assign(periodo=pd.to_datetime(dict(year=F.cod_ano, month=F.cod_mes, day=1)))
        g = agg(F2, "periodo")
        f = px.line(g, x="periodo", y="pct_def", markers=True, color_discrete_sequence=[PALETA["azul"]])
        f.update_layout(yaxis_title="% defeituoso", xaxis_title=None, yaxis_rangemode="tozero")
        st.plotly_chart(f, use_container_width=True)
    st.subheader("Famílias e materiais com maior impacto")
    k = st.radio("Nível", ["Familia", "Material"], horizontal=True)
    g = agg(F, k)
    g = g[g.lotes >= (30 if k == "Familia" else 10)].sort_values("defeituoso", ascending=False).head(15)
    st.dataframe(g.round(1), use_container_width=True, hide_index=True)


# =============================================================== CAUSAS
@st.cache_data(show_spinner="A calcular efeito isolado...")
def efeito_isolado(var: str, niveis: tuple):
    amostra = L.sample(6000, random_state=3).reset_index(drop=True)
    feats = PM["features"]
    out = []
    base = amostra[feats].copy()
    w = amostra[QTY].to_numpy()
    for n in niveis:
        X = base.copy()
        X[var] = n
        X = add_derived(X)
        out.append({"nivel": n, "previsto_pct": 100 * np.average(MODEL.predict(X), weights=w)})
    return pd.DataFrame(out)


def pg_causas():
    cabecalho("Causas do defeituoso", "causas")
    imp = D["imp"]
    gt = imp.groupby(imp.index.map(tema)).sum().sort_values()
    gt = 100 * gt / gt.sum()
    t1, t2, t3, t4 = st.tabs(["O que mais pesa", "Efeito isolado de uma variável", "Etapas e centros de trabalho",
                              "Turnos e tempos"])
    with t1:
        c1, c2 = st.columns(2)
        f = px.bar(gt, x=gt.values, y=gt.index, orientation="h", color_discrete_sequence=[PALETA["azul"]],
                   title="Contribuição por tema para a previsão (%)")
        f.update_layout(xaxis_title="% da importância do modelo", yaxis_title=None)
        c1.plotly_chart(f, use_container_width=True)
        top = imp.head(15).iloc[::-1]
        f = px.bar(top, x=top.values, y=top.index, orientation="h", color_discrete_sequence=[PALETA["laranja"]],
                   title="Top 15 variáveis (|contributo médio|, escala logit)")
        f.update_layout(xaxis_title=None, yaxis_title=None)
        c2.plotly_chart(f, use_container_width=True)
        st.caption("Calculado com as contribuições exactas da árvore (pred_contrib) numa amostra de 30 000 lotes.")
    with t2:
        st.markdown("Efeito **ajustado**: todos os lotes de uma amostra são avaliados como se tivessem o nível "
                    "escolhido, mantendo o resto igual. Isola o efeito da variável do mix de produtos.")
        nome = st.selectbox("Variável", [k for k in DIMS if DIMS[k] not in ("Familia", "Rota", "cod_ano", "n_etapas")],
                            index=0)
        col = DIMS[nome]
        cont = L[col].astype(str).value_counts()
        niveis = tuple(sorted(cont[cont >= 300].index.tolist()))
        if col.startswith("ct_"):
            niveis = niveis
        ef = efeito_isolado(col, niveis)
        obs = agg(L.assign(**{col: L[col].astype(str)}), col).rename(columns={col: "nivel"})
        ef = ef.merge(obs[["nivel", "pct_def", "lotes"]], on="nivel").sort_values("previsto_pct")
        f = go.Figure()
        f.add_bar(x=ef.nivel, y=ef.pct_def, name="Observado", marker_color="#C9D6E8")
        f.add_bar(x=ef.nivel, y=ef.previsto_pct, name="Efeito ajustado (modelo)", marker_color=PALETA["vermelho"])
        f.update_layout(barmode="group", yaxis_title="% defeituoso", xaxis_title=None, legend=dict(orientation="h", y=1.1))
        st.plotly_chart(f, use_container_width=True)
        st.caption("Níveis com ≥300 lotes. A diferença entre barras mostra o quanto do efeito observado se deve ao mix.")
    with t3:
        rows = []
        for p in PROCESSOS:
            m = L[f"proc_{p}"] > 0
            if m.sum() < 200 or (~m).sum() < 200:
                continue
            a, b = agg(L[m], "amostra"), agg(L[~m], "amostra")
            qa, da, qb, db = a.produzido.sum(), a.defeituoso.sum(), b.produzido.sum(), b.defeituoso.sum()
            rows.append({"Etapa": p.title().replace("_", " "), "Lotes com etapa": int(m.sum()),
                         "% def. COM etapa": 100 * da / qa, "% def. SEM etapa": 100 * db / qb})
        e = pd.DataFrame(rows).assign(Diferença=lambda x: x["% def. COM etapa"] - x["% def. SEM etapa"]).sort_values("Diferença")
        f = px.bar(e, x="Diferença", y="Etapa", orientation="h", color="Diferença", color_continuous_scale=ESCALA,
                   title="Diferença em p.p. de % defeituoso: lotes com a etapa vs. sem a etapa")
        st.plotly_chart(f, use_container_width=True)
        st.caption("Comparação observada (não ajustada). Etapas como Tingir/Impregnar estão associadas a tipos de artigo "
                   "específicos; use o separador 'Efeito isolado' para os centros de trabalho.")
        p = st.selectbox("Centros de trabalho da etapa", list(CENTROS), format_func=lambda s: s.title().replace("_", " "))
        g = agg(L, f"ct_{p}")
        g = g[(g.lotes >= 100) & (g[f"ct_{p}"] != "-")].sort_values("pct_def", ascending=False)
        if g.empty:
            st.info("Sem centros de trabalho suficientes.")
        else:
            f = px.bar(g, x=f"ct_{p}", y="pct_def", color="pct_def", color_continuous_scale=ESCALA,
                       hover_data=["lotes", "produzido"], text=g.pct_def.round(1))
            f.update_layout(xaxis_title=None, yaxis_title="% defeituoso")
            st.plotly_chart(f, use_container_width=True)
    with t4:
        c1, c2 = st.columns(2)
        L2 = L.assign(frac3=pd.cut(L.frac_turno3, [-0.01, 0, 0.2, 0.35, 0.5, 1.0],
                                   labels=["0%", "≤20%", "20–35%", "35–50%", ">50%"]))
        g = agg(L2.dropna(subset=["frac3"]), "frac3")
        f = px.bar(g, x="frac3", y="pct_def", text=g.pct_def.round(1), color_discrete_sequence=[PALETA["azul"]],
                   title="% defeituoso vs. peso do turno da noite (3.º turno)")
        f.update_layout(xaxis_title="Fracção das passagens no 3.º turno", yaxis_title="% defeituoso")
        c1.plotly_chart(f, use_container_width=True)
        g = agg(L, "T20_SEGMENTO_TEMPO_OPERACAO")
        g = ordenar(g, "T20_SEGMENTO_TEMPO_OPERACAO", by="T20_SEGMENTO_TEMPO_OPERACAO")
        f = px.bar(g, x="T20_SEGMENTO_TEMPO_OPERACAO", y="pct_def", text=g.pct_def.round(1),
                   color_discrete_sequence=[PALETA["laranja"]], title="% defeituoso vs. tempo de operação (dias)")
        f.update_layout(xaxis_title=None, yaxis_title="% defeituoso")
        c2.plotly_chart(f, use_container_width=True)
        g = agg(L, "n_turnos")
        f = px.bar(g, x="n_turnos", y="pct_def", text=g.pct_def.round(1), title="% defeituoso vs. nº de turnos distintos")
        f.update_layout(xaxis_type="category", yaxis_title="% defeituoso")
        st.plotly_chart(f, use_container_width=True)


# =============================================================== ANALISE ESTATISTICA
CRITICO = 0.30


def fp(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def decisao(p: float, alpha: float) -> str:
    return "**rejeita-se H0**" if p < alpha else "**não se rejeita H0**"


def _amostra_testes(amostra: str, n: int | None) -> pd.DataFrame:
    df = L if amostra == "Todas" else L[L.amostra == amostra]
    return df.sample(n, random_state=7) if n and n < len(df) else df


@st.cache_data(show_spinner="A correr os testes...")
def st_testes(fator: str, amostra: str, n: int | None, min_n: int, alpha: float):
    df = _amostra_testes(amostra, n)
    gs = grupos(df, fator, TARGET, min_n=min_n)
    if len(gs) < 2:
        return None
    r = testes_fator(gs, alpha)
    r["qui"] = qui_quadrado(df, fator, df[TARGET] >= CRITICO, list(gs))
    r["box"] = pd.concat([pd.DataFrame({"grupo": k, "pct": 100 * v}) for k, v in gs.items()]).sample(
        frac=1, random_state=1).groupby("grupo", sort=False).head(3000)
    return r


@st.cache_data(show_spinner="A calcular comparações múltiplas...")
def st_posthoc(fator: str, amostra: str, n: int | None, min_n: int, metodo: str) -> pd.DataFrame:
    return POSTHOC[metodo](grupos(_amostra_testes(amostra, n), fator, TARGET, min_n=min_n))


@st.cache_data(show_spinner="A calcular correlações e ACP...")
def st_acp(metodo: str, n_comp: int | None):
    X = matriz_acp(L)
    corr = X.assign(**{"% defeituoso": L[TARGET]}).corr(method=metodo.lower())
    return corr, kmo_bartlett(X), acp(X, n_comp)


@st.cache_data(show_spinner="A formar clusters...")
def st_clusters(min_lotes: int, base: str, k: int):
    from scipy.cluster.hierarchy import linkage
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    P = perfil_materiais(L, TARGET, QTY, "Quantidade_Defeituoso_Produzido", min_lotes)
    Z = (P[list(VARS_ACP)] - P[list(VARS_ACP)].mean()) / P[list(VARS_ACP)].std(ddof=0)
    Z = Z.fillna(0)
    a = acp(P[list(VARS_ACP)].fillna(P[list(VARS_ACP)].median())) if base.startswith("Componentes") else None
    S = a["scores"] if a is not None else Z
    curva = []
    for kk in range(2, 10):
        km = KMeans(kk, n_init=10, random_state=0).fit(S)
        curva.append({"k": kk, "inercia": km.inertia_,
                      "silhueta": silhouette_score(S, km.labels_, sample_size=min(2000, len(S)), random_state=0)})
    lk = linkage(S.sample(min(len(S), 400), random_state=0), method="ward")
    km = KMeans(k, n_init=10, random_state=0).fit(S)
    # numerar os clusters por % defeituoso crescente, para a leitura ser estavel
    P = P.assign(cl=km.labels_)
    ordem = P.groupby("cl").apply(lambda g: (g.pct_def * g.produzido).sum() / g.produzido.sum()).sort_values()
    P["cluster"] = P.cl.map({c: f"Cluster {i + 1}" for i, c in enumerate(ordem.index)})
    return P.drop(columns="cl"), Z, S, pd.DataFrame(curva), lk, a


def nome_componente(pesos: pd.Series, n: int = 3) -> str:
    top = pesos.abs().sort_values(ascending=False).head(n).index
    return " · ".join(("−" if pesos[v] < 0 else "") + VARS_ACP[v] for v in top)


def pg_estatistica():
    cabecalho("Análise estatística", "estatistica")
    st.caption("Inferência clássica sobre a % de defeituoso por lote: testes de hipóteses, intervalos de confiança, "
               "análise factorial (ACP) e análise de clusters.")
    t1, t2, t3, t4 = st.tabs(["Testes de hipóteses", "Intervalos de confiança", "Correlação e ACP", "Clusters de materiais"])

    with t1:
        c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
        opcoes = [k for k in DIMS if DIMS[k] not in ("cod_mes",)]
        nome = c1.selectbox("Factor a testar", opcoes, index=opcoes.index("Centro: Secar"),
                            help="Compara a % de defeituoso por lote entre os níveis deste factor (até 15 níveis com mais lotes).")
        amostra = c2.selectbox("Amostra", ["Todas", "1_treino", "2_teste"], key="est_amostra")
        tam = c3.select_slider("Nº de lotes", ["500", "2 000", "10 000", "Todos"], value="Todos",
                               help="Reduzir n mostra como a significância depende da dimensão da amostra.")
        alpha = c4.selectbox("Nível de significância α", [0.01, 0.05, 0.10], index=1)
        n = None if tam == "Todos" else int(tam.replace(" ", ""))
        min_n = 100 if n is None or n >= 10000 else 20
        r = st_testes(DIMS[nome], amostra, n, min_n, alpha)
        if r is None:
            st.info("Este factor não tem pelo menos dois níveis com lotes suficientes.")
        else:
            st.markdown(f"**H0:** a distribuição da % de defeituoso é igual em todos os {r['k']} níveis de *{nome}*.  \n"
                        f"**H1:** pelo menos um nível difere. ({fmt(r['N'])} lotes; níveis com ≥{min_n} lotes.)")
            nm = r["normalidade"].assign(media_pct=lambda x: 100 * x.media).sort_values("media_pct")
            f = px.violin(r["box"], x="grupo", y="pct", box=False, points=False,
                          color_discrete_sequence=["#9DB4D3"], category_orders={"grupo": list(nm.grupo)},
                          title="Distribuição da % de defeituoso por lote (até 3 000 lotes por nível): violino + boxplot")
            f.update_traces(spanmode="hard", width=0.9, name="violino", showlegend=True)
            f.add_trace(go.Box(x=r["box"].grupo, y=r["box"].pct, name="boxplot (quartis e bigodes)", boxpoints=False,
                               width=0.18, fillcolor="rgba(255,255,255,0.9)", line=dict(color=PALETA["azul"], width=1.5)))
            f.add_scatter(x=nm.grupo, y=nm.media_pct, mode="markers", name="média",
                          marker=dict(color=PALETA["vermelho"], size=10, symbol="diamond"))
            f.update_layout(xaxis_title=None, yaxis_title="% defeituoso no lote", height=440, boxmode="overlay",
                            violinmode="overlay", legend=dict(orientation="h", y=1.1))
            st.plotly_chart(f, use_container_width=True)
            st.caption("Cada violino mostra a forma da distribuição (mais largo = mais lotes com esse valor). Dentro de cada "
                       "um está o **boxplot**: a caixa vai do 1.º ao 3.º quartil, o traço é a mediana e os **bigodes** "
                       "estendem-se até ao valor mais extremo dentro de 1,5 × a amplitude interquartil. Aqui os bigodes "
                       "chegam quase sempre aos 100% e as duas 'bossas' do violino (perto de 0% e de 100%) mostram a "
                       "bimodalidade, que o boxplot sozinho esconde.")

            st.subheader("1. Pressupostos dos testes paramétricos")
            st.markdown("Regras dos slides (ADBI_03, pp. 25–26): **n ≤ 50 → Shapiro-Wilk**; **n > 50 → Kolmogorov-Smirnov** "
                        "(correcção de Lilliefors). Se a normalidade for rejeitada, invoca-se o **Teorema do Limite Central** "
                        "quando 31 ≤ n ≤ 50 e assimetria/EP ∈ ±z, ou n > 50 e a distribuição não é fortemente assimétrica "
                        f"(|assimetria| ≤ {ASSIMETRIA_FORTE:g}).")
            nm = r["normalidade"]
            tn = pd.DataFrame({
                "Nível": nm.grupo, "n": nm.n, "Teste": nm.teste, "Estatística": nm.estatistica.round(4),
                "p-valor": [("> 0.10" if np.isnan(p) else fp(p)) for p in nm.p],
                "Normalidade": np.where(nm.rejeita, "rejeitada", "não rejeitada"),
                "Assimetria": nm.assimetria.round(2), "TLC aplicável?": nm.tlc})
            st.dataframe(tn, use_container_width=True, hide_index=True)
            lev_s, lev_p = r["levene"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Normalidade", f"{int(nm.rejeita.sum())}/{r['k']} níveis rejeitam",
                      f"{int((~nm.normal_ok).sum())} sem TLC aplicável", delta_color="off", delta_arrow="off")
            c2.metric("Homogeneidade (Levene)", f"W = {lev_s:.1f}", f"p {fp(lev_p)}", delta_color="off", delta_arrow="off",
                      help="Levene centrado na mediana. H0: variâncias iguais entre níveis.")
            teste_rec, post_rec = r["rota"]
            c3.metric("Caminho recomendado", teste_rec, f"post-hoc: {post_rec}", delta_color="off", delta_arrow="off",
                      help="Fluxo dos slides (ADBI_03, p. 55 e 57): pressupostos cumpridos → ANOVA + Tukey; variâncias "
                           "diferentes → Welch / Brown-Forsythe + Games-Howell; sem normalidade nem TLC → Kruskal-Wallis.")

            st.subheader("2. Testes de igualdade entre níveis")
            fa, gl1, gl2, pa, eta2 = r["anova"]
            fw, wd1, wd2, pw = r["welch"]
            fb, bd1, bd2, pb = r["brown_forsythe"]
            h, glk, pk, eps2 = r["kruskal"]
            rec = {"ANOVA": "ANOVA one-way (F)", "Welch": "ANOVA de Welch", "Kruskal-Wallis": "Kruskal-Wallis (H)"}[teste_rec]
            linhas = [
                ["ANOVA one-way (F)", f"F({gl1}, {gl2}) = {fa:.1f}", pa, f"η² = {eta2:.3f} ({magnitude(eta2, 'eta2')})",
                 "Médias; exige normalidade (ou TLC) e variâncias iguais"],
                ["ANOVA de Welch", f"F({wd1}, {wd2:.0f}) = {fw:.1f}", pw, f"η² = {eta2:.3f} ({magnitude(eta2, 'eta2')})",
                 "Médias; não exige variâncias iguais"],
                ["Brown-Forsythe", f"F*({bd1}, {bd2:.0f}) = {fb:.1f}", pb, f"η² = {eta2:.3f} ({magnitude(eta2, 'eta2')})",
                 "Médias; não exige variâncias iguais"],
                ["Kruskal-Wallis (H)", f"H({glk}) = {h:.1f}", pk, f"ε² = {eps2:.3f} ({magnitude(eps2, 'eta2')})",
                 "Não paramétrico (ordens); não exige normalidade"],
            ]
            tab = pd.DataFrame([[("★ " if l[0] == rec else "") + l[0], l[1], fp(l[2]), l[3], l[4]] for l in linhas],
                               columns=["Teste", "Estatística", "p-valor", "Tamanho do efeito", "Nota"])
            st.dataframe(tab, use_container_width=True, hide_index=True)
            p_rec, ef, ef_nome = {"ANOVA": (pa, eta2, "η²"), "Welch": (pw, eta2, "η²"),
                                  "Kruskal-Wallis": (pk, eps2, "ε²")}[teste_rec]
            st.markdown(f"**Conclusão (α = {alpha}), pelo teste recomendado ({teste_rec}):** {decisao(p_rec, alpha)}. "
                        + (f"A % de defeituoso difere entre os níveis de *{nome}*, com efeito "
                           f"**{magnitude(ef, 'eta2')}** ({ef_nome} = {ef:.3f}: o factor explica cerca de "
                           f"{100 * ef:.1f}% da variabilidade)." if p_rec < alpha else
                           "Os dados não mostram diferenças entre os níveis."))

            if r["k"] > 2 and p_rec < alpha:
                st.subheader("3. Comparações múltiplas a posteriori")
                opts = list(POSTHOC)
                metodo = st.radio("Teste post-hoc", opts, index=opts.index(post_rec), horizontal=True,
                                  help="Slides (ADBI_03, p. 57): variâncias homogéneas → Tukey (ou Scheffé, Bonferroni); "
                                       "variâncias heterogéneas → Games-Howell (ou Dunnett's C). Após Kruskal-Wallis, "
                                       "comparações por pares de Dunn com Bonferroni (as que o SPSS apresenta).")
                dn = st_posthoc(DIMS[nome], amostra, n, min_n, metodo)
                niveis = list(r["normalidade"].grupo)
                M = pd.DataFrame(np.nan, index=niveis, columns=niveis)
                for _, row in dn.iterrows():
                    M.loc[row.A, row.B] = M.loc[row.B, row.A] = row.p_aj
                f = px.imshow(M, text_auto=".3f", color_continuous_scale=[[0, PALETA["verde"]], [alpha, "#E8F3EF"],
                                                                         [alpha + 1e-9, "#FFFFFF"], [1, "#FFFFFF"]],
                              zmin=0, zmax=1, aspect="auto", labels=dict(color="p ajustado"),
                              title=f"{metodo}: p-valores ajustados (verde = diferença significativa, p < {alpha})")
                f.update_layout(height=max(350, 32 * len(niveis)), coloraxis_showscale=False)
                st.plotly_chart(f, use_container_width=True)
                ns = dn[dn.p_aj >= alpha]
                st.caption(f"{len(dn) - len(ns)} de {len(dn)} pares diferem significativamente. "
                           + ("Pares sem diferença: " + "; ".join(f"{a} ≈ {b}" for a, b in zip(ns.A, ns.B))
                              if 0 < len(ns) <= 15 else ""))

            st.subheader("4. Independência com o lote crítico (qui-quadrado)")
            q = r["qui"]
            tb = q["tabela"]
            pct = (100 * tb[True] / tb.sum(1)).rename("% lotes críticos").reset_index()
            pct.columns = ["nivel", "pct"]
            c1, c2 = st.columns([2, 1])
            f = px.bar(pct.sort_values("pct"), x="nivel", y="pct", text=pct.sort_values("pct").pct.round(1),
                       color="pct", color_continuous_scale=ESCALA,
                       title=f"% de lotes críticos (≥{CRITICO:.0%} defeituoso) por nível")
            f.add_hline(y=100 * tb[True].sum() / tb.to_numpy().sum(), line_dash="dot", line_color=PALETA["cinza"],
                        annotation_text="global")
            f.update_layout(xaxis_title=None, yaxis_title="% lotes críticos", coloraxis_showscale=False)
            c1.plotly_chart(f, use_container_width=True)
            c2.metric("χ²", fmt(q["chi2"]), f"gl = {q['gl']}; p {fp(q['p'])}", delta_color="off", delta_arrow="off")
            c2.metric("V de Cramér", f"{q['cramer_v']:.3f}", magnitude(q["cramer_v"], "v"), delta_color="off", delta_arrow="off")
            c2.markdown(f"H0: o factor e o lote crítico são independentes → {decisao(q['p'], alpha)}.")
            if q["pct_esp_baixo"] > 20:
                c2.warning(f"{q['pct_esp_baixo']:.0f}% das frequências esperadas < 5: o teste pode não ser fiável.")

    with t2:
        c1, c2, c3 = st.columns([2, 1, 1])
        nome = c1.selectbox("Dimensão", list(DIMS), index=0, key="ic_dim")
        conf = c2.selectbox("Confiança", [0.90, 0.95, 0.99], index=1, format_func=lambda x: f"{x:.0%}")
        metrica = c3.radio("Parâmetro", ["Média da % por lote", "Proporção de lotes críticos"])
        ev = L[TARGET] >= CRITICO
        ic = ic_por_grupo(L, DIMS[nome], TARGET, ev, conf)
        glob = ic_por_grupo(L.assign(_t="Global"), "_t", TARGET, ev, conf).iloc[0]
        col, lo, hi = ("media", "media_lo", "media_hi") if metrica.startswith("Média") else ("prop", "prop_lo", "prop_hi")
        ic = ic[ic.g != "-"].sort_values("n", ascending=False).head(25).sort_values(col)
        ref, rlo, rhi = glob[col], glob[lo], glob[hi]
        ic["posição"] = np.where(ic[lo] > rhi, "Acima da média global",
                                 np.where(ic[hi] < rlo, "Abaixo da média global", "Não difere"))
        cores = {"Acima da média global": PALETA["vermelho"], "Abaixo da média global": PALETA["verde"],
                 "Não difere": PALETA["cinza"]}
        f = go.Figure()
        for pos, cor in cores.items():
            s = ic[ic["posição"] == pos]
            f.add_scatter(x=100 * s[col], y=s.g, mode="markers", name=pos, marker=dict(color=cor, size=10),
                          error_x=dict(type="data", symmetric=False, array=100 * (s[hi] - s[col]),
                                       arrayminus=100 * (s[col] - s[lo]), color=cor, thickness=2),
                          customdata=np.c_[s.n, 100 * s[lo], 100 * s[hi]],
                          hovertemplate="%{y}<br>%{x:.2f}% [%{customdata[1]:.2f}; %{customdata[2]:.2f}]<br>n = %{customdata[0]}")
        f.add_vrect(x0=100 * rlo, x1=100 * rhi, fillcolor=PALETA["azul"], opacity=0.15, line_width=0)
        f.add_vline(x=100 * ref, line_dash="dot", line_color=PALETA["azul"], annotation_text=f"global {100 * ref:.1f}%",
                    annotation_position="bottom right")
        f.update_layout(height=max(420, 34 * len(ic)), xaxis_title=f"{metrica} (%) com IC a {conf:.0%}", yaxis_title=None,
                        yaxis=dict(type="category", tickmode="array", tickvals=list(ic.g), categoryorder="array",
                                   categoryarray=list(ic.g)),
                        legend=dict(orientation="h", y=1.08))
        st.plotly_chart(f, use_container_width=True)
        st.caption("Média: x̄ ± t(n−1) · s/√n. Proporção: p̂ ± z · √(p̂(1−p̂)/n). Níveis com ≥30 lotes (os 25 maiores). "
                   "A média da % por lote é diferente da % ponderada por volume das outras páginas.")
        mostrar = ic[["g", "n", col, lo, hi, "posição"]].copy()
        mostrar[[col, lo, hi]] = (100 * mostrar[[col, lo, hi]]).round(2)
        mostrar.columns = ["Nível", "Lotes", "Estimativa (%)", "Limite inferior (%)", "Limite superior (%)", "Posição"]
        st.dataframe(mostrar.sort_values("Estimativa (%)", ascending=False), use_container_width=True, hide_index=True)

    with t3:
        c1, c2 = st.columns([1, 3])
        metodo = c1.radio("Correlação", ["Spearman", "Pearson"],
                          help="Spearman (ordens) é mais robusta a variáveis binárias e à assimetria da % defeituoso.")
        corr, kb, _ = st_acp(metodo, None)
        rot = {**VARS_ACP, "% defeituoso": "% defeituoso"}
        cm = corr.rename(index=rot, columns=rot)
        f = px.imshow(cm.round(2), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                      title=f"Matriz de correlações ({metodo})")
        f.update_layout(height=720)
        f.update_traces(textfont_size=8)
        c2.plotly_chart(f, use_container_width=True)
        cy = corr["% defeituoso"].drop("% defeituoso").rename(index=VARS_ACP).sort_values()
        f = px.bar(cy, x=cy.values, y=cy.index, orientation="h", color=cy.values, color_continuous_scale="RdBu_r",
                   range_color=[-0.2, 0.2], title="Correlação com a % defeituoso")
        f.update_layout(height=720, xaxis_title=None, yaxis_title=None, coloraxis_showscale=False)
        c1.plotly_chart(f, use_container_width=True)

        st.subheader("Análise de Componentes Principais")
        c = st.columns(3)
        c[0].metric("KMO", f"{kb['kmo']:.3f}", kmo_classe(kb["kmo"]), delta_color="off", delta_arrow="off",
                    help="Kaiser-Meyer-Olkin: compara correlações com correlações parciais. ≥0,7 média; ≥0,8 boa.")
        c[1].metric("Bartlett (esfericidade)", f"χ² = {fmt(kb['bartlett_chi2'])}",
                    f"gl = {kb['bartlett_gl']:.0f}; p {fp(kb['bartlett_p'])}", delta_color="off", delta_arrow="off",
                    help="H0: a matriz de correlações é a identidade (variáveis não correlacionadas).")
        msa_baixo = kb["msa"][kb["msa"] < 0.5].rename(index=VARS_ACP)
        c[2].metric("Variáveis com MSA < 0,5", len(msa_baixo), ", ".join(msa_baixo.index) or "nenhuma", delta_color="off", delta_arrow="off",
                    help="Medida de adequação individual. Abaixo de 0,5 a variável contribui pouco para a estrutura comum.")
        _, _, a0 = st_acp(metodo, None)
        k70 = int((a0["var"].pct_acum < 70).sum() + 1)
        st.markdown("**Critérios de extracção (slides ADBI_04, p. 35):** "
                    f"Kaiser (valor próprio > 1) → **{a0['k']} componentes** "
                    f"({a0['var'].pct_acum.iloc[a0['k'] - 1]:.1f}% da variância); "
                    f"percentagem de variância acumulada ≥ 70% → **{k70} componentes** "
                    f"({a0['var'].pct_acum.iloc[k70 - 1]:.1f}%); "
                    "scree plot → reter as componentes antes de a curva ficar paralela ao eixo dos XX.")
        k = st.slider("Nº de componentes a reter", 2, 12, int(a0["k"]),
                      help=f"Por defeito o critério de Kaiser ({a0['k']}). O critério dos 70% de variância sugere {k70}.")
        _, _, a = st_acp(metodo, k)
        c1, c2 = st.columns(2)
        v = a["var"].head(15).reset_index(names="comp")
        f = go.Figure()
        f.add_bar(x=v.comp, y=v.valor_proprio, name="Valor próprio", marker_color=[
            PALETA["azul"] if i < k else "#C9D6E8" for i in range(len(v))])
        f.add_scatter(x=v.comp, y=v.pct_acum, name="% variância acumulada", yaxis="y2",
                      line=dict(color=PALETA["laranja"], width=3))
        f.add_scatter(x=[v.comp.iloc[0], v.comp.iloc[-1]], y=[70, 70], yaxis="y2", mode="lines", name="70% da variância",
                      line=dict(color=PALETA["laranja"], dash="dot", width=1.5))
        f.add_hline(y=1, line_dash="dot", line_color=PALETA["vermelho"], annotation_text="Kaiser = 1")
        f.update_layout(title="Scree plot", yaxis_title="Valor próprio", legend=dict(orientation="h", y=1.12),
                        yaxis2=dict(overlaying="y", side="right", range=[0, 100], title="% acumulada", showgrid=False))
        c1.plotly_chart(f, use_container_width=True)
        com = a["comunalidades"].rename(index=VARS_ACP).sort_values()
        f = px.bar(com, x=com.values, y=com.index, orientation="h", color_discrete_sequence=[PALETA["verde"]],
                   title="Comunalidades (variância de cada variável explicada)")
        f.add_vline(x=0.5, line_dash="dot", line_color=PALETA["cinza"])
        f.update_layout(xaxis_title=None, yaxis_title=None, height=520)
        c2.plotly_chart(f, use_container_width=True)
        pesos = a["pesos"].rename(index=VARS_ACP)
        f = px.imshow(pesos.round(2), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                      title="Pesos (loadings) após rotação varimax: |peso| ≥ 0,5 define a componente")
        f.update_layout(height=650)
        st.plotly_chart(f, use_container_width=True)
        rc = a["scores"].corrwith(L[TARGET], method="spearman")
        resumo = pd.DataFrame({
            "Componente": a["pesos"].columns,
            "% variância (rodada)": a["pct_rodada"].round(1).to_numpy(),
            "Variáveis dominantes": [nome_componente(a["pesos"][cc]) for cc in a["pesos"].columns],
            "Correlação com % defeituoso (Spearman)": rc.round(3).to_numpy(),
        })
        st.dataframe(resumo, use_container_width=True, hide_index=True)
        st.caption(f"{k} componentes explicam {a['var'].pct_acum.iloc[k - 1]:.1f}% da variância das "
                   f"{len(VARS_ACP)} variáveis. n_etapas e n_passagens ficam de fora por serem somas exactas de outras "
                   "variáveis. Nulos de Nº de fios e peso do 3.º turno imputados pela mediana.")

    with t4:
        c1, c2, c3 = st.columns(3)
        min_lotes = c1.slider("Mínimo de lotes por material", 5, 50, 10, step=5)
        base = c2.radio("Variáveis de agrupamento", ["Componentes da ACP", "Variáveis padronizadas"],
                        help="Usar os scores das componentes elimina a redundância entre variáveis correlacionadas.")
        k = c3.slider("Nº de clusters (K-Means)", 2, 9, 4)
        P, Z, S, curva, lk, ac = st_clusters(min_lotes, base, k)
        st.markdown(f"**{fmt(len(P))} materiais** com ≥{min_lotes} lotes, descritos pela média das "
                    f"{len(VARS_ACP)} variáveis de processo" + (f" resumidas em {ac['k']} componentes." if ac else "."))
        c1, c2 = st.columns(2)
        from plotly.figure_factory import create_dendrogram
        f = create_dendrogram(np.zeros((lk.shape[0] + 1, 1)), linkagefun=lambda _: lk,
                              color_threshold=lk[-(k - 1), 2] if k > 1 else None)
        f.update_layout(title="Dendrograma (Ward, amostra de 400 materiais)", xaxis_showticklabels=False,
                        yaxis_title="Distância de agregação", height=420)
        c1.plotly_chart(f, use_container_width=True)
        f = go.Figure()
        f.add_scatter(x=curva.k, y=curva.inercia, name="Inércia intra-cluster", line=dict(color=PALETA["azul"], width=3))
        f.add_scatter(x=curva.k, y=curva.silhueta, name="Silhueta média", yaxis="y2",
                      line=dict(color=PALETA["laranja"], width=3))
        f.add_vline(x=k, line_dash="dot", line_color=PALETA["vermelho"])
        f.update_layout(title="Escolha do nº de clusters: cotovelo e silhueta", xaxis_title="k",
                        yaxis_title="Inércia", legend=dict(orientation="h", y=1.12), height=420,
                        yaxis2=dict(overlaying="y", side="right", title="Silhueta", showgrid=False))
        c2.plotly_chart(f, use_container_width=True)

        g = P.groupby("cluster").agg(materiais=("lotes", "size"), lotes=("lotes", "sum"), produzido=("produzido", "sum"),
                                     pct_criticos=("pct_criticos", "mean"))
        g["defeituoso"] = P.assign(d=P.pct_def * P.produzido / 100).groupby("cluster").d.sum()
        g["pct_def"] = 100 * g.defeituoso / g.produzido
        g = g.reset_index()
        cz = Z.groupby(P.cluster).mean().rename(columns=VARS_ACP)
        c1, c2 = st.columns([1, 2])
        f = px.bar(g, x="cluster", y="pct_def", text=g.pct_def.round(1), color="pct_def", color_continuous_scale=ESCALA,
                   title="% defeituoso por cluster", hover_data=["materiais", "lotes"])
        f.add_hline(y=100 * L["Quantidade_Defeituoso_Produzido"].sum() / L[QTY].sum(), line_dash="dot",
                    line_color=PALETA["cinza"], annotation_text="empresa")
        f.update_layout(xaxis_title=None, yaxis_title="% defeituoso", coloraxis_showscale=False)
        c1.plotly_chart(f, use_container_width=True)
        f = px.imshow(cz.T.round(2), text_auto=".1f", color_continuous_scale="RdBu_r", zmin=-1.5, zmax=1.5, aspect="auto",
                      title="Perfil dos clusters (média padronizada de cada variável)")
        f.update_layout(height=650)
        c2.plotly_chart(f, use_container_width=True)

        kw = testes_fator({c: P.loc[P.cluster == c, "pct_def"].to_numpy() for c in sorted(P.cluster.unique())})["kruskal"]
        perf = []
        for cl, row in cz.iterrows():
            top = row.sort_values()
            fam = P[P.cluster == cl].Familia.value_counts().head(3).index
            perf.append({"Cluster": cl,
                         "Acima da média": ", ".join(top[top > 0.5].index[::-1][:4]) or "—",
                         "Abaixo da média": ", ".join(top[top < -0.5].index[:4]) or "—",
                         "Famílias mais frequentes": ", ".join(fam)})
        st.dataframe(g.round(1).merge(pd.DataFrame(perf), left_on="cluster", right_on="Cluster").drop(columns="Cluster"),
                     use_container_width=True, hide_index=True)
        st.markdown(f"**Os clusters diferem no defeituoso?** Kruskal-Wallis sobre a % por material: "
                    f"H({kw[1]}) = {kw[0]:.1f}, p {fp(kw[2])}, ε² = {kw[3]:.3f} ({magnitude(kw[3], 'eta2')}). "
                    "O defeituoso não entrou na formação dos grupos, por isso a diferença é uma validação externa: "
                    "o perfil de processo do artigo está associado ao risco.")
        sil = curva.set_index("k").silhueta.get(k, np.nan)
        st.caption(f"Silhueta média para k = {k}: {sil:.2f} (> 0,5 estrutura forte; 0,25–0,5 razoável; < 0,25 fraca, "
                   "grupos sobrepostos). Clusters numerados por % de defeituoso crescente.")


# =============================================================== SIMULADOR
LEVERS_T = {"T19_SEGMENTO_TEMPO_STOCK": "Tempo em stock", "T20_SEGMENTO_TEMPO_OPERACAO": "Tempo de operação",
            "T21_SEGMENTO_TEMPO_DECISAO": "Tempo de decisão"}


def dim_lote(q: float) -> str:
    for lim, lab in [(35, "]000-035]"), (100, "]035-100]"), (170, "]100-170]"), (250, "]170-250]"), (500, "]250-500]")]:
        if q <= lim:
            return lab
    return "]500+]"


def prever(X: pd.DataFrame) -> float:
    return float(MODEL.predict(add_derived(X))[0])


def rating(p: float) -> tuple[str, str]:
    if p < 0.10:
        return "BAIXO", PALETA["verde"]
    if p < 0.30:
        return "MÉDIO", PALETA["laranja"]
    return "ALTO", PALETA["vermelho"]


def opcoes_centro(p: str) -> list[str]:
    c = L[f"ct_{p}"].value_counts()
    return c[(c >= 100) & (c.index != "-")].index.tolist()


def recomendar(X0: pd.DataFrame, max_passos=3):
    """Greedy: em cada passo aplica a alteracao (centro de trabalho / tempo) com maior queda de risco previsto."""
    X, p0, hist = X0.copy(), prever(X0), []
    for _ in range(max_passos):
        base, melhor = prever(X), None
        cand = []
        hist_n = MODEL.te_["Material_Rota"]["cnt"]
        for p in CENTROS:
            if X[f"proc_{p}"].iloc[0] > 0:
                for o in opcoes_centro(p):
                    if o != X[f"ct_{p}"].iloc[0]:
                        Y = X.copy()
                        Y[f"ct_{p}"] = o
                        # so propoe combinacoes material+centros ja realizadas no historico (>=3 lotes)
                        if hist_n.get(add_derived(Y)["Material_Rota"].iloc[0], 0) >= 3:
                            cand.append((f"ct_{p}", o, f"Realizar {p.title().replace('_', ' ')} no centro {o}"))
        for col, nome in LEVERS_T.items():
            for o in sorted(L[col].unique()):
                if o != X[col].iloc[0] and o != "Sem Info":
                    cand.append((col, o, f"{nome}: passar para {o}"))
        for col, o, txt in cand:
            Y = X.copy()
            Y[col] = o
            ganho = base - prever(Y)
            if ganho > 0.01 and (melhor is None or ganho > melhor[0]):
                melhor = (ganho, col, o, txt)
        if melhor is None:
            break
        X[melhor[1]] = melhor[2]
        hist.append({"accao": melhor[3], "ganho_pp": 100 * melhor[0], "risco_apos": 100 * prever(X)})
    return X, hist, p0


def pg_simulador():
    cabecalho("Simulador de lote", "simulador")
    st.caption("Escolha um artigo de partida, ajuste os parâmetros de produção e veja o defeituoso previsto, "
               "os factores de risco e recomendações.")
    feats = PM["features"]
    c0, c1 = st.columns([2, 1])
    modo = c1.radio("Partir de", ["Material", "Família"], horizontal=True,
                    help="Os parâmetros iniciais vêm do lote mais recente do material ou da família escolhidos.")
    chave = "Material" if modo == "Material" else "Familia"
    cont = L[chave].value_counts()
    sel = c0.selectbox(modo, cont.index.tolist(), format_func=lambda x: f"{x}  ({cont[x]} lotes)")
    tmpl = L[L[chave] == sel].sort_values(["cod_ano", "cod_mes"]).iloc[-1]
    hist = L[L[chave] == sel]
    ha = agg(hist.assign(k=1), "k")
    st.info(f"Histórico de **{sel}**: {len(hist)} lotes, % defeituoso médio **{ha.pct_def.iloc[0]:.1f}%**. "
            f"Os parâmetros abaixo vêm do lote mais recente e podem ser alterados.")

    with st.form("sim"):
        a, b, c = st.columns(3)
        qtd = a.number_input("Quantidade planeada (un.)", 5.0, 900.0, float(min(max(tmpl[QTY], 5), 900)), 5.0,
                             help="Define também a dimensão do lote. Lotes pequenos (≤35 un.) têm mais defeituoso.")
        mes = a.selectbox("Mês de produção", list(range(1, 13)), index=int(tmpl.cod_mes) - 1)
        opts = {k: sorted(L[k].unique()) for k in ["T02_SEGMENTO_PRIORIDADE", "T01_SEGMENTO_TECIDO",
                                                   "T04_SEGMENTO_COMPOSICAO", "T06_SEGMENTO_TONALIDADE",
                                                   "T07_SEGMENTO_INTENSIDADE", *LEVERS_T]}
        cli = a.selectbox("Cliente", opts["T02_SEGMENTO_PRIORIDADE"], index=opts["T02_SEGMENTO_PRIORIDADE"].index(tmpl.T02_SEGMENTO_PRIORIDADE))
        tec = a.selectbox("Segmento de tecido", opts["T01_SEGMENTO_TECIDO"], index=opts["T01_SEGMENTO_TECIDO"].index(tmpl.T01_SEGMENTO_TECIDO))
        comp = b.selectbox("Composição", opts["T04_SEGMENTO_COMPOSICAO"], index=opts["T04_SEGMENTO_COMPOSICAO"].index(tmpl.T04_SEGMENTO_COMPOSICAO))
        ton = b.selectbox("Tonalidade", opts["T06_SEGMENTO_TONALIDADE"], index=opts["T06_SEGMENTO_TONALIDADE"].index(tmpl.T06_SEGMENTO_TONALIDADE))
        inten = b.selectbox("Intensidade", opts["T07_SEGMENTO_INTENSIDADE"], index=opts["T07_SEGMENTO_INTENSIDADE"].index(tmpl.T07_SEGMENTO_INTENSIDADE))
        t19 = c.selectbox("Tempo em stock (dias)", opts["T19_SEGMENTO_TEMPO_STOCK"], index=opts["T19_SEGMENTO_TEMPO_STOCK"].index(tmpl.T19_SEGMENTO_TEMPO_STOCK))
        t20 = c.selectbox("Tempo de operação (dias)", opts["T20_SEGMENTO_TEMPO_OPERACAO"], index=opts["T20_SEGMENTO_TEMPO_OPERACAO"].index(tmpl.T20_SEGMENTO_TEMPO_OPERACAO))
        t21 = c.selectbox("Tempo de decisão (dias)", opts["T21_SEGMENTO_TEMPO_DECISAO"], index=opts["T21_SEGMENTO_TEMPO_DECISAO"].index(tmpl.T21_SEGMENTO_TEMPO_DECISAO))

        st.markdown("**Etapas e centros de trabalho**")
        cols = st.columns(4)
        etapas, centros = {}, {}
        for i, p in enumerate(PROCESSOS):
            with cols[i % 4]:
                etapas[p] = st.checkbox(p.title().replace("_", " "), value=bool(tmpl[f"proc_{p}"] > 0), key=f"e_{p}")
                if p in CENTROS:
                    o = opcoes_centro(p)
                    cur = tmpl[f"ct_{p}"]
                    if cur not in o:
                        o = [cur] + o
                    centros[p] = st.selectbox("Centro", o, index=o.index(cur), key=f"c_{p}", label_visibility="collapsed",
                                              disabled=False)
        st.markdown("**Turnos (nº de operações por turno)**")
        t = st.columns(3)
        tc = [t[i].number_input(f"Turno {i + 1}", 0, 40, int(tmpl[f"Turno_{i + 1}_Count"])) for i in range(3)]
        ok = st.form_submit_button("Simular", type="primary")

    X = L.loc[[tmpl.name], feats].copy()
    X[QTY], X["cod_mes"] = qtd, float(mes)
    X["T03_SEGMENTO_DIMENSAO_LOTE"] = dim_lote(qtd)
    X["T02_SEGMENTO_PRIORIDADE"], X["T01_SEGMENTO_TECIDO"] = cli, tec
    X["T04_SEGMENTO_COMPOSICAO"], X["T06_SEGMENTO_TONALIDADE"], X["T07_SEGMENTO_INTENSIDADE"] = comp, ton, inten
    X["T19_SEGMENTO_TEMPO_STOCK"], X["T20_SEGMENTO_TEMPO_OPERACAO"], X["T21_SEGMENTO_TEMPO_DECISAO"] = t19, t20, t21
    for p in PROCESSOS:
        X[f"proc_{p}"] = 1.0 if etapas[p] else 0.0
        if p in CENTROS:
            X[f"ct_{p}"] = centros[p] if etapas[p] else "-"
    for i in range(3):
        X[f"Turno_{i + 1}_Count"] = float(tc[i])
        X[f"Turno_{i + 1}_Flag"] = 1.0 if tc[i] > 0 else 0.0

    p = prever(X)
    nivel, cor = rating(p)
    st.divider()
    r1, r2, r3 = st.columns([1.2, 1, 1])
    g = go.Figure(go.Indicator(mode="gauge+number", value=100 * p, number={"suffix": "%", "valueformat": ".1f"},
                               title={"text": f"Defeituoso previsto - risco {nivel}"},
                               gauge={"axis": {"range": [0, 100]}, "bar": {"color": cor},
                                      "steps": [{"range": [0, 10], "color": "#DDF1EA"}, {"range": [10, 30], "color": "#FCEFD6"},
                                                {"range": [30, 100], "color": "#F9DCDC"}]}))
    g.update_layout(height=300, margin=dict(t=60, b=10))
    r1.plotly_chart(g, use_container_width=True)
    r2.metric("Unidades defeituosas previstas", f"{fmt(p * qtd)} un.", help="% prevista × quantidade planeada.")
    r2.metric("Média da empresa", f"{100 * L.Quantidade_Defeituoso_Produzido.sum() / L[QTY].sum():.1f}%",
              help="% defeituoso de toda a base, para comparar com a previsão.")
    near = L[(L.amostra == "2_teste") & ((L.pred - p).abs() < 0.03)][TARGET]
    if len(near) > 50:
        q10, q50, q90 = np.quantile(near, [0.1, 0.5, 0.9])
        r3.metric("Intervalo típico (80%)", f"{100 * q10:.0f}% – {100 * q90:.0f}%",
                  help="Resultado real de lotes do teste com previsão semelhante. É largo porque o defeituoso é bimodal.")
        r3.caption(f"Resultado real de {len(near)} lotes do teste com previsão semelhante (mediana {100 * q50:.0f}%).")
        r3.metric("Prob. de lote crítico (≥50% defeituoso)", f"{100 * (near >= 0.5).mean():.0f}%",
                  help="Fração dos lotes de teste com previsão semelhante que acabaram com 50% ou mais de defeituoso.")
    r3.metric("Média histórica de " + sel, f"{ha.pct_def.iloc[0]:.1f}%", help="% defeituoso histórica deste artigo.")

    # factores de risco locais
    Xd = add_derived(X)
    Dm = MODEL.design(Xd)
    contrib = pd.Series(MODEL.model_.booster_.predict(Dm, pred_contrib=True)[0][:-1],
                        index=[base_name(c) for c in Dm.columns]).groupby(level=0).sum()
    ct = contrib.groupby(contrib.index.map(tema)).sum().sort_values()
    f = px.bar(ct, x=ct.values, y=ct.index, orientation="h", color=ct.values > 0,
               color_discrete_map={True: PALETA["vermelho"], False: PALETA["verde"]},
               title="Factores que aumentam (vermelho) ou reduzem (verde) o risco face à média (escala logit)")
    f.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, height=380)
    st.plotly_chart(f, use_container_width=True)

    st.subheader("Recomendações")
    X2, passos, p0 = recomendar(X)
    if not passos:
        st.markdown('<div class="rec">Nenhuma alteração de centro de trabalho ou de tempos reduz o risco '
                    'previsto em mais de 1 p.p.</div>', unsafe_allow_html=True)
    else:
        for i, s in enumerate(passos, 1):
            st.markdown(f'<div class="rec"><b>{i}.</b> {s["accao"]} &nbsp;→&nbsp; '
                        f'-{s["ganho_pp"]:.1f} p.p. (risco passa a {s["risco_apos"]:.1f}%)</div>', unsafe_allow_html=True)
        p2 = prever(X2)
        st.success(f"Cenário recomendado: {100 * p0:.1f}% → **{100 * p2:.1f}%** "
                   f"(evita ≈ {fmt((p0 - p2) * qtd)} un. defeituosas neste lote).")
    if p >= 0.30:
        st.markdown('<div class="alerta"><b>Alerta:</b> lote de risco elevado. Considere inspecção reforçada '
                    'em curso e validação prévia das condições de produção.</div>', unsafe_allow_html=True)
    st.caption("As recomendações reflectem associações aprendidas no histórico (não causalidade) e devem ser "
               "validadas num piloto antes de serem generalizadas.")


# =============================================================== MODELO
def pg_modelo():
    cabecalho("Modelo preditivo", "modelo")
    st.markdown("Modelo **LightGBM** (objectivo cross-entropy sobre % defeituoso), estimado **apenas na amostra de treino**. "
                "Variáveis de planeamento: artigo, cliente, dimensão, etapas, centros, turnos, tempos. "
                "Foram excluídos resultados de inspecção (T09/T10/T14/T15) e operações acrescentadas, por não existirem "
                "antes da produção (T10 é idêntica ao alvo).")
    m = D["metricas"].set_index("amostra").T
    m.index = ["Lotes", "R²", "MAE (p.p.)", "MAE ponderado (p.p.)", "AUC (lote ≥30%)", "PR-AUC (lote ≥30%)",
               "% def. real", "% def. previsto", "Erro de volume (%)", "Precisão (alerta ≥25%)", "Recall (alerta ≥25%)"]
    st.dataframe(m.round(3), use_container_width=True)
    c1, c2 = st.columns(2)
    g = D["gains"]
    f = px.line(g, x="pct_lotes", y="pct_def", color="amostra", title="Curva de ganhos: % do defeituoso apanhado",
                color_discrete_map={"treino": PALETA["azul"], "teste": PALETA["vermelho"]})
    f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=PALETA["cinza"]), name="aleatório")
    f.update_layout(xaxis_title="% de lotes inspeccionados (por risco previsto)", yaxis_title="% do defeituoso")
    c1.plotly_chart(f, use_container_width=True)
    dec = D["decis"]
    f = go.Figure()
    f.add_bar(x=dec.decil, y=dec.real_pct, name="Real", marker_color="#C9D6E8")
    f.add_scatter(x=dec.decil, y=dec.previsto_pct, name="Previsto", line=dict(color=PALETA["vermelho"], width=3))
    f.update_layout(title="Calibração por decil de risco (teste)", xaxis_title="Decil (10 = mais arriscado)",
                    yaxis_title="% defeituoso")
    c2.plotly_chart(f, use_container_width=True)
    teste = L[L.amostra == "2_teste"]
    f = px.density_heatmap(teste, x="pred", y=TARGET, nbinsx=40, nbinsy=40, color_continuous_scale="Blues",
                           title="Previsto vs. real por lote (teste)", labels={"pred": "Previsto", TARGET: "Real"})
    st.plotly_chart(f, use_container_width=True)


{"Resumo executivo": pg_resumo, "Explorar produção": pg_explorar, "Causas do defeituoso": pg_causas,
 "Análise estatística": pg_estatistica, "Simulador de lote": pg_simulador, "Modelo preditivo": pg_modelo}[pagina]()
