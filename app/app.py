"""Textil Insight - ambiente de exploracao, causas e simulacao de artigo defeituoso."""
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

from model import base_name
from prepare import CENTROS, PROCESSOS, QTY, TARGET, add_derived

ART = ROOT / "artifacts"
PALETA = {"azul": "#0F4C81", "verde": "#2E9E83", "laranja": "#F2A541", "vermelho": "#D64545", "cinza": "#8A94A6"}
ESCALA = [[0, "#2E9E83"], [0.5, "#F2A541"], [1, "#D64545"]]

st.set_page_config(page_title="Textil Insight", page_icon=":thread:", layout="wide")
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

st.sidebar.title("Textil Insight")
st.sidebar.caption("Menos defeituoso, mais margem.")
pagina = st.sidebar.radio("Navegação", ["Resumo executivo", "Explorar produção", "Causas do defeituoso",
                                          "Simulador de lote", "Modelo preditivo"])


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
 "Simulador de lote": pg_simulador, "Modelo preditivo": pg_modelo}[pagina]()
