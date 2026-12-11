"""Analise estatistica classica (materia de ADBI): testes de hipoteses, intervalos de confianca,
correlacao / ACP e analise de clusters. Funcoes puras sobre pandas/numpy, usadas pela app."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Variaveis numericas conhecidas no planeamento, usadas na ACP e nos clusters.
# n_etapas (= soma das proc_*) e n_passagens (= soma das Turno_*_Count) ficam de fora por serem
# combinacoes lineares exactas de outras, o que tornaria a matriz de correlacoes singular.
VARS_ACP = {
    "log_qtd": "Dimensão do lote (log)",
    "Num_Fios": "Nº de fios",
    "Mat_FS_Consumido_TRAMA": "Fio FS na trama",
    "Mat_FT_Consumido_TRAMA": "Fio FT na trama",
    "Mat_FS_Consumido_TEIA": "Fio FS na teia",
    "Mat_FT_Consumido_TEIA": "Fio FT na teia",
    "T13_SEGMENTO_FLAG_OLICOR": "Olicor",
    "Turno_1_Count": "Passagens 1.º turno",
    "Turno_2_Count": "Passagens 2.º turno",
    "Turno_3_Count": "Passagens 3.º turno",
    "frac_turno3": "Peso do 3.º turno",
    **{f"proc_{p}": f"Etapa {p.title().replace('_', ' ')}" for p in
       ["ABRIR", "ACABAR", "ACABAR_FIXAR", "ENROLAR", "GAZAR", "IMPREGNAR", "LAVAR", "LAVAR_A_SECO",
        "MATURAR", "RAMULAR", "SANFORIZAR", "SECAR", "TINGIR"]},
}


def matriz_acp(df: pd.DataFrame) -> pd.DataFrame:
    """Matriz das variaveis da ACP, com nulos imputados pela mediana (Num_Fios, frac_turno3)."""
    X = df[list(VARS_ACP)].astype(float)
    return X.fillna(X.median())


# ------------------------------------------------------------------ testes de hipoteses
def grupos(df: pd.DataFrame, fator: str, y: str, min_n: int = 100, max_grupos: int = 15,
           excluir: tuple = ("-",)) -> dict[str, np.ndarray]:
    """Valores de y por nivel do factor (niveis com >= min_n lotes, os max_grupos maiores)."""
    s = df[fator].astype(str)
    cont = s.value_counts()
    cont = cont[(cont >= min_n) & ~cont.index.isin(excluir)].head(max_grupos)
    return {g: df.loc[s == g, y].to_numpy(float) for g in cont.index}


def welch_anova(gs: list[np.ndarray]) -> tuple[float, float, float, float]:
    """ANOVA de Welch (nao assume variancias iguais). Devolve F, gl1, gl2, p."""
    k = len(gs)
    n = np.array([len(g) for g in gs], float)
    m = np.array([g.mean() for g in gs])
    v = np.array([g.var(ddof=1) for g in gs])
    w = n / v
    mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    f, df1, df2 = a / b, k - 1, (k ** 2 - 1) / (3 * tmp)
    return f, df1, df2, float(stats.f.sf(f, df1, df2))


def brown_forsythe(gs: list[np.ndarray]) -> tuple[float, float, float, float]:
    """Teste de Brown-Forsythe a igualdade de medias (alternativa a ANOVA sem variancias iguais). F*, gl1, gl2, p."""
    n = np.array([len(g) for g in gs], float)
    m = np.array([g.mean() for g in gs])
    v = np.array([g.var(ddof=1) for g in gs])
    N, k = n.sum(), len(gs)
    gm = (n * m).sum() / N
    den = ((1 - n / N) * v).sum()
    f = (n * (m - gm) ** 2).sum() / den
    c = (1 - n / N) * v / den
    df2 = 1 / (c ** 2 / (n - 1)).sum()
    return f, k - 1, df2, float(stats.f.sf(f, k - 1, df2))


def lilliefors_p(d: float, n: int) -> float:
    """p-valor do Kolmogorov-Smirnov com correccao de Lilliefors (aprox. de Dallal-Wilkinson, como no SPSS).
    A aproximacao so e valida para p <= 0,10; acima disso devolve NaN (ler como 'p > 0,10')."""
    if n > 100:
        d *= (n / 100) ** 0.49
        n = 100
    p = np.exp(-7.01256 * d ** 2 * (n + 2.78019) + 2.99587 * d * np.sqrt(n + 2.78019) - 0.122119
               + 0.974598 / np.sqrt(n) + 1.67997 / n)
    return float(p) if p <= 0.10 else np.nan


ASSIMETRIA_FORTE = 1.0  # |assimetria| > 1: distribuicao fortemente assimetrica (regra de Bulmer)


def normalidade(g: np.ndarray, alpha: float = 0.05) -> dict:
    """Pressuposto de normalidade segundo os slides (ADBI_03, pp. 25-26):
    n <= 50 -> Shapiro-Wilk; 31 <= n <= 50 e S-W rejeita -> TLC se assimetria/EP dentro de +-z(alpha/2);
    n > 50 -> Kolmogorov-Smirnov (Lilliefors); se rejeita -> TLC se a distribuicao nao for fortemente assimetrica."""
    n = len(g)
    sk = float(stats.skew(g, bias=False)) if n > 2 else np.nan
    ep = np.sqrt(6 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3))) if n > 2 else np.nan
    if n <= 50:
        r = stats.shapiro(g)
        teste, est, p = "Shapiro-Wilk", r.statistic, r.pvalue
    else:
        z = (g - g.mean()) / g.std(ddof=1)
        est = stats.kstest(z, "norm").statistic
        teste, p = "Kolmogorov-Smirnov (Lilliefors)", lilliefors_p(est, n)
    rejeita = bool(p < alpha) if not np.isnan(p) else False
    if not rejeita:
        tlc, ok = "não é preciso", True
    elif n <= 30:
        tlc, ok = "não (n ≤ 30)", False
    elif n <= 50:
        ok = abs(sk / ep) <= stats.norm.ppf(1 - alpha / 2)
        tlc = "sim (assimetria/EP aceitável)" if ok else "não (assimetria/EP elevada)"
    else:
        ok = abs(sk) <= ASSIMETRIA_FORTE
        tlc = "sim (n > 50, assimetria moderada)" if ok else "não (fortemente assimétrica)"
    return {"n": n, "teste": teste, "estatistica": est, "p": p, "rejeita": rejeita,
            "assimetria": sk, "assimetria_ep": sk / ep if n > 2 else np.nan, "tlc": tlc, "normal_ok": ok}


def tukey(gs: dict[str, np.ndarray]) -> pd.DataFrame:
    """Post-hoc de Tukey HSD (variancias homogeneas)."""
    nomes = list(gs)
    r = stats.tukey_hsd(*gs.values())
    return pd.DataFrame([{"A": a, "B": b, "dif": gs[a].mean() - gs[b].mean(), "p_aj": r.pvalue[i, j]}
                         for i, a in enumerate(nomes) for j, b in enumerate(nomes) if j > i])


def games_howell(gs: dict[str, np.ndarray]) -> pd.DataFrame:
    """Post-hoc de Games-Howell (variancias heterogeneas, dimensoes diferentes)."""
    nomes, k = list(gs), len(gs)
    est = {g: (len(v), v.mean(), v.var(ddof=1)) for g, v in gs.items()}
    linhas = []
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            (na, ma, va), (nb, mb, vb) = est[a], est[b]
            sa, sb = va / na, vb / nb
            q = abs(ma - mb) / np.sqrt(sa + sb) * np.sqrt(2)
            gl = (sa + sb) ** 2 / (sa ** 2 / (na - 1) + sb ** 2 / (nb - 1))
            linhas.append({"A": a, "B": b, "dif": ma - mb, "p_aj": float(stats.studentized_range.sf(q, k, gl))})
    return pd.DataFrame(linhas)


def dunn(gs: dict[str, np.ndarray]) -> pd.DataFrame:
    """Comparacoes multiplas apos Kruskal-Wallis (Dunn, p ajustado por Bonferroni; o que o SPSS apresenta)."""
    nomes = list(gs)
    todos = np.concatenate([gs[k] for k in nomes])
    r = stats.rankdata(todos)
    N = len(todos)
    _, t = np.unique(todos, return_counts=True)
    empates = (t ** 3 - t).sum()
    s2 = N * (N + 1) / 12 - empates / (12 * (N - 1))
    pos, rm, ns = 0, {}, {}
    for k in nomes:
        n = len(gs[k])
        rm[k], ns[k] = r[pos:pos + n].mean(), n
        pos += n
    m = len(nomes) * (len(nomes) - 1) / 2
    linhas = []
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            z = (rm[a] - rm[b]) / np.sqrt(s2 * (1 / ns[a] + 1 / ns[b]))
            p = 2 * stats.norm.sf(abs(z))
            linhas.append({"A": a, "B": b, "dif": z, "p_aj": min(1.0, p * m)})
    return pd.DataFrame(linhas)


POSTHOC = {"Tukey": tukey, "Games-Howell": games_howell, "Dunn (Bonferroni)": dunn}


def testes_fator(gs: dict[str, np.ndarray], alpha: float = 0.05) -> dict:
    """Bateria de testes para comparar >2 grupos, com o caminho de decisao dos slides (ADBI_03, p. 55):
    pressupostos OK -> ANOVA + Tukey; variancias diferentes -> Welch/Brown-Forsythe + Games-Howell;
    sem normalidade (nem TLC) -> Kruskal-Wallis."""
    v = list(gs.values())
    N, k = sum(len(g) for g in v), len(v)
    norm = pd.DataFrame([{"grupo": nome, "media": g.mean(), "mediana": np.median(g), "dp": g.std(ddof=1),
                          **normalidade(g, alpha)} for nome, g in gs.items()])
    lev = stats.levene(*v, center="median")
    f = stats.f_oneway(*v)
    todos = np.concatenate(v)
    ssb = sum(len(g) * (g.mean() - todos.mean()) ** 2 for g in v)
    sst = ((todos - todos.mean()) ** 2).sum()
    kw = stats.kruskal(*v)
    normal_ok, homog = bool(norm.normal_ok.all()), lev.pvalue >= alpha
    if not normal_ok:
        rota = ("Kruskal-Wallis", "Dunn (Bonferroni)")
    elif homog:
        rota = ("ANOVA", "Tukey")
    else:
        rota = ("Welch", "Games-Howell")
    return {
        "N": N, "k": k, "alpha": alpha,
        "normalidade": norm, "normal_ok": normal_ok, "homogeneo": homog, "rota": rota,
        "levene": (lev.statistic, lev.pvalue),
        "anova": (f.statistic, k - 1, N - k, f.pvalue, ssb / sst),  # eta^2
        "welch": welch_anova(v),
        "brown_forsythe": brown_forsythe(v),
        "kruskal": (kw.statistic, k - 1, kw.pvalue, kw.statistic / (N - 1)),  # epsilon^2
    }


def qui_quadrado(df: pd.DataFrame, fator: str, evento: pd.Series, niveis: list[str]) -> dict:
    """Teste de independencia do qui-quadrado entre o factor e um evento binario (ex.: lote critico)."""
    s = df[fator].astype(str)
    m = s.isin(niveis)
    tab = pd.crosstab(s[m], evento[m])
    chi2, p, gl, esp = stats.chi2_contingency(tab)
    n = tab.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    return {"tabela": tab, "chi2": chi2, "gl": gl, "p": p, "cramer_v": v,
            "pct_esp_baixo": 100 * (esp < 5).mean()}


def magnitude(valor: float, tipo: str) -> str:
    """Leitura qualitativa do tamanho do efeito (convencoes de Cohen)."""
    lim = {"eta2": (0.01, 0.06, 0.14), "v": (0.1, 0.3, 0.5)}[tipo]
    return "desprezável" if valor < lim[0] else "pequeno" if valor < lim[1] else "médio" if valor < lim[2] else "grande"


# ------------------------------------------------------------------ intervalos de confianca
def ic_por_grupo(df: pd.DataFrame, fator: str, y: str, evento: pd.Series, conf: float = 0.95,
                 min_n: int = 30) -> pd.DataFrame:
    """IC para a media de y (t-Student) e para a proporcao do evento (aprox. normal) por nivel."""
    z = stats.norm.ppf(0.5 + conf / 2)
    d = pd.DataFrame({"g": df[fator].astype(str), "y": df[y].astype(float), "e": evento.astype(float)})
    g = d.groupby("g").agg(n=("y", "size"), media=("y", "mean"), dp=("y", "std"), prop=("e", "mean"))
    g = g[g.n >= min_n].copy()
    t = stats.t.ppf(0.5 + conf / 2, g.n - 1)
    g["media_ei"] = t * g.dp / np.sqrt(g.n)
    g["prop_ei"] = z * np.sqrt(g.prop * (1 - g.prop) / g.n)
    g["media_lo"], g["media_hi"] = g.media - g.media_ei, g.media + g.media_ei
    g["prop_lo"] = (g.prop - g.prop_ei).clip(lower=0)
    g["prop_hi"] = (g.prop + g.prop_ei).clip(upper=1)
    return g.reset_index()


# ------------------------------------------------------------------ correlacao e ACP
def kmo_bartlett(X: pd.DataFrame) -> dict:
    """Adequabilidade da ACP: KMO global, MSA por variavel e teste de esfericidade de Bartlett."""
    R = np.corrcoef(X.to_numpy(), rowvar=False)
    Ri = np.linalg.pinv(R)
    d = np.sqrt(np.outer(np.diag(Ri), np.diag(Ri)))
    P = -Ri / d
    np.fill_diagonal(P, 0)
    R0 = R.copy()
    np.fill_diagonal(R0, 0)
    r2, p2 = (R0 ** 2), (P ** 2)
    kmo = r2.sum() / (r2.sum() + p2.sum())
    msa = pd.Series(r2.sum(0) / (r2.sum(0) + p2.sum(0)), index=X.columns)
    n, p = X.shape
    _, logdet = np.linalg.slogdet(R)
    chi2 = -(n - 1 - (2 * p + 5) / 6) * logdet
    gl = p * (p - 1) / 2
    return {"kmo": kmo, "msa": msa, "bartlett_chi2": chi2, "bartlett_gl": gl,
            "bartlett_p": float(stats.chi2.sf(chi2, gl))}


def kmo_classe(k: float) -> str:
    """Classificacao de Kaiser para o KMO."""
    for lim, txt in [(0.9, "excelente"), (0.8, "boa"), (0.7, "média"), (0.6, "medíocre"), (0.5, "má")]:
        if k >= lim:
            return txt
    return "inaceitável"


def varimax(L: np.ndarray, gamma: float = 1.0, iters: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Rotacao ortogonal varimax dos pesos (loadings)."""
    p, k = L.shape
    Rm, d = np.eye(k), 0.0
    for _ in range(iters):
        Lr = L @ Rm
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - (gamma / p) * Lr @ np.diag((Lr ** 2).sum(0))))
        Rm = u @ vt
        d_old, d = d, s.sum()
        if d_old and d / d_old < 1 + tol:
            break
    return L @ Rm


def acp(X: pd.DataFrame, n_comp: int | None = None, rodar: bool = True) -> dict:
    """ACP sobre a matriz de correlacoes. Por defeito retem componentes com valor proprio > 1 (Kaiser)."""
    Z = (X - X.mean()) / X.std(ddof=0)
    R = np.corrcoef(Z.to_numpy(), rowvar=False)
    val, vec = np.linalg.eigh(R)
    ordem = np.argsort(val)[::-1]
    val, vec = val[ordem], vec[:, ordem]
    k = n_comp or int((val > 1).sum())
    L = vec[:, :k] * np.sqrt(val[:k])
    if rodar and k > 1:
        L = varimax(L)
    L = L * np.sign(L[np.abs(L).argmax(0), range(k)])  # sinal: maior peso positivo
    nomes = [f"C{i + 1}" for i in range(k)]
    pesos = pd.DataFrame(L, index=X.columns, columns=nomes)
    # scores por regressao: F = Z R^-1 L
    scores = pd.DataFrame(Z.to_numpy() @ np.linalg.pinv(R) @ L, index=X.index, columns=nomes)
    var = pd.DataFrame({"valor_proprio": val, "pct_var": 100 * val / val.sum()},
                       index=[f"C{i + 1}" for i in range(len(val))])
    var["pct_acum"] = var.pct_var.cumsum()
    return {"var": var, "k": k, "pesos": pesos, "scores": scores,
            "comunalidades": (pesos ** 2).sum(1), "pct_rodada": 100 * (pesos ** 2).sum(0) / len(X.columns)}


# ------------------------------------------------------------------ clusters
def perfil_materiais(df: pd.DataFrame, y: str, qty: str, def_col: str, min_lotes: int = 10) -> pd.DataFrame:
    """Uma linha por material (>= min_lotes) com a media das variaveis de processo e o defeituoso."""
    X = matriz_acp(df)
    X["Material"], X["Familia"] = df["Material"], df["Familia"]
    X["_q"], X["_d"], X["_c"] = df[qty], df[def_col], (df[y] >= 0.3).astype(float)
    g = X.groupby("Material")
    perfil = g[list(VARS_ACP)].mean()
    perfil["lotes"] = g.size()
    perfil["produzido"] = g["_q"].sum()
    perfil["pct_def"] = 100 * g["_d"].sum() / g["_q"].sum()
    perfil["pct_criticos"] = 100 * g["_c"].mean()
    perfil["Familia"] = g["Familia"].first()
    return perfil[perfil.lotes >= min_lotes]
