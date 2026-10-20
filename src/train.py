"""Treina o modelo final (so amostra de treino), avalia treino/teste e grava os artefactos para a app."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

from model import DefectModel, base_name
from prepare import DEF, QTY, TARGET, build_features, load_raw, plan_features

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "artifacts"
OUT.mkdir(exist_ok=True)
PARAMS = dict(num_leaves=127, min_child_samples=30, learning_rate=0.03)
HIGH_RISK = 0.30  # lote "problematico": >= 30% de defeituoso


def evaluate(y, p, q, label):
    yq, pq = y * q, p * q
    return {
        "amostra": label, "lotes": int(len(y)),
        "R2": r2_score(y, p), "MAE_pp": 100 * mean_absolute_error(y, p),
        "MAE_pond_pp": 100 * np.average(np.abs(y - p), weights=q),
        "AUC_lote_30pct": roc_auc_score(y >= HIGH_RISK, p),
        "PR_AUC_lote_30pct": average_precision_score(y >= HIGH_RISK, p),
        "defeituoso_real_pct": 100 * yq.sum() / q.sum(), "defeituoso_previsto_pct": 100 * pq.sum() / q.sum(),
        "erro_volume_pct": 100 * (pq.sum() / yq.sum() - 1),
        "precisao_alerta": precision_score(y >= HIGH_RISK, p >= 0.25),
        "recall_alerta": recall_score(y >= HIGH_RISK, p >= 0.25),
    }


def main():
    df = load_raw()
    X = build_features(df)
    y, q = df[TARGET].to_numpy(), df[QTY].to_numpy()
    tr = (df.amostra == "1_treino").to_numpy()
    te = ~tr
    grp = df.Ordem_producao.to_numpy()
    feats = plan_features(X)

    Xt, yt = X[tr].reset_index(drop=True), y[tr]
    a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=1).split(Xt, groups=grp[tr]))
    m0 = DefectModel(feats, PARAMS).fit(Xt.iloc[a], yt[a], grp[tr][a], Xt.iloc[b], yt[b])
    model = DefectModel(feats, PARAMS, n_estimators=int(m0.n_estimators * 1.1)).fit(Xt, yt, grp[tr])
    print("iteracoes:", model.n_estimators)

    p = model.predict(X)
    res = [evaluate(y[tr], p[tr], q[tr], "treino"), evaluate(y[te], p[te], q[te], "teste")]
    # referencia: previsao por media global e por segmento (treino)
    seg = (df.T01_SEGMENTO_TECIDO + "|" + df.T03_SEGMENTO_DIMENSAO_LOTE + "|" + df.T04_SEGMENTO_COMPOSICAO)
    sm = pd.Series(y[tr]).groupby(seg[tr].values).mean()
    pb = seg.map(sm).fillna(y[tr].mean()).to_numpy()
    res.append({**evaluate(y[te], pb[te], q[te], "teste_baseline_segmentos")})
    res.append({**evaluate(y[te], np.full(te.sum(), y[tr].mean()), q[te], "teste_baseline_media")})
    metrics = pd.DataFrame(res)
    print(metrics.round(3).T.to_string())

    # ganhos acumulados: % do defeituoso total apanhado ao inspeccionar o top-X% lotes mais arriscados
    gains = []
    for label, mask in (("treino", tr), ("teste", te)):
        d = pd.DataFrame({"p": p[mask], "y": y[mask], "q": q[mask]}).sort_values("p", ascending=False)
        d["def"] = d.y * d.q
        d["pct_lotes"] = np.arange(1, len(d) + 1) / len(d)
        d["pct_def"] = d["def"].cumsum() / d["def"].sum()
        d["amostra"] = label
        gains.append(d.iloc[::50][["amostra", "pct_lotes", "pct_def"]])
    pd.concat(gains).to_csv(OUT / "gains.csv", index=False)

    # decis de risco (teste)
    d = pd.DataFrame({"p": p[te], "y": y[te], "q": q[te]})
    d["decil"] = pd.qcut(d.p.rank(method="first"), 10, labels=False) + 1
    dec = d.groupby("decil").apply(lambda g: pd.Series({
        "lotes": len(g), "previsto_pct": 100 * (g.p * g.q).sum() / g.q.sum(),
        "real_pct": 100 * (g.y * g.q).sum() / g.q.sum()})).reset_index()
    dec.to_csv(OUT / "decis_teste.csv", index=False)
    print(dec.round(2).to_string())

    # explicacao: contribuicoes por variavel (espaco logit) numa amostra
    D = model.design(X)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(X), 30000, replace=False))
    contrib = model.model_.booster_.predict(D.iloc[idx], pred_contrib=True)
    cdf = pd.DataFrame(contrib[:, :-1], columns=[base_name(c) for c in D.columns])
    cdf = cdf.T.groupby(level=0).sum().T
    cdf.index = idx
    cdf.to_parquet(OUT / "contrib_sample.parquet")
    imp = cdf.abs().mean().sort_values(ascending=False)
    imp.to_csv(OUT / "importancia.csv", header=["mean_abs_logit"])
    print(imp.head(25).round(4).to_string())

    out = df[["cod_ano", "cod_mes", "Ordem_producao", "Lote", "amostra", QTY, DEF, TARGET]].copy()
    out = pd.concat([out, X.drop(columns=[QTY, "cod_mes"])], axis=1)
    out["pred"] = p
    out.to_parquet(OUT / "lotes.parquet")
    joblib.dump({"model": model, "features": feats, "high_risk": HIGH_RISK}, OUT / "modelo.joblib")
    metrics.to_csv(OUT / "metricas.csv", index=False)
    (OUT / "metricas.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
