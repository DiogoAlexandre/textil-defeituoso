"""Modelo preditivo de % de defeituoso (LightGBM + target encoding fora-da-amostra)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

HC_COLS = ["Material", "Familia", "Rota", "Centros", "Material_Rota", "Familia_Centros"]  # target encoding
SMOOTH = 20.0


def base_name(col: str) -> str:
    """Nome da variavel de origem de uma coluna do desenho (remove sufixos _te/_n do target encoding)."""
    if col.endswith("_te"):
        return col[:-3]
    return col[:-2] if col.endswith("_n") and col[:-2] in HC_COLS else col


def _te_fit(keys: pd.Series, y: np.ndarray, prior: float) -> dict:
    g = pd.DataFrame({"k": keys.values, "y": y}).groupby("k")["y"].agg(["sum", "count"])
    enc = (g["sum"] + prior * SMOOTH) / (g["count"] + SMOOTH)
    return {"enc": enc.to_dict(), "cnt": g["count"].to_dict(), "prior": prior}


def _te_apply(keys: pd.Series, m: dict):
    enc = keys.map(m["enc"]).fillna(m["prior"]).to_numpy()
    cnt = keys.map(m["cnt"]).fillna(0).to_numpy()
    return enc, cnt


class DefectModel:
    def __init__(self, features: list[str], params: dict | None = None, n_estimators: int | None = None):
        self.features = features
        self.params = {"objective": "cross_entropy", "learning_rate": 0.04, "num_leaves": 63,
                       "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1,
                       "colsample_bytree": 0.7, "reg_lambda": 5.0, "cat_smooth": 20,
                       "cat_l2": 10, "verbose": -1, "n_jobs": -1, "random_state": 7}
        if params:
            self.params.update(params)
        self.n_estimators = n_estimators
        self.hc = [c for c in HC_COLS if c in features]
        self.cat_cols = [c for c in features if c not in HC_COLS and
                         (c.startswith("ct_") or c in _CATS)]

    # ---- codificacao -------------------------------------------------
    def _design(self, X: pd.DataFrame, te_cols: dict | None = None) -> pd.DataFrame:
        D = X[[c for c in self.features if c not in self.hc]].copy()
        for c in self.cat_cols:
            D[c] = pd.Categorical(D[c], categories=self.levels_[c])
        for c in self.hc:
            te, cnt = te_cols[c] if te_cols else _te_apply(X[c], self.te_[c])
            D[f"{c}_te"] = te
            D[f"{c}_n"] = np.log1p(cnt)
        return D

    def _oof_te(self, X, y, groups, k=5):
        out = {c: (np.zeros(len(X)), np.zeros(len(X))) for c in self.hc}
        for tr, va in GroupKFold(k).split(X, y, groups):
            for c in self.hc:
                m = _te_fit(X[c].iloc[tr], y[tr], float(y[tr].mean()))
                e, n = _te_apply(X[c].iloc[va], m)
                out[c][0][va], out[c][1][va] = e, n * k / (k - 1)  # escala para o tamanho do treino completo
        return out

    # ---- API ---------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: np.ndarray, groups, X_val=None, y_val=None, weight=None):
        self.levels_ = {c: sorted(X[c].astype(str).unique()) for c in self.cat_cols}
        prior = float(y.mean())
        self.te_ = {c: _te_fit(X[c], y, prior) for c in self.hc}
        D = self._design(X, self._oof_te(X, y, groups))
        self.columns_ = list(D.columns)
        if X_val is not None:
            Dv = self._design(X_val)
            m = lgb.LGBMRegressor(n_estimators=4000, **self.params)
            m.fit(D, y, sample_weight=weight, eval_set=[(Dv, y_val)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            self.n_estimators = int(m.best_iteration_ or 300)
            self.model_ = m
        else:
            self.model_ = lgb.LGBMRegressor(n_estimators=self.n_estimators or 400, **self.params)
            self.model_.fit(D, y, sample_weight=weight)
        return self

    def design(self, X):
        return self._design(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model_.predict(self._design(X)), 0, 1)


_CATS = ["T01_SEGMENTO_TECIDO", "T02_SEGMENTO_PRIORIDADE", "T03_SEGMENTO_DIMENSAO_LOTE",
         "T04_SEGMENTO_COMPOSICAO", "T05_SEGMENTO_TITULAGEM_TRAMA", "T05_SEGMENTO_TITULAGEM_TEIA",
         "T06_SEGMENTO_TONALIDADE", "T07_SEGMENTO_INTENSIDADE", "T11_SEGMENTO_ORDENS_PRODUCAO",
         "T12_SEGMENTO_TIPO_TELA", "T17_SEGMENTO_ANTIGUIDADE_1", "T18_SEGMENTO_ANTIGUIDADE_2",
         "T19_SEGMENTO_TEMPO_STOCK", "T20_SEGMENTO_TEMPO_OPERACAO", "T21_SEGMENTO_TEMPO_DECISAO",
         "Tipo_tecido", "Ponto_base"]
