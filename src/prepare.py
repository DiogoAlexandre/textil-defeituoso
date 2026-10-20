"""Carregamento e engenharia de variaveis do dataset textil."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = str(Path(__file__).resolve().parents[1] / "data" / "textil.txt")

TARGET = "PERC_DEF"
QTY = "Quantidade_Real_Produzida"
DEF = "Quantidade_Defeituoso_Produzido"

PROCESSOS = ["ABRIR", "ACABAR", "ACABAR_FIXAR", "ENROLAR", "GAZAR", "IMPREGNAR", "LAVAR",
             "LAVAR_A_SECO", "MATURAR", "RAMULAR", "SANFORIZAR", "SECAR", "TINGIR"]
# O nome da coluna do centro de trabalho de GAZAR esta escrito GASAR no ficheiro
CENTRO_COL = {p: f"processo_{'GASAR' if p == 'GAZAR' else p}_Centro_trab" for p in PROCESSOS}
CENTROS = {p: c for p, c in CENTRO_COL.items() if p not in ("IMPREGNAR", "LAVAR_A_SECO")}  # 100% vazias

# Resultados de inspecao: so existem depois de a producao ter avancado -> fora do modelo de planeamento
LEAK_ALWAYS = ["T10_SEGMENTO_REVISTA_FINAL_PERC_DEF", TARGET, DEF]  # T10 == PERC_DEF (fuga directa)
MONITOR_COLS = ["T09_SEGMENTO_REVISTA_PREVIA_PERC_DEF", "T15_SEGMENTO_REVISTA_TINGIMENTO_PERC_DEF",
                "Nr_Operacoes_Ultimacao", "Nr_Op_Acrescentada_Ultimacao",
                "T16_SEGMENTO_PERC_OPERACOES_ACRESCENTADAS"]

CAT_COLS = ["T01_SEGMENTO_TECIDO", "T02_SEGMENTO_PRIORIDADE", "T03_SEGMENTO_DIMENSAO_LOTE",
            "T04_SEGMENTO_COMPOSICAO", "T05_SEGMENTO_TITULAGEM_TRAMA", "T05_SEGMENTO_TITULAGEM_TEIA",
            "T06_SEGMENTO_TONALIDADE", "T07_SEGMENTO_INTENSIDADE", "T11_SEGMENTO_ORDENS_PRODUCAO",
            "T12_SEGMENTO_TIPO_TELA", "T17_SEGMENTO_ANTIGUIDADE_1", "T18_SEGMENTO_ANTIGUIDADE_2",
            "T19_SEGMENTO_TEMPO_STOCK", "T20_SEGMENTO_TEMPO_OPERACAO", "T21_SEGMENTO_TEMPO_DECISAO",
            "Tipo_tecido", "Ponto_base"]
BIN_COLS = ["Mat_FS_Consumido_TRAMA", "Mat_FT_Consumido_TRAMA", "Mat_FS_Consumido_TEIA",
            "Mat_FT_Consumido_TEIA", "T08_SEGMENTO_SUBCONTRATACAO", "T13_SEGMENTO_FLAG_OLICOR"]
NUM_COLS = ["Num_Fios", QTY, "cod_mes", "Turno_1_Count", "Turno_2_Count", "Turno_3_Count",
            "Turno_1_Flag", "Turno_2_Flag", "Turno_3_Flag"]


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|", low_memory=False)
    df = df[df["amostra"].notna()].reset_index(drop=True)  # ultima linha e o rodape "(n rows affected)"
    df["cod_ano"] = df["cod_ano"].astype(int)
    df["cod_mes"] = df["cod_mes"].astype(int)
    return df


def _rota(df: pd.DataFrame) -> pd.Series:
    nomes = np.array([p.title().replace("_", " ") for p in PROCESSOS])
    m = df[[f"proc_{p}" for p in PROCESSOS]].to_numpy() > 0
    return pd.Series([" > ".join(nomes[r]) if r.any() else "Sem etapas" for r in m], index=df.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Devolve um dataframe so com colunas de entrada (sem alvo, sem fuga)."""
    X = pd.DataFrame(index=df.index)
    for c in CAT_COLS:
        X[c] = df[c].fillna("NA").astype(str)
    for c in BIN_COLS + NUM_COLS:
        X[c] = df[c].astype(float)
    X["Num_Fios"] = X["Num_Fios"].clip(upper=30000)
    for p in PROCESSOS:
        X[f"proc_{p}"] = df[f"processo_{p}"].astype(float)
    for p, c in CENTROS.items():
        X[f"ct_{p}"] = df[c].fillna("-").replace({"#": "-"}).astype(str)
    X["Familia"] = df["Familia"].fillna("NA").astype(str)
    X["Material"] = df["Material"].astype(str)
    X = add_derived(X)
    for c in MONITOR_COLS:
        X[c] = df[c].astype(float)
    return X


def add_derived(X: pd.DataFrame) -> pd.DataFrame:
    """Recalcula as variaveis derivadas a partir das colunas base (usado tambem no simulador)."""
    X = X.copy()
    X["log_qtd"] = np.log1p(X[QTY])
    X["n_etapas"] = X[[f"proc_{p}" for p in PROCESSOS]].sum(axis=1)
    X["n_turnos"] = X[["Turno_1_Flag", "Turno_2_Flag", "Turno_3_Flag"]].sum(axis=1)
    X["n_passagens"] = X[["Turno_1_Count", "Turno_2_Count", "Turno_3_Count"]].sum(axis=1)
    X["frac_turno3"] = X["Turno_3_Count"] / X["n_passagens"].replace(0, np.nan)
    X["tem_fio_teia_ft"] = X["Mat_FT_Consumido_TEIA"]
    X["usa_tingimento"] = X["proc_TINGIR"]
    X["Rota"] = _rota(X)
    X["Centros"] = X[[f"ct_{p}" for p in CENTROS]].agg("|".join, axis=1)
    X["Material_Rota"] = X["Material"] + "#" + X["Centros"]
    X["Familia_Centros"] = X["Familia"] + "#" + X["Centros"]
    return X


def plan_features(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in MONITOR_COLS]
