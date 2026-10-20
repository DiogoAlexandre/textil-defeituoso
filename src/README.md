# src

Código reutilizável. Executar a partir da raiz do repo.

| Ficheiro | Descrição |
|---|---|
| `prepare.py` | Leitura do `data/textil.txt`, listas de variáveis, engenharia de variáveis (`build_features`, `add_derived`) e exclusão de variáveis com fuga de informação. |
| `model.py` | `DefectModel`: LightGBM (cross-entropy sobre % defeituoso) com *target encoding* fora-da-amostra para Material, Família, Rota e Centros. |
| `train.py` | Treina só na amostra de treino, avalia treino e teste (baselines, ganhos, decis, importâncias) e grava os resultados em `artifacts/`. |

```powershell
.\.venv\Scripts\python.exe src\train.py
```
