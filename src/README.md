# src

Código reutilizável. Executar a partir da raiz do repo.

| Ficheiro | Descrição |
|---|---|
| `prepare.py` | Leitura do `data/textil.txt`, listas de variáveis, engenharia de variáveis (`build_features`, `add_derived`) e exclusão de variáveis com fuga de informação. |
| `model.py` | `DefectModel`: LightGBM (cross-entropy sobre % defeituoso) com *target encoding* fora-da-amostra para Material, Família, Rota e Centros. |
| `train.py` | Treina só na amostra de treino, avalia treino e teste (baselines, ganhos, decis, importâncias) e grava os resultados em `artifacts/`. |
| `estatistica.py` | Inferência clássica usada na página *Análise estatística*, seguindo os slides de ADBI: normalidade (Shapiro-Wilk se n ≤ 50, Kolmogorov-Smirnov/Lilliefors se n > 50, com verificação do TLC), Levene, ANOVA, Welch, Brown-Forsythe, Kruskal-Wallis, *post-hoc* de Tukey, Games-Howell e Dunn, qui-quadrado com V de Cramér, intervalos de confiança, KMO/Bartlett, ACP com varimax e perfil de materiais para clusters. |

```powershell
.\.venv\Scripts\python.exe src\train.py
```
