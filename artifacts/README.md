# artifacts

Gerados por `src/train.py`; não editar à mão.

| Ficheiro | Descrição |
|---|---|
| `modelo.joblib` | Modelo treinado e lista de variáveis de planeamento. |
| `lotes.parquet` | Todos os lotes com variáveis de entrada, alvo e previsão (`pred`). Base natural para exportar para Power BI. |
| `metricas.csv` / `.json` | Métricas em treino, teste e baselines. |
| `gains.csv` | Curva de ganhos (% do defeituoso apanhado vs. % de lotes por risco). |
| `decis_teste.csv` | Calibração por decil de risco na amostra de teste. |
| `importancia.csv` | Importância média absoluta por variável (escala logit). |
| `contrib_sample.parquet` | Contribuições por variável numa amostra de 30 000 lotes. |
