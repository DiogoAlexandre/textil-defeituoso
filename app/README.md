# app

Aplicação Streamlit do **RiuPéle Textil**, que funciona como dashboard de apoio à decisão: explorar os dados de produção, perceber as causas do defeituoso e simular lotes. O ficheiro principal é `app.py`.

| Página | Descrição |
|---|---|
| Resumo executivo | KPIs, evolução, concentração do defeituoso e potencial de poupança. |
| Explorar produção | Filtros e análise por qualquer dimensão ou centro de trabalho, cruzamentos 2D, evolução mensal. |
| Causas do defeituoso | Importância por tema, efeito isolado ajustado, etapas, centros, turnos e tempos. |
| Análise estatística | Testes de hipóteses (pressupostos, ANOVA, Welch, Brown-Forsythe, Kruskal-Wallis, Tukey, Games-Howell, Dunn, qui-quadrado), intervalos de confiança, correlação e ACP, clusters de materiais. |
| Simulador de lote | Previsão do defeituoso para um lote, factores de risco e recomendações. |
| Modelo preditivo | Métricas em treino e teste, ganhos, calibração. |

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Lê tudo de `artifacts/`; correr `src\train.py` primeiro se a pasta estiver vazia.
