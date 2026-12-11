# Guia de leitura da app e dos resultados

Como interpretar cada página da app (`app/app.py`) com os números da amostra fornecida: 160 546 lotes, 112 251 de treino e 48 295 de teste. A narrativa completa está em [relatorio.md](relatorio.md).

## Conceitos a ter presentes

- **% defeituoso agregada** = soma do defeituoso / soma do produzido (ponderada por volume). É a que aparece nos gráficos. A `PERC_DEF` de um lote é a do próprio lote.
- **O alvo é bimodal.** 71 % dos lotes têm ≤ 10 % de defeituoso e 10,9 % têm ≥ 80 %. Esses lotes quase totalmente perdidos valem 58 % de todo o defeituoso. Uma previsão de 25 % raramente é "um lote com 25 %": é uma mistura de lotes bons e de alguns perdidos. Por isso o simulador mostra também a probabilidade de lote crítico.
- **Volume importa.** Uma categoria com % muito alta mas pouco volume pesa pouco. Ler sempre a % e as unidades em conjunto.
- **Associação não é causalidade.** Os gráficos mostram o que aconteceu no histórico, não o que aconteceria se se mudasse uma condição.

## Resumo executivo

| Elemento | Como ler | Resultado na amostra |
|---|---|---|
| Produzido / Defeituoso / % | Totais de toda a base | 24,0 M / 3,75 M / **15,6 %** |
| Lotes com ≥ 50 % defeituoso | Quota de lotes graves e quanto do defeituoso concentram | 12,6 % dos lotes, 64,7 % do defeituoso |
| % por ano | Tendência. Variações de 2–3 p.p. não chegam para concluir melhoria | 2020: 17,7 %; 2021: 14,5 %; 2022: 13,9 %; 2023: 17,8 %; 2024: 15,3 % |
| % por cliente | Comparar com a média de 15,6 % | HB 19,3 %; Outros 17,2 %; I 9,6 % |
| Excesso vs. média por segmento × cliente | Unidades defeituosas acima do que a média da empresa daria para esse volume. Barras mais altas = maior oportunidade. A cor é a % | "Outros" concentra 80 % do defeituoso |
| "O que o modelo permite" | Qualidade do modelo no teste, em linguagem de gestão | Top 20 % de lotes por risco = 50 % do defeituoso; AUC 0,86 contra 0,67 de uma referência por segmentos; erro de volume -5,3 % |
| Potencial de poupança | Aplica a redução escolhida às unidades defeituosas dos lotes com previsão ≥ 30 % | Usa todos os lotes (treino incluído), por isso é uma ordem de grandeza e não uma promessa |

## Explorar produção

- **Filtros (barra lateral):** ano, cliente, segmento de tecido, composição, dimensão do lote e amostra. Os KPIs do topo recalculam-se com os filtros. Para validar o modelo, filtrar a amostra `2_teste`.
- **Por dimensão:** barras claras = unidades produzidas, laranja = unidades defeituosas (eixo direito), linha vermelha = % defeituoso (eixo esquerdo), linha a tracejado = média do filtro. Categorias com menos de 20 lotes são omitidas.
- **Cruzamento de 2 dimensões:** mapa de calor da % defeituoso. Procurar células vermelhas com volume relevante (células com menos de 20 lotes não aparecem).
- **Evolução no tempo:** % mensal. Dezembro (19,5 %) e setembro–outubro (16,7 %) são os piores meses.
- **Famílias e materiais:** ordenados por unidades defeituosas, não por %. Mostra onde está o impacto absoluto (COLETTE pesa 13 % do defeituoso mesmo com 16,7 %).

## Causas do defeituoso

| Separador | Como ler | Resultado na amostra |
|---|---|---|
| O que mais pesa | Percentagem da importância do modelo por tema. Diz **quanto** cada tema ajuda a prever, não se aumenta ou reduz o defeituoso | Histórico do artigo 43,8 %; características 15,5 %; dimensão do lote 10,1 %; centros 7,3 %; turnos 6,3 % |
| Efeito isolado | Barra cinzenta = % observada. Barra vermelha = previsão do modelo se todos os lotes tivessem esse nível, com o resto igual. Se a vermelha for menor que a cinzenta, parte do efeito observado vinha do mix de artigos | Ex.: comparar os centros de uma etapa depois de retirar o efeito do tipo de artigo |
| Etapas e centros | Diferença em p.p. entre lotes com e sem a etapa (observada, não ajustada). Em baixo, % por centro de trabalho (≥ 100 lotes) | Tingir +10,4 p.p., Abrir +9,6 p.p. `PRM40001` é o pior em Acabar, Ramular e Secar |
| Turnos e tempos | % por peso do 3.º turno, por tempo de operação e por nº de turnos | O 3.º turno **não** é pior. Operação > 14 dias: 22,8 % |

Como o histórico do artigo domina (44 %), saber **qual** é o material é o que mais pesa, mas não é uma alavanca de produção. As alavancas são os centros, os tempos, a dimensão do lote e a rota.

## Análise estatística

Confirma com inferência clássica (matéria de ADBI) o que as páginas anteriores mostram. Detalhe em §4.1 do relatório.

| Separador | Como ler | Resultado na amostra |
|---|---|---|
| Testes de hipóteses | H0: a % de defeituoso é igual em todos os níveis do factor. **Violino + boxplot:** o violino mostra a forma da distribuição; o boxplot central mostra a mediana, os quartis e os bigodes (até 1,5 × a amplitude interquartil). **Pressupostos (slides):** Shapiro-Wilk se n ≤ 50, Kolmogorov-Smirnov (Lilliefors) se n > 50, Levene para as variâncias; a coluna "TLC aplicável?" diz se se pode ignorar a não-normalidade. O **caminho recomendado** segue o fluxo dos slides: ANOVA + Tukey; variâncias diferentes → Welch/Brown-Forsythe + Games-Howell; sem normalidade nem TLC → Kruskal-Wallis + Dunn. O teste recomendado aparece com ★. O **qui-quadrado** testa a independência com o lote crítico (≥ 30 %). **Ler sempre o tamanho do efeito** (ε², η², V de Cramér); com 160 mil lotes quase tudo dá p < 0,05. Reduzir o "Nº de lotes" mostra como o p-valor depende de n | Centro de Secar: K-S rejeita em todos os níveis, 12 de 14 fortemente assimétricos → Kruskal-Wallis, H = 6 563, ε² = 0,065 (médio); `PRM40001` só não difere de `PADU0001`. Ano: p < 0,001 mas ε² = 0,003 (desprezável) |
| Intervalos de confiança | Ponto = estimativa; barra = IC. Vermelho = acima da média global (o IC não a cruza), verde = abaixo, cinzento = não difere. Pode escolher a média da % por lote (t-Student) ou a proporção de lotes críticos (aproximação normal), a 90/95/99 % | Global 17,6 % [17,5; 17,8]. `PRM40001` 37,4 % [36,4; 38,4]; lotes ≤ 35 un. 33,6 % [32,7; 34,4] |
| Correlação e ACP | Matriz de correlações (Spearman por defeito) e correlação de cada variável com a % defeituoso. **KMO** ≥ 0,7 e **Bartlett** com p < 0,05 validam a ACP. **Nº de componentes:** a app compara Kaiser (valor próprio > 1), ≥ 70 % da variância acumulada (linha tracejada no scree plot) e o ponto onde o scree plot achata. **Pesos** após varimax: \|peso\| ≥ 0,5 define a componente. **Comunalidades** < 0,5 = variável mal representada | KMO 0,72 (média); Kaiser → 7 componentes (63,5 %), 70 % → 9. As correlações com o defeituoso são fracas (\|ρ\| ≤ 0,18), por isso é preciso um modelo multivariado |
| Clusters de materiais | **Dendrograma** (Ward) e **cotovelo/silhueta** ajudam a escolher k; o **K-Means** faz a partição. O heatmap mostra o perfil de cada cluster (vermelho = acima da média). O defeituoso não entra na formação dos grupos; se os clusters diferirem no defeituoso (Kruskal-Wallis), o perfil de processo prevê o risco | k = 4: o cluster "tingido / aberto / muitas passagens" tem 22,9 % contra 12,1 % do melhor; H(3) = 184, ε² = 0,076 |

## Simulador de lote

1. Escolher o material (ou a família). Os parâmetros vêm do lote mais recente desse artigo. O valor por defeito é o material mais frequente, que é genérico (9 578 lotes); escolha o seu artigo.
2. Alterar quantidade, mês, cliente, tecido, composição, cor, tempos, etapas, centros e turnos, e carregar em **Simular**.
3. Ler os resultados:

| Elemento | Como ler |
|---|---|
| Indicador | % de defeituoso esperada. Zonas: verde < 10 % (risco baixo), amarelo 10–30 % (médio), vermelho ≥ 30 % (alto) |
| Unidades defeituosas previstas | % prevista × quantidade planeada |
| Média da empresa / do material | Referências para ver se o lote está acima ou abaixo do normal |
| Intervalo típico (80 %) | Resultado real de lotes do teste com previsão semelhante. Intervalos largos são normais por causa da bimodalidade |
| Prob. de lote crítico | Fracção desses lotes que acabaram com ≥ 50 % de defeituoso |
| Factores de risco | Barras vermelhas aumentam o risco face à média, verdes reduzem (escala logit, serve para comparar a ordem de grandeza) |
| Recomendações | Até 3 alterações (centro de trabalho ou tempos) que mais reduzem o risco previsto. Só aparecem centros já usados com o mesmo material e quedas > 1 p.p. |

Se não aparecerem recomendações, não é erro: não há alternativa suportada pelo histórico. Validar qualquer recomendação num piloto antes de a aplicar.

## Modelo preditivo

| Métrica | Treino | Teste | O que significa |
|---|---|---|---|
| R² | 0,49 | 0,39 | Parte da variação entre lotes que o modelo explica. Os 61 % restantes dependem de factores não observados |
| MAE (p.p.) | 13,1 | 14,3 | Erro médio por lote, em pontos percentuais |
| AUC (lote ≥ 30 %) | 0,90 | 0,86 | Probabilidade de um lote mau ter risco superior ao de um bom. 0,5 = acaso |
| % def. real / previsto | 15,6 / 14,8 | 15,5 / 14,7 | O modelo subestima o total em cerca de 5 % |
| Precisão / recall do alerta (previsto ≥ 25 %) | 0,61 / 0,70 | 0,53 / 0,61 | Em 100 alertas, 53 são lotes ≥ 30 %; o alerta apanha 61 % desses lotes |

- **Treino vs. teste:** a descida (R² 0,49 → 0,39) indica algum sobreajuste, mas sem colapso. **Os números a reportar são os do teste.**
- **Referências:** a média global (R² 0,00) e a média por segmentos (R² 0,07, AUC 0,67) mostram o valor acrescentado do modelo.
- **Curva de ganhos:** quanto mais acima da diagonal, melhor. 10 % dos lotes mais arriscados = 33 % do defeituoso; 20 % = 50 %; 30 % = 62 %.
- **Calibração por decil:** barras = real, linha = previsto. Concordam bem até ao 8.º decil e no último o real (65,8 %) fica acima do previsto (56,4 %): o modelo é conservador nos extremos.
- **Previsto vs. real:** duas nuvens de pontos (lotes bons e lotes perdidos) mostram a bimodalidade. Nenhuma previsão pontual acerta nos lotes perdidos; o valor está em ordenar o risco.

## Roteiro sugerido para apresentar

1. **Problema:** 15,6 % de defeituoso, concentrado em poucos lotes (Resumo executivo).
2. **Onde:** clientes, tecidos, lotes pequenos, famílias e materiais críticos (Explorar).
3. **Porquê:** centros, tempos de espera, tingimento (Causas).
4. **Prova estatística:** os testes de hipóteses, os intervalos de confiança, a ACP e os clusters confirmam que as diferenças não se devem ao acaso e mostram que efeitos importam (Análise estatística).
5. **Previsão:** modelo treinado em treino, validado no teste (Modelo preditivo).
6. **Acção:** simulador num lote real, com recomendações e plano de piloto (Simulador e §7 do relatório).
