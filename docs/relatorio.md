# Textil Insight – Reduzir o artigo defeituoso

## 1. Resumo para a administração

**Enquadramento.** A empresa produz tecido para três grandes grupos de clientes e quer reduzir o artigo defeituoso. Entre 2020 e 2024 produziu 24,0 milhões de unidades em 160 546 lotes, das quais 3,75 milhões saíram defeituosas (**15,6 %**).

**Objectivos de gestão.** Perceber onde e porquê surge o defeituoso, prever o risco de um lote antes de o produzir e dar às equipas de produção uma ferramenta simples para decidir: a Textil Insight.

| O que descobrimos | Porque importa | O que recomendamos |
|---|---|---|
| **Poucos lotes causam a maior parte do problema.** 15,5 % dos lotes geram 71 % do defeituoso. | Dá para actuar sobre poucos lotes, sem mexer em toda a produção. | Avaliar o risco de cada lote com o simulador antes de o produzir e rever os de risco elevado. |
| **Há máquinas muito piores do que outras.** Em Secar, o `PRM40001` e o `PADU0001` têm cerca de 32 % de defeituoso, contra 12–13 % nos melhores centros. O `PRM40001` é também o pior em Acabar e em Ramular. | É uma causa localizada, que a empresa pode corrigir. | Auditar o `PRM40001`, o `PADU0001`, o `PJET0012`, o `PENR0003` e o `PBRQ0002`. |
| **Lotes pequenos e esperas longas pioram o resultado.** Até 35 un. há 31,8 % de defeituoso (contra 13,4 % nos lotes de 170–250 un.); operações com mais de 14 dias chegam a 22,8 %. | São decisões de planeamento, que a empresa controla. | Agrupar encomendas pequenas; operar em menos de 8 dias e decidir em 2 dias sempre que possível. |
| **O risco pode ser previsto antes de produzir.** Ao acompanhar os 20 % de lotes de maior risco, o modelo apanha 50 % do defeituoso (amostra de teste). | Permite concentrar a atenção da produção onde ela mais conta. | Usar o simulador no planeamento. Evitar 15 % do defeituoso dos lotes de risco elevado equivaleria a cerca de 253 000 unidades (6,7 % do total), mas é um cenário e não uma previsão. |

Os testes estatísticos (§4.1) confirmam que estas diferenças não se devem ao acaso. São, no entanto, associações observadas no histórico e não prova de causa: recomendamos validar as acções num piloto antes de as generalizar. O peso de cada grupo de factores na previsão está em §4; o artigo/material pesa 44 %, mas as etapas e os centros captam boa parte do mesmo efeito.

## 2. Dados e preparação

| Tópico | Decisão |
|---|---|
| Ficheiro | `data/textil.txt` (dentro do repo), separador `|`, 73 colunas; a última linha é rodapé (`rows affected`) e foi removida. |
| Unidade de análise | Lote (160 546 lotes únicos, 42 988 ordens, 9 688 materiais, 652 famílias). |
| Amostras | Divisão fornecida: treino 112 251 / teste 48 295 lotes (% defeituoso quase igual: 15,6 % vs 15,5 %). |
| Alvo | `PERC_DEF` = defeituoso / produzido; ponderado por volume nas métricas agregadas. |
| **Fuga de informação** | `T10_SEGMENTO_REVISTA_FINAL_PERC_DEF` é idêntica ao alvo (correlação 1,0) e foi excluída. `T09`/`T14` são duplicadas e, com `T15` e as operações acrescentadas de ultimação, só existem depois de a produção avançar. O modelo de planeamento não as usa (testado: acrescentá-las **não melhora** o teste, R² 0,36 vs 0,38). |
| Colunas vazias | Centros de `IMPREGNAR` e `LAVAR_A_SECO` (100 % vazios) – tratados como etapa sem centro. |
| Novas variáveis | Rota de produção (sequência de etapas), nº de etapas, nº de turnos/passagens, peso do 3.º turno, combinações Material×Centros e Família×Centros, `log(quantidade)`. |
| Alta cardinalidade | `Material`, `Família`, `Rota`, `Centros` e combinações: *target encoding* suavizado calculado **fora-da-amostra (5-fold agrupado por ordem)** no treino, para evitar sobreajuste. |
| Variáveis de ano | `cod_ano` não entra no modelo (não é extrapolável); `cod_mes` entra como sazonalidade. |

## 3. Exploração: o que os dados mostram

- **Cliente:** HB 19,3 %, Outros 17,2 %, I 9,6 %. “Outros” concentra 80 % do defeituoso por volume.
- **Segmento de tecido:** Branco TF 29,4 %, Cor TP 24,8 %, Preto 14,9 %, Cor TF 13,5 %, Mesclas 9,3 %.
- **Dimensão do lote:** lotes ≤ 35 un. têm 31,8 % e 35–100 un. 20,8 %; os de 170–250 un. 13,4 %.
- **Tipo de tecido:** Cetins 29,1 %, Panamá 24,0 %, Double Face 17,2 %, Dobby 8,6 %.
- **Composição:** Algodão outros (20,5 %) e Fibras artificiais (20,4 %) vs. Poliéster/Viscose (9,5 %).
- **Antiguidade:** artigos *one-shot* 21,1 % vs. contínuos 13,9 %.
- **Sazonalidade:** dezembro 19,5 %, setembro–outubro 16,7 %; abril 13,1 %.
- **Famílias críticas:** COCONUT (60 %), CUTE TWILL (51 %), WANG (36 %), KELLY, CUTE e POWERMAX (≈ 32 %). Em volume, COLETTE gera 13 % do defeituoso.
- **Materiais:** 457 dos 2 426 materiais com ≥ 10 lotes têm > 30 % de defeituoso; o material genérico `TC517600040` (9 578 lotes) pesa sozinho 6,3 %.

## 4. Causas do defeituoso

Importância por tema (contribuições exactas da árvore, amostra de 30 000 lotes):

| Tema | Peso |
|---|---|
| Histórico do artigo (material/família) | 43,8 % |
| Características (cor, fio, composição, ligamento) | 15,5 % |
| Dimensão do lote | 10,1 % |
| Centros de trabalho | 7,3 % |
| Turnos | 6,3 % |
| Antiguidade do artigo | 4,8 % |
| Tempos (stock / operação / decisão) | 4,8 % |
| Etapas do processo | 3,3 % |
| Mês | 2,5 % |
| Cliente | 1,5 % |

**Etapas** (observado, com vs. sem): Tingir 24,2 % vs 13,8 %; Abrir 23,1 % vs 13,5 %; Maturar 18,8 % vs 14,4 %; Impregnar 19,3 % vs 14,9 %. Etapas “de acabamento” (Acabar+Fixar, Enrolar, Lavar, Sanforizar) aparecem com menos defeituoso porque se associam a artigos mais simples.

**Centros de trabalho** (≥ 300 lotes):

| Etapa | Melhor | Pior |
|---|---|---|
| Tingir | PTMS0002 20,5 % | PJET0012/13/14 32–35 %; PFUK0001 28,4 % |
| Secar | PRM20002 13,1 % | PRM40001 32,3 %; PADU0001 32,6 % |
| Acabar | PRM40004 11,0 % | PRM40001 25,0 % |
| Ramular | PRM40005 12,4 % | PRM40001 27,9 % |
| Enrolar | PESD0001 12,6 % | PENR0003 24,7 % |
| Lavar | PPC20002 12,3 % | PBRQ0002 21,8 % |
| Maturar | PBFM0001 17,9 % | PCBM0001 26,9 % |

`PRM40001` é o pior centro em três etapas (Acabar, Ramular, Secar) e está acima da média numa quarta (Acabar+Fixar, 19,4 %): **sinal forte de problema de equipamento/procedimento**.

**Tempos:** operação > 14 dias 22,8 % vs 13–14 % até 7 dias; decisão > 14 dias 26,8 % vs 14,6 % em 0–2 dias. Esperar degrada o tecido ou revela lotes problemáticos.

**Turnos:** o 3.º turno **não** surge como pior (13,1 % quando > 50 % das passagens são nocturnas vs 17,9 % sem 3.º turno). A suspeita habitual de “turno da noite” não é sustentada pelos dados.

> As comparações observadas misturam efeito do artigo. O separador *Causas → Efeito isolado* da app avalia cada variável com o resto fixo (efeito ajustado).

### 4.1 Validação estatística (inferência clássica)

As diferenças acima foram confirmadas com os métodos de ADBI. Página *Análise estatística* da app, `src/estatistica.py`.

**Pressupostos (regras dos slides, ADBI_03, pp. 25–26 e 55–57).**
- **Normalidade.** Usa-se o Shapiro-Wilk para n ≤ 50 e o Kolmogorov-Smirnov com correcção de Lilliefors para n > 50. Com 380 a 57 744 lotes por nível, todos os níveis usam o K-S, e o K-S rejeita a normalidade em todos (p < 0,001). A % por lote é bimodal: muitos lotes perto de 0 %, um grupo perto de 100 %.
- **TLC.** Pelas regras dos slides, com n > 50 pode invocar-se o Teorema do Limite Central se a distribuição não for fortemente assimétrica. Os slides não quantificam este limite; adoptou-se |assimetria| ≤ 1, a regra de Bulmer. No Centro de Secar, 12 dos 14 níveis têm assimetria entre 1,5 e 2,6, por isso o TLC não se pode invocar.
- **Homogeneidade.** O Levene rejeita a igualdade das variâncias em todos os factores (p < 0,001).
- **Caminho recomendado** (fluxo da p. 55): **Kruskal-Wallis**, com comparações por pares de **Dunn** (Bonferroni). A ANOVA, a Welch e a Brown-Forsythe, esta seguida de Games-Howell, aparecem para comparação e chegam à mesma decisão.
- **Lote crítico.** A independência entre o factor e o lote crítico (≥ 30 %) testa-se com o **qui-quadrado**.

| Factor (níveis com ≥ 100 lotes, máx. 15) | Kruskal-Wallis H | p | ε² | Efeito | V de Cramér (lote crítico) |
|---|---|---|---|---|---|
| Família (15 maiores) | 7 549 | < 0,001 | 0,092 | médio | 0,17 |
| Centro: Secar | 6 563 | < 0,001 | 0,065 | médio | 0,19 |
| Centro: Acabar | 4 179 | < 0,001 | 0,059 | pequeno | 0,16 |
| Centro: Tingir | 1 156 | < 0,001 | 0,048 | pequeno | 0,11 |
| Segmento de tecido | 7 369 | < 0,001 | 0,046 | pequeno | 0,18 |
| Centro: Ramular | 928 | < 0,001 | 0,044 | pequeno | 0,19 |
| Cliente | 6 722 | < 0,001 | 0,042 | pequeno | 0,10 |
| Dimensão do lote | 5 805 | < 0,001 | 0,036 | pequeno | 0,14 |
| Tempo de operação | 5 364 | < 0,001 | 0,033 | pequeno | 0,09 |
| Nº de etapas | 3 675 | < 0,001 | 0,023 | pequeno | 0,11 |
| Ano | 409 | < 0,001 | 0,003 | desprezável | 0,05 |
| Mês | 361 | < 0,001 | 0,002 | desprezável | 0,05 |

Leitura:
- **Com 160 mil lotes tudo é "significativo"; o que distingue é o tamanho do efeito.** O ano e o mês rejeitam H0, mas o efeito é desprezável (ε² ≤ 0,003). Numa amostra de 500 lotes o ano já não é significativo (p = 0,24). As variações entre anos não são uma tendência.
- **Os centros de trabalho e a família/artigo têm os maiores efeitos.** Confirma a §4: o centro de Secar explica cerca de 6,5 % da variabilidade (em postos), mais do que o cliente ou a dimensão do lote.
- **Comparações múltiplas (Secar).** O Dunn dá 75 dos 91 pares diferentes; o Games-Howell, que compara médias, dá 62. `PRM40001` é significativamente pior do que todos os outros centros excepto `PADU0001` (p ajustado = 1), e os dois formam o grupo de pior desempenho. `PRM20002`, `PRM40004` e `PRM40006` não diferem entre si e formam o grupo de melhor desempenho.
- **Cliente:** os três pares diferem (I < Outros < HB).

**Intervalos de confiança a 95 %** (média da % por lote, t-Student; proporção de lotes críticos, aproximação normal). Global: média 17,6 % [17,5; 17,8], lotes críticos 15,5 % [15,3; 15,7].

| Nível | Média % por lote [IC 95 %] | % lotes críticos [IC 95 %] |
|---|---|---|
| Secar `PRM40001` | 37,4 [36,4; 38,4] | 36,8 [35,7; 38,0] |
| Secar `PRM20002` | 14,2 [14,0; 14,4] | 12,1 [11,8; 12,3] |
| Cliente HB / I / Outros | 21,6 [20,8; 22,3] / 10,4 [10,2; 10,7] / 19,4 [19,2; 19,6] | 20,2 / 8,3 / 17,2 |
| Lote ≤ 35 un. | 33,6 [32,7; 34,4] | 31,9 [30,9; 32,9] |
| Tempo de operação 15+ dias | 25,9 [25,4; 26,4] | 23,8 [23,1; 24,4] |

Os intervalos não se sobrepõem. A diferença de `PRM40001` (cerca de 2,6 vezes o melhor centro) e o efeito dos lotes pequenos e das esperas longas não se explicam pelo acaso da amostragem.

**Correlação e Análise de Componentes Principais.** Usaram-se 24 variáveis de processo conhecidas no planeamento: fios, Olicor, passagens por turno, peso do 3.º turno, etapas e dimensão do lote. Ficaram de fora `n_etapas` e `n_passagens`, que são somas exactas de outras variáveis.
- Adequação: **KMO = 0,72** (média), Bartlett χ²(276) = 1 506 112, p < 0,001. A ACP justifica-se. Têm MSA < 0,5 o peso do 3.º turno, Gazar e Ramular.
- O nº de componentes depende do critério (slides ADBI_04, p. 35). O critério de Kaiser retém **7 componentes (63,5 % da variância)**; o critério dos ≥ 70 % de variância acumulada pediria 9 (71,3 %). Optou-se por Kaiser, porque as componentes 8 e 9 têm valor próprio < 1 (explicam menos do que uma variável isolada) e o scree plot achata a partir da 8.ª. A rotação foi varimax.

| Componente | Variáveis dominantes (\|peso\| ≥ 0,5) | Interpretação | ρ com % defeituoso |
|---|---|---|---|
| C1 | Maturar, passagens 1.º/2.º turno, Acabar, Impregnar, Tingir | Processo longo com tratamento químico | +0,08 |
| C2 | Acabar+Fixar, Sanforizar, Enrolar, Lavar (+); Abrir, Tingir (−) | Acabamento "standard" de artigo simples | −0,09 |
| C3 | Peso e passagens do 3.º turno | Turno da noite | 0,00 |
| C4 | Olicor, fio FT na teia e na trama | Artigo Olicor com fio FT | −0,10 |
| C5 | Secar, Gazar | Secagem/gazagem | −0,02 |
| C6 | Fio FS na teia e na trama, nº de fios | Artigo com fio FS e mais fios | +0,16 |
| C7 | Ramular | Ramulagem | +0,16 |

As correlações individuais com a % de defeituoso são fracas (|ρ| ≤ 0,18). O defeituoso não depende de uma variável isolada, e por isso se usa um modelo multivariado (§5). O 3.º turno (C3) não tem relação com o defeituoso, o que confirma a conclusão sobre turnos.

**Análise de clusters.** Agruparam-se 2 426 materiais com ≥ 10 lotes, cada um descrito pela média das variáveis de processo e reduzido às componentes da ACP. A escolha do número de grupos usou o dendrograma de Ward e o cotovelo/silhueta; a partição final é do K-Means. O defeituoso **não entrou** na formação dos grupos. Com k = 4:

| Cluster | Materiais | Lotes | % defeituoso | Perfil (média padronizada > 0,5 ou < −0,5) | Famílias frequentes |
|---|---|---|---|---|---|
| 1 | 904 | 65 130 | 12,1 % | Mais Gazar, Olicor e Secar; menos Maturar | COLETTE, MOVIMIENTO, GYM |
| 2 | 709 | 40 639 | 12,8 % | Mais Acabar+Fixar; menos Secar, Gazar e Abrir | VIGOGNA, BOTANY, BRIT |
| 3 | 343 | 15 300 | 17,8 % | Lotes menores, menos Lavar e passagens; mais Lavar a seco | COLETTE, DUP, BRIT |
| 4 | 470 | 18 421 | **22,9 %** | Mais Tingir, Abrir, passagens e nº de fios; menos fio FT, Olicor e acabamento standard | POPELS, EVELYN LEVE, DENISE |

O Kruskal-Wallis entre clusters dá H(3) = 184,4, p < 0,001, ε² = 0,076 (médio). Os grupos têm risco diferente apesar de terem sido formados sem olhar para o defeituoso. **O perfil de processo do artigo (tingido, aberto, com muitas passagens) identifica à partida os artigos de risco**, mesmo sem histórico. A silhueta (≈ 0,17) é baixa: os perfis formam um contínuo e não grupos bem separados, por isso os clusters servem para segmentar e não para classificar com rigor.

> Limitação comum: lotes da mesma ordem de produção não são totalmente independentes, por isso os p-valores são optimistas. As conclusões apoiam-se sobretudo nos tamanhos do efeito e nos intervalos.

## 5. Modelo preditivo

**Algoritmo:** LightGBM (objectivo *cross-entropy* sobre % defeituoso, saída em [0,1]), early stopping em 15 % do treino separado por ordem de produção, reajustado em todo o treino. **Estimado apenas na amostra de treino.**

| Métrica | Treino | Teste | Baseline segmentos (teste) | Baseline média (teste) |
|---|---|---|---|---|
| R² (por lote) | 0,49 | **0,39** | 0,07 | 0,00 |
| MAE (p.p.) | 13,1 | **14,3** | 19,8 | 21,0 |
| AUC (lote ≥ 30 %) | 0,90 | **0,86** | 0,67 | 0,50 |
| PR-AUC (lote ≥ 30 %) | 0,73 | **0,62** | 0,27 | 0,15 |
| % def. real / previsto | 15,6 / 14,8 | 15,5 / 14,7 | 15,5 / 15,8 | 15,5 / 17,7 |
| Erro de volume | -5,1 % | -5,3 % | +1,6 % | +14,0 % |
| Precisão / recall do alerta (previsto ≥ 25 %) | 0,61 / 0,70 | **0,53 / 0,61** | 0,31 / 0,35 | – |

Leitura:
- Gap treino → teste moderado (R² 0,49 → 0,39): ligeiro sobreajuste, não colapso.
- **Calibração por decil (teste):** previsto 2,9 % / real 2,6 % no decil mais seguro; 56,4 % / 65,8 % no decil mais arriscado. O modelo ordena bem e **subestima ligeiramente os lotes extremos** (efeito da natureza bimodal do alvo).
- **Concentração:** top 10 % de lotes por risco → 33 % do defeituoso; top 20 % → 50 %; top 30 % → 62 %.
- Lotes com previsão ≥ 30 % (13,6 % dos lotes no teste) têm defeituoso real de 58,7 %.
- Limitação: o ponto de partida mais forte é o histórico do material. Para materiais **novos** (sem lotes no treino, 2,6 % dos lotes de teste) a previsão é menos precisa: R² de 0,18 e AUC de 0,74, contra 0,39 e 0,86 nos restantes.
- **Comparação com modelos mais simples** (mesmas amostras de treino e teste; regressões sem afinação nem interacções):

| Modelo | R² (teste) | AUC (teste) | Erro médio (p.p.) | Erro de volume | Defeituoso nos 20 % de maior risco |
|---|---|---|---|---|---|
| Média por segmentos | 0,07 | 0,67 | 19,8 | +1,6 % | 27 % |
| Regressão linear, sem histórico do artigo | 0,14 | 0,74 | 18,7 | +0,5 % | 32 % |
| Regressão logística, sem histórico do artigo | 0,14 | 0,74 | 18,5 | +0,1 % | 32 % |
| Regressão linear, com histórico do artigo | 0,24 | 0,81 | 17,6 | +1,3 % | 41 % |
| Regressão logística, com histórico do artigo | 0,28 | 0,82 | 16,4 | −0,5 % | 43 % |
| **LightGBM final** | **0,39** | **0,86** | **14,3** | −5,3 % | **50 %** |
| LightGBM, sem histórico do artigo | 0,38 | 0,85 | 14,8 | −1,8 % | 49 % |

  O LightGBM fica claramente à frente, sobretudo porque apanha sozinho as combinações entre artigo, centros e prazos. A regressão logística acerta melhor no volume total. Sem as variáveis de histórico do artigo (material, família, rota, centros e combinações) o LightGBM perde apenas 0,01 de R², porque as etapas, os centros e os segmentos já identificam em boa parte o artigo: a importância de 43,8 % do histórico (secção 4) não o torna indispensável.

## 6. Solução: app Streamlit

| Página | Para quem | O que faz |
|---|---|---|
| Resumo executivo | Administração | KPIs, evolução, concentração do defeituoso, potencial de poupança ajustável. |
| Explorar produção | Equipas de produção | Filtros (ano, cliente, tecido, composição, lote), análise por qualquer dimensão ou centro de trabalho, cruzamentos 2D, evolução mensal, famílias/materiais críticos. |
| Causas | Qualidade / engenharia | Importância por tema, efeito isolado ajustado, etapas, centros, turnos e tempos. |
| Análise estatística | Qualidade / equipa de dados | Testes de hipóteses seguindo o fluxo dos slides (normalidade K-S/Shapiro-Wilk e TLC, Levene; ANOVA + Tukey, Welch/Brown-Forsythe + Games-Howell ou Kruskal-Wallis + Dunn; qui-quadrado) com pressupostos e tamanho do efeito; intervalos de confiança; correlação, KMO/Bartlett e ACP com varimax; clusters de materiais (Ward + K-Means). |
| Simulador de lote | Planeamento | Parte de um material/família, permite alterar quantidade, mês, cliente, etapas, centros, tempos e turnos; devolve % e unidades defeituosas previstas, intervalo típico, probabilidade de lote crítico (≥ 50 %), factores de risco e **recomendações (até 3 alterações)**. |
| Modelo preditivo | Equipa de dados | Métricas treino/teste, ganhos, calibração, previsto vs real. |

As recomendações do simulador só propõem alterações de centro de trabalho já realizadas no histórico para o mesmo material (≥ 3 lotes) e mudanças de tempos de stock/operação/decisão, e só se reduzirem o risco previsto em mais de 1 p.p.

## 7. Plano de acção sugerido

1. **Triagem (0–30 dias):** aplicar o simulador a todos os lotes planeados; lotes com risco ≥ 30 % entram em fila de revisão (13,6 % dos lotes, ≈ 40 % do defeituoso).
2. **Auditoria técnica:** `PRM40001` (3 etapas), tingimento `PJET0012/13/14`/`PFUK0001`, enroladora `PENR0003`, lavagem `PBRQ0002`.
3. **Disciplina de prazos:** limitar operação > 14 dias e decisão > 7 dias (alvo: reduzir a cauda 15+).
4. **Artigos:** plano por família/material crítico (COCONUT, CUTE TWILL, WANG, KELLY…); considerar não aceitar lotes < 35 un. sem receita validada.
5. **Piloto controlado:** testar as recomendações em A/B em 2–3 famílias para medir o ganho causal antes de generalizar.

## 8. Limitações e próximos passos

- Padrões são **associações**, não causalidade; o piloto confirma.
- A divisão treino/teste é por lote e uma ordem de produção pode ter lotes nas duas amostras. Num uso real, validar com partição temporal.
- `Quantidade_Real_Produzida` é usada como proxy da quantidade planeada.
- Tempos T19–T21 podem ser em parte consequência de problemas (retrabalho); o modelo sem tempos tem R² 0,36 vs 0,38.
- Melhorias: classificador dedicado a lote crítico, intervalos de previsão por *quantile regression*, custo por unidade defeituosa para converter o simulador em euros.

## 9. Como executar

```powershell
.\.venv\Scripts\python.exe src\train.py      # treina e grava artifacts\ (apenas se quiser re-treinar)
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Estrutura: `src/` (preparação, modelo, treino), `app/` (aplicação), `data/textil.txt` (dados), `artifacts/` (resultados do treino), `docs/` (este relatório). Ver o `README.md` da raiz.

## Anexo – Dicionário de variáveis e papel no modelo

O dicionário fornecido pela empresa confirma as decisões de §2.

| Variáveis | Significado | Papel |
|---|---|---|
| `cod_ano`, `cod_mes` | Ano, mês | Só o mês entra (sazonalidade) |
| `Ordem_producao`, `Lote` | Identificadores | Não entram; a ordem serve para separar grupos na validação |
| `Material`, `Familia` | Artigo | Entram (*target encoding*) |
| `T01`–`T04`, `T05_*`, `T06`, `T07`, `T11`, `T12`, `Tipo_tecido`, `Ponto_base`, `Num_Fios`, `Mat_F*_TRAMA/TEIA` | Segmentos de tecido, cliente, dimensão, composição, titulagem, cor, fio | Entram |
| `T08` subcontratação, `T13` Olicor | Flags de processo | Entram |
| `T17`, `T18` | Antiguidade do artigo | Entram |
| `T19`, `T20`, `T21` | Tempo em stock, de operação e de decisão | Entram (ver limitações) |
| `processo_*`, `processo_*_Centro_trab` | Etapas e centros de trabalho | Entram |
| `Turno_1..3_Count/Flag` | Operações por turno | Entram |
| `Quantidade_Real_Produzida` | Quantidade produzida | Entra (proxy da quantidade planeada) |
| `T09`, `T14` | % defeituoso na revista prévia (duplicadas) | **Excluídas**: resultado de inspecção |
| `T10` | % defeituoso na revista final | **Excluída**: igual ao alvo |
| `T15` | % defeituoso na revista de tingimento | **Excluída**: resultado de inspecção |
| `Nr_Operacoes_Ultimacao`, `Nr_Op_Acrescentada_Ultimacao`, `T16` | Operações de ultimação (e adicionais, i.e. retrabalho) | **Excluídas**: só se conhecem após a produção |
| `Quantidade_Defeituoso_Produzido`, `PERC_DEF` | Alvo | Alvo |
| `amostra` | Treino / teste | Respeitada |
