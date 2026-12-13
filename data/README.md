# data

| Ficheiro | Descrição |
|---|---|
| `textil.txt` | Base agregada por ordem de produção/lote. Separador `\|`, 73 colunas, 160 546 lotes (2020–2024). A última linha é um rodapé (`rows affected`) e é ignorada. Coluna `amostra`: `1_treino` (112 251) / `2_teste` (48 295). |

O ficheiro tem 109 MB (acima do limite de 100 MB do GitHub): usar Git LFS ou não o versionar.

O dicionário de variáveis consta do enunciado do trabalho (Anexo 1). As decisões sobre quais as variáveis usadas no modelo estão no Anexo A do relatório ([docs/Relatorio_Textil_Insight.pdf](../docs/Relatorio_Textil_Insight.pdf)).

Pontos de atenção:
- `T10_SEGMENTO_REVISTA_FINAL_PERC_DEF` é igual ao alvo `PERC_DEF` (fuga de informação).
- `T09`/`T14` (duplicadas), `T15` e as operações de ultimação acrescentadas só existem depois da produção.
- Os centros de trabalho de `IMPREGNAR` e `LAVAR_A_SECO` estão 100% vazios.
