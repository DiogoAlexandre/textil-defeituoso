# data

| Ficheiro | Descrição |
|---|---|
| `textil.txt` | Base agregada por ordem de produção/lote. Separador `\|`, 73 colunas, 160 546 lotes (2020–2024). A última linha é um rodapé (`rows affected`) e é ignorada. Coluna `amostra`: `1_treino` (112 251) / `2_teste` (48 295). |

O ficheiro tem cerca de 109 MB, acima do limite de 100 MB por ficheiro do GitHub, por isso **não está incluído no repositório** (está listado no `.gitignore`). Foi disponibilizado no âmbito da unidade curricular. Para voltar a treinar o modelo, basta colocá-lo nesta pasta com o nome `textil.txt`; a aplicação não precisa dele, porque lê os resultados já gerados em `artifacts/`.

O dicionário de variáveis consta do enunciado do trabalho (Anexo 1).

Pontos de atenção:
- `T10_SEGMENTO_REVISTA_FINAL_PERC_DEF` é igual ao alvo `PERC_DEF` (fuga de informação).
- `T09`/`T14` (duplicadas), `T15` e as operações de ultimação acrescentadas só existem depois da produção.
- Os centros de trabalho de `IMPREGNAR` e `LAVAR_A_SECO` estão 100% vazios.
