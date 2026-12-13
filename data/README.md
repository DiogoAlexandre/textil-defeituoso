# data

| Ficheiro | Descrição |
|---|---|
| `textil.txt` | Base agregada por ordem de produção/lote. Separador `\|`, 73 colunas, 160 546 lotes (2020–2024). A última linha é um rodapé (`rows affected`) e é ignorada. Coluna `amostra`: `1_treino` (112 251) / `2_teste` (48 295). |

O ficheiro foi disponibilizado no âmbito da unidade curricular. Para voltar a treinar o modelo, basta colocá-lo nesta pasta com o nome `textil.txt`; a aplicação não precisa dele, porque lê os resultados já gerados em `artifacts/`.
