# Perguntas

Uma pasta por pergunta. Cada uma termina de um destes jeitos: **muda a fórmula**, **vira aprendizado** ou **fica aberta**, dizendo que dado falta.

| Pasta | Pergunta | Situação em 24/12/2026 |
|---|---|---|
| [P01](P01_vizinhos/PERGUNTA.md) | O que separa um ponto do vizinho dentro da comunidade? | **em andamento** (rodada RF01) |
| [P02](P02_corrego_ou_rio/RESPOSTA.md) | Quando vale a altura do córrego e quando vale a do rio? | respondida em parte |
| [P03](P03_tres_partes/RESPOSTA.md) | A fórmula mais curta basta? | respondida em parte; falta dado novo |
| [P04](P04_baixada/PERGUNTA.md) | O lugar que retém água é diferente do que só é baixo? | aberta |
| [P05](P05_lugar_novo/PERGUNTA.md) | Funciona onde nunca olhamos? | pronta para abrir, espera a autora |
| [P06](P06_resposta/PERGUNTA.md) | Como dizer o resultado a quem mora ou decide? | aberta |

## Regras

1. `PERGUNTA.md` é escrita **antes** da conta: o que se quer saber, com que dado, e que resultado mudaria a fórmula.
2. `conta.py` só lê `1_base` e `motor`. Se precisar de dado novo, ele entra antes na base, com ficha.
3. `resultado.json` sai da conta. `notas.csv` guarda a nota de cada unidade.
4. `RESPOSTA.md` cabe em uma página e cita base, fórmula e motor.
5. Uma pergunta em execução por vez.

## As duas contas refeitas

A P02 e a P03 repetem, só com a estrutura nova, as contas da NF01 e da PD01. **Não são prova nova:** servem para mostrar que a base e o motor bastam. A [conferência](CONFERENCIA.json) compara cada nota com a que o código antigo gravou:

| Conta | Notas comparadas | Maior diferença |
|---|---:|---:|
| P02, 788 comunidades | 2.364 | 0 |
| P03, água contra seco longe | 2.280 | 0,0004 |
| P03, água contra seco vizinho | 1.965 | 0 |

A diferença de 0,0004 aparece em três eventos, só na leitura da H0 sozinha, e não muda nenhum número publicado.
