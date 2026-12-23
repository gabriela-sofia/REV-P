# As 16 versões da fórmula

O artigo V11 cita 16 ajustes. Hoje vale um: **M14, a [fórmula 1](../2_formula/versoes/formula_1/POR_QUE.md)**. Os outros ficam aqui para que qualquer número antigo possa ser ligado à versão que o produziu.

As linhas são cópia da especificação, que traz também as médias, os desvios e a versão Q (M1 a M3) por inteiro. "Receita 1" enche as depressões; "z07.2r" é a receita atual.

## O que cada uma aprendeu

| Código | Versão | Receita | Linhas / eventos / grupos | Onde aparece |
| --- | --- | --- | --- | --- |
| M1 | Q, com dados brasileiros | cadeia do acervo, 30 m | 91.446 / 130 / 43 | 3.1, teste global e contraste F5 − Q |
| M2 | Q, sem Brasil | cadeia do acervo, 30 m | 36.331 / 59 / 43 | 3.2, comunidades; 3.4 |
| M3 | Q, sem Brasil e com grupos reservados | cadeia do acervo, 30 m | não registrado / não registrado / 29 | 3.3 e 3.4, ruas do Recife |
| M4 | F3, todos os eventos | receita 1 (depressões preenchidas) | 91.420 / 130 / 43 | 3.1, efeito da H100 em 20 grupos |
| M5 | F3, sem América do Sul | receita 1 (depressões preenchidas) | 30.049 / 48 / 37 | 3.1, efeito da H100 no ensaio brasileiro |
| M6 | F5, todos os eventos | receita 1 (depressões preenchidas) | 86.600 / 130 / 43 | 3.1, 20 grupos e 23 eventos |
| M7 | F5, sem Brasil (pacote do serviço) | receita 1 (depressões preenchidas) | 32.085 / 59 / 43 | 3.1, WorldFloods e Kuro Siwo; 3.2; 3.5; 3.6 |
| M8 | F5, sem América do Sul | receita 1 (depressões preenchidas) | 26.544 / 48 / 37 | 3.1, ensaio brasileiro |
| M9 | F5, ajuste usado nos setores do SGB | receita 1 (depressões preenchidas) | 28.804 / 58 / 39 | 3.1, setores de risco |
| M10 | F5 na z07.2, todos | z07.2 | 34.974 / 55 / 38 | 3.6, seis consultas; 3.8 |
| M11 | F5 na z07.2, sem os sistemas dos alvos | z07.2 | 32.028 / 49 / não registrado | 3.8, piloto selado |
| M12 | F5 na z07.2r, todos (regra única) | z07.2r | 35.006 / 55 / 38 | 3.6, régua única; 3.8 |
| M13 | F5 na z07.2r, sem os sistemas dos alvos | z07.2r | 32.060 / 49 / não registrado | 3.8, Moçambique e Níger corrigidos |
| M14 | F5-mar, todos | z07.2r | 36.021 / 56 / 38 | 3.6, consulta por coordenada |
| M15 | F5-mar, sem o Rio Grande do Sul | z07.2r | 31.823 / 49 / 36 | 3.2, comunidades medidas de novo |
| M16 | F5 na z07.2r, sem o Rio Grande do Sul | z07.2r | 30.808 / 48 / 36 | 3.2, cobertura sem a extensão |

## Pesos e corte

| Código | H0 | declive | área do canal | distância | H100 ou referência | corte |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 | −1,126300 | −0,330829 | 0,239768 | −0,378472 | — | não há |
| M5 | −1,134095 | −0,248499 | 0,255427 | −0,344084 | — | não há |
| M6 | −0,497935 | −0,083644 | 0,093126 | −0,301472 | −1,216507 | não há |
| M7 | −0,742967 | −0,012322 | 0,151377 | −0,290287 | −1,013778 | não há |
| M8 | −0,706573 | −0,036505 | 0,127090 | −0,287947 | −1,021724 | não há |
| M9 | −0,752278 | −0,106817 | 0,119442 | −0,299232 | −1,012396 | não há |
| M10 | −0,912206 | 0,054056 | 0,219025 | −0,246793 | −0,683152 | 0,351807 |
| M11 | −0,918637 | −0,002164 | 0,254486 | −0,224471 | −0,654832 | 0,338957 |
| M12 | −0,928510 | 0,028592 | 0,265154 | −0,236483 | −0,588556 | 0,296107 |
| M13 | −0,937042 | −0,026001 | 0,293499 | −0,216040 | −0,550922 | 0,308737 |
| M14 | −0,861258 | 0,056508 | 0,221225 | −0,273865 | −0,702796 | 0,347334 |
| M15 | −0,878570 | 0,096407 | 0,224470 | −0,245553 | −0,728662 | 0,400626 |
| M16 | −0,943170 | 0,088735 | 0,260673 | −0,206257 | −0,614248 | 0,318852 |

Peso negativo: quanto maior a medida, menor o escore. Não compare pesos de receitas diferentes: a mesma medida muda com a receita.
