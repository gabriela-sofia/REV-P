# A fórmula hoje

**Vale a [fórmula 1](versoes/formula_1/POR_QUE.md)**: base 1, motor atual. É de pesquisa e ainda não passou por prova externa.
**Em avaliação: a [candidata 2](versoes/candidata_2/POR_QUE.md)**, com três partes no lugar de cinco.

## A conta

Cada medida é transformada, comparada com a média do treino e multiplicada por um peso. A soma é o escore: **maior = mais propenso**.

`escore = soma de peso × (T(medida) − média) ÷ desvio`

`T` é ln(1 + medida); na área do canal, ln(medida). Os números estão em `pesos.json` de cada versão, e a conta em [motor/formula.py](../motor/formula.py).

O escore ordena lugares. Não é probabilidade, nem previsão de uma cheia.

## As partes

| Parte | Peso na fórmula 1 | Situação |
|---|---:|---|
| [H0](partes/H0.md) | −0,86 | em aberto no país; ajuda em São Paulo |
| [H100](partes/H100.md) | −0,70 | **agrega** |
| [Distância](partes/distancia.md) | −0,27 | **agrega** entre lugares; em aberto entre vizinhos |
| [Área do canal](partes/area_canal.md) | +0,22 | não faz falta na prova fácil |
| [Declive](partes/declive.md) | +0,06 | não faz falta na prova fácil; sinal ao contrário do esperado |

O peso não diz sozinho quanto a parte ajuda, porque as alturas dividem informação. Quem diz é a retirada: tirar a parte, treinar de novo e ver quanto se perde.

## Como uma versão muda

1. A pergunta é escrita antes da conta, em `3_perguntas`.
2. O ganho aparece em lugares deixados fora do treino.
3. Nasce uma pasta nova em `versoes/`, com `pesos.json` e `POR_QUE.md`: o que entrou, o que saiu e o que ela perde.
4. Este arquivo passa a apontar para ela. Versão antiga não é editada.
