# Imagem de radar

**Perguntamos:** o radar acha a água sozinho, e o que ele aprende melhora a fórmula?

**Fizemos:** treinamos redes pequenas para delimitar água em imagens Sentinel-1, com e sem a imagem de antes, e depois junto com a física.

## O que deu

- **A rede delimita água:** sobreposição de 0,449, contra 0,395 do limiar clássico [D05].
- **A imagem de antes piorou:** −0,08937 de sobreposição em dez eventos [D01].
- **Escolher os exemplos por incerteza não mostrou ganho:** +0,03316, inconclusivo [D02].
- **O radar não ensinou a física:** +0,0015 [D03] e +0,00315 [D04], os dois abaixo do ganho que buscávamos.

## O que fica

O radar mostra onde a água está, e pode servir de referência. Ele não entra no escore, que diz onde ela tende a chegar. As redes eram pequenas, com treino curto: isso não fecha a questão para outras.

## Quando vale voltar

Se faltar água observada dentro das comunidades, com imagem que enxergue entre as casas.

## Dados desta frente

Saem imagens e matrizes de radar (grupo 5). O conjunto principal é público.
