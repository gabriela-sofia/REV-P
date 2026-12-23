# PD01: o que cada parte da fórmula agrega, em prova difícil

23/12/2026, gravado antes de calcular. Pergunta da autora: "só uma feature carrega todo o ganho? tudo da fórmula tem que agregar". Dados já lidos em outros testes: é **desenvolvimento**. Fórmula, artigo, serviço, TE04 e reservas não mudam.

## Treino sempre fora
- Cinco termos, como na F5: ln(1+H0), ln(1+declive), ln(área do canal), ln(1+distância ao canal de 10 km²), ln(1+H100). Regressão logística L2 (C=1), peso igual por evento, padronização dos doadores.
- Doadores: MT12, WorldFloods e Kuro Siwo. **A base avaliada nunca treina**, e sai dos doadores todo ponto a menos de 100 km de um ponto avaliado. T2 (Brasil) e RS 2024 construído nunca treinam.
- Avaliadas: MT12, WorldFloods, Kuro Siwo, T2, RS 2024 construído. SGB e São Paulo ficam fora: não são água observada.
- Ajustam-se os 31 subconjuntos dos cinco termos.

## Três provas, da fácil à difícil
- **Fácil:** todos os pares água–seco do evento.
- **Vizinhos:** pares a menos de 1 km.
- **Desempate:** pares do mesmo evento em que o ajuste com os outros quatro termos dá quase a mesma nota (diferença ≤ 0,1 desvio-padrão). O termo que falta aponta o lado certo? 0,50 é cara ou coroa. Feito em todos os pares e nos vizinhos.

## Medidas
1. Retirada: AUC com os cinco − AUC sem o termo, **com novo ajuste**. Fácil e vizinhos.
2. Desempate de cada termo.
3. Parcela de Shapley: divisão do ganho sobre 0,50 entre os cinco, média sobre todas as ordens de entrada. Descritiva.
4. Fórmulas curtas fixadas aqui: H100; H0+H100; H0+H100+distância; e a completa. Os 31 resultados são publicados, mas nenhum subconjunto é escolhido pela nota nas bases avaliadas.

## Unidade e decisão
- Unidade: cheia/lugar. Eventos com centro a menos de 100 km, em qualquer base, formam um só conjunto; o RS 2024 conta como uma cheia. Média com peso igual por conjunto; 2.000 sorteios de conjuntos, semente 20261223.
- Principal: retirada nas duas provas, 5 termos × 2 = 10 comparações, intervalo de 99,5%.
- **Agrega**: intervalo todo acima de zero. **Atrapalha**: todo abaixo. **Não faz falta**: todo dentro de ±0,005. **Em aberto**: o resto. Desempate confirma quando acima de 0,50 a 99,5%.
- Controles: um termo de ruído sorteado precisa não agregar; repetição com o "seco" coberto e baixo tratado como desconhecido no treino e na prova (onde há cobertura).
- Favelas: os pesos treinados aqui são aplicados às FCUs do estudo de 16/12 com ao menos 5 pontos de cada classe, como leitura descritiva.

## O que contraria cada lado
- "Só a H100 carrega" cai se outro termo agregar nas duas provas.
- "Tudo agrega" cai se algum termo não fizer falta ou atrapalhar.
