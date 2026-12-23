# PD01: o que cada parte da fórmula agrega

24/12/2026. [Protocolo](PROTOCOLO_PD01.md) antes da conta; [emenda 1](EMENDA_1_PD01.md) depois da primeira rodada. Dados já vistos: **desenvolvimento, não confirmação**. Fórmula, artigo, serviço e reservas não mudaram.

## Resposta
1. **A H100 não carrega tudo, mas carrega a maior parte.** Sozinha: 0,820. Com as cinco: 0,836. Diferença +0,016 [0,002; 0,033], em 89 cheias/lugares, com treino sempre fora.
2. **Declividade e área do canal não fazem falta na prova fácil.** Com três partes (H0, H100, distância) a nota é a mesma: 0,836; diferença 0,000 [−0,002; 0,003].
3. **Entre vizinhos, o ganho da fórmula sobre a H100 não aparece:** +0,005 [−0,015; 0,027]. Está em aberto, não é empate.
4. **Treinar com pares difíceis não resolveu:** −0,003 [−0,011; 0,004] diante do treino normal.

## Parte por parte (treino fiel ao oficial, R1; intervalos de 99,5%)

| Parte | Tirar e treinar de novo: perda, todos | Perda, vizinhos | Quando o resto empata, acerta o lado (todos; vizinhos) | Leitura |
|---|---|---|---|---|
| H100, altura sobre o canal grande | +0,021 [0,009; 0,035] | +0,016 [0,006; 0,027] | 67%; 65% | **Agrega nas duas provas** |
| Distância ao canal | +0,006 [0,003; 0,010] | +0,007 [−0,002; 0,016] | 56%; 58% | **Agrega na fácil**; em aberto entre vizinhos |
| H0, altura sobre o canal local | +0,004 [−0,001; 0,010] | +0,005 [−0,004; 0,015] | 57%; 60% | Tem informação própria no desempate; o ganho na nota está em aberto |
| Declividade | +0,001 [−0,001; 0,003] | −0,001 [−0,007; 0,005] | 56%; 55% | Aponta o lado certo, mas **não faz falta** na fácil; em aberto entre vizinhos |
| Área do canal | 0,000 [−0,002; 0,001] | 0,000 [−0,012; 0,012] | 52%; 54% (os dois cruzam 50%) | **Não faz falta** na fácil; sem informação própria demonstrada |

Desempate: 50% é cara ou coroa. Todos os desempates de H100, distância, H0 e declividade ficam acima de 50% com 99,5%.

**Dentro da versão de três (conta feita depois de ver o resultado):** tirar a H100 custa 0,026 e tirar a distância custa 0,007, ambos sustentados; tirar o H0 custa 0,008 [−0,001; 0,022], em aberto. Entre vizinhos, só a H100 se sustenta.

## O que eu corrigi no caminho
Na primeira rodada a declividade ganhou peso no sentido contrário. O ajuste não separava as cheias nem equilibrava água e seco, como a fórmula oficial faz. Com o treino fiel, o peso volta ao sentido físico. As conclusões sobre H100, distância na prova fácil, declividade e área na prova fácil são iguais nas duas rodadas. O ganho sobre a H100 sozinha passou de em aberto (+0,015 [−0,001; 0,033]) para acima de zero.

## Tentativas de derrubar
- **Outra unidade** (peso igual por base, sem o RS): cheia − H100 = +0,012 [0,001; 0,023]; cinco − três = 0,000 [−0,002; 0,002]. Mantém.
- **"Seco" coberto como desconhecido:** cheia − H100 = +0,014 [0,001; 0,031]; cinco − três dentro de ±0,003. Mantém. Entre vizinhos, a H100 fica em 0,760 e a fórmula em 0,760. O desempate da declividade entre vizinhos deixa de se sustentar.
- **Ruído sorteado como sexta parte:** não agrega, como devia.
- **Por base:** a fórmula perde da H100 no RS 2024 (−0,022 na fácil; −0,039 entre vizinhos). O ganho é maior no WorldFloods (+0,021) e nas cheias brasileiras (+0,016).

## Favelas (38 com pontos suficientes, três cheias, descritivo)
H100 sozinha 0,690; H0+H100 0,682; três partes 0,678; as cinco 0,673. Todas as diferenças em aberto. A ordem dos números não favorece colocar mais partes. Só 27 do RS sofrem do rótulo duvidoso já descrito no OB01.

## Consequência
- "Tudo tem que agregar" é um critério justo, e **a fórmula de cinco partes não passa nele**. A de três passa em parte: H100 e distância sustentadas, H0 em aberto.
- A versão de três é **candidata**, não troca. Foi fixada antes da conta como fórmula curta, mas avaliada em dados já vistos.
- O teto entre vizinhos parece vir das medidas e do rótulo, não do treino: três treinos diferentes ficam entre 0,747 e 0,754.
- A prova externa pronta (contrato R5) **não cobra vizinhos nem inclui a versão de três**. Com 9 grupos, a comparação com a H100 já era prevista como sem resposta. Incluir as duas leituras como descritivas só é honesto antes de abrir a água.

## Limites
AUC é ordem, não acerto de mancha. Pares vizinhos se concentram na borda da água. Os doadores são poucos no Kuro Siwo. As duas alturas dividem informação, então a parcela de cada uma depende da ordem de entrada (Shapley na fácil: H100 0,105; H0 0,078; declividade 0,065; distância 0,060; área 0,029).

## Por que entre vizinhos não aparece (descritivo, depois dos resultados)
Pares água–seco a menos de 1 km, separados pela diferença de H100 entre os dois pontos (`por_que.json`, IC 95% por cheia/lugar):

| Diferença de altura | Parte dos pares | H100 sozinha acerta | F5 oficial acerta |
|---|---:|---|---|
| menos de 1 m | 44% | 0,64 [0,61; 0,67] | 0,63 |
| 1 a 2 m | 10% | 0,76 [0,70; 0,81] | 0,78 |
| 2 a 5 m | 14% | 0,81 [0,76; 0,85] | 0,83 |
| 5 a 10 m | 10% | 0,82 [0,75; 0,88] | 0,83 |
| mais de 10 m | 22% | 0,85 [0,78; 0,92] | 0,86 |

As faixas usam conjuntos de cheias diferentes (37 a 61). A elevação bruta repete o desenho em MT12 e T2 (0,60 abaixo de 1 m; 0,90 acima de 10 m).

- **Compatível com** água quase nivelada entre vizinhos: decide quem está mais baixo, e o erro se concentra onde o desnível é menor que 1 m. Não prova a causa: pares quase iguais são difíceis para qualquer medida, e o rótulo também erra mais na borda da água.
- **Uma suposição minha não se confirmou:** eu esperava que distância e área quase não mudassem entre vizinhos. Mudam bastante (metade a 70% da variação entre pontos distantes; H100, 29%). Elas variam, mas isso não vira acerto.
- **Teste que separa as explicações:** mesmas cheias, mesmos pontos, trocando só o terreno de 30 m por um detalhado. Se o acerto subir abaixo de 1 m, o limite era a medida do chão. Se não subir, sobra o rótulo ou a própria água. Nas bases há cerca de 30 cheias em caixas aproximadas de países com terreno detalhado; a disponibilidade em cada lugar **não foi conferida**.
