# NF01: três perguntas que saem da aplicação nacional

24/12/2026. Gravado **depois** do diagnóstico sem rótulo (`n00`, `n01`) e da contagem de suporte (`n02`), e **antes** de cruzar C1, H0 ou H100 com qualquer setor. Estratos novos são exploratórios. Nada aqui muda C1, receita, artigo ou serviço.

**C1** é só o pacote congelado `f5c_z07_2r_dev@1`, aplicado ao país. Resultados da F5 e do PD01 não são transferidos para ela. **H100\*** é a altura de referência da C1: sobre o canal de 100 km², ou sobre a cota zero do produto.

## O que eu já sabia
- Satélite, 37 FCUs: C1 − H100\* −0,004, indecidível. SAIDA02: H100 melhor que H0 no RS. PD01: H0 em aberto entre vizinhos.
- R08: em pontos de 18 municípios, uma versão antiga da fórmula empatava com a HAND dentro de FCU (0,820 e 0,818, indecidível).
- C1 e H100\* nunca foram comparadas com os setores do SGB nem com os de São Paulo.

## Evidência
| Fonte | O que é | Unidade |
|---|---|---|
| SGB, setor fluvial | risco alto e muito alto, traçado em vistoria. Só os 260 municípios já abertos (R06 a R10/R12) | município |
| SGB, enxurrada | idem | município |
| São Paulo, risco hidrológico | vistoria da Defesa Civil (R05) | FCU, uma só cidade |
| Satélite (RT01) | água vista, quatro cheias | FCU, por cheia |

Setor **não é água observada**, e fora de setor **não é seco**. Célula em setor de qualquer outro tipo sai dos dois lados. FCU elegível: pelo menos 5 células respondidas dentro e 5 fora.

## P1. Dentro da comunidade, a C1 segue o córrego mais próximo. Isso é bom?
**Padrão.** Na FCU mediana, a correlação de postos da C1 é 0,98 com H0 e 0,92 com H100\*. O desvio interno da parcela da H0 é o triplo do da H100\*.

| Explicação | O que prevê | O que a contraria |
|---|---|---|
| A. A água que atinge a comunidade é a do córrego ao lado | H0 acima de H100\* nos setores | H0 abaixo |
| B. É efeito da conta: o logaritmo achata alturas grandes, e a H100\* perde voz em morro | a razão entre os desvios cresce com a H100\* da FCU e fica abaixo de 1 em FCU baixa | razão sem crescimento ou acima de 1 na faixa mais baixa |
| C. Depende da água: satélite vê rio grande; vistoria vê córrego | H100\* melhor no satélite e H0 melhor nos setores | mesmo sentido nas duas fontes |
| D. O setor é traçado acompanhando o córrego | não separável só com estes dados; vale o que o manual do SGB disser | — |

**Medida.** AUC interna (setor × fora) de C1, −H0 e −H100\* nas **mesmas células**. Média por FCU, depois por município, peso igual por município. 2.000 sorteios de municípios, semente 20261224.
**Principais, SGB fluvial, IC 98,3%:** H0 − H100\*; C1 − H100\*; C1 − H0. Sustentado: intervalo inteiro de um lado do zero. Relevante: média de pelo menos 0,02. O resto é indecidível, não empate.
**Secundários, IC 95%:** enxurrada; São Paulo; pares em que H0 e H100\* discordam; sem células de fora a menos de 60 m de um setor; retirar uma UF por vez.

## P2. O número continua o mesmo quando a conta troca de régua?
**Padrão.** 29,5% das respostas usam a cota zero; 284 FCUs têm células vizinhas com réguas diferentes; 140 têm células em mais de um bloco.

| Explicação | O que prevê | O que a contraria |
|---|---|---|
| A. A régua muda o número: o canal de 100 km² fica acima da cota zero | na troca, o lado da cota zero tem H100\* maior, quase sempre | sinal dividido |
| B. É só o divisor de águas, diferença física | salto igual ao de vizinhas que trocam de canal local sem trocar de régua | salto maior |
| C. A borda do bloco corta o caminho da água | salto na emenda maior que o de pares paralelos da mesma FCU | salto igual |

**Medida.** Diferença entre células vizinhas da mesma FCU; mediana por FCU. Sinal da troca: fração de FCUs com H100\* maior no lado da cota zero, sorteando municípios, IC 95%; A sustentada se o intervalo ficar acima de 0,5. Excesso de salto no escore: contra vizinhas da mesma FCU que trocam só de canal local. Emenda: contra pares na mesma direção, de 1 a 10 células para dentro. Emenda relevante se a média do excesso ficar sustentada acima de zero e chegar a 0,05; irrelevante se o limite superior ficar abaixo de 0,05.
Sem rótulo: é continuidade do cálculo, não acerto.

## P3. A ordem interna existe nas comunidades planas, ou só onde o morro facilita?
**Padrão.** O desnível interno de H100\* vai de menos de 1 m a mais de 60 m. Quase a metade das FCUs não tem nenhuma célula acima do corte, e 544 têm todas.

| Explicação | O que prevê | O que a contraria |
|---|---|---|
| A. A conta só separa morro de baixada | AUC perto de 0,5 em FCU com desnível de até 5 m | limite inferior acima de 0,5 ali |
| B. A ordem vale também no plano | AUC acima de 0,5 em todas as faixas com 8 municípios ou mais | intervalo que inclui 0,5 |

**Medida.** AUC da C1, SGB fluvial, por faixa de desnível (p90 − p10 da H100\*): até 2, 2–5, 5–10, 10–20, 20–50, mais de 50 m. IC 95% por município. Depois, a fração das FCUs e dos moradores do país em cada faixa e a fração com evidência. Faixa sem 8 municípios: sem resposta.

## Tentativas de derrubar, fixadas
1. Trocar os rótulos dentro da FCU deslocando o setor (rotação da lista de células em ordem de linha e coluna): a AUC média deve cair para perto de 0,5.
2. Área de setor igual à FCU quase toda: repetir só com FCUs em que o setor ocupa de 10% a 90%.
3. Uma UF por vez.
4. Refazer as AUCs por outra conta.

## Limites
Resultado contrário ou indecidível encerra a pergunta neste ciclo; nenhuma variante será procurada. São dados abertos: isto é desenvolvimento. Aplicação nacional não é validação nacional.
