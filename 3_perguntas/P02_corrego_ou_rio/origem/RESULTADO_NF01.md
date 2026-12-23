# NF01: o que a aplicação nacional da C1 mostra dentro das FCUs

24/12/2026. Ciclo 1 concluído. Desenvolvimento, em municípios já abertos. [Protocolo](PROTOCOLO_NF01.md) gravado antes de cruzar a C1 com qualquer setor; [emenda 1](EMENDA_1_NF01.md), antes de ver qualquer salto. C1, receita, artigo e serviço não mudaram.

**AUC**: em quantos pares o ponto do setor recebe escore maior. 0,5 é sorteio. **Setor** é área de risco traçada em vistoria: **não é água vista**, e fora dele **não é seco**. **H100\*** é a altura sobre o rio de 100 km² ou sobre a cota zero do produto.

## P1. A C1 segue o córrego mais próximo. Isso é bom?

**Padrão.** Dentro da FCU mediana, a C1 anda com a altura do córrego (0,98) mais do que com a do rio grande (0,92).

![Figura 1](figuras/fig1_quem_ordena.png)

| Fonte | FCUs / unidades | C1 | H0 | H100\* | H0 − H100\* | C1 − H100\* | C1 − H0 |
|---|---|---:|---:|---:|---|---|---|
| SGB, inundação (principal, IC 98,3%) | 509 / 73 mun. | 0,690 | 0,693 | 0,683 | +0,010 [−0,013; 0,037] | +0,008 [−0,010; 0,026] | −0,002 [−0,018; 0,012] |
| SGB, enxurrada | 82 / 29 mun. | 0,645 | 0,653 | 0,611 | +0,042 [−0,014; 0,110] | +0,034 [−0,010; 0,084] | −0,007 [−0,035; 0,012] |
| São Paulo | 197, uma cidade | 0,776 | 0,777 | 0,726 | **+0,051 [0,030; 0,070]** | **+0,050 [0,032; 0,067]** | −0,001 [−0,008; 0,007] |
| Satélite, água vista | 37, três cheias | 0,668 | 0,644 | 0,672 | −0,028 [−0,063; 0,010] | −0,004 [−0,031; 0,024] | +0,024 [−0,008; 0,055] |

| Explicação | Veredito |
|---|---|
| A. A água vem do córrego ao lado | Sustentada em São Paulo; indecidível no SGB e no satélite |
| B. É só o logaritmo achatando a altura grande | **Não basta.** A razão entre os desvios das parcelas cresce de 1,8 a 7,5 com a altura, como previsto, mas já passa de 1 nas comunidades baixas |
| C. Depende de que água chega | Compatível: o sinal vira entre São Paulo e satélite. Não demonstrada, porque o satélite é indecidível |
| D. O setor acompanha o córrego | **Não separável.** O SGB declara usar a distância às drenagens |

**Conclusão.** Nenhuma das quatro fontes mostrou ganho da C1 sobre a **melhor** altura. No SGB, a diferença para a H0 cabe toda na margem de ±0,02.

**Leitura feita depois do resultado, ainda hipótese.** A melhor altura muda com a fonte, e a C1 fica sempre perto dela: em média 0,002 abaixo no SGB, 0,001 em São Paulo, 0,004 no satélite e 0,007 na enxurrada. Errar a altura custa 0,05 em São Paulo e 0,03 no satélite. Contra a média das duas alturas, a C1 ganha 0,025 [0,016; 0,033] em São Paulo; nas outras três fontes é indecidível. O papel da combinação pode ser **não precisar saber antes que água vai chegar**, e não acertar mais que a melhor medida.

## P2. O número continua o mesmo quando a régua muda?

**Troca entre rio grande e cota zero: não.** São 4.908 pares de vizinhas em 284 FCUs.
- O lado da cota zero tem altura maior em 89% das FCUs [83%; 94%]. Na H0, que não troca de régua, é 51% [42%; 60%], como se espera de um divisor de águas.
- O salto mediano é de 2 m. No escore, passa em 0,18 [0,13; 0,23] o de vizinhas da mesma FCU que só trocam de córrego.
- **É consequência da definição:** o rio de 100 km² está acima da cota zero, então a mesma casa parece mais alta quando medida pela cota zero.
- Descontando o salto, 1,5% dos pares da FCU mediana mudam de ordem (11,8% no décimo pior) e 4,9% das células da cota zero mudam de lado do corte. É uma conta de tamanho, não uma correção proposta.

**Emenda entre blocos: não separada da distância.** Entraram 65 FCUs. O excesso de salto foi 0,087 [0,032; 0,157] contra vizinhas a 30 m, acima do critério de relevância. Mas contra pares internos na diagonal, a 42 m, foi 0,020 [−0,033; 0,084]. Só 23 das 65 passam de 0,05. As grades não se encaixam, e só 13 pares coincidem a menos de 8 m, em três FCUs. **Não dá para afirmar defeito nem ausência dele.**

## P3. A ordem interna existe nas comunidades planas?

![Figura 2](figuras/fig2_plano_e_morro.png)

**Existe, mas é fraca.** No SGB, 0,63 [0,57; 0,69] até 2 m de desnível e 0,63 [0,58; 0,68] de 2 a 5 m; sobe a 0,86 de 20 a 50 m. Em São Paulo, até 5 m, 0,67 [0,62; 0,72]. No satélite, até 5 m, 0,59 em 27 FCUs, contra 0,89 em 10 com mais desnível (descritivo). A ideia de que a conta "só separa morro de baixada" foi contrariada. No plano, a vantagem da C1 sobre a simples distância ao canal é indecidível: +0,053 [−0,013; 0,112].

São 3.020 FCUs com até 5 m de desnível, com 3,7 milhões de moradores no cadastro.

## Casos
![Figura 3](figuras/fig3_casos.png)

Escolhidos por regra (`n07_casos.py`): são **extremos**, não exemplos típicos.
- **A. Barca, Canoas.** Metade da comunidade é medida pelo rio e metade pela cota zero, com 2,9 m de salto. Descontado o salto, 53 das 54 células da cota zero mudariam de lado do corte.
- **B. Futuro Melhor, São Paulo.** A altura do córrego acha a área de risco (0,69) e a do rio grande inverte (0,37). A C1 fica no meio (0,52).
- **C. Rabo da Cobra, Boca do Acre.** Com 1,2 m de desnível, as três medidas apontam ao contrário (C1 0,14). A causa não foi identificada: terreno, traçado do setor ou mecanismo não representado.

## Tentativas de derrubar

| Teste | Resultado |
|---|---|
| Setor girado ao acaso na FCU | C1 cai a 0,507 |
| FCUs com 10% a 90% de setor (367) | C1 − H0 0,000 [−0,019; 0,015] |
| Sem células de fora a até duas casas da grade do setor | C1 − H0 +0,003 [−0,019; 0,021] |
| Uma UF por vez | C1 − H0 entre −0,005 e +0,001 |
| AUC por outra conta, 60 FCUs | diferença máxima 2 × 10⁻¹⁶ |
| Satélite refeito do zero | repete o RT01: 0,668 e −0,004 |
| Emenda contra pares mais distantes | derrubou a leitura de defeito claro |

## Desvios
- `n03` rodou com commit livre de 9,9 GiB (guarda: 12). Em `n00` a `n02` a guarda não foi medida. Os demais cálculos passaram pela guarda, salvo a escolha dos casos, que só lê tabelas pequenas. A trava global do projeto não foi usada em nenhum.
- `n04` falhou uma vez por supor grade única; daí a emenda 1.
- Outros programas foram fechados para liberar memória.
- As conferências de `n06`, a leitura "não precisar saber que água chega" e os casos vieram **depois** dos resultados.
