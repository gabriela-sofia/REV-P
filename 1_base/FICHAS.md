# Base 1: o que tem aqui e por quê

Tudo o que a fórmula e as perguntas atuais usam como dado, em sete tabelas. Só medida e observação; nenhum mapa em imagem. O arquivo [MANIFESTO.json](v1/MANIFESTO.json) guarda linhas, colunas, hash e a origem de cada tabela.

## As tabelas

| Tabela | O que é uma linha | Por que está aqui |
|---|---|---|
| `fcu_celulas` | uma célula de terreno de cerca de 30 m com o centro dentro de uma favela ou comunidade urbana | é onde a fórmula é aplicada: 12.347 das 12.348 comunidades (uma não tem centro de célula) |
| `fcu_cadastro` | uma comunidade | nome, município, moradores, área e quanto dela tem resposta |
| `fcu_poligonos` | uma comunidade | o contorno, para mapa e cruzamento |
| `fcu_agua` | um ponto dentro de comunidade, em uma cheia | água vista por satélite em cinco áreas do país |
| `fcu_setores` | uma célula em município com setor de risco já examinado | mostra se a célula está dentro de um setor oficial |
| `treino` | um ponto com água ou seco, em 56 eventos | é o que ensina a fórmula |
| `agua_e_setores` | um ponto de prova já feita, em oito bases | mede se uma versão nova acerta mais ou menos que a anterior |

## As medidas, iguais em todas

| Coluna | O que é | Unidade |
|---|---|---|
| `H0` | altura sobre o canal mais próximo no caminho da água | m |
| `H100` | altura sobre o primeiro canal com 100 km² de área de drenagem | m |
| `altura_cota_zero` | altura sobre o plano de cota zero do terreno, quando o caminho chega a ele | m |
| `altura_referencia` | a que a fórmula usa: `H100` ou, se a água chega antes à cota zero, `altura_cota_zero` | m |
| `referencia` | qual das duas foi usada | |
| `distancia` | distância a um canal com 10 km² | m |
| `declive` | inclinação do terreno | graus |
| `area_canal` | área de drenagem do canal aonde a água chega | km² |

`agua_e_setores` só tem `H100`: ali a cota zero não foi usada.

## De onde vem cada coisa

| Origem | Entra em | Licença |
|---|---|---|
| Terreno FABDEM V1-2 ([DOI](https://doi.org/10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn)) | todas as medidas | CC BY-NC-SA 4.0: não comercial |
| HydroSHEDS v1, área de drenagem | medidas | a conferir |
| IBGE, favelas e comunidades urbanas 2022 | `fcu_*` | a conferir |
| Setores de risco do SGB; GeoSampa, em São Paulo | `fcu_setores`, bases `SGB_*` | a conferir |
| SP156, chamados de alagamento | base `SP_chamados` | a conferir |
| Copernicus EMS, Sen1Floods11 e UFO | `treino`; EMS também na base `MT12` | a conferir |
| Manchas MODIS no método do Global Flood Database | base `T2_Brasil` | produção do projeto |
| WorldFloods | base `WorldFloods` | CC BY-NC 4.0: não comercial |
| Kuro Siwo | base `KuroSiwo` | CC BY 4.0 |
| UFRGS, água do RS em 06/05/2024 (Zenodo 14617475) | base `RS2024_construido` | CC BY 4.0 |

**Antes de publicar esta base**, as licenças "a conferir" precisam ser lidas na fonte.

## Cuidados para não errar a leitura

1. **Sem água vista não é seco.** Em `fcu_agua`, só vale onde `observado` é verdadeiro. Mesmo ali, telhado e rua estreita escondem água do satélite.
2. **Setor não é água.** É área de risco traçada em vistoria. Fora do setor também não é seco.
3. **Duas receitas de terreno.** `fcu_*` e `treino` usam a receita atual (z07.2r). `agua_e_setores` usa a anterior. Servem para comparar versões dentro da mesma base, não para juntar medidas.
4. **Tudo aqui já foi visto.** Nenhuma tabela serve como prova nova. A prova externa (R5) está guardada fora daqui, fechada.
5. **Célula sem resposta não é lugar seguro.** `respondida` e `motivo` dizem por que a conta não foi feita.
6. **A ordem de `treino` importa.** Ela faz parte do sorteio dos pontos que ensinam. Não reordene.
7. **`escore_f5_antiga`** é o da versão sem Brasil, a que passou por essas provas. Não é o da fórmula 1.

## Regras

- A `v1` está fechada. Mudou um dado, nasce a `v2`, com o motivo.
- Só entra o que a fórmula ou uma pergunta usa.
- Para conferir se nada mudou: `python -m motor.conferir`, na raiz.
- [montar.py](v1/montar.py) mostra de que arquivo do acervo antigo saiu cada coluna; fica como rastro e não roda aqui. [CONFERENCIA.json](v1/CONFERENCIA.json) traz a comparação com o acervo antigo, feita antes de qualquer limpeza.
