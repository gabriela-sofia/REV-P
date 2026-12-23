# REV-P

Uma conta que diz, para qualquer coordenada, quão propenso o lugar é a inundar pela forma do terreno, e que mostra de onde saiu a resposta. O foco são as **favelas e comunidades urbanas do Brasil**, onde há poucos registros.

## O que vale hoje (24/12/2026)

| | Versão | Onde |
|---|---|---|
| **Base** | base 1: sete tabelas, 98 MB | [fichas](1_base/FICHAS.md) |
| **Fórmula** | fórmula 1, com cinco partes (no artigo, F5-mar) | [estado](2_formula/ESTADO.md) |
| **Em avaliação** | candidata 2, com três partes | [por quê](2_formula/versoes/candidata_2/POR_QUE.md) |
| **Pergunta em andamento** | o que separa um ponto do vizinho dentro da comunidade? | [P01](3_perguntas/P01_vizinhos/PERGUNTA.md) |

## O que sabemos e o que não sabemos

- A fórmula 1 foi calculada em 2.268.080 células das 12.348 comunidades; 98% tiveram resposta. **Isso é cobertura, não acerto.**
- Dentro das comunidades, a ordem concorda com áreas de risco oficiais (0,690 no país; 0,5 é sorteio). Ela **não ganhou** da melhor altura sozinha.
- Três partes deram a mesma nota que cinco em dados já vistos. Falta dado novo.
- **Ainda não houve prova externa.** O escore ordena lugares; não é chance de inundar, nem previsão. Ficar sem resposta não quer dizer lugar seguro.

## As pastas

| Pasta | O que tem |
|---|---|
| [`1_base`](1_base/FICHAS.md) | tudo o que o projeto usa como dado, e só isso |
| [`2_formula`](2_formula/ESTADO.md) | a fórmula parte por parte e as versões |
| [`3_perguntas`](3_perguntas/README.md) | uma pasta por pergunta: escrita antes, conta e resposta |
| [`4_aprendizado`](4_aprendizado/README.md) | o que cada frente encerrada ensinou, com 85 números rastreados |
| `motor` | o código que calcula, ajusta e avalia |

As regras estão em [ESTRUTURA.md](ESTRUTURA.md).

## Conferir que está tudo certo

```bash
pip install -r requirements.txt
python -X utf8 4_aprendizado/conferir.py
python -X utf8 -m motor.conferir
python -X utf8 3_perguntas/P02_corrego_ou_rio/conta.py
python -X utf8 3_perguntas/P03_tres_partes/conta.py
```

O primeiro comando roda com o que está aqui. Os outros três precisam das tabelas da base, que **ainda não são públicas**: falta conferir a licença de algumas fontes. O [manifesto](1_base/v1/MANIFESTO.json) guarda a impressão digital de cada uma. Python 3.10.

Projeto de pesquisa de Gabriela Sofia, em desenvolvimento.
