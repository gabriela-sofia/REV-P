# Como o projeto é organizado

**Uma base leve, uma fórmula em versões, perguntas que tentam melhorá-la e o que aprendemos no caminho.** Cada coisa tem um lugar só.

```text
REV-P/
├── README.md          que base vale, que fórmula vale, que pergunta está aberta
├── 1_base/            tudo o que o projeto usa como dado, e só isso
├── 2_formula/         a fórmula parte por parte e cada versão com o seu porquê
├── 3_perguntas/       uma pasta por pergunta
├── 4_aprendizado/     uma página por frente encerrada
└── motor/             um código só: calcular, ajustar e avaliar
```

## 1. A base
1. Só entra o que a fórmula ou uma pergunta usa. A ficha diz quem usa.
2. Mapa em imagem não entra. Vira medida em tabela, com endereço, data, receita e impressão digital.
3. Cada linha diz seu papel: ensina, já foi usada em prova, ou contexto. Prova ainda fechada nunca entra.
4. Mudou o dado, nasce a `v2`, com o motivo. A `v1` não é editada.

## 2. A fórmula
Há **uma versão que vale** e, no máximo, uma candidata. Uma versão só muda se:
1. a pergunta foi escrita antes da conta;
2. o ganho aparece em lugares deixados de fora;
3. o `POR_QUE.md` diz o que entrou, o que saiu e o que ela perde.

## 3. As perguntas
1. `PERGUNTA.md` vem antes da conta: o que se quer saber, com que dado, e que resultado mudaria a fórmula.
2. `conta.py` só lê `1_base` e `motor`.
3. `resultado.json` sai da conta, e `RESPOSTA.md` cabe em uma página.
4. Uma pergunta em execução por vez. Ela muda a fórmula, vira aprendizado ou fica aberta, dizendo que dado falta.

## 4. O aprendizado
O que perguntamos, o que deu, o limite e quando valeria voltar. Cada número aponta para uma linha do `LIVRO.csv`, com o trecho original.

## Todo número novo cita três coisas
**base, fórmula e motor.** Com elas, qualquer pessoa refaz a conta.

## O que ainda falta
- **Medir um lugar novo com o `motor`.** Hoje ele calcula a fórmula a partir de medidas prontas.
- **Publicar as tabelas da base.** Antes, é preciso ler as licenças marcadas "a conferir" nas [fichas](1_base/FICHAS.md).
- **Prova externa** ([P05](3_perguntas/P05_lugar_novo/PERGUNTA.md)).
