# PD01, emenda 1

Escrita **depois** da primeira rodada e antes desta. Motivo: a declividade desempatou no sentido físico (0,57), mas recebeu peso no sentido contrário. O ajuste da primeira rodada não era fiel ao da fórmula oficial, que tem intercepto por evento e peso igual entre água e seco dentro do evento. Defeito meu; a primeira rodada fica guardada e publicada como sensibilidade.

- **R1, treino fiel:** logística com intercepto por evento, peso igual por evento e metade para cada classe, L2 (C=1) só nos coeficientes. Passa a ser a leitura principal de "agrega".
- **R2, treino difícil:** a mesma regressão sobre diferenças entre pares água–seco a menos de 1 km no mesmo evento doador (até 3.000 por evento, peso igual por evento, sem intercepto).
- Mesmas provas, unidade, controles, doadores e critérios do protocolo. Retirada em R1: 10 comparações a 99,5%.
- Perguntas extras, na prova dos vizinhos, a 99%: R2 − R1; R2 − H100; R2 − (H0+H100+distância em R2). R2 só é candidata se vencer R1 e H100 ali e não perder mais de 0,005 na prova fácil. Mesmo assim seria candidata, não troca de fórmula.
- Favelas: R1 e R2, com e sem cada termo, nas FCUs com 5 pontos de cada classe; IC 95% por FCU, descritivo, uma cheia por estado.
