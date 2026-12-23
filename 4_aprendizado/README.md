# O que aprendemos

> Os documentos e commits citados são do acervo antigo do projeto, que fica fora deste repositório. O trecho de onde saiu cada número está copiado no [LIVRO.csv](LIVRO.csv).

Uma página por frente encerrada. Serve para seguir em frente sem repetir teste e sem guardar centenas de gigabytes.

| Página | Em uma frase |
|---|---|
| [01 Contra a altura simples](01_contra_a_altura_simples.md) | ganha da altura do córrego; contra a do rio grande, o ganho é pequeno ou não aparece |
| [02 Receita do terreno](02_receita_do_terreno.md) | peso e receita andam juntos |
| [03 Mudar a fórmula](03_mudar_a_formula.md) | com as mesmas cinco medidas, outra conta rende quase nada |
| [04 Radar](04_radar.md) | mostra onde a água está; não ensinou a física |
| [05 Imagem e contexto](05_imagem_e_contexto.md) | ajudou lá fora, piorou nos setores brasileiros |
| [06 Chuva](06_chuva.md) | diz quando, não onde |
| [07 Sensores de rua](07_sensores_de_rua.md) | água de rua é outro problema |
| [08 Ruas do Recife](08_ruas_do_recife.md) | rua longa tem mais relato |
| [09 Setores de risco](09_setores_de_risco.md) | concorda com o campo; enxurrada é diferente |
| [10 Encostas de Petrópolis](10_encostas_de_petropolis.md) | não superou o declive |
| [11 Cortes e faixas](11_corte_e_faixas.md) | comparar com os vizinhos vale mais que um número fixo |
| [12 Dimensão social](12_dimensao_social.md) | sem registro não é sem problema |
| [13 Lugar novo](13_lugar_novo.md) | ainda falta a prova externa |
| [As 16 versões](versoes_da_formula.md) | que ajuste produziu cada número antigo |

## Como rastrear um número

O código entre colchetes, como `[A03]`, é uma linha do [LIVRO.csv](LIVRO.csv). Ela traz o número com o intervalo, o limite, o documento, **o trecho exato do original**, o commit e onde achar o dado de novo. Para abrir um original, mesmo que ele saia da pasta:

`git show 722a0910:caminho/do/documento.md`

Para conferir tudo: `python 4_aprendizado/conferir.py`, na raiz. A conferência procura o trecho no original e cada número no trecho. **Ela prova que a cópia é fiel, não que o estudo antigo estava certo.**

## Como ler

- **Indecidível** não é empate: os dados não bastaram.
- **Ganho excluído:** se existe, é menor que o que decidimos considerar relevante.
- **Desenvolvimento:** dado já visto. Orienta, não confirma.
- Os números são diferenças de AUC, salvo quando a frase diz outra coisa. AUC mede ordem, não porcentagem de acerto.
- Os intervalos têm níveis diferentes de estudo para estudo; o original diz qual.

## O que não está aqui

O que ainda está em aberto nas comunidades (PD01, NF01, CE01) fica em `2_formula` e nas perguntas. Resultados secundários ficam só nos originais.
