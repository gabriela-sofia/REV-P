"""Confere o aprendizado. Uso, na raiz: python 4_aprendizado/conferir.py [pasta do acervo antigo]

1. cada número do achado está no trecho original copiado no LIVRO.csv;
2. cada número das páginas vem de um achado citado na mesma linha;
3. nenhum achado fica fora das páginas.

Com a pasta do acervo antigo, confere também que o trecho existe, letra por letra, no documento e no commit citados,
e que as 16 versões são iguais às da especificação."""
from __future__ import annotations

import csv
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

AQUI = Path(__file__).resolve().parent
ACERVO = Path(sys.argv[1]) if len(sys.argv) > 1 else None
NUM = re.compile(r"(?<!\d)(?<!\d[,.])[-+]?\d+(?:\.\d{3})*(?:,\d+)?")
FORA = re.compile(r"\]\([^)]*\)|https?://\S+|`[^`]*`|\[[A-M]\d\d\]")       # links, código e identificadores não são números do texto


def numeros(t: str) -> set[str]:
    """Números com sinal de menos; ponto decimal vira vírgula e ponto de milhar some."""
    t = re.sub(r"(?<![\d.,])0\.(?=\d)", "0,", t.replace("−", "-"))
    return {n.replace(".", "") for n in NUM.findall(t)}


def sem_fonte(ditos: set[str], fonte: set[str]) -> set[str]:
    """O sinal conta: menos só casa com menos, mais não casa com menos. Número sem sinal casa pelo valor."""
    aceita = {"-": ("-",), "+": ("+", "")}
    return {n for n in ditos if not any(s + n.lstrip("+-") in fonte for s in aceita.get(n[0], ("", "+", "-")))}


@lru_cache
def original(doc: str, commit: str) -> str:
    r = subprocess.run(["git", "show", f"{commit}:{doc}"], cwd=ACERVO, capture_output=True)
    if r.returncode:
        raise SystemExit(f"{doc} não existe em {commit}")
    return r.stdout.decode("utf-8").replace("\r\n", "\n")


def main() -> int:
    livro = {r["id"]: r for r in csv.DictReader((AQUI / "LIVRO.csv").open(encoding="utf-8-sig"))}
    erros = []
    for i, r in livro.items():
        if ACERVO and r["trecho_no_original"] not in original(r["documento"], r["commit"]):
            erros.append(f"{i}: trecho não está no original")
        if falta := sem_fonte(numeros(r["numero"]), numeros(r["trecho_no_original"])):
            erros.append(f"{i}: número fora do trecho {sorted(falta)}")
        if ACERVO and (falta := sem_fonte(numeros(r["achado"] + " " + r["limite"]), numeros(original(r["documento"], r["commit"])))):
            erros.append(f"{i}: número do contexto não aparece no documento {sorted(falta)}")
    usados, paginas = set(), sorted(AQUI.glob("[0-9][0-9]_*.md"))
    for p in paginas:
        for k, linha in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            ids = set(re.findall(r"\[([A-M]\d\d)\]", linha))
            usados |= ids
            if ids - set(livro):
                erros.append(f"{p.name}:{k}: achado inexistente {ids - set(livro)}")
            if any(livro[i]["pagina"] != p.name[:2] for i in ids & set(livro)):
                erros.append(f"{p.name}:{k}: achado de outra página")
            tem = set().union(*(numeros(livro[i]["trecho_no_original"]) for i in ids & set(livro)))
            contexto = set().union(*(numeros(livro[i]["achado"] + " " + livro[i]["limite"]) for i in ids & set(livro)))
            ditos = numeros(FORA.sub(" ", linha)) if ids or re.search(r"\d,\d|\d%", linha) else set()
            soltos = sem_fonte({n for n in ditos if "," in n or re.search(rf"(?<!\d){n}%", linha.replace("−", "-")) or (len(n) > 3 and not re.fullmatch(r"20[12]\d", n))}, tem) | sem_fonte({n for n in ditos if not re.fullmatch(r"20[12]\d", n)}, tem | contexto)
            if soltos:
                erros.append(f"{p.name}:{k}: número sem fonte na linha {sorted(soltos)}")
        for alvo in re.findall(r"\]\((?!http)([^)#]+)\)", p.read_text(encoding="utf-8")):
            if not (p.parent / alvo).exists():
                erros.append(f"{p.name}: link quebrado {alvo}")
    espec = original("docs/ems_execucao_20261219/ESPECIFICACAO_FORMULA_POR_VERSAO_20261223.md", "722a0910").splitlines() if ACERVO else None
    linhas = [x for x in (AQUI / "versoes_da_formula.md").read_text(encoding="utf-8").splitlines() if re.match(r"\| M\d", x)]
    if len(linhas) != 29 or (ACERVO and set(linhas) - set(espec)):
        erros.append("versoes_da_formula.md difere da especificação")
    if set(livro) - usados:
        erros.append(f"achados fora das páginas: {sorted(set(livro) - usados)}")
    print(f"{len(livro)} achados, {len({r['documento'] for r in livro.values()})} documentos, {len(paginas)} páginas")
    print("\n".join(erros) or ("tudo confere, também com o acervo" if ACERVO else "tudo confere"))
    return bool(erros)


if __name__ == "__main__":
    sys.exit(main())
