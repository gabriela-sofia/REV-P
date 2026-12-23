"""Prova que base, fórmula e motor continuam sendo os mesmos. Não usa nada do acervo antigo.

Uso, na raiz do projeto: python -m motor.conferir"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from motor.ajuste import ajustar
from motor.formula import BASE, VERSOES, carregar, escore

TOL = 1e-9
# Suplemento S3 do artigo V11, tabela S3.8: ponto Recife 0, sem canal de 100 km² antes do plano de cota zero
EXEMPLO = ({"H0": 0.043450356, "declive": 0.128640518, "area_canal": 0.237168430, "distancia": 2858.198733468, "altura_referencia": 2.574718237}, 0.546563147)


def main() -> int:
    falhas = []

    def ver(nome, ok, detalhe=""):
        print("ok   " if ok else "FALHA", nome, detalhe)
        if not ok:
            falhas.append(nome)
    m = json.loads((BASE / "MANIFESTO.json").read_text(encoding="utf-8"))["tabelas"]
    for nome, x in m.items():
        ver(f"base: {nome}", hashlib.sha256((BASE / f"{nome}.parquet").read_bytes()).hexdigest() == x["sha256"], f"{x['linhas']} linhas")
    sobra = {p.stem for p in BASE.glob("*.parquet")} ^ set(m)
    ver("base: nenhuma tabela fora do manifesto", not sobra, str(sobra or ""))
    t = pd.read_parquet(BASE / "treino.parquet")
    for v in sorted(p.name for p in VERSOES.iterdir() if (p / "pesos.json").exists()):
        g = carregar(v)
        r = ajustar(t, g["partes"])
        dif = max(float(np.abs(np.asarray(r[k]) - np.asarray(g[k])).max()) for k in ("peso", "media", "desvio", "corte"))
        ver(f"fórmula: {v} sai da base", dif < TOL and all(r[k] == g[k] for k in ("pontos", "linhas_que_ensinam", "eventos", "grupos")), f"maior diferença {dif:.1e}")
    s = float(escore(pd.DataFrame([EXEMPLO[0]]), carregar("formula_1"))[0])
    ver("motor: exemplo do artigo", abs(s - EXEMPLO[1]) < 1e-7, f"{s:.9f}")
    print("tudo confere" if not falhas else f"{len(falhas)} falha(s)")
    return bool(falhas)


if __name__ == "__main__":
    sys.exit(main())
