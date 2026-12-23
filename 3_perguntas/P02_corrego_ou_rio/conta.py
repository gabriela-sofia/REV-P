"""P02: dentro da comunidade, quem ordena melhor as áreas de risco, a altura do córrego (H0), a do rio (H100) ou a fórmula 1?

Lê só 1_base e motor. Uso, na raiz: python -X utf8 3_perguntas/P02_corrego_ou_rio/conta.py"""
import json
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
from motor.avaliacao import auc, intervalo  # noqa: E402
from motor.formula import BASE, carregar, escore  # noqa: E402

MIN = 5  # células dentro e fora do setor para a comunidade entrar
c = pd.read_parquet(BASE / "fcu_celulas.parquet", columns=["bloco", "linha", "coluna", "H0", "declive", "area_canal", "distancia", "altura_referencia"])
c["ponto_id"] = c.bloco.astype(str) + "_" + c.linha.astype(str) + "_" + c.coluna.astype(str)
s = pd.read_parquet(BASE / "fcu_setores.parquet")
q = s[s.respondida].merge(c.drop(columns=["bloco", "linha", "coluna"]), on="ponto_id", validate="one_to_one")
q["formula_1"], q["corrego"], q["rio"] = escore(q, carregar("formula_1")), -q.H0, -q.altura_referencia
M, r, notas = ["formula_1", "corrego", "rio"], {}, []
for fonte, tipo, conf, unidade in (("SGB", "fluvial", 98.3, "municipio"), ("SGB", "enxurrada", 95, "municipio"), ("SP", "fluvial", 95, "CD_FCU")):
    g0, L = q[(q.fonte == fonte) & (q[tipo] | ~q.algum)], []
    for f, g in g0.groupby("CD_FCU", observed=True):
        y = g[tipo].to_numpy()
        if y.sum() >= MIN and (~y).sum() >= MIN:
            L.append({"prova": f"{fonte}_{tipo}", "CD_FCU": f, "municipio": f"{g.UF.iloc[0]}{g.NM_MUN.iloc[0]}", **{m: auc(y, g[m]) for m in M}})
    t = pd.DataFrame(L)
    notas.append(t)
    por = lambda v: intervalo(v.groupby(t[unidade], sort=True).mean(), conf)  # noqa: E731
    r[f"{fonte}_{tipo}"] = {"comunidades": len(t), "confianca": conf, **{m: por(t[m]) for m in M},
                            "corrego-rio": por(t.corrego - t.rio), "formula_1-rio": por(t.formula_1 - t.rio), "formula_1-corrego": por(t.formula_1 - t.corrego)}
pd.concat(notas).to_csv(AQUI / "notas.csv", index=False, lineterminator="\n")
(AQUI / "resultado.json").write_text(json.dumps({"base": "v1", "formula": "formula_1", **r}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(r, ensure_ascii=False, indent=1))
