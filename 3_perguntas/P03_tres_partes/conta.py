"""P03: que parte da fórmula faz falta? Treina sem o lugar da prova, tira uma parte de cada vez e compara.

Lê só 1_base e motor. Uso, na raiz: python -X utf8 3_perguntas/P03_tres_partes/conta.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
from motor.ajuste import codigo, logistica, pesos_da_cheia  # noqa: E402
from motor.avaliacao import auc, auc_pares, grupos_proximos, intervalo, pares_vizinhos  # noqa: E402
from motor.formula import BASE, transformar  # noqa: E402

ENSINAM = ["MT12", "WorldFloods", "KuroSiwo"]
PROVAS = ENSINAM + ["T2_Brasil", "RS2024_construido"]
P = ["H0", "declive", "area_canal", "distancia", "H100"]
TRES = ["H0", "distancia", "H100"]
CONJUNTOS = {"cinco": P, "tres": TRES, "H0 e H100": ["H0", "H100"], **{p: [p] for p in P}, **{f"cinco sem {p}": [x for x in P if x != p] for p in P},
             "tres sem H0": ["distancia", "H100"], "tres sem H100": ["H0", "distancia"]}
SEMENTE, PARES, MIN = 20261223, 60000, 5


def esfera(d):
    a, b = np.radians(d.lat.to_numpy()), np.radians(d.lon.to_numpy())
    return 6371 * np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]


B = pd.read_parquet(BASE / "agua_e_setores.parquet").rename(columns={"H100": "altura_referencia"})  # nesta tabela a referência é sempre a H100
B[["evento", "grupo"]] = B[["evento", "grupo"]].astype(str)
B = {k: B[B.base == k].reset_index(drop=True) for k in PROVAS}
L = []
for alvo in PROVAS:
    d = B[alvo]
    t = pd.concat([B[k].assign(evento=k + ":" + B[k].evento) for k in ENSINAM if k != alvo], ignore_index=True)
    t = t[cKDTree(esfera(d)).query(esfera(t))[0] >= 100].reset_index(drop=True)       # nada a menos de 100 km ensina
    n = t.groupby("evento").classe.transform("sum")
    t = t[np.minimum(n, t.groupby("evento").classe.transform("size") - n) >= MIN].reset_index(drop=True)
    X, y, e = transformar(t, P), t.classe.to_numpy(int), codigo(t.evento)[1]
    mu, sd = X.mean(0), X.std(0)
    X, Z, w = (X - mu) / sd, (transformar(d, P) - mu) / sd, pesos_da_cheia(y, e)
    S = {}
    for nome, partes in CONJUNTOS.items():
        k = [P.index(p) for p in partes]
        S[nome] = Z[:, k] @ logistica(X[:, k], y.astype(float), w, e, penalidade=1 / len(y))
    for ev, idx in d.groupby("evento").indices.items():
        v = d.classe.to_numpy()[idx]
        if min(v.sum(), (1 - v).sum()) < MIN:
            continue
        g = d.iloc[idx]
        i, j = pares_vizinhos(g.lat, g.lon, v)
        perto = len(i) >= 30 and len(np.unique(i)) >= 5
        if perto and len(i) > PARES:
            q = np.random.default_rng(SEMENTE).choice(len(i), PARES, replace=False)
            i, j = i[q], j[q]
        L.append({"prova": alvo, "evento": ev, "grupo": g.grupo.iloc[0], "lat": g.lat.mean(), "lon": g.lon.mean(),
                  **{f"todos|{m}": auc(v, s[idx]) for m, s in S.items()}, **{f"vizinhos|{m}": auc_pares(s[idx], i, j) if perto else np.nan for m, s in S.items()}})
u = pd.DataFrame(L)
juntos = [np.where(u.prova == "RS2024_construido")[0], *u.groupby(["prova", "grupo"]).indices.values()]          # o RS de 2024 é uma cheia só
u["lugar"] = grupos_proximos(u.lat, u.lon, 100, juntos)
u.to_csv(AQUI / "notas.csv", index=False, lineterminator="\n")
num = [k for k in u if "|" in k]
g = u.groupby(["lugar", "prova", "grupo"])[num].mean().groupby("lugar").mean()
r = {"base": "v1", "eventos": len(u), "lugares": len(g), "confianca": 99.5}
for pv in ("todos", "vizinhos"):
    a = lambda m: g[f"{pv}|{m}"]  # noqa: E731
    dif = lambda x, z: intervalo(a(x) - a(z), 99.5, SEMENTE)  # noqa: E731
    r[pv] = {"nota": {m: round(float(a(m).mean()), 4) for m in ("cinco", "tres", "H0 e H100", *P)},
             "cinco-H100": dif("cinco", "H100"), "cinco-tres": dif("cinco", "tres"), "tres-H100": dif("tres", "H100"),
             "falta que cada parte faz nas cinco": {p: dif("cinco", f"cinco sem {p}") for p in P},
             "falta que cada parte faz nas tres": {"H0": dif("tres", "tres sem H0"), "distancia": dif("tres", "H0 e H100"), "H100": dif("tres", "tres sem H100")}}
(AQUI / "resultado.json").write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(r, ensure_ascii=False, indent=1))
