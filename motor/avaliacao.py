"""Mede ordem: em quantos pares água–seco o ponto com água recebe escore maior. 0,5 é sorteio."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata


def auc(y, s) -> float:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def auc_por_unidade(tabela: pd.DataFrame, s, unidade, minimo=1) -> pd.Series:
    """Uma nota por unidade; as sem os dois lados ficam fora, e quem chama deve contá-las."""
    t = pd.DataFrame({"y": tabela["classe"].to_numpy(int), "s": np.asarray(s, float), "u": pd.Series(np.asarray(unidade, str))})
    r = {u: auc(d.y, d.s) for u, d in t.groupby("u") if min(d.y.sum(), (1 - d.y).sum()) >= minimo}
    return pd.Series(r, dtype=float)


def auc_pares(s, i, j) -> float:
    """O mesmo, em pares escolhidos: i é água, j é seco. Empate vale meio acerto."""
    a, b = np.asarray(s)[i], np.asarray(s)[j]
    return float(((a > b) + .5 * (a == b)).mean())


def pares_vizinhos(lat, lon, y, raio_m=1000) -> tuple[np.ndarray, np.ndarray]:
    """Todos os pares água–seco a menos de raio_m."""
    lat, lon, y = np.asarray(lat, float), np.asarray(lon, float), np.asarray(y)
    xy = np.c_[lon * np.cos(np.radians(lat.mean())) * 111320, lat * 110570]
    p, n = np.where(y == 1)[0], np.where(y == 0)[0]
    viz = cKDTree(xy[n]).query_ball_point(xy[p], raio_m)
    i = np.repeat(p, [len(q) for q in viz])
    return i, n[np.concatenate([np.asarray(q, int) for q in viz]).astype(int)] if len(i) else np.array([], int)


def intervalo(v, conf=95., semente=20261224, repeticoes=2000) -> dict:
    """Média por unidade e intervalo por reamostragem das unidades. Com menos de 8 unidades não há intervalo."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    r = {"unidades": len(v), "media": round(float(v.mean()), 4) if len(v) else None}
    if len(v) >= 8:
        b = np.random.default_rng(semente).choice(v, (repeticoes, len(v))).mean(1)
        r["ic"] = [round(float(z), 4) for z in np.percentile(b, [(100 - conf) / 2, 50 + conf / 2])]
    return r


def grupos_proximos(lat, lon, km=100, ligar=()) -> np.ndarray:
    """Eventos a menos de km um do outro contam como um lugar só; `ligar` traz listas de posições que também ficam juntas."""
    a, b = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    pai = list(range(len(a)))

    def raiz(k):
        while pai[k] != k:
            k = pai[k]
        return k
    for i, j in cKDTree(6371 * np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]).query_pairs(km):
        pai[raiz(i)] = raiz(j)
    for g in ligar:
        for k in g[1:]:
            pai[raiz(k)] = raiz(g[0])
    return np.array([raiz(k) for k in range(len(a))])
