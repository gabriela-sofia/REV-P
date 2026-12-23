"""Aprende os pesos. Cada evento pesa 1, metade água e metade seco, com um ponto de partida próprio por evento, que não entra no escore.

motor/conferir.py prova que ele devolve os pesos guardados em 2_formula."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from motor.formula import transformar

TETO, SEMENTE, PENALIDADE = 400, 20261010, 1e-4       # até 400 pontos por evento e classe
NIVEIS = np.linspace(.005, .995, 121)                 # cortes candidatos


def codigo(v) -> tuple[np.ndarray, np.ndarray]:
    return np.unique(np.asarray(v, str), return_inverse=True)


def amostra(y, e) -> np.ndarray:
    """Linhas que ensinam. A ordem da tabela faz parte do sorteio: a base v1 já vem ordenada por ponto_id."""
    r = np.random.default_rng(SEMENTE).random(len(y))
    o = np.lexsort((r, y, e))
    k = e[o] * 2 + y[o]
    ini = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    pos = np.arange(len(o)) - np.repeat(ini, np.diff(np.r_[ini, len(o)]))
    return np.sort(o[pos < TETO])


def pesos_da_cheia(y, e) -> np.ndarray:
    c = np.bincount(e * 2 + y, minlength=2 * (e.max() + 1))
    return .5 / c[e * 2 + y] / len(np.unique(e))


def logistica(x, y, w, e, passos=60, tol=1e-9, penalidade=PENALIDADE) -> np.ndarray:
    n_e, p = e.max() + 1, x.shape[1]
    b, a = np.zeros(p), np.zeros(n_e)

    def perda(a, b):
        s = a[e] + x @ b
        return np.sum(w * (np.logaddexp(0, s) - y * s)) + .5 * penalidade * b @ b
    f = perda(a, b)
    for _ in range(passos):
        q = expit(a[e] + x @ b)
        r, h = w * (q - y), w * q * (1 - q)
        ga, gb = np.bincount(e, r, n_e), x.T @ r + penalidade * b
        d = np.bincount(e, h, n_e) + 1e-15
        c = np.column_stack([np.bincount(e, h * x[:, j], n_e) for j in range(p)])
        S = (x * h[:, None]).T @ x + penalidade * np.eye(p) - c.T @ (c / d[:, None])
        db = np.linalg.solve(S, gb - c.T @ (ga / d))
        da = (ga - c @ db) / d
        t = 1.0
        while t > 1e-6:
            f1 = perda(a - t * da, b - t * db)
            if f1 <= f + 1e-15:
                break
            t /= 2
        a, b, f = a - t * da, b - t * db, f1
        if max(np.abs(ga).max(), np.abs(gb).max()) < tol:
            return b
    if max(np.abs(ga).max(), np.abs(gb).max()) >= 100 * tol:
        raise RuntimeError("o ajuste não convergiu")
    return b


def _pesos(X, y, e) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = X.mean(0), X.std(0, ddof=1)
    e = np.unique(e, return_inverse=True)[1]
    return logistica((X - mu) / sd, y.astype(float), pesos_da_cheia(y, e), e), mu, sd


def corte(s, y, e, g, am) -> float:
    """O corte que melhor separa água de seco, em média de grupos. Empate, depois de arredondar a 10 casas: o mais baixo."""
    niveis = np.quantile(s[am], NIVEIS)
    k, n_e, K = np.searchsorted(niveis, s, "right"), e.max() + 1, len(NIVEIS)
    h = np.bincount((e * 2 + y) * (K + 1) + k, minlength=2 * n_e * (K + 1)).reshape(n_e, 2, K + 1).astype(float)
    acima = h[:, :, ::-1].cumsum(2)[:, :, ::-1][:, :, 1:] / h.sum(2, keepdims=True)
    g_do_e = np.zeros(n_e, int)
    g_do_e[e] = g
    n = np.bincount(g_do_e)[:, None]
    agua, seco = (np.stack([np.bincount(g_do_e, acima[:, c, j]) for j in range(K)], 1) / n for c in (1, 0))
    return float(niveis[int(np.round((agua - seco).mean(0), 10).argmax())])


def ajustar(treino, partes) -> dict:
    """Uma versão da fórmula, com todos os pontos que ensinam."""
    X, y = transformar(treino, partes), treino["classe"].to_numpy(int)
    (_, e), (_, g) = codigo(treino["evento"]), codigo(treino["grupo"])
    am = amostra(y, e)
    b, mu, sd = _pesos(X[am], y[am], e[am])
    s = ((X - mu) * (b / sd)).sum(1)
    return {"partes": list(partes), "peso": b.tolist(), "media": mu.tolist(), "desvio": sd.tolist(), "corte": corte(s, y, e, g, am),
            "pontos": len(y), "linhas_que_ensinam": len(am), "eventos": int(e.max() + 1), "grupos": int(g.max() + 1)}


def escore_retido(treino, partes, por="bloco") -> np.ndarray:
    """Escore de cada ponto vindo de um ajuste que não viu o território dele."""
    X, y = transformar(treino, partes), treino["classe"].to_numpy(int)
    (_, e), (_, g) = codigo(treino["evento"]), codigo(treino[por])
    am, s = amostra(y, e), np.full(len(y), np.nan)
    for f in range(g.max() + 1):
        t = am[g[am] != f]
        b, mu, sd = _pesos(X[t], y[t], e[t])
        s[g == f] = ((X[g == f] - mu) * (b / sd)).sum(1)
    return s
