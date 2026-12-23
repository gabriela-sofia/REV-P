"""A conta da fórmula: escore = soma de peso · (T(medida) − média) / desvio. Escore maior = mais propenso."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "1_base/v1"
VERSOES = RAIZ / "2_formula/versoes"

# parte: (coluna na base, transformação)
PARTES = {
    "H0": ("H0", np.log1p),
    "declive": ("declive", np.log1p),
    "area_canal": ("area_canal", np.log),
    "distancia": ("distancia", np.log1p),
    "H100": ("altura_referencia", np.log1p),   # canal de 100 km² ou, se o caminho chega antes ao plano de cota zero, a altura sobre ele
}


def carregar(versao: str) -> dict:
    return json.loads((VERSOES / versao / "pesos.json").read_text(encoding="utf-8"))


def transformar(tabela, partes) -> np.ndarray:
    """Uma coluna por parte. Medida ausente ou fora do domínio fica sem valor; nada é preenchido."""
    with np.errstate(all="ignore"):
        x = np.column_stack([PARTES[p][1](np.asarray(tabela[PARTES[p][0]], float)) for p in partes])
    return np.where(np.isfinite(x), x, np.nan)


def parcelas(tabela, versao: dict) -> np.ndarray:
    x = transformar(tabela, versao["partes"])
    return (x - np.asarray(versao["media"])) * (np.asarray(versao["peso"]) / np.asarray(versao["desvio"]))


def escore(tabela, versao: dict) -> np.ndarray:
    return parcelas(tabela, versao).sum(1)
