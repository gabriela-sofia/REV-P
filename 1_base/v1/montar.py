"""Como a base v1 foi montada, a partir do acervo antigo. Fica como rastro: depois da limpeza, só roda com o acervo do commit de origem.

Uso, na raiz do projeto: python -X utf8 1_base/v1/montar.py
Só seleciona, renomeia e comprime. Nenhuma medida é recalculada, arredondada ou preenchida; só a coordenada de fcu_celulas é guardada em precisão simples."""
from __future__ import annotations

import glob
import hashlib
import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
R = AQUI.parents[1]
LR = R / "local_runs"
sys.path[:0] = [str(R), str(R / "docs/confronto_empirico_20261223/scripts")]
warnings.filterwarnings("ignore")
FN = LR / "fcu-nacional-20261223"
NOMES = {"H0_m": "H0", "slope_deg": "declive", "Ar0_ref_km2": "area_canal", "dist_canal10_m": "distancia", "H100_m": "H100", "altura_sobre_o_mar_m": "altura_cota_zero"}
MEDIDAS = list(NOMES.values())
SAIDA: dict = {}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gravar(nome: str, t: pd.DataFrame, fontes: list) -> None:
    arq = AQUI / f"{nome}.parquet"
    if arq.exists():
        raise SystemExit(f"{arq.name} já existe; a v1 não se reescreve. Mudou o dado, crie a v2.")
    t.to_parquet(arq, index=False, compression="zstd")
    fontes = sorted({Path(f).resolve() for f in fontes})
    conj = hashlib.sha256("".join(f"{f.relative_to(R).as_posix()} {sha(f)}\n" for f in fontes).encode()).hexdigest()
    rel = [f.relative_to(R).as_posix() for f in fontes]
    SAIDA[nome] = {"linhas": len(t), "colunas": [str(c) for c in t.columns], "bytes": arq.stat().st_size, "sha256": sha(arq),
                   "fontes": rel if len(rel) <= 40 else [f"{len(rel)} arquivos em {Path(rel[0]).parent.as_posix()}/"], "sha256_das_fontes": conj}
    print(nome, len(t), round(arq.stat().st_size / 1e6, 1), "MB", flush=True)


def categorias(t, *cols):
    for c in cols:
        t[c] = t[c].astype("category")
    return t


def fcu_celulas():
    L, fontes = [], []
    for f in sorted(glob.glob(str(FN / "execucao/blocos/*__pontos.parquet"))):
        rel = f.replace("__pontos", "__relacao")
        d = pd.read_parquet(f).merge(pd.read_parquet(rel), on=["linha", "coluna"], how="left", validate="one_to_one")
        t = d[["linha", "coluna"]].astype("int16")
        t.insert(0, "bloco", Path(f).name[:7])
        t["CD_FCU"] = d.CD_FCU
        for a, b in {"lat_celula": "lat", "lon_celula": "lon", **NOMES, "altura_de_referencia_m": "altura_referencia"}.items():
            t[b] = d[a].astype("float32" if b in ("lat", "lon") else float)          # coordenada: erro de até meio metro; medida: exata
        t["referencia"], t["respondida"], t["motivo"] = d.referencia, d.respondida, d.motivo
        L.append(t)
        fontes += [f, rel]
    gravar("fcu_celulas", categorias(pd.concat(L, ignore_index=True), "bloco", "CD_FCU", "referencia", "motivo"), fontes)


def fcu_cadastro_e_poligonos():
    import geopandas as gpd
    f = FN / "execucao/FCUS_NACIONAIS.parquet"
    c = pd.read_parquet(f)
    fora = {"geometry", "pacote", "receita_sha256", "blocos_concluidos", "estado_execucao", "estado_observacao"}
    gravar("fcu_cadastro", c[[k for k in c if k not in fora and not k.startswith(("escore_", "observacao_"))]], [f])
    g = FN / "preparo/geometrias_nacionais.parquet"
    p = gpd.read_parquet(g)
    gravar("fcu_poligonos", p[["cd_fcu", "geometry"]].rename(columns={"cd_fcu": "CD_FCU"}), [g])


def fcu_agua():
    from scripts.evo01 import nucleo as N
    f = LR / "f5-fcu-atributos-20261216/pontos_fcu.parquet"
    p = pd.read_parquet(f, columns=["ponto_id", "coorte", "CD_FCU", "episodio", "lat", "lon", "observado", "y"])
    terr = glob.glob(str(LR / "evo01-20261223/terreno/*.parquet"))
    d = pd.concat([pd.read_parquet(x) for x in terr])
    d = d[d.conjunto == "fcu"]
    d["altura_referencia"], mar = N.referencia(d.H100_m, d.situacao100, d.altura_sobre_o_mar_m)
    d["referencia"] = np.where(~np.isfinite(d.altura_referencia), "", np.where(mar, "cota_zero_do_produto", "canal_100km2"))
    d = d.rename(columns=NOMES)[["ponto_id", *MEDIDAS, "altura_referencia", "referencia"]]
    t = p.merge(d, on="ponto_id", how="left", validate="one_to_one", indicator=True)
    if not (t.pop("_merge") == "both").all():
        raise SystemExit("ponto de água sem medida correspondente")
    t = t.rename(columns={"y": "agua_vista"})
    gravar("fcu_agua", categorias(t, "coorte", "CD_FCU", "episodio", "referencia"), [f, *terr])


def fcu_setores():
    f = LR / "investigacao-nacional-fcus/setores_celulas.parquet"
    gravar("fcu_setores", categorias(pd.read_parquet(f).drop(columns=["bloco"]), "CD_FCU", "fonte", "UF", "NM_MUN"), [f])


def treino():
    from scripts.desenvolvimento_z import vetores_z07 as vz
    from scripts.ems import trf02_candidata as tc2
    from scripts.evo01 import nucleo as N
    from scripts.interpretacao_classes import base_dev as bd
    b = N.base()
    t, *_ = N.quadro(b[b.pop_a | b.costa], "grupo_original")
    z = t.rename(columns={f"z_{k}": v for k, v in NOMES.items()} | {"altura_sobre_o_mar_m": "altura_cota_zero", "evento_id": "evento", "grupo_original": "grupo"})
    h, usa = N.referencia(z.H100, z.situacao100, z.altura_cota_zero)
    z["altura_referencia"] = np.where(usa, h, z.H100)
    z["referencia"] = np.where(usa, "cota_zero_do_produto", "canal_100km2")
    z["declive"] = z.declive.clip(lower=0)
    z = z[["ponto_id", "evento", "grupo", "bloco", "fonte", "classe", "lat", "lon", *MEDIDAS, "altura_referencia", "referencia", "construido_frac"]]
    if not z.ponto_id.is_monotonic_increasing:
        raise SystemExit("a ordem do treino mudou; ela faz parte do sorteio")
    gravar("treino", categorias(z, "evento", "grupo", "bloco", "fonte", "referencia"), [*tc2.partes_corrigidas(), bd.FASE0, bd.DS06, *glob.glob(str(vz.CONTEXTO / "*.parquet"))])


ROTULO = {"SGB_AB": "setor de risco do SGB", "SGB_C": "setor de risco do SGB", "SP_chamados": "chamado de alagamento da prefeitura"}


def agua_e_setores():
    import ce01
    L = []
    for nome, d in ce01.bases().items():
        if nome == "DEV":                                                  # já está em treino
            continue
        d = d.copy()
        cob = ce01.cobertura(d) if {"wc", "constr"} & set(d.columns) else np.full(len(d), "", object)
        t = d.rename(columns={"ev": "evento", "gr": "grupo", "y": "classe", "Ar0": "area_canal", "dist": "distancia", "F": "escore_f5_antiga"})
        t.insert(0, "base", nome)
        t["cobertura"], t["rotulo"] = cob, ROTULO.get(nome, "água de satélite")
        L.append(t[["base", "rotulo", "evento", "grupo", "classe", "lat", "lon", "H0", "declive", "area_canal", "distancia", "H100", "cobertura", "escore_f5_antiga"]])
    fontes = [LR / p for p in ("fisica-gfi/fase4/modelos.pkl", "mt12-replicacao-externa/v1/avaliacao/predicoes.parquet", "fisica-gfi/fase4/mt12_canal_de_referencia.parquet",
              "testes-fortes/v1/t2_confirmatorio_gdacs/execucao/predicoes.parquet", "validacao-global/vg04_kurosiwo/atributos_E.parquet",
              *(f"validacao-global/vg01_worldfloods/{k}_{o}.parquet" for k in ("atributos", "escores") for o in "ABD"),
              *(f"fisica-urbana/{p}" for p in ("r06_sgb_nacional/atributos_ondaA.parquet", "r06_sgb_nacional/atributos_ondaB.parquet", "r10_sgb_reserva_externa/atributos_ondaC.parquet",
                                               "r11_ufrgs_rs2024/atributos.parquet", "r02_sp_distancia/atributos.parquet")))]
    t = pd.concat(L, ignore_index=True)
    t["classe"] = t.classe.astype("int8")
    gravar("agua_e_setores", categorias(t, "base", "rotulo", "evento", "grupo", "cobertura"), fontes)


if __name__ == "__main__":
    if (AQUI / "MANIFESTO.json").exists():
        raise SystemExit("a v1 já está fechada")
    for passo in (fcu_celulas, fcu_cadastro_e_poligonos, fcu_agua, fcu_setores, treino, agua_e_setores):
        passo()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=R, capture_output=True, text=True, check=True).stdout.strip()
    m = {"base": "v1", "montada_em_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit_de_origem": commit, "codigo_sha256": sha(__file__), "tabelas": SAIDA}
    (AQUI / "MANIFESTO.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("total", round(sum(v["bytes"] for v in SAIDA.values()) / 1e6, 1), "MB")
