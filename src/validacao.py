"""Roda o detector (a) nas células sorteadas e (b) em volta de quadras OSM para medir recall."""

from __future__ import annotations

import os

import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from .amostragem import LADO_TILES, osm_descobertas
from .detector import _dist_m, detectar
from .geo import DADOS, RAIZ, Z, latlon_para_pixel
from .imagens import mosaico

RES = RAIZ / os.environ.get("QUADRAS_SAIDA", "resultados")  # --rapido grava em resultados_rapido/
RAIO_MATCH_M = 20.0  # detecção a <= 20 m do ponto OSM conta como a mesma quadra (ponto OSM = centróide do polígono, que pode cobrir 2+ quadras)


def conf_max_no_raio(deteccoes_perto: str, raio: float = RAIO_MATCH_M) -> float:
    """Maior confiança entre as detecções dentro do raio (0 se nenhuma)."""
    return max([c for d, c in json.loads(deteccoes_perto) if d <= raio], default=0.0)


def detectar_celulas(amostra: pd.DataFrame, saida=RES / "deteccoes_amostra.csv") -> pd.DataFrame:
    """Detecções (conf >= 0.10) em cada célula da amostra. Retomável: pula células já feitas."""
    RES.mkdir(exist_ok=True)
    feitas = pd.read_csv(saida) if saida.exists() else pd.DataFrame(columns=["cx", "cy"])
    ja = set(zip(feitas.cx, feitas.cy)) if len(feitas) else set()
    vazias = RES / "celulas_processadas.csv"
    proc = set(map(tuple, pd.read_csv(vazias)[["cx", "cy"]].values)) if vazias.exists() else set()
    linhas = feitas.to_dict("records")
    for r in tqdm(list(amostra.itertuples()), desc="células"):
        if (r.cx, r.cy) in proc:
            continue
        img = mosaico(r.cx * LADO_TILES, r.cy * LADO_TILES, LADO_TILES, LADO_TILES)
        for d in detectar(img, r.cx * LADO_TILES, r.cy * LADO_TILES):
            linhas.append(dict(cx=r.cx, cy=r.cy, **d))
        proc.add((r.cx, r.cy))
        pd.DataFrame(linhas, columns=["cx", "cy", "lat", "lon", "conf", "comp_m", "larg_m"]).to_csv(saida, index=False)
        pd.DataFrame(sorted(proc), columns=["cx", "cy"]).to_csv(vazias, index=False)
    return pd.read_csv(saida)


def recall_osm(n: int = 200, semente: int = 42, saida=RES / "recall_osm.csv") -> pd.DataFrame:
    """Para n quadras OSM sorteadas, baixa 4×4 tiles em volta e registra as detecções a <= 40 m do ponto OSM."""
    osm = osm_descobertas()
    osm = osm.iloc[np.random.default_rng(semente).permutation(len(osm))[:n]]
    linhas = []
    for r in tqdm(list(osm.itertuples()), desc="recall OSM"):
        px, py = latlon_para_pixel(r.lat, r.lon, Z)
        tx, ty = int(px // 256) - 1, int(py // 256) - 1  # quadra fica no 2º tile: longe das bordas
        dets = detectar(mosaico(tx, ty, 4, 4), tx, ty)
        ponto = dict(lat=r.lat, lon=r.lon)
        # guarda (distância, confiança) de todas as detecções a <= 40 m: o raio de casamento é escolhido depois
        perto = [(round(_dist_m(d, ponto), 1), round(d["conf"], 3)) for d in dets if _dist_m(d, ponto) <= 40]
        linhas.append(dict(osm_tipo=r.osm_tipo, osm_id=r.osm_id, lat=r.lat, lon=r.lon,
                           deteccoes_perto=json.dumps(perto)))
    out = pd.DataFrame(linhas)
    out.to_csv(saida, index=False)
    return out
