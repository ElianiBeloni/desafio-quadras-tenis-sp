"""Grade de células, estratos por densidade OSM e sorteio da amostra.

Célula = bloco 8×8 tiles z18 (2048×2048 px ≈ 1,12 km × 1,12 km ≈ 1,25 km²).
Estratos (pela contagem OSM da célula, que conhecemos para TODAS as células):
  0 quadras OSM | 1–2 | 3 ou mais.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from shapely import contains_xy

from .geo import DADOS, Z, latlon_para_pixel, limite_municipio, pixel_para_latlon

LADO_TILES = 8
LADO_PX = LADO_TILES * 256
NOMES_ESTRATO = {0: "0 OSM", 1: "1-2 OSM", 2: "3+ OSM"}


def estrato(n_osm: int) -> int:
    return 0 if n_osm == 0 else (1 if n_osm <= 2 else 2)


def osm_descobertas() -> pd.DataFrame:
    """Quadras OSM sem tag de cobertura (covered/indoor = yes são excluídas: não aparecem no satélite)."""
    o = pd.read_csv(DADOS / "osm_quadras.csv")
    coberta = (o["covered"] == "yes") | (o["indoor"] == "yes")
    return o[~coberta].reset_index(drop=True)


def celula_de(lat: float, lon: float) -> tuple[int, int]:
    px, py = latlon_para_pixel(lat, lon, Z)
    return int(px // LADO_PX), int(py // LADO_PX)


def grade() -> pd.DataFrame:
    """Todas as células cujo centro cai dentro do município, com contagem OSM e estrato."""
    poli = limite_municipio()
    x_min, y_min, x_max, y_max = poli.bounds
    cx0, cy1 = celula_de(y_min, x_min)  # y_min (lat sul) -> cy maior
    cx1, cy0 = celula_de(y_max, x_max)
    linhas = []
    for cx in range(cx0, cx1 + 1):
        for cy in range(cy0, cy1 + 1):
            lat, lon = pixel_para_latlon((cx + .5) * LADO_PX, (cy + .5) * LADO_PX, Z)
            if contains_xy(poli, lon, lat):
                linhas.append((cx, cy))
    g = pd.DataFrame(linhas, columns=["cx", "cy"])
    osm = osm_descobertas()
    cel = [celula_de(la, lo) for la, lo in zip(osm.lat, osm.lon)]
    cont = pd.Series(cel).value_counts()
    g["n_osm"] = [int(cont.get((a, b), 0)) for a, b in zip(g.cx, g.cy)]
    g["estrato"] = g.n_osm.map(estrato)
    return g


def sortear(g: pd.DataFrame, n_total: int = 60, semente: int = 42) -> pd.DataFrame:
    """Amostra aleatória estratificada, mesma quantidade por estrato (sobre-amostra os estratos densos)."""
    rng = np.random.default_rng(semente)
    por_estrato = n_total // 3
    partes = []
    for h, sub in g.groupby("estrato"):
        n = min(por_estrato, len(sub))
        partes.append(sub.iloc[rng.choice(len(sub), n, replace=False)])
    return pd.concat(partes).reset_index(drop=True)
