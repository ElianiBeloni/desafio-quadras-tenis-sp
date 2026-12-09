"""Utilitários geográficos: matemática de tiles XYZ (Web Mercator) e limite do município."""

from __future__ import annotations

import json
import math
from pathlib import Path

import truststore

truststore.inject_into_ssl()  # usa o repositório de certificados do Windows (Esri não envia a cadeia completa)

import requests
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import linemerge, polygonize, unary_union

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "dados"
Z = 18  # zoom fixo do projeto
UA = {"User-Agent": "quadras-tenis-sp-estudo/0.1"}  # genérico, sem dados pessoais


def latlon_para_pixel(lat: float, lon: float, z: int = Z) -> tuple[float, float]:
    """Coordenadas globais de pixel (256 px por tile) no zoom z."""
    n = 256 * 2**z
    px = (lon + 180) / 360 * n
    py = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return px, py


def pixel_para_latlon(px: float, py: float, z: int = Z) -> tuple[float, float]:
    n = 256 * 2**z
    lon = px / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * py / n))))
    return lat, lon


def metros_por_pixel(lat: float, z: int = Z) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / 2**z


def limite_municipio() -> Polygon:
    """Polígono do município de SP (relação OSM 298285), baixado uma vez e guardado em dados/."""
    arq = DADOS / "limite_sp.geojson"
    if arq.exists():
        return shape(json.loads(arq.read_text(encoding="utf-8")))
    DADOS.mkdir(exist_ok=True)
    consulta = "[out:json][timeout:180];rel(298285);out geom;"
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": consulta},
                      headers=UA, timeout=300)
    r.raise_for_status()
    membros = r.json()["elements"][0]["members"]
    linhas = [[(p["lon"], p["lat"]) for p in m["geometry"]]
              for m in membros if m["type"] == "way" and m["role"] == "outer"]
    from shapely.geometry import LineString
    poligonos = list(polygonize(linemerge([LineString(l) for l in linhas])))
    geom = unary_union(poligonos)
    arq.write_text(json.dumps(mapping(geom)), encoding="utf-8")
    return geom
