"""Baixa do OpenStreetMap (Overpass API) as quadras de tênis do município de São Paulo.

Saída: dados/osm_quadras.json (resposta bruta) e dados/osm_quadras.csv (uma linha por quadra).
O OSM é usado como fonte de candidatas e verdade parcial, não como contagem final.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "dados"
OVERPASS = "https://overpass-api.de/api/interpreter"
# Relação 298285 = município de São Paulo (admin_level=8). Área Overpass = 3600000000 + id.
CONSULTA = """
[out:json][timeout:180];
area(3600298285)->.sp;
(
  nwr["leisure"="pitch"]["sport"~"tennis"](area.sp);
);
out center tags;
"""


def main() -> None:
    DADOS.mkdir(exist_ok=True)
    resposta = requests.post(OVERPASS, data={"data": CONSULTA}, timeout=300,
                             headers={"User-Agent": "quadras-tenis-sp-estudo/0.1"})
    resposta.raise_for_status()
    bruto = resposta.json()
    (DADOS / "osm_quadras.json").write_text(json.dumps(bruto, ensure_ascii=False), encoding="utf-8")
    linhas = []
    for el in bruto["elements"]:
        centro = el.get("center") or {"lat": el.get("lat"), "lon": el.get("lon")}
        tags = el.get("tags", {})
        linhas.append({
            "osm_tipo": el["type"], "osm_id": el["id"],
            "lat": centro["lat"], "lon": centro["lon"],
            "sport": tags.get("sport"), "covered": tags.get("covered"),
            "indoor": tags.get("indoor"), "surface": tags.get("surface"),
            "access": tags.get("access"),
        })
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(DADOS / "osm_quadras.csv", index=False)
    print(f"{len(tabela)} elementos OSM com sport~tennis")
    print(tabela[["osm_tipo", "covered", "indoor"]].value_counts(dropna=False).head(20))


if __name__ == "__main__":
    main()
