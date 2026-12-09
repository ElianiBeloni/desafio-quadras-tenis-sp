"""Pipeline ponta a ponta: python -m src.pipeline [--rapido]"""

from __future__ import annotations

import argparse
import os
import sys
import time

if "--rapido" in sys.argv:  # precisa vir antes dos imports dos módulos que leem a variável
    os.environ["QUADRAS_SAIDA"] = "resultados_rapido"

import pandas as pd

from . import amostragem, figuras, relatorio, validacao
from .geo import DADOS, RAIZ
from .osm_quadras import main as baixar_osm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="demo pequena (6 células, 15 quadras OSM)")
    ap.add_argument("--n-celulas", type=int, default=200)
    ap.add_argument("--n-recall", type=int, default=200)
    a = ap.parse_args()
    n_cel, n_rec = (6, 15) if a.rapido else (a.n_celulas, a.n_recall)
    t0 = time.time()
    if not (DADOS / "osm_quadras.csv").exists():
        baixar_osm()
    g = amostragem.grade()
    print(f"{len(g)} células no município; por estrato:\n{g.estrato.value_counts().sort_index()}")
    amostra = amostragem.sortear(g, n_cel)
    validacao.RES.mkdir(exist_ok=True)
    g.to_csv(validacao.RES / "grade.csv", index=False)
    amostra.to_csv(validacao.RES / "amostra_celulas.csv", index=False)
    dets = validacao.detectar_celulas(amostra)
    validacao.recall_osm(n_rec)
    # recortes de TODAS as detecções (conf >= 0,10) para inspeção visual de precisão
    rot = validacao.RES / "rotulos_precisao.csv"
    if rot.exists():  # recortes só das detecções já rotuladas (ids = os do CSV de rótulos)
        figuras.folhas(pd.read_csv(rot).set_index("id").sort_values("conf", ascending=False), "revisao_deteccoes")
    if a.rapido:
        print("modo rápido: pulando relatório final (rótulos de precisão valem só para a execução completa)")
    else:
        relatorio.main()
    print(f"etapas de dados prontas em {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
