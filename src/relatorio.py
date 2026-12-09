"""Etapa final: limiar, estimativa com intervalo, tabela de sensibilidade e figuras."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import figuras
from .estimativa import captura_recaptura, contagem_por_celula, estimar, ic_total_bruto, wilson
from .validacao import RAIO_MATCH_M, RES, conf_max_no_raio

LIMIAR = 0.20  # escolhido: melhor equilíbrio precisão×recall (ver README)


def main(limiar: float = LIMIAR) -> None:
    grade = pd.read_csv(RES / "grade.csv")
    amostra = pd.read_csv(RES / "amostra_celulas.csv")
    dets = pd.read_csv(RES / "deteccoes_amostra.csv")
    rot = pd.read_csv(RES / "rotulos_precisao.csv")
    rec = pd.read_csv(RES / "recall_osm.csv")
    conf_osm = rec.deteccoes_perto.map(lambda x: conf_max_no_raio(x, RAIO_MATCH_M))

    def pr_rec(t):
        r = rot[rot.conf >= t]
        return (int(r.correta.sum()), len(r)), (int((conf_osm >= t).sum()), len(conf_osm))

    # tabela de sensibilidade ao limiar
    linhas = []
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        prec, rc = pr_rec(t)
        if prec[1] == 0:  # nenhuma detecção acima do limiar: precisão indefinida
            linhas.append(dict(limiar=t, det_bruto=0, recall=rc[0] / rc[1], estimativa=float('nan')))
            continue
        e = estimar(grade, amostra, dets, t, prec, rc, B=2000)
        pw, rw = wilson(*prec), wilson(*rc)
        linhas.append(dict(limiar=t, precisao=e["precisao"], prec_ic_inf=pw[0], prec_ic_sup=pw[1],
                           recall=e["recall"], rec_ic_inf=rw[0], rec_ic_sup=rw[1], det_bruto=e["total_det_bruto"],
                           estimativa=e["estimativa"], ic_inf=e["ic95"][0], ic_sup=e["ic95"][1],
                           razao_osm=e["razao_osm"]))
    sens = pd.DataFrame(linhas)
    sens.to_csv(RES / "sensibilidade_limiar.csv", index=False)

    prec, rc = pr_rec(limiar)
    e = estimar(grade, amostra, dets, limiar, prec, rc, B=10000)
    boots = e.pop("_boots")
    am = contagem_por_celula(amostra, dets, limiar)
    e["captura_recaptura_amostra"] = captura_recaptura(am, dets, limiar)
    cr = e["captura_recaptura_amostra"]
    # Lincoln–Petersen: completude do OSM = n_ambos / n_det  ->  total = OSM_total / completude
    e["lincoln_petersen_total"] = float(grade.n_osm.sum() * cr["n_det"] / max(cr["n_ambos"], 1))
    e["precisao_wilson95"] = wilson(*prec)
    e["recall_wilson95"] = wilson(*rc)
    e["amostragem_bruta"] = ic_total_bruto(grade, amostra, dets, limiar)
    e["osm_total_descobertas"] = int(grade.n_osm.sum())
    e["n_celulas_grade"] = len(grade)
    e["n_celulas_amostra"] = len(amostra)
    (RES / "estimativa.json").write_text(json.dumps(e, indent=2, ensure_ascii=False), encoding="utf-8")

    # figura 1: precisão e recall por limiar
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(sens.limiar, sens.precisao, "o-", label="precisão (inspeção visual)")
    ax[0].plot(sens.limiar, sens.recall, "s-", label="recall (vs OSM)")
    ax[0].axvline(limiar, ls="--", c="gray"); ax[0].set_xlabel("limiar de confiança"); ax[0].legend()
    ax[0].set_title("Validação do detector")
    ax[1].hist(boots, bins=50, color="#4c78a8")
    ax[1].axvline(e["estimativa"], c="k"); ax[1].axvline(e["ic95"][0], c="r", ls="--"); ax[1].axvline(e["ic95"][1], c="r", ls="--")
    ax[1].set_title("Bootstrap do total estimado"); ax[1].set_xlabel("quadras descobertas em SP")
    fig.tight_layout(); fig.savefig(RES / "fig_validacao_estimativa.png", dpi=130)

    # figura 2: mapa das células (grade, amostra e detecções)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(grade.cx, -grade.cy, c=grade.estrato, cmap="Greys", s=8, alpha=.5)
    ax.scatter(amostra.cx, -amostra.cy, c="tab:red", s=18, label="células amostradas")
    ax.set_title("Grade municipal (cinza = estrato OSM) e amostra"); ax.legend(); ax.set_aspect("equal")
    fig.savefig(RES / "fig_mapa_amostra.png", dpi=130)

    # evidência: recortes de quadras OSM que o detector NÃO achou (revelam telhados, sombra, falhas reais)
    perdidas = rec[conf_osm < limiar].copy()
    perdidas["conf"] = conf_osm[conf_osm < limiar]
    figuras.folhas(perdidas, "revisao_perdidas_osm", por_folha=36)

    print(json.dumps(e, indent=2, ensure_ascii=False)); print(sens.round(3).to_string())


if __name__ == "__main__":
    main()
