"""Estimativa do total de quadras descobertas no município.

1. Por célula amostrada: detecções com conf >= limiar.
2. Expansão estratificada: T_det = Σ_h N_h · média_h(detecções por célula)  (h = estrato OSM).
3. Correção de erro do detector: T = T_det · precisão / recall   (precisão e recall estimados
   na validação, com incerteza Beta).
4. Intervalo: bootstrap (reamostra células dentro de cada estrato + sorteia precisão/recall).
Comparações: estimador de razão com o OSM e captura-recaptura (Lincoln–Petersen).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .amostragem import NOMES_ESTRATO, osm_descobertas, celula_de
from .detector import _dist_m
from .validacao import RAIO_MATCH_M, RES


def contagem_por_celula(amostra: pd.DataFrame, dets: pd.DataFrame, limiar: float) -> pd.DataFrame:
    d = dets[dets.conf >= limiar]
    c = d.groupby(["cx", "cy"]).size()
    out = amostra.copy()
    out["n_det"] = [int(c.get((a, b), 0)) for a, b in zip(out.cx, out.cy)]
    return out


def total_expandido(am: pd.DataFrame, N_h: pd.Series, col: str = "n_det") -> float:
    return float(sum(N_h[h] * sub[col].mean() for h, sub in am.groupby("estrato")))


def estimar(grade: pd.DataFrame, amostra: pd.DataFrame, dets: pd.DataFrame, limiar: float,
            prec: tuple[int, int], rec: tuple[int, int], B: int = 5000, semente: int = 7) -> dict:
    """prec/rec = (acertos, total) da validação."""
    rng = np.random.default_rng(semente)
    N_h = grade.estrato.value_counts()
    am = contagem_por_celula(amostra, dets, limiar)
    P, R = (prec[0] + .5) / (prec[1] + 1), (rec[0] + .5) / (rec[1] + 1)
    pontual = total_expandido(am, N_h) * P / R
    boots = []
    for _ in range(B):
        # estrato inteiramente amostrado (n = N, censo) não tem erro de amostragem: não reamostra
        partes = [sub if len(sub) >= N_h[h] else sub.iloc[rng.integers(0, len(sub), len(sub))]
                  for h, sub in am.groupby("estrato")]
        b = pd.concat(partes)
        p = rng.beta(prec[0] + .5, prec[1] - prec[0] + .5)
        r = rng.beta(rec[0] + .5, rec[1] - rec[0] + .5)
        boots.append(total_expandido(b, N_h) * p / r)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    por_estrato = {NOMES_ESTRATO[h]: dict(N=int(N_h[h]), n=len(s), media_det=float(s.n_det.mean()))
                   for h, s in am.groupby("estrato")}
    # sanidade 1: estimador de razão com OSM (soma das detecções / soma das quadras OSM nas células amostradas)
    X_total = grade.n_osm.sum()
    razao = am.n_det.sum() / max(am.n_osm.sum(), 1) * X_total * P / R
    return dict(limiar=limiar, precisao=P, recall=R, total_det_bruto=total_expandido(am, N_h),
                estimativa=pontual, ic95=[float(lo), float(hi)], por_estrato=por_estrato,
                razao_osm=float(razao), osm_total_celulas=int(X_total), _boots=np.array(boots))


def captura_recaptura(am: pd.DataFrame, dets: pd.DataFrame, limiar: float) -> dict:
    """Lincoln–Petersen nas células amostradas: N = n_osm · n_det / n_ambos (assume independência)."""
    osm = osm_descobertas()
    osm["cel"] = [celula_de(a, b) for a, b in zip(osm.lat, osm.lon)]
    d = dets[dets.conf >= limiar]
    n1 = n2 = m = 0
    for r in am.itertuples():
        o = osm[osm.cel == (r.cx, r.cy)]
        dd = d[(d.cx == r.cx) & (d.cy == r.cy)]
        n1 += len(o); n2 += len(dd)
        for q in o.itertuples():
            if any(_dist_m(x, dict(lat=q.lat, lon=q.lon)) <= RAIO_MATCH_M for x in dd.to_dict("records")):
                m += 1
    return dict(n_osm=n1, n_det=n2, n_ambos=m)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """IC 95 % de Wilson para uma proporção k/n (melhor que o IC normal quando p é perto de 0 ou 1)."""
    p = k / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    meia = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centro - meia), float(centro + meia)


def ic_total_bruto(grade: pd.DataFrame, amostra: pd.DataFrame, dets: pd.DataFrame, limiar: float,
                   B: int = 5000, semente: int = 7) -> dict:
    """IC bootstrap só da amostragem (total bruto de detecções, sem correção) e tamanho de amostra
    necessário para uma margem relativa alvo (a variância do total cai com 1/n)."""
    rng = np.random.default_rng(semente)
    N_h = grade.estrato.value_counts()
    am = contagem_por_celula(amostra, dets, limiar)
    boots = []
    for _ in range(B):
        b = pd.concat([sub if len(sub) >= N_h[h] else sub.iloc[rng.integers(0, len(sub), len(sub))]
                       for h, sub in am.groupby("estrato")])
        boots.append(total_expandido(b, N_h))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ponto = total_expandido(am, N_h)
    meia_rel = (hi - lo) / 2 / ponto
    return dict(total_bruto=ponto, ic95=[float(lo), float(hi)], meia_largura_relativa=float(meia_rel),
                n_para_margem_15pct=int(np.ceil(len(am) * (meia_rel / 0.15) ** 2)))
