"""Testes rápidos (sem rede, sem modelo): python -m uv run pytest"""
import numpy as np
import pandas as pd

from src.detector import deduplicar
from src.estimativa import total_expandido, wilson
from src.geo import latlon_para_pixel, metros_por_pixel, pixel_para_latlon


def test_tile_latlon_ida_e_volta():
    px, py = latlon_para_pixel(-23.55, -46.63)
    lat, lon = pixel_para_latlon(px, py)
    assert abs(lat + 23.55) < 1e-9 and abs(lon + 46.63) < 1e-9


def test_resolucao_z18_sp():
    assert 0.5 < metros_por_pixel(-23.55) < 0.6


def test_deduplicar_mantem_maior_confianca():
    d = [dict(lat=-23.5, lon=-46.6, conf=0.5), dict(lat=-23.50001, lon=-46.6, conf=0.9),
         dict(lat=-23.51, lon=-46.6, conf=0.3)]
    r = deduplicar(d)
    assert len(r) == 2 and r[0]["conf"] == 0.9


def test_wilson_contem_proporcao():
    lo, hi = wilson(93, 100)
    assert lo < 0.93 < hi and 0 <= lo and hi <= 1


def test_estimador_estratificado():
    am = pd.DataFrame(dict(estrato=[0, 0, 1, 1], n_det=[0, 2, 4, 6]))
    N_h = pd.Series({0: 10, 1: 5})
    assert total_expandido(am, N_h) == 10 * 1 + 5 * 5
