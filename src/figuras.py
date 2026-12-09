"""Figuras de evidência: mosaicos de recortes das detecções (para inspeção visual de precisão)."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .geo import RAIZ, Z, latlon_para_pixel
from .imagens import baixar_tile

RES = RAIZ / os.environ.get("QUADRAS_SAIDA", "resultados")  # --rapido grava em resultados_rapido/
LADO = 96  # recorte de 96 px ≈ 53 m


def recorte(lat: float, lon: float) -> Image.Image:
    px, py = latlon_para_pixel(lat, lon, Z)
    x0, y0 = int(px - LADO / 2), int(py - LADO / 2)
    tela = Image.new("RGB", (LADO, LADO))
    for tx in range(x0 // 256, (x0 + LADO) // 256 + 1):
        for ty in range(y0 // 256, (y0 + LADO) // 256 + 1):
            tela.paste(baixar_tile(tx, ty), (tx * 256 - x0, ty * 256 - y0))
    return tela


def folhas(df: pd.DataFrame, prefixo: str, por_folha: int = 30, colunas: int = 6, ampliar: int = 2) -> list:
    """Gera folhas de recortes numerados (índice = id do df) em resultados/. Devolve os caminhos."""
    caminhos = []
    tam = LADO * ampliar
    for k in range(0, len(df), por_folha):
        parte = df.iloc[k:k + por_folha]
        linhas = -(-len(parte) // colunas)
        folha = Image.new("RGB", (colunas * tam, linhas * tam))
        for i, (idx, r) in enumerate(parte.iterrows()):
            im = recorte(r.lat, r.lon).resize((tam, tam), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            c = LADO * ampliar // 2
            d.rectangle([c - 24, c - 24, c + 24, c + 24], outline=(255, 255, 0))  # caixa de referência ~ 1 quadra
            d.rectangle([0, 0, 92, 14], fill=(0, 0, 0))
            d.text((2, 1), f"#{idx} c={r.conf:.2f}", fill=(255, 255, 255))
            folha.paste(im, ((i % colunas) * tam, (i // colunas) * tam))
        arq = RES / f"{prefixo}_{k // por_folha + 1}.jpg"
        folha.save(arq, quality=85)
        caminhos.append(arq)
    return caminhos
