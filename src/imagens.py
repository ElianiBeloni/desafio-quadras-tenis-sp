"""Download (com cache em disco) de tiles de satélite e montagem de mosaicos.

Fonte: Esri World Imagery (XYZ), zoom 18 (~0,55 m/px em SP).
Uso restrito a estudo/não comercial; a data da imagem varia por local e não é conhecida aqui.
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

from .geo import RAIZ, UA, Z

CACHE = RAIZ / "cache" / "tiles"
URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
_sessao = requests.Session()
_sessao.headers.update(UA)


def baixar_tile(x: int, y: int, z: int = Z) -> Image.Image:
    arq = CACHE / str(z) / f"{x}_{y}.jpg"
    if arq.exists():
        return Image.open(arq).convert("RGB")
    for tentativa in range(4):
        try:
            r = _sessao.get(URL.format(z=z, x=x, y=y), timeout=30)
            r.raise_for_status()
            arq.parent.mkdir(parents=True, exist_ok=True)
            arq.write_bytes(r.content)
            return Image.open(io.BytesIO(r.content)).convert("RGB")
        except requests.RequestException:
            time.sleep(1 + 2 * tentativa)  # espera crescente antes de tentar de novo
    raise RuntimeError(f"falha ao baixar tile {z}/{x}/{y}")


def mosaico(x0: int, y0: int, nx: int, ny: int, z: int = Z, trabalhadores: int = 6) -> np.ndarray:
    """Cola nx*ny tiles a partir do tile (x0,y0); devolve array RGB (ny*256, nx*256, 3)."""
    coords = [(x0 + i, y0 + j) for j in range(ny) for i in range(nx)]
    with ThreadPoolExecutor(trabalhadores) as ex:  # poucas conexões simultâneas: gentil com o servidor
        imgs = list(ex.map(lambda c: baixar_tile(c[0], c[1], z), coords))
    tela = Image.new("RGB", (nx * 256, ny * 256))
    for (x, y), im in zip(coords, imgs):
        tela.paste(im, ((x - x0) * 256, (y - y0) * 256))
    return np.asarray(tela)
