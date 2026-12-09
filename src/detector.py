"""Detector de quadras: YOLOv8-OBB pré-treinado no DOTA (classe 'tennis court'), sem fine-tuning."""

from __future__ import annotations

import numpy as np

from .geo import RAIZ, Z, metros_por_pixel, pixel_para_latlon

CLASSE_TENIS = 4  # índice de 'tennis court' no DOTA
JANELA = 1024  # tamanho da entrada do modelo (px)
CONF_MIN = 0.10  # guardamos tudo >= 0.10; o limiar final é escolhido depois, na validação
_modelo = None


def modelo(pesos: str = "yolov8s-obb.pt"):
    global _modelo
    if _modelo is None:
        from ultralytics import YOLO
        _modelo = YOLO(str(RAIZ / "checkpoints" / pesos) if (RAIZ / "checkpoints" / pesos).exists() else pesos)
    return _modelo


def _janelas(h: int, w: int, passo: int):
    """Origens (y, x) de janelas JANELA×JANELA com sobreposição, cobrindo toda a imagem."""
    ys = list(range(0, max(h - JANELA, 0) + 1, passo))
    xs = list(range(0, max(w - JANELA, 0) + 1, passo))
    if ys[-1] + JANELA < h: ys.append(h - JANELA)
    if xs[-1] + JANELA < w: xs.append(w - JANELA)
    return [(y, x) for y in ys for x in xs]


def detectar(img: np.ndarray, x0: int, y0: int, passo: int = 512) -> list[dict]:
    """Roda o detector num mosaico cujo canto superior esquerdo é o tile (x0,y0).

    Devolve lista de dicts {lat, lon, conf, comp_m, larg_m}, já sem duplicatas
    (a sobreposição entre janelas faz a mesma quadra aparecer 2+ vezes).
    """
    h, w = img.shape[:2]
    origens = _janelas(h, w, passo)
    crops = [np.ascontiguousarray(img[y:y + JANELA, x:x + JANELA, ::-1]) for y, x in origens]  # BGR p/ ultralytics
    res = modelo().predict(crops, imgsz=JANELA, conf=CONF_MIN, verbose=False, batch=4)
    brutas = []
    for (oy, ox), r in zip(origens, res):
        if r.obb is None:
            continue
        for (cx, cy, ww, hh, _), c, k in zip(r.obb.xywhr.numpy(), r.obb.conf.numpy(), r.obb.cls.numpy()):
            if int(k) != CLASSE_TENIS:
                continue
            lat, lon = pixel_para_latlon(x0 * 256 + ox + cx, y0 * 256 + oy + cy, Z)
            mpp = metros_por_pixel(lat)
            brutas.append(dict(lat=lat, lon=lon, conf=float(c),
                               comp_m=float(max(ww, hh) * mpp), larg_m=float(min(ww, hh) * mpp)))
    return deduplicar(brutas)


def deduplicar(dets: list[dict], dist_m: float = 8.0) -> list[dict]:
    """Mantém a detecção de maior confiança entre as que estão a menos de dist_m metros."""
    mantidas: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if all(_dist_m(d, m) > dist_m for m in mantidas):
            mantidas.append(d)
    return mantidas


def _dist_m(a: dict, b: dict) -> float:
    dy = (a["lat"] - b["lat"]) * 111_320
    dx = (a["lon"] - b["lon"]) * 111_320 * np.cos(np.radians(a["lat"]))
    return float(np.hypot(dx, dy))
