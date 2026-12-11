"""Comparación de ORBE-U contra la U-Net de referencia (cuaderno 07).

Dos niveles de comparación, porque responden preguntas distintas:

1. **Entre semillas** (`permutacion_semillas`): ¿la diferencia de Dice medio entre
   las dos arquitecturas es mayor que la que hay entre semillas de una misma
   arquitectura? Es el criterio H2. Con 5 semillas por modelo hay C(10, 5) = 252
   formas de repartir las 10 corridas en dos grupos, y la prueba las recorre todas:
   el p más pequeño posible (dos colas) es 2/252 ≈ 0,008.

2. **Por imagen** (`bootstrap_pareado`): para cada foto de validación, la diferencia
   ORBE-U − U-Net de una métrica (media de las semillas de cada modelo). Es una
   comparación pareada: la misma foto en los dos modelos, así que la dificultad de
   la foto se cancela. El intervalo del 95 % se obtiene remuestreando las fotos.

Además: `tiempo_inferencia` (milisegundos por imagen) y `atencion_por_zona` (qué
deja pasar cada compuerta en perro, fondo y frontera).
"""

from __future__ import annotations

import itertools
import math
import time

import numpy as np
import torch

from src.representations.analisis import ZONAS, etiquetas_por_celda
from src.representations.hooks import modo_evaluacion


def permutacion_semillas(a, b, n_max: int = 200_000, semilla: int = 0) -> dict:
    """Prueba de permutación de dos colas para la diferencia de medias (b − a).

    Si el número de reparticiones posibles es ≤ n_max se recorren todas (prueba
    exacta); si no, se toman n_max al azar. p = fracción de reparticiones con una
    diferencia al menos tan grande, en valor absoluto, como la observada.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    todos, na = np.concatenate([a, b]), len(a)
    observada = b.mean() - a.mean()
    total = len(todos)
    if math.comb(total, na) <= n_max:
        difs = []
        for idx in itertools.combinations(range(total), na):
            m = np.zeros(total, bool)
            m[list(idx)] = True
            difs.append(todos[~m].mean() - todos[m].mean())
        exacta = True
    else:
        rng = np.random.default_rng(semilla)
        difs = []
        for _ in range(n_max):
            p = rng.permutation(total)
            difs.append(todos[p[na:]].mean() - todos[p[:na]].mean())
        exacta = False
    difs = np.asarray(difs)
    p = float((np.abs(difs) >= abs(observada) - 1e-12).mean())
    return {"diferencia": float(observada), "p": p, "permutaciones": len(difs), "exacta": exacta}


def bootstrap_pareado(diferencias, n: int = 10_000, nivel: float = 0.95, semilla: int = 0) -> dict:
    """Media de las diferencias por imagen y su intervalo bootstrap (percentiles)."""
    d = np.asarray(diferencias, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(semilla)
    medias = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    cola = (1 - nivel) / 2
    return {"media": float(d.mean()), "inf": float(np.quantile(medias, cola)),
            "sup": float(np.quantile(medias, 1 - cola)), "n": int(len(d))}


@torch.no_grad()
def tiempo_inferencia(modelo, ds, n: int = 50, dispositivo=None, calentamiento: int = 5) -> dict:
    """Milisegundos por imagen (lote de 1), medidos con la GPU sincronizada."""
    dispositivo = torch.device(dispositivo or next(modelo.parameters()).device)
    en_gpu = dispositivo.type == "cuda"
    tiempos = []
    with modo_evaluacion(modelo):
        for k in range(n + calentamiento):            # si ds tiene menos imágenes, se repiten
            x = ds[k % len(ds)]["imagen"][None].to(dispositivo)
            if en_gpu:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            modelo(x)
            if en_gpu:
                torch.cuda.synchronize()
            if k >= calentamiento:
                tiempos.append(1000 * (time.perf_counter() - t0))
    t = np.asarray(tiempos)
    return {"mediana_ms": float(np.median(t)), "p90_ms": float(np.quantile(t, 0.9)), "n": int(len(t))}


@torch.no_grad()
def atencion_por_zona(modelo, ds, compuertas=None, dispositivo=None, progreso: bool = True):
    """α medio de cada compuerta en perro, fondo y frontera, por imagen.

    Usa la misma regla de celdas que el análisis de representaciones
    (src/representations/analisis.etiquetas_por_celda). Devuelve un DataFrame con
    una fila por imagen y compuerta.
    """
    import pandas as pd

    dispositivo = torch.device(dispositivo or next(modelo.parameters()).device)
    compuertas = list(compuertas or getattr(modelo, "compuertas"))
    modulos = dict(modelo.named_modules())
    capturas: dict[str, torch.Tensor] = {}
    handles = [modulos[c].register_forward_hook(lambda _m, _e, s, c=c: capturas.__setitem__(c, s.detach()))
               for c in compuertas]
    filas, t0 = [], time.time()
    try:
        with modo_evaluacion(modelo):
            for k in range(len(ds)):
                item = ds[k]
                modelo(item["imagen"][None].to(dispositivo))
                mascara = item["mascara"].to(dispositivo)
                for c in compuertas:
                    alfa = capturas[c][0, 0]
                    et = etiquetas_por_celda(mascara, item["tamano_red"], alfa.shape)
                    fila = {"image_id": item["image_id"], "compuerta": c}
                    for zona, cod in ZONAS.items():
                        v = alfa[et == cod]
                        fila[f"alfa_{zona}"] = float(v.mean()) if v.numel() else np.nan
                    filas.append(fila)
                if progreso and ((k + 1) % 100 == 0 or k + 1 == len(ds)):
                    print(f"  {k + 1}/{len(ds)} imágenes · {time.time() - t0:.0f} s")
    finally:
        for h in handles:
            h.remove()
    return pd.DataFrame(filas)
