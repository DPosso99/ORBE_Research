"""Auditoría de casi duplicados entre particiones (hallazgo H1, acción A6).

El MD5 solo detecta copias idénticas byte a byte. Una misma foto recortada,
recomprimida o con otro tamaño tiene otro MD5, pero casi el mismo hash
perceptual (pHash):

    1. La imagen se pasa a gris y se reduce a 32 × 32.
    2. Se calcula su transformada discreta del coseno (DCT) y se toman las 8 × 8
       frecuencias más bajas, que describen la estructura gruesa.
    3. Cada coeficiente se compara con la mediana: 1 si es mayor, 0 si no → 64 bits.

Dos fotos se comparan por la distancia de Hamming entre sus 64 bits (cuántos
bits difieren). Con distancia ≤ 8 son candidatas a casi duplicado; la decisión
final es una revisión manual, como en Barz y Denzler (2020).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PARES = (("val", "train"), ("test", "train"), ("test", "val"))


def calcular_hashes(raiz: str | Path, ids: list[str]) -> np.ndarray:
    import imagehash

    hashes = np.empty(len(ids), dtype=np.uint64)
    for k, i in enumerate(ids):
        with Image.open(Path(raiz) / "images" / f"{i}.jpg") as im:
            hashes[k] = np.uint64(int(str(imagehash.phash(im.convert("RGB"))), 16))
    return hashes


def _bits_distintos(a: np.ndarray, b: np.uint64) -> np.ndarray:
    x = np.bitwise_xor(a, b)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int64)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def pares_candidatos(particion: dict, raiz: str | Path, umbral: int = 8, hashes: dict | None = None):
    """Devuelve un DataFrame (id_a, conjunto_a, id_b, conjunto_b, distancia), ordenado por distancia.

    `hashes` permite reutilizar hashes ya calculados ({image_id: uint64}).
    """
    import pandas as pd

    ids = {c: particion["particiones"][c] for c in ("train", "val", "test")}
    if hashes is None:
        todos = [i for c in ids for i in ids[c]]
        hashes = dict(zip(todos, calcular_hashes(raiz, todos)))
    filas = []
    for consulta, referencia in PARES:
        h_ref = np.array([hashes[i] for i in ids[referencia]], dtype=np.uint64)
        for i in ids[consulta]:
            d = _bits_distintos(h_ref, np.uint64(hashes[i]))
            for j in np.flatnonzero(d <= umbral):
                filas.append({"id_a": i, "conjunto_a": consulta, "id_b": ids[referencia][j],
                              "conjunto_b": referencia, "distancia": int(d[j])})
    columnas = ["id_a", "conjunto_a", "id_b", "conjunto_b", "distancia"]
    return pd.DataFrame(filas, columns=columnas).sort_values(["distancia", "id_a"]).reset_index(drop=True)
