"""Partición congelada (hallazgo H1, decisión D-07).

Dos caminos, con el mismo formato de salida (splits.json):

1. **La del equipo** (`cargar_particion_csv`): el splits.csv del notebook de datos.
   Es la que vale para comparar resultados entre cuadernos.
2. **Provisional** (`construir_particion_provisional`): misma regla descrita en el
   notebook del equipo (test oficial; 15 % del trainval como validación,
   estratificado por raza, semilla 42). Sirve para avanzar mientras llega la
   oficial, pero no garantiza las mismas imágenes: se reemplaza cuando llegue.

La huella SHA-256 identifica la partición. Cada corrida la guarda en su
config.yaml; si dos corridas tienen huellas distintas, no son comparables.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

from src.data.oxford import cargar_imagen, ids_perros, imagenes_sin_animal, raza
from src.data.transforms import recorte_central

CONJUNTOS = ("train", "val", "test")
_SINONIMOS = {
    "train": "train", "entrenamiento": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val", "validacion": "val", "validación": "val",
    "test": "test", "prueba": "test", "testing": "test",
}


def huella(particiones: dict[str, list[str]]) -> str:
    texto = "\n".join(f"{c},{i}" for c in CONJUNTOS for i in sorted(particiones[c]))
    return hashlib.sha256(texto.encode()).hexdigest()


def _empaquetar(particiones: dict[str, list[str]], fuente: str, regla: str, raiz: str | Path | None) -> dict:
    particiones = {c: sorted(particiones[c]) for c in CONJUNTOS}
    p = {
        "fuente": fuente,
        "regla": regla,
        "fecha": date.today().isoformat(),
        "conteos": {c: len(v) for c, v in particiones.items()},
        "huella_sha256": huella(particiones),
        "particiones": particiones,
    }
    if raiz is not None:
        todos = [i for c in CONJUNTOS for i in particiones[c]]
        p["sin_animal"] = sorted(imagenes_sin_animal(raiz, todos))
    verificar_particion(p)
    return p


def construir_particion_provisional(raiz: str | Path, frac_val: float = 0.15, semilla: int = 42) -> dict:
    from sklearn.model_selection import train_test_split

    trainval, test = ids_perros(raiz, "trainval"), ids_perros(raiz, "test")
    train, val = train_test_split(trainval, test_size=frac_val, stratify=[raza(i) for i in trainval],
                                  random_state=semilla)
    regla = (f"PROVISIONAL · test oficial (perros); validación = {frac_val:.0%} del trainval, "
             f"estratificada por raza, train_test_split(random_state={semilla})")
    return _empaquetar({"train": train, "val": val, "test": test}, "provisional", regla, raiz)


def cargar_particion_csv(ruta_csv: str | Path, raiz: str | Path | None = None,
                         columna_id: str | None = None, columna_conjunto: str | None = None) -> dict:
    """Lee el splits.csv del equipo. Detecta las columnas por nombre si no se indican.

    Acepta ids con o sin extensión ('beagle_1' o 'beagle_1.jpg') y nombres de
    conjunto en español o inglés.
    """
    with open(ruta_csv, newline="", encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    if not filas:
        raise ValueError(f"{ruta_csv} está vacío")
    columnas = list(filas[0])
    columna_id = columna_id or next((c for c in columnas if c.lower() in
                                     ("image_id", "id", "imagen", "image", "nombre", "filename", "archivo")), None)
    columna_conjunto = columna_conjunto or next((c for c in columnas if c.lower() in
                                                 ("split", "particion", "partición", "partition", "conjunto", "set")), None)
    if not columna_id or not columna_conjunto:
        raise KeyError(f"No reconozco las columnas de {columnas}; indícalas con columna_id y columna_conjunto")

    particiones = {c: [] for c in CONJUNTOS}
    for f in filas:
        conjunto = _SINONIMOS.get(f[columna_conjunto].strip().lower())
        if conjunto is None:
            raise ValueError(f"Conjunto desconocido: {f[columna_conjunto]!r}")
        particiones[conjunto].append(Path(f[columna_id].strip()).stem)
    return _empaquetar(particiones, f"equipo · {Path(ruta_csv).name}", "Partición del notebook de datos del equipo", raiz)


def verificar_particion(p: dict) -> None:
    """Falla si hay imágenes repetidas entre conjuntos o razas ausentes en validación."""
    conj = {c: set(p["particiones"][c]) for c in CONJUNTOS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        comunes = conj[a] & conj[b]
        if comunes:
            raise ValueError(f"{len(comunes)} imágenes en {a} y {b} a la vez, por ejemplo {sorted(comunes)[:3]}")
    faltan = {raza(i) for i in conj["train"]} - {raza(i) for i in conj["val"]}
    if faltan:
        raise ValueError(f"Razas sin imágenes de validación: {sorted(faltan)}")
    if p.get("huella_sha256") and p["huella_sha256"] != huella(p["particiones"]):
        raise ValueError("La huella no corresponde a las particiones: el archivo se modificó")


def agregar_normalizacion(p: dict, raiz: str | Path, lado: int = 256) -> dict:
    """Media y desviación RGB, en escala 0–1, calculadas SOLO con el entrenamiento.

    Se mide sobre la entrada que verá la red (lado corto a `lado`, recorte central),
    acumulando sumas por canal: media = Σx / n, desv = sqrt(Σx² / n − media²).
    """
    suma, suma2, n = np.zeros(3), np.zeros(3), 0
    for i in p["particiones"]["train"]:
        x = recorte_central(cargar_imagen(raiz, i), lado).reshape(-1, 3).astype(np.float64) / 255.0
        suma += x.sum(0)
        suma2 += (x ** 2).sum(0)
        n += x.shape[0]
    media = suma / n
    p["normalizacion"] = {"media": media.round(6).tolist(),
                          "desv": np.sqrt(suma2 / n - media ** 2).round(6).tolist(),
                          "calculada_con": f"train ({len(p['particiones']['train'])} imágenes), lado {lado}"}
    return p


def decisiones_por_defecto(pares, umbral_auto: int = 4):
    """Propone qué hacer con cada par candidato de la auditoría (src/data/duplicados.py).

    Regla: el test oficial nunca se toca, para seguir siendo comparable con la literatura.
      · par test ↔ train/val  → se quita la copia de train o val
      · par val ↔ train       → se quita la copia de val (validación debe ser independiente)
    Con distancia ≤ umbral_auto (por defecto 4 de 64 bits) la decisión es "excluir": a esa
    distancia son la misma foto o una ráfaga casi idéntica. Por encima queda "revisar" y la
    decide una persona mirando el par ("excluir" o "mantener").
    """
    tabla = pares.copy()
    tabla["a_excluir"] = tabla["id_b"].where(tabla["conjunto_a"] == "test", tabla["id_a"])
    tabla["conjunto_excluido"] = tabla["conjunto_b"].where(tabla["conjunto_a"] == "test", tabla["conjunto_a"])
    tabla["decision"] = ["excluir" if d <= umbral_auto else "revisar" for d in tabla["distancia"]]
    return tabla


def aplicar_exclusiones(p: dict, decisiones) -> dict:
    """Quita de train/val las imágenes marcadas "excluir" y deja constancia en la partición.

    Devuelve una partición nueva: conteos y huella recalculados, sin normalización
    (hay que volver a calcularla, porque cambió el entrenamiento). Los pares "revisar"
    no se aplican: hay que decidirlos antes.
    """
    import copy

    q = copy.deepcopy(p)
    pendientes = int((decisiones["decision"] == "revisar").sum())
    filas = decisiones[decisiones["decision"] == "excluir"]
    quitadas = []
    for f in filas.itertuples():
        conj = f.conjunto_excluido
        if conj not in ("train", "val"):
            raise ValueError(f"Nunca se excluye del test: {f.a_excluir}")
        if f.a_excluir in q["particiones"][conj]:
            q["particiones"][conj].remove(f.a_excluir)
            otro = f.id_a if f.a_excluir == f.id_b else f.id_b
            quitadas.append({"image_id": f.a_excluir, "conjunto": conj, "duplicado_de": otro,
                             "distancia": int(f.distancia)})
    q["conteos"] = {c: len(q["particiones"][c]) for c in CONJUNTOS}
    q["huella_sha256"] = huella(q["particiones"])
    q.pop("normalizacion", None)
    q["depuracion"] = {"fecha": date.today().isoformat(), "excluidas": quitadas,
                       "pares_sin_decidir": pendientes,
                       "regla": "test intacto; se quita la copia de train o val (val si el par es val ↔ train)"}
    verificar_particion(q)
    return q


def guardar_particion(p: dict, ruta: str | Path) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    return ruta


def cargar_particion(ruta: str | Path) -> dict:
    p = json.loads(Path(ruta).read_text(encoding="utf-8"))
    verificar_particion(p)
    return p
