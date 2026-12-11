"""Lectura de Oxford-IIIT Pet (solo perros) y recodificación del trimap.

Estructura que deja torchvision al descargar (OxfordIIITPet(..., download=True)):

    <raiz>/images/<image_id>.jpg
    <raiz>/annotations/trimaps/<image_id>.png     valores 1 = animal, 2 = fondo, 3 = frontera
    <raiz>/annotations/trainval.txt               "image_id clase especie raza" (especie 1 = gato, 2 = perro)
    <raiz>/annotations/test.txt

donde <raiz> = <carpeta de descarga>/oxford-iiit-pet.

Recodificación (decisión D-10):  1 → 1 (animal) · 2 → 0 (fondo) · 3 → 255 (ignorado).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.losses import IGNORAR

ESPECIE_PERRO = 2


def leer_lista(raiz: str | Path, conjunto: str) -> list[dict]:
    """Lee annotations/<conjunto>.txt ('trainval' o 'test') y devuelve una fila por imagen."""
    filas = []
    for linea in (Path(raiz) / "annotations" / f"{conjunto}.txt").read_text().splitlines():
        if not linea.strip() or linea.startswith("#"):
            continue
        image_id, clase, especie, raza_id = linea.split()[:4]
        filas.append({"image_id": image_id, "clase": int(clase), "especie": int(especie), "raza_id": int(raza_id)})
    return filas


def ids_perros(raiz: str | Path, conjunto: str) -> list[str]:
    return sorted(f["image_id"] for f in leer_lista(raiz, conjunto) if f["especie"] == ESPECIE_PERRO)


def ids_gatos(raiz: str | Path) -> list[str]:
    """Todos los gatos (trainval + test): no se cruzan con la prueba, que es solo de perros."""
    return sorted(f["image_id"] for c in ("trainval", "test") for f in leer_lista(raiz, c) if f["especie"] != ESPECIE_PERRO)


def raza(image_id: str) -> str:
    """'american_bulldog_100' → 'american_bulldog'."""
    return image_id.rsplit("_", 1)[0]


def recodificar_trimap(trimap: np.ndarray) -> np.ndarray:
    y = np.full(trimap.shape, IGNORAR, dtype=np.uint8)
    y[trimap == 1] = 1
    y[trimap == 2] = 0
    return y


def cargar_imagen(raiz: str | Path, image_id: str) -> np.ndarray:
    """H × W × 3 en uint8. Algunas fotos del dataset están en gris, CMYK o RGBA: se pasan a RGB."""
    with Image.open(Path(raiz) / "images" / f"{image_id}.jpg") as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def cargar_mascara(raiz: str | Path, image_id: str) -> np.ndarray:
    """H × W en uint8 con valores {0, 1, 255}."""
    with Image.open(Path(raiz) / "annotations" / "trimaps" / f"{image_id}.png") as im:
        return recodificar_trimap(np.asarray(im))


def imagenes_sin_animal(raiz: str | Path, ids: list[str]) -> list[str]:
    """Imágenes cuyo trimap no tiene ni un píxel de animal (decisión D-17)."""
    return [i for i in ids if not (cargar_mascara(raiz, i) == 1).any()]


def normalizar(imagen: np.ndarray, media, desv) -> torch.Tensor:
    """uint8 H × W × 3 → float32 3 × H × W, con la media y la desviación del entrenamiento (en escala 0–1)."""
    x = torch.from_numpy(imagen).permute(2, 0, 1).float().div_(255.0)
    media = torch.as_tensor(media, dtype=torch.float32).view(3, 1, 1)
    desv = torch.as_tensor(desv, dtype=torch.float32).view(3, 1, 1)
    return (x - media) / desv


def semilla_muestra(semilla: int, epoca: int, indice: int) -> int:
    """Semilla propia de cada (corrida, época, imagen).

    Así el aumento no depende de cuántos workers haya ni de si la sesión se
    cortó y se reanudó: la imagen 17 de la época 5 recibe siempre la misma
    transformación.
    """
    return (semilla * 1_000_003 + epoca * 10_007 + indice) % (2**32)


class OxfordPerros(Dataset):
    """Dataset de perros de Oxford-IIIT Pet.

    modo "train": aplica `transform` (un A.Compose) y devuelve imagen y máscara del mismo tamaño.
    modo "eval":  aplica `transform` (transforms.Evaluacion) y devuelve además la máscara en
                  resolución original y el tamaño antes del relleno, para medir sin deformar.
    """

    def __init__(self, raiz: str | Path, ids: list[str], media, desv, transform, modo: str = "train",
                 semilla: int = 0) -> None:
        if modo not in ("train", "eval"):
            raise ValueError("modo debe ser 'train' o 'eval'")
        self.raiz, self.ids = Path(raiz), list(ids)
        self.media, self.desv = media, desv
        self.transform, self.modo, self.semilla = transform, modo, semilla
        self.epoca = 0

    def fijar_epoca(self, epoca: int) -> None:
        self.epoca = epoca

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        image_id = self.ids[i]
        imagen, mascara = cargar_imagen(self.raiz, image_id), cargar_mascara(self.raiz, image_id)
        if self.modo == "train":
            self.transform.set_random_seed(semilla_muestra(self.semilla, self.epoca, i))
            r = self.transform(image=imagen, mask=mascara)
            return {"imagen": normalizar(r["image"], self.media, self.desv),
                    "mascara": torch.from_numpy(r["mask"]).long(),
                    "image_id": image_id}
        r = self.transform(imagen, mascara)
        return {"imagen": normalizar(r["image"], self.media, self.desv),
                "mascara": torch.from_numpy(r["mask"]).long(),
                "mascara_original": torch.from_numpy(mascara).long(),
                "tamano_red": torch.tensor(r["tamano_red"]),
                "image_id": image_id}
