"""Tamaño y aumento de datos (hallazgos H4 y H5). Probado con albumentations 2.0.8.

Entrenamiento
    1. Lado corto a 256 px conservando la proporción (no se deforma al animal).
    2. Recorte aleatorio de 256 × 256.
    3. Volteo horizontal (p = 0,5): un perro mirando a la izquierda sigue siendo un perro.
    4. Rotación de ±15° y escala de 0,8 a 1,2 (p = 0,7). Lo que queda fuera de la foto se
       rellena con negro en la imagen y con 255 en la máscara, así que no cuenta en la pérdida.
    5. Brillo, contraste y saturación ±20 % (p = 0,8). Solo afecta a la imagen.
    No se usan volteo vertical ni rotaciones de 90°: crean fotos que el test nunca tendrá.

Evaluación (validación y prueba)
    1. Lado corto a 256 px conservando la proporción.
    2. Relleno abajo y a la derecha hasta un múltiplo de 16 (255 en la máscara).
    Se devuelve el tamaño antes del relleno para recortar la predicción y llevarla
    a la resolución original, donde se calculan las métricas.

La máscara SIEMPRE se interpola con vecino más cercano: interpolar {0, 1, 255}
como números crearía valores intermedios que no son ninguna clase.
"""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np

from src.losses import IGNORAR

AUMENTO_POR_DEFECTO = {
    "volteo_horizontal": 0.5,
    "rotacion_grados": 15,
    "escala": [0.8, 1.2],
    "prob_afin": 0.7,
    "color": 0.2,
    "prob_color": 0.8,
}


def entrenamiento(lado: int = 256, aumento: dict | None = None) -> A.Compose:
    a = {**AUMENTO_POR_DEFECTO, **(aumento or {})}
    return A.Compose(
        [
            A.SmallestMaxSize(max_size=lado, interpolation=cv2.INTER_LINEAR),
            A.RandomCrop(height=lado, width=lado),
            A.HorizontalFlip(p=a["volteo_horizontal"]),
            A.Affine(scale=tuple(a["escala"]), rotate=(-a["rotacion_grados"], a["rotacion_grados"]),
                     interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                     border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=IGNORAR, p=a["prob_afin"]),
            A.ColorJitter(brightness=a["color"], contrast=a["color"], saturation=a["color"], hue=0.0,
                          p=a["prob_color"]),
        ],
        mask_interpolation=cv2.INTER_NEAREST,
    )


class Evaluacion:
    """Transformación determinista: redimensionar y rellenar. Se llama como f(imagen, mascara)."""

    def __init__(self, lado: int = 256, multiplo: int = 16) -> None:
        self.redimensionar = A.Compose([A.SmallestMaxSize(max_size=lado, interpolation=cv2.INTER_LINEAR)],
                                       mask_interpolation=cv2.INTER_NEAREST)
        self.rellenar = A.Compose([A.PadIfNeeded(min_height=None, min_width=None, pad_height_divisor=multiplo,
                                                 pad_width_divisor=multiplo, position="top_left",
                                                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=IGNORAR)])

    def __call__(self, imagen: np.ndarray, mascara: np.ndarray) -> dict:
        r = self.redimensionar(image=imagen, mask=mascara)
        tamano_red = r["image"].shape[:2]
        p = self.rellenar(image=r["image"], mask=r["mask"])
        return {"image": p["image"], "mask": p["mask"], "tamano_red": tuple(int(v) for v in tamano_red)}


def recorte_central(imagen: np.ndarray, lado: int = 256) -> np.ndarray:
    """Lado corto a `lado` y recorte central: entrada fija para las activaciones."""
    t = A.Compose([A.SmallestMaxSize(max_size=lado, interpolation=cv2.INTER_LINEAR),
                   A.CenterCrop(height=lado, width=lado)])
    return t(image=imagen)["image"]
