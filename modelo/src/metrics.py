"""Métricas por imagen, sin la frontera y en resolución original (decisión D-11).

Para una imagen, con P = píxeles predichos como animal, G = píxeles de animal
del objetivo, y solo píxeles válidos (objetivo ≠ 255):

    Dice = 2 |P ∩ G| / (|P| + |G|)
    IoU  =   |P ∩ G| / |P ∪ G|          y se cumple Dice = 2·IoU / (1 + IoU)

Si P y G están vacíos (no hay animal y la red no predice ninguno), ambas valen 1.
La predicción se binariza con umbral 0,5 fijo, igual para todos los modelos.

`metricas_pixel` agrega tres más, con los mismos píxeles válidos (V = todos ellos):

    Precision = |P ∩ G| / |P|           de lo que la red marcó como animal, cuánto lo era
    Recall    = |P ∩ G| / |G|           del animal real, cuánto encontró la red
    Exactitud = (|P ∩ G| + |V − P − G|) / |V|   píxeles bien clasificados, animal o fondo

Precision baja = la red se "desborda" al fondo; Recall bajo = se queda corta y deja
partes del animal fuera. La exactitud casi siempre es alta porque el fondo ocupa la
mayor parte de la foto: sirve para comparar con la literatura, no para decidir.
Convención para denominadores en cero: si P y G están vacíos, todas valen 1; si solo
uno lo está, la que divide por él vale 0 (como zero_division=0 de scikit-learn).

Primero se recorta el relleno, luego se suben los logits a la resolución de la
foto con interpolación bilineal y al final se aplica la sigmoide y el umbral.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.losses import IGNORAR

UMBRAL = 0.5


def dice_iou(prediccion: torch.Tensor, objetivo: torch.Tensor) -> tuple[float, float]:
    """prediccion: H × W booleana. objetivo: H × W con {0, 1, 255}."""
    m = objetivo != IGNORAR
    p = prediccion.bool() & m
    g = (objetivo == 1) & m
    inter = (p & g).sum().item()
    sp, sg = p.sum().item(), g.sum().item()
    if sp + sg == 0:
        return 1.0, 1.0
    return 2 * inter / (sp + sg), inter / (sp + sg - inter)


def metricas_pixel(prediccion: torch.Tensor, objetivo: torch.Tensor) -> dict[str, float]:
    """Dice, IoU, Precision, Recall y exactitud de una imagen (sin la frontera).

    prediccion: H × W booleana. objetivo: H × W con {0, 1, 255}.
    """
    m = objetivo != IGNORAR
    p = prediccion.bool() & m
    g = (objetivo == 1) & m
    tp = (p & g).sum().item()
    sp, sg, validos = p.sum().item(), g.sum().item(), m.sum().item()
    tn = validos - sp - sg + tp
    vacios = sp + sg == 0
    d, iou = dice_iou(prediccion, objetivo)
    return {
        "dice": d,
        "iou": iou,
        "precision": 1.0 if vacios else (tp / sp if sp else 0.0),
        "recall": 1.0 if vacios else (tp / sg if sg else 0.0),
        "exactitud": (tp + tn) / validos if validos else 1.0,
    }


def a_resolucion_original(logits: torch.Tensor, tamano_red, tamano_original) -> torch.Tensor:
    """logits (1 × 1 × Hp × Wp, o Hp × Wp) → probabilidad H × W de la foto original."""
    z = logits.float().reshape(1, 1, *logits.shape[-2:])
    h, w = (int(v) for v in tamano_red)
    z = z[..., :h, :w]
    z = F.interpolate(z, size=tuple(int(v) for v in tamano_original), mode="bilinear", align_corners=False)
    return torch.sigmoid(z)[0, 0]


def evaluar_lote_eval(logits: torch.Tensor, lote: dict) -> list[dict]:
    """Métricas de cada imagen de un lote del DataLoader de evaluación."""
    filas = []
    for k in range(logits.shape[0]):
        original = lote["mascara_original"][k]
        prob = a_resolucion_original(logits[k], lote["tamano_red"][k], original.shape[-2:])
        d, iou = dice_iou(prob > UMBRAL, original.to(prob.device))
        filas.append({"image_id": lote["image_id"][k], "dice": d, "iou": iou})
    return filas
