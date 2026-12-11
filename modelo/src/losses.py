"""Pérdida común de ORBE-U: BCE + Dice suave, ignorando la frontera del trimap.

Convención de la máscara objetivo (decisión D-10 del plan):
    0   = fondo
    1   = animal
    255 = región ambigua del trimap (contorno y accesorios): no cuenta

Con la máscara de válidos m_i (1 si el píxel no es 255):

    L_BCE = −(1 / Σ m_i) Σ m_i [g_i log p_i + (1 − g_i) log(1 − p_i)]
    D     = (2 Σ m_i p_i g_i + s) / (Σ m_i p_i + Σ m_i g_i + s)      por imagen
    L     = w_bce · L_BCE + w_dice · (1 − media de D en el lote)

Por qué el suavizado s = 1 está arriba y abajo: si una imagen no tiene animal
(g = 0 en todos sus píxeles válidos) y la red predice p ≈ 0, D = s / s = 1 y la
pérdida es ≈ 0, como debe ser. Con s solo en el denominador, D = 0 y la red sería
castigada por acertar. Con 65.536 píxeles por imagen, s = 1 no cambia nada más.

Por qué el gradiente es exactamente 0 en la frontera: cada término lleva el
factor m_i, y ∂L/∂z_i hereda ese factor. La red no se castiga por lo que el
anotador tampoco pudo decidir.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORAR = 255


def separar_objetivo(objetivo: torch.Tensor, ignore_index: int = IGNORAR) -> tuple[torch.Tensor, torch.Tensor]:
    """De una máscara {0, 1, 255} de forma B × H × W saca (g, m), ambos B × 1 × H × W en float."""
    if objetivo.dim() == 4:
        objetivo = objetivo.squeeze(1)
    m = (objetivo != ignore_index).unsqueeze(1).float()
    g = (objetivo == 1).unsqueeze(1).float()
    return g, m


class BCEDiceIgnorando(nn.Module):
    def __init__(self, peso_bce: float = 1.0, peso_dice: float = 1.0, suavizado: float = 1.0,
                 ignore_index: int = IGNORAR) -> None:
        super().__init__()
        self.peso_bce = peso_bce
        self.peso_dice = peso_dice
        self.suavizado = suavizado
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
        # La pérdida se calcula en float32 aunque el modelo corra en float16 (AMP).
        logits = logits.float()
        g, m = separar_objetivo(objetivo, self.ignore_index)

        bce = F.binary_cross_entropy_with_logits(logits, g, reduction="none")
        bce = (bce * m).sum() / m.sum().clamp_min(1.0)

        p = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (p * g * m).sum(dims)
        suma = (p * m).sum(dims) + (g * m).sum(dims)
        dice = (2 * inter + self.suavizado) / (suma + self.suavizado)

        return self.peso_bce * bce + self.peso_dice * (1 - dice.mean())
