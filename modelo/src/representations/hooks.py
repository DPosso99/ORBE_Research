"""Representation Observatory: qué ve la U-Net por dentro.

Un forward hook es una función que PyTorch llama justo después de que una capa
calcula su salida. Aquí la usamos para copiar esa salida y resumirla, sin
cambiar nada del cálculo: el hook no devuelve nada, así que la salida sigue
igual y el gradiente no se toca.

Para cada imagen, capa y época se guarda un RepresentationRecord con tres
estadísticas por canal c del mapa A_c (de tamaño H' × W'):

    media[c]          = promedio de A_c                → cuánto se activa el canal
    desviacion[c]     = desviación de A_c               → cuánto varía en el espacio
    frac_casi_cero[c] = fracción de píxeles con |A_c| ≤ umbral
                        → después de ReLU, qué parte del mapa está "apagada"

Se guardan resúmenes y no los mapas completos porque 32 imágenes × 5 capas ×
3 épocas de mapas en float32 ocuparían varios GB. Si se pide, se conservan los
mapas de unas pocas imágenes para dibujarlos.

Uso típico:

    registros, mapas = extraer_representaciones(modelo, imagenes, ids, run_id="unet_s0", epoca=0)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Iterator

import torch
import torch.nn as nn


def resumir_por_canal(a: torch.Tensor, umbral: float = 1e-6) -> dict[str, torch.Tensor]:
    """a: B × C × H × W → media, desviación y fracción casi cero, cada una B × C."""
    a = a.detach().float()
    return {
        "media": a.mean(dim=(2, 3)),
        "desviacion": a.std(dim=(2, 3), unbiased=False),
        "frac_casi_cero": (a.abs() <= umbral).float().mean(dim=(2, 3)),
    }


class ObservadorRepresentaciones:
    """Engancha hooks en capas con nombre y acumula sus resúmenes.

    Úsalo como gestor de contexto para que los hooks se quiten siempre:

        with ObservadorRepresentaciones(modelo, ["enc1", "bottleneck"]) as obs:
            modelo(x)
        obs.resumenes["enc1"]   # lista de dicts, uno por forward
    """

    def __init__(self, modelo: nn.Module, puntos: Iterable[str] | None = None,
                 umbral: float = 1e-6, guardar_mapas: int = 0) -> None:
        self.modelo = modelo
        self.puntos = list(puntos if puntos is not None else getattr(modelo, "puntos_hook"))
        self.umbral = umbral
        self.guardar_mapas = guardar_mapas
        self.resumenes: dict[str, list[dict[str, torch.Tensor]]] = {p: [] for p in self.puntos}
        self.formas: dict[str, tuple[int, ...]] = {}
        self.mapas: dict[str, list[torch.Tensor]] = {p: [] for p in self.puntos}
        self._handles: list = []

        modulos = dict(modelo.named_modules())
        faltan = [p for p in self.puntos if p not in modulos]
        if faltan:
            raise KeyError(f"Capas inexistentes: {faltan}. Revisa modelo.named_modules().")
        self._modulos = {p: modulos[p] for p in self.puntos}

    def _hacer_hook(self, nombre: str):
        def hook(_modulo, _entrada, salida):
            self.formas[nombre] = tuple(salida.shape[1:])
            self.resumenes[nombre].append({k: v.cpu() for k, v in resumir_por_canal(salida, self.umbral).items()})
            ya = sum(t.shape[0] for t in self.mapas[nombre])
            if ya < self.guardar_mapas:
                self.mapas[nombre].append(salida.detach()[: self.guardar_mapas - ya].to("cpu", torch.float16))
        return hook

    def __enter__(self) -> "ObservadorRepresentaciones":
        for nombre, modulo in self._modulos.items():
            self._handles.append(modulo.register_forward_hook(self._hacer_hook(nombre)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@contextmanager
def modo_evaluacion(modelo: nn.Module) -> Iterator[None]:
    """eval() + no_grad() y, al salir, devuelve el modelo al modo en que estaba.

    eval() importa: con BatchNorm en modo entrenamiento, las activaciones de una
    imagen dependerían de las otras imágenes del lote.
    """
    estaba_entrenando = modelo.training
    modelo.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        modelo.train(estaba_entrenando)


def extraer_representaciones(modelo: nn.Module, imagenes: torch.Tensor, ids: list[str], run_id: str,
                             epoca: int, puntos: Iterable[str] | None = None, lote: int = 8,
                             umbral: float = 1e-6, guardar_mapas: int = 0,
                             dispositivo: str | torch.device | None = None):
    """Pasa un conjunto FIJO de imágenes y devuelve (registros, mapas).

    imagenes: N × C × H × W ya normalizadas (siempre las mismas en todas las épocas).
    registros: lista de RepresentationRecord (dicts), uno por imagen y capa.
    mapas: {capa: tensor k × C × H' × W'} de las primeras `guardar_mapas` imágenes.
    """
    if len(ids) != imagenes.shape[0]:
        raise ValueError("Debe haber un id por imagen.")
    dispositivo = dispositivo or next(modelo.parameters()).device
    obs = ObservadorRepresentaciones(modelo, puntos, umbral=umbral, guardar_mapas=guardar_mapas)
    with modo_evaluacion(modelo), obs:
        for i in range(0, imagenes.shape[0], lote):
            modelo(imagenes[i:i + lote].to(dispositivo))

    registros = []
    for capa in obs.puntos:
        stats = {k: torch.cat([r[k] for r in obs.resumenes[capa]]) for k in ("media", "desviacion", "frac_casi_cero")}
        for j, image_id in enumerate(ids):
            registros.append({
                "run_id": run_id,
                "epoch": int(epoca),
                "image_id": image_id,
                "layer": capa,
                "n_channels": int(obs.formas[capa][0]),
                "activation_shape": list(obs.formas[capa]),
                "mean": stats["media"][j].tolist(),
                "std": stats["desviacion"][j].tolist(),
                "frac_casi_cero": stats["frac_casi_cero"][j].tolist(),
                # Resúmenes de un número por capa, cómodos para tablas y Streamlit
                "mean_activation": float(stats["media"][j].mean()),
                "activation_sparsity": float(stats["frac_casi_cero"][j].mean()),
            })
    mapas = {capa: torch.cat(t) for capa, t in obs.mapas.items() if t}
    return registros, mapas


def guardar_registros(registros: list[dict], ruta: str) -> str:
    """Guarda en Parquet si pyarrow está disponible (Colab lo trae); si no, en JSON Lines."""
    import json
    import os

    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    try:
        import pandas as pd

        base = os.path.splitext(ruta)[0]
        pd.DataFrame(registros).to_parquet(base + ".parquet", index=False)
        return base + ".parquet"
    except Exception:
        base = os.path.splitext(ruta)[0]
        with open(base + ".jsonl", "w", encoding="utf-8") as fh:
            for r in registros:
                fh.write(json.dumps(r) + "\n")
        return base + ".jsonl"
