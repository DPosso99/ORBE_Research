"""Predicciones de una corrida terminada, para la línea de evaluación.

    from src.predict import predecir
    tabla = predecir(".../runs/unet_f32_s0", conjunto="test")

Escribe en la carpeta de la corrida:
    pred_<conjunto>/<image_id>.npy     probabilidad de animal, float16, tamaño original de la foto
    metricas_<conjunto>.csv           Dice, IoU, Precision, Recall y exactitud por imagen
                                      (sin frontera), raza y tamaño de la foto
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data import transforms as T
from src.data.oxford import OxfordPerros, raza
from src.data.splits import cargar_particion
from src.metrics import UMBRAL, a_resolucion_original, metricas_pixel
from src.models.unet import construir_modelo


def predecir(carpeta_corrida: str | Path, conjunto: str = "test", guardar_probabilidades: bool = True,
             raiz: str | Path | None = None, dispositivo: str | torch.device | None = None, tta: bool = False):
    import pandas as pd

    carpeta = Path(carpeta_corrida)
    cfg = yaml.safe_load((carpeta / "config.yaml").read_text(encoding="utf-8"))
    ruta_particion = Path(cfg["datos"]["particion"])
    if not ruta_particion.exists():  # la corrida se entrenó en otra máquina: se usa la copia del proyecto (la huella se verifica abajo)
        ruta_particion = Path(__file__).resolve().parents[1] / "salidas" / "particion" / "splits.json"
    particion = cargar_particion(ruta_particion)
    if particion["huella_sha256"] != cfg["datos"]["huella_particion"]:
        raise ValueError("La partición actual no es la misma con la que se entrenó esta corrida")
    dispositivo = torch.device(dispositivo or ("cuda" if torch.cuda.is_available() else "cpu"))

    e = cfg["experimento"]
    modelo = construir_modelo(e["modelo"], 3, 1, e["base_filters"]).to(dispositivo)
    best = torch.load(carpeta / "best.pt", map_location=dispositivo, weights_only=False)
    modelo.load_state_dict(best["modelo"])
    modelo.eval()

    norm = particion["normalizacion"]
    ds = OxfordPerros(raiz or cfg["datos"]["raiz"], particion["particiones"][conjunto], norm["media"], norm["desv"],
                      T.Evaluacion(cfg["datos"]["lado"]), "eval")
    conjunto_archivo = conjunto + ("_tta" if tta else "")  # no pisa los resultados sin TTA
    salida = carpeta / f"pred_{conjunto_archivo}"
    if guardar_probabilidades:
        salida.mkdir(exist_ok=True)

    filas = []
    with torch.no_grad():
        for lote in DataLoader(ds, batch_size=1, num_workers=cfg["datos"]["num_workers"]):
            x = lote["imagen"].to(dispositivo)
            logits = modelo(x)
            if tta:  # promedio con la foto volteada; al deshacer el volteo el relleno vuelve a la derecha y se recorta igual
                logits = (logits + modelo(x.flip(-1)).flip(-1)) / 2
            original = lote["mascara_original"][0]
            prob = a_resolucion_original(logits[0], lote["tamano_red"][0], original.shape)
            image_id = lote["image_id"][0]
            filas.append({"image_id": image_id, "raza": raza(image_id),
                          **metricas_pixel(prob > UMBRAL, original.to(prob.device)),
                          "alto": original.shape[0], "ancho": original.shape[1]})
            if guardar_probabilidades:
                np.save(salida / f"{image_id}.npy", prob.cpu().numpy().astype(np.float16))

    tabla = pd.DataFrame(filas)
    tabla.to_csv(carpeta / f"metricas_{conjunto_archivo}.csv", index=False)
    return tabla
