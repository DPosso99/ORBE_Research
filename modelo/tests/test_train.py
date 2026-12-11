"""Pruebas del entrenamiento: métricas, reanudación tras un corte y predicción.

Usan el Oxford falso de test_datos.py, una U-Net de 4 filtros base e imágenes de 32 px, en CPU.
"""

import csv

import pytest
import torch

from src.data.splits import agregar_normalizacion, construir_particion_provisional, guardar_particion
from src.losses import IGNORAR
from src.metrics import dice_iou
from src.predict import predecir
from src.train import cargar_config, entrenar
from test_datos import crear_oxford_falso


def test_dice_iou_casos_limite():
    y = torch.tensor([[0, 1, 1, IGNORAR]])
    assert dice_iou(torch.tensor([[0, 1, 1, 1]]).bool(), y) == (1.0, 1.0)  # lo predicho en 255 no cuenta
    assert dice_iou(torch.zeros(1, 4).bool(), torch.zeros(1, 4).long()) == (1.0, 1.0)  # sin animal y sin predicción
    d, iou = dice_iou(torch.tensor([[1, 1, 0, 0]]).bool(), y)
    assert d == pytest.approx(0.5) and iou == pytest.approx(1 / 3)
    assert d == pytest.approx(2 * iou / (1 + iou))


@pytest.fixture
def entorno(tmp_path):
    raiz = crear_oxford_falso(tmp_path / "oxford-iiit-pet")
    p = agregar_normalizacion(construir_particion_provisional(raiz), raiz, lado=32)
    ruta = guardar_particion(p, tmp_path / "splits.json")

    def cfg(nombre, epocas=3):
        return cargar_config("configs/base.yaml", {
            "experimento.base_filters": 4, "experimento.nombre_corrida": nombre,
            "datos.raiz": str(raiz), "datos.particion": str(ruta), "datos.lado": 32, "datos.num_workers": 0,
            "entrenamiento.epocas_max": epocas, "entrenamiento.lote": 4,
            "representaciones.n_imagenes": 4, "representaciones.epocas": [0, 2],
            "salida.carpeta_corridas": str(tmp_path / "runs"),
        })
    return cfg


def _filas(carpeta):
    with open(carpeta / "metrics.csv") as fh:
        return [{k: v for k, v in f.items() if k != "segundos"} for f in csv.DictReader(fh)]


def test_corte_y_reanudacion_reproducen_la_corrida_sin_corte(entorno):
    sin_corte = entrenar(entorno("seguida"), registrar=lambda *_: None)
    con_corte = entorno("cortada")
    entrenar(con_corte, max_epocas_sesion=1, registrar=lambda *_: None)   # "se cae Colab" tras la época 1
    carpeta = entrenar(con_corte, registrar=lambda *_: None)              # reanuda en la época 2
    assert len(_filas(carpeta)) == 3
    assert _filas(carpeta) == _filas(sin_corte)
    assert "reanudada desde la época 1" in (carpeta / "notas.md").read_text(encoding="utf-8")
    for nombre in ("config.yaml", "entorno.txt", "last.pt", "best.pt"):
        assert (carpeta / nombre).exists()
    reps = sorted(p.stem for p in (carpeta / "representaciones").iterdir())
    assert reps[:2] == ["epoca_000", "epoca_002"] and reps[2].startswith("final_epoca_")


def test_una_corrida_terminada_no_se_vuelve_a_entrenar(entorno):
    cfg = entorno("terminada", epocas=1)
    carpeta = entrenar(cfg, registrar=lambda *_: None)
    entrenar(cfg, registrar=lambda *_: None)
    assert len(_filas(carpeta)) == 1


def test_predicciones_en_resolucion_original(entorno):
    carpeta = entrenar(entorno("predice", epocas=1), registrar=lambda *_: None)
    tabla = predecir(carpeta, conjunto="test")
    assert len(tabla) == 12 and tabla["dice"].between(0, 1).all()
    import numpy as np
    prob = np.load(carpeta / "pred_test" / f"{tabla.image_id[0]}.npy")
    assert prob.shape == (48, 64) and prob.dtype == np.float16
    assert (carpeta / "metricas_test.csv").exists()
