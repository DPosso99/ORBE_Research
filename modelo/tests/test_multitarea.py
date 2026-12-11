"""Pruebas de la versión multitarea con el Oxford falso de test_datos.py, en CPU."""

import csv

import numpy as np
import pytest
import torch

from src.data import transforms as T
from src.data.splits import agregar_normalizacion, construir_particion_provisional, guardar_particion
from src.losses import IGNORAR
from src.multitarea import (OxfordMultitarea, PerdidaMultitarea, UNetResNet34Multitarea, caja_de_mascara,
                            cajas_cabeza, cargar_multitarea, entrenar_multitarea, iou_caja, mascara_cabeza,
                            predecir_foto, predecir_multitarea, razas)
from src.train import cargar_config
from test_datos import crear_oxford_falso

CAJA = (10, 8, 30, 20)  # x0, y0, x1, y1 desde 0, sin incluir x1 ni y1


@pytest.fixture
def raiz(tmp_path):
    """Oxford falso con un xml de cabeza en cada foto de trainval y ninguno en test, como el real."""
    raiz = crear_oxford_falso(tmp_path / "oxford-iiit-pet")
    (raiz / "annotations" / "xmls").mkdir()
    x0, y0, x1, y1 = CAJA
    for linea in (raiz / "annotations" / "trainval.txt").read_text().splitlines():
        (raiz / "annotations" / "xmls" / f"{linea.split()[0]}.xml").write_text(
            f"<annotation><object><name>dog</name><bndbox><xmin>{x0 + 1}</xmin><ymin>{y0 + 1}</ymin>"
            f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object></annotation>")
    return raiz


def test_caja_voc_a_pixeles_y_de_vuelta(raiz):
    assert cajas_cabeza(raiz, "pug_trainval0") == [CAJA]
    assert cajas_cabeza(raiz, "pug_test0") == []
    m = mascara_cabeza([CAJA], 48, 64)
    assert m.sum() == 20 * 12 and caja_de_mascara(m) == CAJA
    assert (mascara_cabeza([], 48, 64) == IGNORAR).all()
    assert iou_caja((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert caja_de_mascara(np.zeros((5, 5), bool)) is None


def test_la_caja_sale_de_la_mancha_mas_grande():
    m = np.zeros((40, 40), np.uint8)
    m[2:4, 2:4] = 1
    m[10:30, 15:35] = 1
    assert caja_de_mascara(m) == (15, 10, 35, 30)


def test_razas_y_dataset(raiz):
    _, nombres, perro = razas(raiz)
    assert nombres == ["beagle", "pug", "saint_bernard", "Bengal"] and perro == [True, True, True, False]
    ids = ["pug_trainval0", "pug_test0"]
    ds = OxfordMultitarea(raiz, ids, [0.5] * 3, [0.25] * 3, T.entrenamiento(32), "train")
    con, sin = ds[0], ds[1]
    assert con["mascara"].shape == (2, 32, 32) and con["raza"] == 1
    assert set(con["mascara"][1].unique().tolist()) <= {0, 1, IGNORAR} and (con["mascara"][1] == 1).any()
    assert (sin["mascara"][1] == IGNORAR).all()  # sin xml la cabeza no cuenta en la pérdida
    ev = OxfordMultitarea(raiz, ids, [0.5] * 3, [0.25] * 3, T.Evaluacion(32), "eval")
    assert ev[0]["caja"].tolist() == list(CAJA) and ev[1]["caja"].tolist() == [-1] * 4


def test_salidas_y_gradiente_de_las_tres_tareas():
    m = UNetResNet34Multitarea(base_filters=4, n_razas=5, preentrenado=False)
    logits, logits_raza = m(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, 2, 64, 64) and logits_raza.shape == (2, 5)
    y = torch.zeros(2, 2, 64, 64, dtype=torch.long)
    y[1, 1] = IGNORAR  # una foto sin caja
    perdida = PerdidaMultitarea()((logits, logits_raza), y, torch.tensor([0, 3]))
    perdida.backward()
    assert torch.isfinite(perdida)
    assert m.clasificador[-1].weight.grad.abs().sum() > 0 and m.head.weight.grad.abs().sum() > 0


def _filas(carpeta):
    with open(carpeta / "metrics.csv") as fh:
        return [{k: v for k, v in f.items() if k != "segundos"} for f in csv.DictReader(fh)]


def test_entrena_reanuda_y_predice(raiz, tmp_path):
    p = agregar_normalizacion(construir_particion_provisional(raiz), raiz, lado=32)
    ruta = guardar_particion(p, tmp_path / "splits.json")

    def cfg(nombre):
        c = cargar_config("configs/base.yaml", {
            "experimento.base_filters": 4, "experimento.nombre_corrida": nombre,
            "datos.raiz": str(raiz), "datos.particion": str(ruta), "datos.lado": 32, "datos.num_workers": 0,
            "entrenamiento.epocas_max": 2, "entrenamiento.lote": 4, "representaciones.n_imagenes": 4,
            "salida.carpeta_corridas": str(tmp_path / "runs")})
        c["experimento"]["preentrenado"] = False
        return c

    callado = lambda *_: None  # noqa: E731
    seguida = entrenar_multitarea(cfg("seguida"), registrar=callado)
    entrenar_multitarea(cfg("cortada"), max_epocas_sesion=1, registrar=callado)  # "se cae Colab" tras la época 1
    cortada = entrenar_multitarea(cfg("cortada"), registrar=callado)
    assert len(_filas(cortada)) == 2 and _filas(cortada) == _filas(seguida)
    assert "reanudada desde la época 1" in (cortada / "notas.md").read_text(encoding="utf-8")
    assert entrenar_multitarea(cfg("seguida"), registrar=callado) == seguida  # terminada: no vuelve a entrenar
    assert len(_filas(seguida)) == 2

    tabla = predecir_multitarea(seguida, "val", tta=True, dispositivo="cpu")
    assert len(tabla) == len(p["particiones"]["val"]) and tabla.iou_cabeza.notna().all()
    assert tabla.dice.between(0, 1).all() and set(tabla.acierto_especie) <= {0, 1}
    assert (seguida / "metricas_multitarea_val_tta.csv").exists()
    prueba = predecir_multitarea(seguida, "test", tta=False, dispositivo="cpu")
    assert prueba.iou_cabeza.isna().all()  # la prueba de Oxford no trae cajas

    modelo, c = cargar_multitarea(seguida)
    foto = np.zeros((48, 64, 3), np.uint8)
    prob, caja, probs = predecir_foto(modelo, foto, [0.5] * 3, [0.25] * 3, c["datos"]["lado"])
    assert prob.shape == (48, 64) and probs.shape == (4,) and probs.sum() == pytest.approx(1, abs=1e-5)
    assert caja is None or len(caja) == 4
