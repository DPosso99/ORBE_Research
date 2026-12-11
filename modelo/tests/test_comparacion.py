"""Pruebas de src/comparacion.py (comparación ORBE-U contra U-Net)."""

import numpy as np
import pytest
import torch

from src.comparacion import atencion_por_zona, bootstrap_pareado, permutacion_semillas, tiempo_inferencia
from src.data import transforms as T
from src.data.oxford import OxfordPerros
from src.data.splits import agregar_normalizacion, construir_particion_provisional
from src.models.unet import UNetAtencion
from test_datos import crear_oxford_falso


def test_permutacion_grupos_iguales_da_p_1():
    r = permutacion_semillas([0.95, 0.96, 0.955, 0.957, 0.953], [0.95, 0.96, 0.955, 0.957, 0.953])
    assert r["diferencia"] == pytest.approx(0) and r["p"] == pytest.approx(1.0)
    assert r["exacta"] and r["permutaciones"] == 252


def test_permutacion_grupos_separados_da_el_minimo_posible():
    r = permutacion_semillas([0.950, 0.951, 0.952, 0.953, 0.954], [0.960, 0.961, 0.962, 0.963, 0.964])
    assert r["diferencia"] == pytest.approx(0.01)
    assert r["p"] == pytest.approx(2 / 252)            # solo la repartición observada y su espejo


def test_permutacion_al_azar_se_parece_a_la_exacta():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 6), rng.normal(0.8, 1, 6)
    exacta = permutacion_semillas(a, b)
    azar = permutacion_semillas(a, b, n_max=500, semilla=1)
    assert exacta["exacta"] and not azar["exacta"]
    assert azar["p"] == pytest.approx(exacta["p"], abs=0.06)


def test_bootstrap_pareado():
    constante = bootstrap_pareado(np.full(50, 0.01))
    assert constante["media"] == constante["inf"] == constante["sup"] == pytest.approx(0.01)
    d = np.random.default_rng(0).normal(0.02, 0.05, 400)
    r = bootstrap_pareado(np.append(d, np.nan))          # los NaN se ignoran
    assert r["n"] == 400 and r["inf"] < r["media"] < r["sup"]
    assert r["sup"] - r["inf"] == pytest.approx(2 * 1.96 * 0.05 / np.sqrt(400), rel=0.2)


@pytest.fixture
def ds_y_modelo(tmp_path):
    raiz = crear_oxford_falso(tmp_path / "oxford-iiit-pet", n_trainval=6, n_test=1, alto=96, ancho=120)
    p = agregar_normalizacion(construir_particion_provisional(raiz), raiz, lado=64)
    n = p["normalizacion"]
    ds = OxfordPerros(raiz, p["particiones"]["val"], n["media"], n["desv"], T.Evaluacion(64), "eval")
    torch.manual_seed(0)
    return ds, UNetAtencion(base_filters=4)


def test_atencion_por_zona_y_tiempo(ds_y_modelo):
    ds, modelo = ds_y_modelo
    t = atencion_por_zona(modelo, ds, progreso=False)
    assert len(t) == len(ds) * 4 and set(t.compuerta) == set(UNetAtencion.compuertas)
    valores = t[["alfa_animal", "alfa_fondo"]].to_numpy()
    assert np.isfinite(valores).all() and (valores >= 0).all() and (valores <= 1).all()
    modelo.train()
    tiempo = tiempo_inferencia(modelo, ds, n=len(ds) + 2, calentamiento=1)
    assert tiempo["n"] == len(ds) + 2 and tiempo["mediana_ms"] > 0
    assert modelo.training                                # devuelve el modelo en el modo en que llegó
