"""Pruebas del análisis de representaciones (src/representations/analisis.py)."""

import numpy as np
import pytest
import torch

from src.data import transforms as T
from src.data.oxford import OxfordPerros
from src.data.splits import agregar_normalizacion, construir_particion_provisional
from src.losses import IGNORAR
from src.models.unet import construir_modelo
from src.representations.analisis import (etiquetas_por_celda, evolucion, medir_representaciones, rango_efectivo,
                                          resumen_correlacion)
from test_datos import crear_oxford_falso


def test_rango_efectivo_cuenta_los_canales_independientes():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(4, 20000))
    x = np.vstack([base, base + 1e-3 * rng.normal(size=base.shape)])     # 8 canales: 4 independientes, cada uno repetido
    r = resumen_correlacion(np.cov(x))
    assert r["rango_efectivo"] == pytest.approx(4, abs=0.05)
    assert r["pares_redundantes_pct"] == pytest.approx(100 * 4 / 28)    # 4 pares redundantes de 28 posibles
    assert rango_efectivo(np.eye(6)) == pytest.approx(6)


def test_canal_muerto_no_entra_en_la_correlacion():
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(size=(3, 5000)), np.zeros((1, 5000))])
    r = resumen_correlacion(np.cov(x))
    assert r["canales_muertos"] == 1 and r["canales"] == 4
    assert r["rango_efectivo"] == pytest.approx(3, abs=0.05)


def test_etiquetas_por_celda_mayoria_y_relleno():
    m = torch.zeros(8, 8, dtype=torch.long)
    m[:4, :4] = 1                          # perro arriba a la izquierda
    m[:4, 4:5] = IGNORAR                   # frontera
    m[:, 5:] = IGNORAR                     # relleno: la imagen real mide 8 × 5
    e = etiquetas_por_celda(m, (8, 5), (2, 2))
    assert e.tolist() == [[1, -1], [0, -1]]   # a la derecha, 3 de 4 columnas son relleno: no se usan
    m[:4, 5:6] = IGNORAR
    assert etiquetas_por_celda(m, (8, 6), (2, 2))[0, 1] == 2   # mitad frontera, mitad relleno → frontera
    mezcla = torch.zeros(4, 4, dtype=torch.long)
    mezcla[:, :1] = 1                                          # 25 % perro, 25 % frontera, 50 % fondo → fondo
    mezcla[:, 1:2] = IGNORAR
    assert etiquetas_por_celda(mezcla, (4, 4), (1, 1)).item() == 0
    mezcla[:, 2:3] = 1                                         # 50 % perro → perro
    assert etiquetas_por_celda(mezcla, (4, 4), (1, 1)).item() == 1
    mezcla[:, 2:3] = IGNORAR                                   # 25 % perro, 50 % frontera, 25 % fondo → frontera
    assert etiquetas_por_celda(mezcla, (4, 4), (1, 1)).item() == 2
    e1 = etiquetas_por_celda(m, (8, 5), (8, 8))
    assert e1[0, 4] == 2 and e1[0, 7] == -1 and e1[7, 0] == 0


def test_evolucion_similitud_y_canales_muertos():
    import pandas as pd

    filas = []
    for epoca, final, medias in ((0, False, [0.1, 0.5, 0.2]), (5, True, [0.2, 1.0, 0.4])):
        for img in ("a", "b"):
            filas.append({"image_id": img, "layer": "enc1", "epoch": epoca, "es_final": final,
                          "momento": "final" if final else "época 0", "mean": medias, "std": [0.1, 0.1, 0.1],
                          "frac_casi_cero": [1.0, 0.2, 0.3]})
    t = evolucion(pd.DataFrame(filas))
    assert list(t.momento) == ["época 0", "final"]
    assert t.similitud_con_final.tolist() == pytest.approx([1.0, 1.0])   # mismo perfil, otra escala
    assert t.canales_muertos_pct.tolist() == pytest.approx([100 / 3, 100 / 3])


def test_medir_representaciones_en_una_unet_pequena(tmp_path):
    raiz = crear_oxford_falso(tmp_path / "oxford-iiit-pet", n_trainval=6, n_test=1, alto=96, ancho=120)
    p = agregar_normalizacion(construir_particion_provisional(raiz), raiz, lado=64)
    n = p["normalizacion"]
    ds = OxfordPerros(raiz, p["particiones"]["val"], n["media"], n["desv"], T.Evaluacion(64), "eval")
    torch.manual_seed(0)
    modelo = construir_modelo("unet", 3, 1, 4)
    with torch.no_grad():                  # apaga el canal 0 de enc1: BatchNorm con peso y sesgo 0 → ReLU da 0
        bn = modelo.enc1.bloque[4]
        bn.weight[0] = 0.0
        bn.bias[0] = 0.0
    por_imagen, por_capa, covs = medir_representaciones(modelo, ds, progreso=False)
    assert list(por_capa.capa) == modelo.puntos_hook
    assert len(por_imagen) == len(ds) * len(modelo.puntos_hook)
    enc1 = por_capa.set_index("capa").loc["enc1"]
    assert enc1.canales == 4 and enc1.canales_muertos == 1
    assert 1 <= enc1.rango_efectivo <= 3 + 1e-9
    assert por_capa.set_index("capa").loc["bottleneck", "resolucion"] == "1/16"
    assert por_imagen[["act_animal", "act_fondo", "selectividad"]].notna().all().all()
    assert covs["dec1"].shape == (4, 4)
