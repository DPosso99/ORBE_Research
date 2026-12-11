"""Pruebas del pipeline de datos con un Oxford-IIIT Pet falso en miniatura.

Ejecutar desde la carpeta raíz del proyecto:   python -m pytest -q
"""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.data import transforms as T
from src.data.duplicados import pares_candidatos
from src.data.oxford import (OxfordPerros, cargar_mascara, ids_perros, imagenes_sin_animal, raza,
                             recodificar_trimap)
from src.data.splits import (agregar_normalizacion, aplicar_exclusiones, cargar_particion,
                             cargar_particion_csv, construir_particion_provisional, decisiones_por_defecto,
                             guardar_particion, huella)
from src.losses import IGNORAR
from src.metrics import a_resolucion_original, dice_iou, metricas_pixel

RAZAS_PERRO = ["beagle", "pug", "saint_bernard"]


def crear_oxford_falso(raiz, n_trainval=12, n_test=4, alto=48, ancho=64, semilla=0):
    """Misma estructura de carpetas que deja torchvision. Cada perro es una elipse con su borde ambiguo.

    El primer beagle de test no tiene animal (como las 9 imágenes reales sin animal).
    """
    rng = np.random.default_rng(semilla)
    (raiz / "images").mkdir(parents=True)
    (raiz / "annotations" / "trimaps").mkdir(parents=True)
    yy, xx = np.mgrid[:alto, :ancho]
    listas = {"trainval": [], "test": []}
    especies = [(r, 2) for r in RAZAS_PERRO] + [("Bengal", 1)]
    for k, (nombre, especie) in enumerate(especies):
        for conjunto, n in (("trainval", n_trainval), ("test", n_test)):
            for j in range(n):
                image_id = f"{nombre}_{conjunto}{j}"
                cy, cx = rng.uniform(0.35, 0.65) * alto, rng.uniform(0.35, 0.65) * ancho
                ry, rx = rng.uniform(0.15, 0.3) * alto, rng.uniform(0.15, 0.3) * ancho
                d = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
                trimap = np.where(d < 0.8, 1, np.where(d > 1.2, 2, 3)).astype(np.uint8)
                if image_id == "beagle_test0":
                    trimap[trimap != 2] = 2
                base = rng.integers(40, 90, (alto, ancho, 3))
                img = np.clip(base + (trimap == 1)[..., None] * np.array([120, 60 + 20 * k, 30]), 0, 255)
                Image.fromarray(img.astype(np.uint8)).save(raiz / "images" / f"{image_id}.jpg", quality=95)
                Image.fromarray(trimap).save(raiz / "annotations" / "trimaps" / f"{image_id}.png")
                listas[conjunto].append(f"{image_id} {k + 1} {especie} {k + 1}")
    for conjunto, lineas in listas.items():
        (raiz / "annotations" / f"{conjunto}.txt").write_text("\n".join(lineas) + "\n")
    return raiz


@pytest.fixture
def raiz(tmp_path):
    return crear_oxford_falso(tmp_path / "oxford-iiit-pet")


# ------------------------------------------------------------------ lectura
def test_solo_perros_y_trimap_recodificado(raiz):
    ids = ids_perros(raiz, "trainval")
    assert len(ids) == 12 * len(RAZAS_PERRO) and all(i[0].islower() for i in ids)
    assert raza("saint_bernard_trainval3") == "saint_bernard"
    y = recodificar_trimap(np.array([[1, 2, 3]], dtype=np.uint8))
    assert y.tolist() == [[1, 0, IGNORAR]]
    assert set(np.unique(cargar_mascara(raiz, ids[0]))) <= {0, 1, IGNORAR}


def test_detecta_imagenes_sin_animal(raiz):
    assert imagenes_sin_animal(raiz, ids_perros(raiz, "test")) == ["beagle_test0"]


# ------------------------------------------------------------------ partición
def test_particion_provisional_sin_fuga_y_estratificada(raiz):
    p = construir_particion_provisional(raiz)
    tr, va, te = (set(p["particiones"][c]) for c in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te)
    assert te == set(ids_perros(raiz, "test"))
    assert {raza(i) for i in va} == set(RAZAS_PERRO)
    assert p["sin_animal"] == ["beagle_test0"]
    assert p["huella_sha256"] == huella(p["particiones"])
    assert construir_particion_provisional(raiz)["huella_sha256"] == p["huella_sha256"]  # determinista


def test_carga_el_csv_del_equipo_con_otros_nombres_de_columna(raiz, tmp_path):
    p = construir_particion_provisional(raiz)
    nombres = {"train": "entrenamiento", "val": "validacion", "test": "prueba"}
    filas = ["imagen,particion"] + [f"{i}.jpg,{nombres[c]}" for c in nombres for i in p["particiones"][c]]
    (tmp_path / "splits.csv").write_text("\n".join(filas))
    q = cargar_particion_csv(tmp_path / "splits.csv")
    assert q["huella_sha256"] == p["huella_sha256"]


def test_detecta_fuga_y_archivo_modificado(raiz, tmp_path):
    p = construir_particion_provisional(raiz)
    ruta = guardar_particion(p, tmp_path / "splits.json")
    datos = json.loads(ruta.read_text())
    datos["particiones"]["val"].append(datos["particiones"]["test"][0])
    ruta.write_text(json.dumps(datos))
    with pytest.raises(ValueError):
        cargar_particion(ruta)


def test_normalizacion_usa_solo_entrenamiento(raiz):
    p = agregar_normalizacion(construir_particion_provisional(raiz), raiz, lado=32)
    n = p["normalizacion"]
    assert len(n["media"]) == 3 and all(0 < m < 1 for m in n["media"]) and all(s > 0 for s in n["desv"])
    assert str(len(p["particiones"]["train"])) in n["calculada_con"]


# ------------------------------------------------------------------ transformaciones
def test_aumento_mueve_igual_imagen_y_mascara():
    """Un cuadrado pintado en la imagen debe quedar exactamente donde lo deja la máscara."""
    img = np.zeros((96, 128, 3), np.uint8)
    y = np.zeros((96, 128), np.uint8)
    img[30:70, 40:90] = 255
    y[30:70, 40:90] = 1
    t = T.entrenamiento(64, {"prob_color": 0.0, "prob_afin": 1.0})
    for s in range(20):
        t.set_random_seed(s)
        r = t(image=img, mask=y)
        m = r["mask"]
        assert set(np.unique(m)) <= {0, 1, IGNORAR}  # nunca aparecen etiquetas nuevas
        validos = m != IGNORAR
        blanco = r["image"][..., 0] > 127
        acuerdo = (blanco[validos] == (m[validos] == 1)).mean()
        assert acuerdo > 0.97, (s, acuerdo)


def test_misma_semilla_mismo_aumento():
    img = np.random.default_rng(0).integers(0, 255, (80, 100, 3), dtype=np.uint8)
    y = (img[..., 0] > 128).astype(np.uint8)
    t = T.entrenamiento(64)
    t.set_random_seed(7); a = t(image=img, mask=y)
    t.set_random_seed(7); b = t(image=img, mask=y)
    assert np.array_equal(a["image"], b["image"]) and np.array_equal(a["mask"], b["mask"])


def test_evaluacion_rellena_a_multiplo_de_16_y_vuelve_al_tamano_original():
    img = np.zeros((375, 500, 3), np.uint8)
    y = np.zeros((375, 500), np.uint8)
    y[100:200, 150:300] = 1
    r = T.Evaluacion(256)(img, y)
    h, w = r["image"].shape[:2]
    assert h % 16 == 0 and w % 16 == 0
    assert r["tamano_red"] == (256, 341)
    assert (r["mask"][256:, :] == IGNORAR).all() and (r["mask"][:, 341:] == IGNORAR).all()
    # Una predicción perfecta en la resolución de la red, llevada a la original, da Dice ≈ 1
    logits = torch.where(torch.from_numpy(r["mask"]) == 1, 10.0, -10.0)
    prob = a_resolucion_original(logits, r["tamano_red"], y.shape)
    assert prob.shape == (375, 500)
    assert dice_iou(prob > 0.5, torch.from_numpy(y).long())[0] > 0.97


def test_precision_recall_exactitud_casos_a_mano():
    # objetivo: 3 animal, 2 fondo, 1 frontera (255). Predicción: 2 aciertos, 1 animal perdido, 1 fondo de más
    y = torch.tensor([[1, 1, 1, 0, 0, IGNORAR]])
    m = metricas_pixel(torch.tensor([[1, 1, 0, 1, 0, 1]]).bool(), y)
    assert m["precision"] == pytest.approx(2 / 3)      # de 3 marcados (sin contar la frontera), 2 eran animal
    assert m["recall"] == pytest.approx(2 / 3)         # de 3 de animal, encontró 2
    assert m["exactitud"] == pytest.approx(3 / 5)      # 2 aciertos de animal + 1 de fondo, de 5 válidos
    assert (m["dice"], m["iou"]) == dice_iou(torch.tensor([[1, 1, 0, 1, 0, 1]]).bool(), y)
    vacio = metricas_pixel(torch.zeros(1, 4).bool(), torch.zeros(1, 4).long())
    assert vacio == {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0, "exactitud": 1.0}
    nada = metricas_pixel(torch.zeros(1, 3).bool(), torch.tensor([[1, 1, 0]]))
    assert nada["precision"] == 0.0 and nada["recall"] == 0.0 and nada["exactitud"] == pytest.approx(1 / 3)


def test_precision_recall_coinciden_con_la_definicion_en_mascaras_al_azar():
    rng = np.random.default_rng(3)
    for _ in range(20):
        y = rng.choice([0, 1, IGNORAR], size=(30, 40), p=[0.5, 0.4, 0.1])
        p = rng.random((30, 40)) < 0.45
        m = metricas_pixel(torch.from_numpy(p), torch.from_numpy(y))
        v = y != IGNORAR
        tp, fp, fn = (p & (y == 1) & v).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
        tn = (~p & (y == 0)).sum()
        assert m["precision"] == pytest.approx(tp / (tp + fp))
        assert m["recall"] == pytest.approx(tp / (tp + fn))
        assert m["exactitud"] == pytest.approx((tp + tn) / v.sum())
        assert m["dice"] == pytest.approx(2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]))


def test_dataset_entrega_tensores_listos(raiz):
    p = agregar_normalizacion(construir_particion_provisional(raiz), raiz, lado=32)
    n = p["normalizacion"]
    ds = OxfordPerros(raiz, p["particiones"]["train"], n["media"], n["desv"], T.entrenamiento(32), "train")
    item = ds[0]
    assert item["imagen"].shape == (3, 32, 32) and item["mascara"].shape == (32, 32)
    assert item["imagen"].dtype == torch.float32 and item["mascara"].dtype == torch.int64
    ds_eval = OxfordPerros(raiz, p["particiones"]["val"], n["media"], n["desv"], T.Evaluacion(32), "eval")
    e = ds_eval[0]
    assert e["imagen"].shape[1] % 16 == 0 and e["imagen"].shape[2] % 16 == 0
    assert e["mascara_original"].shape == (48, 64)


# ------------------------------------------------------------------ casi duplicados
def test_encuentra_una_foto_de_prueba_recomprimida_en_entrenamiento(raiz):
    p = construir_particion_provisional(raiz)
    original = p["particiones"]["test"][1]
    copia = "pug_trainvalcopia"
    with Image.open(raiz / "images" / f"{original}.jpg") as im:
        w, h = im.size
        im.crop((1, 1, w - 1, h - 1)).resize((w + 8, h + 6)).save(raiz / "images" / f"{copia}.jpg", quality=60)
    p["particiones"]["train"].append(copia)
    pares = pares_candidatos(p, raiz, umbral=8)
    assert ((pares["id_a"] == original) & (pares["id_b"] == copia)).any()


# ------------------------------------------------------------------ depuración de duplicados
@pytest.fixture
def raiz_grande(tmp_path):
    """Más imágenes por raza, para que quitar dos de validación no deje una raza vacía."""
    return crear_oxford_falso(tmp_path / "oxford-grande", n_trainval=40, n_test=4)


def _pares_ejemplo(p):
    import pandas as pd

    te, tr, va = p["particiones"]["test"], p["particiones"]["train"], p["particiones"]["val"]
    return pd.DataFrame([
        {"id_a": te[0], "conjunto_a": "test", "id_b": tr[0], "conjunto_b": "train", "distancia": 0},
        {"id_a": te[1], "conjunto_a": "test", "id_b": va[0], "conjunto_b": "val", "distancia": 4},
        {"id_a": va[1], "conjunto_a": "val", "id_b": tr[1], "conjunto_b": "train", "distancia": 0},
        {"id_a": te[2], "conjunto_a": "test", "id_b": tr[2], "conjunto_b": "train", "distancia": 8},
    ])


def test_decisiones_nunca_tocan_el_test(raiz_grande):
    p = construir_particion_provisional(raiz_grande)
    d = decisiones_por_defecto(_pares_ejemplo(p))
    assert list(d.decision) == ["excluir", "excluir", "excluir", "revisar"]
    assert list(d.conjunto_excluido) == ["train", "val", "val", "train"]
    assert not set(d.a_excluir) & set(p["particiones"]["test"])


def test_aplicar_exclusiones(raiz_grande):
    p = construir_particion_provisional(raiz_grande)
    pares = _pares_ejemplo(p)
    q = aplicar_exclusiones(p, decisiones_por_defecto(pares))
    assert q["particiones"]["test"] == p["particiones"]["test"]            # test intacto
    assert pares.id_b[0] not in q["particiones"]["train"]                  # copia de train fuera
    assert pares.id_b[1] not in q["particiones"]["val"]                    # copia de val fuera
    assert pares.id_a[2] not in q["particiones"]["val"]                    # par val ↔ train: sale el de val
    assert pares.id_b[3] in q["particiones"]["train"]                      # "revisar" no se aplica
    assert q["conteos"]["train"] == p["conteos"]["train"] - 1
    assert q["huella_sha256"] != p["huella_sha256"] and "normalizacion" not in q
    assert len(q["depuracion"]["excluidas"]) == 3 and q["depuracion"]["pares_sin_decidir"] == 1
    assert p["conteos"]["train"] == len(p["particiones"]["train"])         # el original no cambia
