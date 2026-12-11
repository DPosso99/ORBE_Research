"""Entrenamiento reproducible y reanudable en Colab (plan, secciones 7 y 9).

Uso desde un cuaderno:

    from src.train import cargar_config, entrenar
    cfg = cargar_config("configs/base.yaml", {"datos.particion": ".../splits.json", "experimento.semilla": 0})
    ruta = entrenar(cfg)                      # si existe last.pt, reanuda sola

Carpeta de cada corrida (una por modelo, filtros y semilla):

    <carpeta_corridas>/<modelo>_f<base>_s<semilla>/
        config.yaml        configuración completa + huella de la partición
        entorno.txt        una línea por sesión: versiones, GPU, fecha
        metrics.csv        una fila por época
        last.pt            checkpoint completo para reanudar
        best.pt            pesos con el mejor Dice de validación
        representaciones/  RepresentationRecord de las épocas elegidas y del mejor modelo
        notas.md           cortes, reanudaciones y fin de la corrida

El nombre no lleva fecha a propósito: al reanudar otro día, la corrida tiene que
encontrar su propia carpeta.
"""

from __future__ import annotations

import copy
import csv
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data import transforms as T
from src.data.oxford import OxfordPerros, cargar_imagen, ids_gatos, imagenes_sin_animal, normalizar
from src.data.splits import cargar_particion
from src.losses import BCEDiceIgnorando
from src.metrics import evaluar_lote_eval
from src.models.unet import construir_modelo, contar_parametros
from src.representations.hooks import extraer_representaciones, guardar_registros

COLUMNAS = ["epoca", "perdida_train", "perdida_val", "dice_val", "iou_val", "lr", "segundos", "mejor"]


# --------------------------------------------------------------------- configuración
def cargar_config(ruta: str | Path, cambios: dict | None = None) -> dict:
    """Lee el YAML y aplica cambios con claves 'seccion.campo', p. ej. {'experimento.semilla': 3}."""
    cfg = yaml.safe_load(Path(ruta).read_text(encoding="utf-8"))
    for clave, valor in (cambios or {}).items():
        seccion, campo = clave.split(".", 1)
        if seccion not in cfg or campo not in cfg[seccion]:
            raise KeyError(f"Clave desconocida en la configuración: {clave}")
        cfg[seccion][campo] = valor
    return cfg


def nombre_corrida(cfg: dict) -> str:
    e = cfg["experimento"]
    return e.get("nombre_corrida") or f"{e['modelo']}_f{e['base_filters']}_s{e['semilla']}"


def fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla % 2**32)
    torch.manual_seed(semilla)


def describir_entorno(dispositivo: torch.device) -> str:
    import albumentations

    gpu = torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else "sin GPU"
    return (f"{datetime.now().isoformat(timespec='seconds')} · Python {platform.python_version()} · "
            f"torch {torch.__version__} · albumentations {albumentations.__version__} · GPU: {gpu}")


# --------------------------------------------------------------------- checkpoints
def guardar_atomico(objeto: dict, ruta: Path) -> None:
    """Escribe a un temporal y lo renombra: un corte a mitad de la escritura no corrompe el archivo."""
    tmp = ruta.with_suffix(ruta.suffix + ".tmp")
    torch.save(objeto, tmp)
    os.replace(tmp, ruta)


def estados_aleatorios() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restaurar_aleatorios(e: dict) -> None:
    # PyTorch solo acepta estados aleatorios como ByteTensor en CPU, aunque sean de la GPU.
    random.setstate(e["python"])
    np.random.set_state(e["numpy"])
    torch.set_rng_state(e["torch"].cpu())
    if e.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in e["cuda"]])


# --------------------------------------------------------------------- datos
def preparar_datos(cfg: dict, particion: dict):
    d = cfg["datos"]
    if "normalizacion" not in particion:
        raise KeyError("La partición no tiene media y desviación: ejecuta splits.agregar_normalizacion y guárdala.")
    media, desv = particion["normalizacion"]["media"], particion["normalizacion"]["desv"]
    excluir = set(particion.get("sin_animal", [])) if d["excluir_sin_animal"] else set()
    ids_train = [i for i in particion["particiones"]["train"] if i not in excluir]
    if d.get("gatos"):
        gatos = ids_gatos(d["raiz"])
        vacios = set(imagenes_sin_animal(d["raiz"], gatos))
        ids_train += [i for i in gatos if i not in vacios]
    ids_val = particion["particiones"]["val"]
    ds_train = OxfordPerros(d["raiz"], ids_train, media, desv, T.entrenamiento(d["lado"], cfg["aumento"]),
                            "train", semilla=cfg["experimento"]["semilla"])
    ds_val = OxfordPerros(d["raiz"], ids_val, media, desv, T.Evaluacion(d["lado"]), "eval")

    # Imágenes fijas para las activaciones: siempre las mismas, del mismo tamaño
    sin = set(particion.get("sin_animal", []))
    ids_fijas = [i for i in sorted(ids_val) if i not in sin][: cfg["representaciones"]["n_imagenes"]]
    fijas = torch.stack([normalizar(T.recorte_central(cargar_imagen(d["raiz"], i), d["lado"]), media, desv)
                         for i in ids_fijas])
    return ds_train, ds_val, fijas, ids_fijas


def cargador_train(ds: OxfordPerros, cfg: dict, epoca: int, cuda: bool) -> DataLoader:
    ds.fijar_epoca(epoca)
    g = torch.Generator().manual_seed(cfg["experimento"]["semilla"] * 1000 + epoca)  # orden propio de cada época
    return DataLoader(ds, batch_size=cfg["entrenamiento"]["lote"], shuffle=True, generator=g, drop_last=True,
                      num_workers=cfg["datos"]["num_workers"], pin_memory=cuda)


# --------------------------------------------------------------------- bucle
def validar(modelo, cargador, f_perdida, dispositivo, usar_amp: bool) -> tuple[float, float, float]:
    modelo.eval()
    perdidas, filas = [], []
    with torch.no_grad():
        for lote in cargador:
            x = lote["imagen"].to(dispositivo)
            with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=usar_amp):
                logits = modelo(x)
            perdidas.append(f_perdida(logits, lote["mascara"].to(dispositivo)).item())
            filas += evaluar_lote_eval(logits, lote)
    return float(np.mean(perdidas)), float(np.mean([f["dice"] for f in filas])), float(np.mean([f["iou"] for f in filas]))


def entrenar(cfg: dict, max_epocas_sesion: int | None = None, dispositivo: str | torch.device | None = None,
             registrar=print) -> Path:
    """Entrena (o reanuda) una corrida. `max_epocas_sesion` corta tras N épocas, para simular un corte."""
    cfg = copy.deepcopy(cfg)
    dispositivo = torch.device(dispositivo or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = dispositivo.type == "cuda"
    usar_amp = bool(cfg["entrenamiento"]["amp"]) and cuda
    e, ent = cfg["experimento"], cfg["entrenamiento"]

    if not cfg["datos"].get("particion"):
        raise ValueError("Falta datos.particion (ruta a splits.json)")
    particion = cargar_particion(cfg["datos"]["particion"])
    cfg["datos"]["huella_particion"] = particion["huella_sha256"]

    carpeta = Path(cfg["salida"]["carpeta_corridas"]) / nombre_corrida(cfg)
    (carpeta / "representaciones").mkdir(parents=True, exist_ok=True)
    ruta_last, ruta_best, ruta_metricas = carpeta / "last.pt", carpeta / "best.pt", carpeta / "metrics.csv"
    with open(carpeta / "entorno.txt", "a", encoding="utf-8") as fh:
        fh.write(describir_entorno(dispositivo) + "\n")

    ds_train, ds_val, fijas, ids_fijas = preparar_datos(cfg, particion)
    cargador_val = DataLoader(ds_val, batch_size=1, shuffle=False, num_workers=cfg["datos"]["num_workers"])

    fijar_semillas(e["semilla"])
    modelo = construir_modelo(e["modelo"], 3, 1, e["base_filters"]).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=ent["lr"], weight_decay=ent["weight_decay"])
    planificador = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=ent["plateau_factor"],
                                                              patience=ent["plateau_paciencia"])
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)
    f_perdida = BCEDiceIgnorando(cfg["perdida"]["peso_bce"], cfg["perdida"]["peso_dice"])

    inicio, mejor, sin_mejorar, terminada = 1, -1.0, 0, False
    if ruta_last.exists():
        # Se carga en CPU: load_state_dict ya copia pesos y estado del optimizador a la GPU,
        # y los estados aleatorios tienen que quedarse en CPU (ver restaurar_aleatorios).
        ck = torch.load(ruta_last, map_location="cpu", weights_only=False)
        if ck["huella_particion"] != particion["huella_sha256"]:
            raise ValueError("last.pt se entrenó con otra partición: usa otra carpeta de corrida")
        modelo.load_state_dict(ck["modelo"]); opt.load_state_dict(ck["optimizador"])
        planificador.load_state_dict(ck["planificador"]); escalador.load_state_dict(ck["escalador"])
        restaurar_aleatorios(ck["aleatorios"])
        inicio, mejor, sin_mejorar, terminada = ck["epoca"] + 1, ck["mejor_dice"], ck["sin_mejorar"], ck["terminada"]
        with open(carpeta / "notas.md", "a", encoding="utf-8") as fh:
            fh.write(f"- {datetime.now():%Y-%m-%d %H:%M} · reanudada desde la época {ck['epoca']}\n")
        registrar(f"Reanudando {carpeta.name} desde la época {inicio} (mejor Dice {mejor:.4f})")
        if terminada:
            registrar("La corrida ya había terminado; no hay nada que hacer.")
            return carpeta
    else:
        cfg["experimento"]["parametros"] = contar_parametros(modelo)
        (carpeta / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        with open(ruta_metricas, "w", newline="") as fh:
            csv.writer(fh).writerow(COLUMNAS)
        with open(carpeta / "notas.md", "a", encoding="utf-8") as fh:
            fh.write(f"# {carpeta.name}\n\n- {datetime.now():%Y-%m-%d %H:%M} · inicio · "
                     f"{cfg['experimento']['parametros']:,} parámetros · partición {particion['huella_sha256'][:12]}\n")
        registrar(f"Nueva corrida {carpeta.name}: {cfg['experimento']['parametros']:,} parámetros")

    epocas_rep = set(cfg["representaciones"]["epocas"])
    if inicio == 1 and 0 in epocas_rep:
        registros, _ = extraer_representaciones(modelo, fijas, ids_fijas, carpeta.name, 0, dispositivo=dispositivo)
        guardar_registros(registros, carpeta / "representaciones" / "epoca_000")

    sesion = 0
    for epoca in range(inicio, ent["epocas_max"] + 1):
        t0 = time.time()
        fijar_semillas(e["semilla"] * 1000 + epoca)
        modelo.train()
        perdidas = []
        for lote in cargador_train(ds_train, cfg, epoca, cuda):
            x, y = lote["imagen"].to(dispositivo, non_blocking=True), lote["mascara"].to(dispositivo, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=usar_amp):
                perdida = f_perdida(modelo(x), y)
            escalador.scale(perdida).backward()
            escalador.step(opt)
            escalador.update()
            perdidas.append(perdida.item())

        perdida_val, dice_val, iou_val = validar(modelo, cargador_val, f_perdida, dispositivo, usar_amp)
        planificador.step(dice_val)
        es_mejor = dice_val > mejor
        if es_mejor:
            mejor, sin_mejorar = dice_val, 0
            guardar_atomico({"modelo": modelo.state_dict(), "epoca": epoca, "dice_val": dice_val,
                             "config": cfg}, ruta_best)
        else:
            sin_mejorar += 1
        terminada = sin_mejorar >= ent["paciencia_early_stopping"] or epoca == ent["epocas_max"]

        segundos = time.time() - t0
        with open(ruta_metricas, "a", newline="") as fh:
            csv.writer(fh).writerow([epoca, f"{np.mean(perdidas):.6f}", f"{perdida_val:.6f}", f"{dice_val:.6f}",
                                     f"{iou_val:.6f}", f"{opt.param_groups[0]['lr']:.2e}", f"{segundos:.1f}", int(es_mejor)])
        guardar_atomico({"epoca": epoca, "mejor_dice": mejor, "sin_mejorar": sin_mejorar, "terminada": terminada,
                         "huella_particion": particion["huella_sha256"], "modelo": modelo.state_dict(),
                         "optimizador": opt.state_dict(), "planificador": planificador.state_dict(),
                         "escalador": escalador.state_dict(), "aleatorios": estados_aleatorios()}, ruta_last)
        registrar(f"época {epoca:>3} · pérdida {np.mean(perdidas):.4f} / {perdida_val:.4f} · Dice val {dice_val:.4f}"
                  f"{' ★' if es_mejor else ''} · {segundos:.0f} s")

        if epoca in epocas_rep:
            registros, _ = extraer_representaciones(modelo, fijas, ids_fijas, carpeta.name, epoca, dispositivo=dispositivo)
            guardar_registros(registros, carpeta / "representaciones" / f"epoca_{epoca:03d}")

        if terminada:
            break
        sesion += 1
        if max_epocas_sesion is not None and sesion >= max_epocas_sesion:
            registrar(f"Sesión detenida tras {sesion} épocas; vuelve a llamar a entrenar() para reanudar.")
            return carpeta

    # Fin: activaciones del mejor modelo
    best = torch.load(ruta_best, map_location=dispositivo, weights_only=False)
    modelo.load_state_dict(best["modelo"])
    registros, _ = extraer_representaciones(modelo, fijas, ids_fijas, carpeta.name, best["epoca"], dispositivo=dispositivo)
    guardar_registros(registros, carpeta / "representaciones" / f"final_epoca_{best['epoca']:03d}")
    with open(carpeta / "notas.md", "a", encoding="utf-8") as fh:
        fh.write(f"- {datetime.now():%Y-%m-%d %H:%M} · terminada en la época {epoca} · "
                 f"mejor Dice de validación {mejor:.4f} (época {best['epoca']})\n")
    registrar(f"Terminada. Mejor Dice de validación {mejor:.4f} en la época {best['epoca']}")
    return carpeta
