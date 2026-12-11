"""Versión multitarea de la U-Net con encoder ResNet-34: una red, tres salidas.

    1. Máscara del animal: el trimap de Oxford, como en todos nuestros modelos.
    2. Caja de la cabeza: annotations/xmls de Oxford (Pascal VOC, una cabeza por foto).
       La red pinta la caja como un rectángulo en un segundo canal del decoder, y la caja
       predicha es el rectángulo que encierra la mancha más grande de ese canal. Así el
       aumento de datos mueve la caja igual que la foto, sin código aparte.
    3. Raza: la columna CLASS-ID de las listas de Oxford (37 salidas; entrenando solo con perros compiten las 25 de perro).
       Sale de layer4 de la misma ResNet-34 (la parte que la U-Net descarta), puesta sobre
       el bottleneck con sus pesos de ImageNet.

Todas las etiquetas vienen del dataset y las pusieron personas. Oxford no trae cajas para su
prueba, así que la caja se mide en validación (367 fotos). La época se elige por el Dice del
animal en validación, como en todos nuestros modelos: la caja y la raza no influyen en esa
elección.

    from src.multitarea import entrenar_multitarea, predecir_multitarea
    carpeta = entrenar_multitarea(cfg)                    # cfg de src.train.cargar_config; reanuda sola
    tabla = predecir_multitarea(carpeta, "test", tta=True)
"""

from __future__ import annotations

import copy
import csv
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data import transforms as T
from src.data.oxford import (ESPECIE_PERRO, OxfordPerros, cargar_imagen, cargar_mascara, leer_lista, normalizar,
                             raza, semilla_muestra)
from src.data.splits import cargar_particion
from src.losses import IGNORAR, BCEDiceIgnorando
from src.metrics import UMBRAL, a_resolucion_original, metricas_pixel
from src.models.unet import UNetResNet34, contar_parametros
from src.train import (cargador_train, describir_entorno, estados_aleatorios, fijar_semillas, guardar_atomico,
                       nombre_corrida, preparar_datos, restaurar_aleatorios)

COLUMNAS = ["epoca", "perdida_train", "perdida_val", "dice_val", "iou_cabeza_val", "acierto_raza_val", "lr",
            "segundos", "mejor"]
# factor_lr_resnet: las capas de ImageNet aprenden más lento; con el lr de la U-Net pierden lo que saben de razas.
POR_DEFECTO = {"peso_cabeza": 1.0, "peso_raza": 0.5, "factor_lr_resnet": 0.1}


# --------------------------------------------------------------------- etiquetas
def razas(raiz: str | Path) -> tuple[dict[str, int], list[str], list[bool]]:
    """image_id → clase (0 a 36), y por clase el nombre de la raza y si es de perro."""
    filas = [f for c in ("trainval", "test") for f in leer_lista(raiz, c)]
    nombres = {f["clase"] - 1: raza(f["image_id"]) for f in filas}
    perro = {f["clase"] - 1: f["especie"] == ESPECIE_PERRO for f in filas}
    n = max(nombres) + 1
    return {f["image_id"]: f["clase"] - 1 for f in filas}, [nombres[c] for c in range(n)], [perro[c] for c in range(n)]


def cajas_cabeza(raiz: str | Path, image_id: str) -> list[tuple[int, int, int, int]]:
    """Cajas de annotations/xmls/<id>.xml como (x0, y0, x1, y1) en píxeles desde 0, sin incluir x1 ni y1.

    Pascal VOC cuenta desde 1 e incluye el último píxel (en Oxford xmin vale 1 como mínimo y
    xmax llega al ancho de la foto). Lista vacía si la foto no tiene xml, como toda la prueba.
    """
    ruta = Path(raiz) / "annotations" / "xmls" / f"{image_id}.xml"
    if not ruta.exists():
        return []
    return [(int(b.findtext("xmin")) - 1, int(b.findtext("ymin")) - 1, int(b.findtext("xmax")), int(b.findtext("ymax")))
            for b in ET.parse(ruta).getroot().iter("bndbox")]


def mascara_cabeza(cajas, alto: int, ancho: int) -> np.ndarray:
    """1 dentro de las cajas y 0 fuera; 255 en toda la foto si no tiene caja (no cuenta en la pérdida)."""
    if not cajas:
        return np.full((alto, ancho), IGNORAR, np.uint8)
    m = np.zeros((alto, ancho), np.uint8)
    for x0, y0, x1, y1 in cajas:
        m[y0:y1, x0:x1] = 1
    return m


def caja_de_mascara(binaria: np.ndarray) -> tuple[int, int, int, int] | None:
    """Rectángulo (x0, y0, x1, y1) de la mancha más grande, o None si no hay ninguna."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(binaria.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    return int(x), int(y), int(x + w), int(y + h)


def iou_caja(a, b) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------- datos
class OxfordMultitarea(OxfordPerros):
    """OxfordPerros con la caja de la cabeza y la raza.

    train: "mascara" es 2 × H × W (canal 0 animal, canal 1 cabeza; 255 = no cuenta).
    eval:  lo mismo que OxfordPerros, más "caja" en la resolución original ((-1, -1, -1, -1) si no tiene).
    Los dos modos agregan "raza", la clase de 0 a 36.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.clase = razas(self.raiz)[0]

    @classmethod
    def desde(cls, ds: OxfordPerros) -> "OxfordMultitarea":
        return cls(ds.raiz, ds.ids, ds.media, ds.desv, ds.transform, ds.modo, ds.semilla)

    def __getitem__(self, i: int) -> dict:
        image_id = self.ids[i]
        cajas = cajas_cabeza(self.raiz, image_id)
        if self.modo == "eval":  # solo Bengal_105, un gato de entrenamiento, tiene dos cajas
            return {**super().__getitem__(i), "raza": self.clase[image_id],
                    "caja": torch.tensor(cajas[0] if cajas else (-1, -1, -1, -1))}
        imagen, mascara = cargar_imagen(self.raiz, image_id), cargar_mascara(self.raiz, image_id)
        self.transform.set_random_seed(semilla_muestra(self.semilla, self.epoca, i))
        r = self.transform(image=imagen, mask=np.stack([mascara, mascara_cabeza(cajas, *mascara.shape)], axis=-1))
        return {"imagen": normalizar(r["image"], self.media, self.desv),
                "mascara": torch.from_numpy(r["mask"]).permute(2, 0, 1).long(),
                "raza": self.clase[image_id], "image_id": image_id}


# --------------------------------------------------------------------- modelo y pérdida
class UNetResNet34Multitarea(UNetResNet34):
    """UNetResNet34 con dos canales de salida (animal y cabeza) y una cabeza de raza.

    forward devuelve (logits de las máscaras B × 2 × H × W, logits de raza B × n_razas).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 2, base_filters: int = 32, n_razas: int = 37,
                 preentrenado: bool = True) -> None:
        super().__init__(in_channels, out_channels, base_filters, preentrenado)
        from torchvision.models import ResNet34_Weights, resnet34

        self.config.update(n_razas=n_razas, tareas=["animal", "cabeza", "raza"])
        capa4 = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if preentrenado else None).layer4   # 1/32, 512
        self.clasificador = nn.Sequential(capa4, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                                          nn.Linear(512, n_razas))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = x.shape[-2:]
        if h % self.multiplo or w % self.multiplo:
            raise ValueError(f"H y W deben ser múltiplos de {self.multiplo}; llegó {h} × {w}.")
        e1, e2 = self.enc1(x), self.enc2(x)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)
        d1 = self.dec1(self.dec2(self.dec3(self.dec4(b, e4), e3), e2), e1)
        return self.head(d1), self.clasificador(b)


class PerdidaMultitarea(nn.Module):
    """BCE + Dice del animal + peso_cabeza · (BCE + Dice de la cabeza) + peso_raza · entropía cruzada."""

    def __init__(self, peso_cabeza: float = 1.0, peso_raza: float = 0.5, peso_bce: float = 1.0,
                 peso_dice: float = 1.0) -> None:
        super().__init__()
        self.mascara = BCEDiceIgnorando(peso_bce, peso_dice)
        self.peso_cabeza, self.peso_raza = peso_cabeza, peso_raza

    def forward(self, salida, mascara: torch.Tensor, clase: torch.Tensor) -> torch.Tensor:
        logits, logits_raza = salida
        return (self.mascara(logits[:, :1], mascara[:, 0])
                + self.peso_cabeza * self.mascara(logits[:, 1:], mascara[:, 1])
                + self.peso_raza * F.cross_entropy(logits_raza.float(), clase))


# --------------------------------------------------------------------- predicción y métricas
def _adelante(modelo, x: torch.Tensor, tta: bool):
    logits, logits_raza = modelo(x)
    if tta:  # promedio con la foto volteada, como en predict.py
        lv, rv = modelo(x.flip(-1))
        logits, logits_raza = (logits + lv.flip(-1)) / 2, (logits_raza + rv) / 2
    return logits, logits_raza


def evaluar(modelo, cargador, dispositivo, usar_amp: bool = False, tta: bool = False,
            perdida: BCEDiceIgnorando | None = None) -> list[dict]:
    """Métricas por foto con un DataLoader de evaluación de lote 1: las del animal como en predict.py,
    IoU de la caja de la cabeza (NaN si la foto no tiene caja) y si acertó la raza."""
    modelo.eval()
    filas = []
    with torch.no_grad():
        for lote in cargador:
            x = lote["imagen"].to(dispositivo)
            with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=usar_amp):
                logits, logits_raza = _adelante(modelo, x, tta)
            original, tamano = lote["mascara_original"][0], lote["tamano_red"][0]
            p_animal = a_resolucion_original(logits[0, 0], tamano, original.shape)
            caja = caja_de_mascara((a_resolucion_original(logits[0, 1], tamano, original.shape) > UMBRAL).cpu().numpy())
            real = tuple(lote["caja"][0].tolist())
            clase, pred = int(lote["raza"][0]), int(logits_raza[0].argmax())
            fila = {"image_id": lote["image_id"][0], "raza": raza(lote["image_id"][0]),
                    **metricas_pixel(p_animal > UMBRAL, original.to(p_animal.device)),
                    "iou_cabeza": float("nan") if real[0] < 0 else (iou_caja(caja, real) if caja else 0.0),
                    **dict(zip(("caja_x0", "caja_y0", "caja_x1", "caja_y1"), caja or (float("nan"),) * 4)),
                    "clase": clase, "clase_pred": pred, "acierto_raza": int(pred == clase)}
            if perdida is not None:
                fila["perdida"] = perdida(logits[:, :1], lote["mascara"].to(dispositivo)).item()
            filas.append(fila)
    return filas


def cargar_multitarea(carpeta_corrida: str | Path, dispositivo: str | torch.device = "cpu"):
    """El modelo de best.pt, en modo evaluación, con la configuración de la corrida."""
    carpeta = Path(carpeta_corrida)
    cfg = yaml.safe_load((carpeta / "config.yaml").read_text(encoding="utf-8"))
    e = cfg["experimento"]
    modelo = UNetResNet34Multitarea(3, 2, e["base_filters"], e["n_razas"], preentrenado=False)  # los pesos vienen de best.pt
    modelo.load_state_dict(torch.load(carpeta / "best.pt", map_location="cpu", weights_only=True)["modelo"])
    return modelo.to(dispositivo).eval(), cfg


def predecir_foto(modelo, imagen: np.ndarray, media, desv, lado: int, tta: bool = True):
    """Foto RGB uint8 → (probabilidad de animal H × W, caja de la cabeza o None, probabilidades de raza)."""
    r = T.Evaluacion(lado)(imagen, np.zeros(imagen.shape[:2], np.uint8))
    x = normalizar(r["image"], media, desv)[None].to(next(modelo.parameters()).device)
    with torch.no_grad():
        logits, logits_raza = _adelante(modelo, x, tta)
    p_animal = a_resolucion_original(logits[0, 0], r["tamano_red"], imagen.shape[:2])
    p_cabeza = a_resolucion_original(logits[0, 1], r["tamano_red"], imagen.shape[:2])
    return (p_animal.cpu().numpy(), caja_de_mascara((p_cabeza > UMBRAL).cpu().numpy()),
            torch.softmax(logits_raza[0].float(), 0).cpu().numpy())


def predecir_multitarea(carpeta_corrida: str | Path, conjunto: str = "test", tta: bool = True,
                        raiz: str | Path | None = None, dispositivo: str | torch.device | None = None):
    """Métricas por foto de una corrida terminada → metricas_multitarea_<conjunto>[_tta].csv en su carpeta."""
    import pandas as pd

    carpeta = Path(carpeta_corrida)
    dispositivo = torch.device(dispositivo or ("cuda" if torch.cuda.is_available() else "cpu"))
    modelo, cfg = cargar_multitarea(carpeta, dispositivo)
    ruta_particion = Path(cfg["datos"]["particion"])
    if not ruta_particion.exists():  # se entrenó en otra máquina: copia del proyecto (la huella se verifica abajo)
        ruta_particion = Path(__file__).resolve().parents[1] / "salidas" / "particion" / "splits.json"
    particion = cargar_particion(ruta_particion)
    if particion["huella_sha256"] != cfg["datos"]["huella_particion"]:
        raise ValueError("La partición actual no es la misma con la que se entrenó esta corrida")

    raiz = raiz or cfg["datos"]["raiz"]
    norm = particion["normalizacion"]
    ds = OxfordMultitarea(raiz, particion["particiones"][conjunto], norm["media"], norm["desv"],
                          T.Evaluacion(cfg["datos"]["lado"]), "eval")
    tabla = pd.DataFrame(evaluar(modelo, DataLoader(ds, batch_size=1, num_workers=cfg["datos"]["num_workers"]),
                                 dispositivo, tta=tta))
    _, nombres, perro = razas(raiz)
    tabla["raza_pred"] = [nombres[p] for p in tabla.clase_pred]
    tabla["acierto_especie"] = [int(perro[p] == perro[c]) for p, c in zip(tabla.clase_pred, tabla.clase)]
    tabla.to_csv(carpeta / f"metricas_multitarea_{conjunto}{'_tta' if tta else ''}.csv", index=False)
    return tabla


# --------------------------------------------------------------------- entrenamiento
def entrenar_multitarea(cfg: dict, max_epocas_sesion: int | None = None, dispositivo: str | torch.device | None = None,
                        registrar=print) -> Path:
    """Como src.train.entrenar, con las tres tareas: mismos datos, aumento, optimizador, early stopping
    por el Dice del animal en validación y reanudación desde last.pt. No guarda representaciones."""
    cfg = copy.deepcopy(cfg)
    cfg["multitarea"] = {**POR_DEFECTO, **cfg.get("multitarea", {})}
    dispositivo = torch.device(dispositivo or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = dispositivo.type == "cuda"
    usar_amp = bool(cfg["entrenamiento"]["amp"]) and cuda
    e, ent, mt = cfg["experimento"], cfg["entrenamiento"], cfg["multitarea"]

    if not cfg["datos"].get("particion"):
        raise ValueError("Falta datos.particion (ruta a splits.json)")
    particion = cargar_particion(cfg["datos"]["particion"])
    cfg["datos"]["huella_particion"] = particion["huella_sha256"]

    carpeta = Path(cfg["salida"]["carpeta_corridas"]) / nombre_corrida(cfg)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_last, ruta_best, ruta_metricas = carpeta / "last.pt", carpeta / "best.pt", carpeta / "metrics.csv"
    with open(carpeta / "entorno.txt", "a", encoding="utf-8") as fh:
        fh.write(describir_entorno(dispositivo) + "\n")

    ds_t, ds_v, _, _ = preparar_datos(cfg, particion)  # las mismas fotos que el modelo de una sola tarea
    ds_train, ds_val = OxfordMultitarea.desde(ds_t), OxfordMultitarea.desde(ds_v)
    cargador_val = DataLoader(ds_val, batch_size=1, shuffle=False, num_workers=cfg["datos"]["num_workers"])

    fijar_semillas(e["semilla"])
    e["n_razas"] = len(razas(cfg["datos"]["raiz"])[1])
    modelo = UNetResNet34Multitarea(3, 2, e["base_filters"], e["n_razas"], e.get("preentrenado", True)).to(dispositivo)
    resnet = {id(p) for parte in (modelo.enc2, modelo.enc3, modelo.enc4, modelo.bottleneck, modelo.clasificador[0])
              for p in parte.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in modelo.parameters() if id(p) not in resnet]},
                             {"params": [p for p in modelo.parameters() if id(p) in resnet],
                              "lr": ent["lr"] * mt["factor_lr_resnet"]}],
                            lr=ent["lr"], weight_decay=ent["weight_decay"])
    planificador = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=ent["plateau_factor"],
                                                              patience=ent["plateau_paciencia"])
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)
    f_perdida = PerdidaMultitarea(mt["peso_cabeza"], mt["peso_raza"], cfg["perdida"]["peso_bce"],
                                  cfg["perdida"]["peso_dice"])

    inicio, mejor, sin_mejorar, terminada = 1, -1.0, 0, False
    if ruta_last.exists():
        ck = torch.load(ruta_last, map_location="cpu", weights_only=False)  # ver src.train: estados aleatorios en CPU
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
        e["parametros"] = contar_parametros(modelo)
        (carpeta / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        with open(ruta_metricas, "w", newline="") as fh:
            csv.writer(fh).writerow(COLUMNAS)
        with open(carpeta / "notas.md", "a", encoding="utf-8") as fh:
            fh.write(f"# {carpeta.name}\n\n- {datetime.now():%Y-%m-%d %H:%M} · inicio · {e['parametros']:,} parámetros"
                     f" · partición {particion['huella_sha256'][:12]}\n")
        registrar(f"Nueva corrida {carpeta.name}: {e['parametros']:,} parámetros")

    sesion = 0
    for epoca in range(inicio, ent["epocas_max"] + 1):
        t0 = time.time()
        fijar_semillas(e["semilla"] * 1000 + epoca)
        modelo.train()
        perdidas = []
        for lote in cargador_train(ds_train, cfg, epoca, cuda):
            x = lote["imagen"].to(dispositivo, non_blocking=True)
            y, c = lote["mascara"].to(dispositivo, non_blocking=True), lote["raza"].to(dispositivo, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=usar_amp):
                perdida = f_perdida(modelo(x), y, c)
            escalador.scale(perdida).backward()
            escalador.step(opt)
            escalador.update()
            perdidas.append(perdida.item())

        filas = evaluar(modelo, cargador_val, dispositivo, usar_amp, perdida=f_perdida.mascara)
        perdida_val, dice_val = np.mean([f["perdida"] for f in filas]), np.mean([f["dice"] for f in filas])
        iou_cabeza, acierto = np.nanmean([f["iou_cabeza"] for f in filas]), np.mean([f["acierto_raza"] for f in filas])
        planificador.step(dice_val)
        es_mejor = dice_val > mejor
        if es_mejor:
            mejor, sin_mejorar = float(dice_val), 0
            guardar_atomico({"modelo": modelo.state_dict(), "epoca": epoca, "dice_val": mejor, "config": cfg}, ruta_best)
        else:
            sin_mejorar += 1
        terminada = sin_mejorar >= ent["paciencia_early_stopping"] or epoca == ent["epocas_max"]

        segundos = time.time() - t0
        with open(ruta_metricas, "a", newline="") as fh:
            csv.writer(fh).writerow([epoca, f"{np.mean(perdidas):.6f}", f"{perdida_val:.6f}", f"{dice_val:.6f}",
                                     f"{iou_cabeza:.6f}", f"{acierto:.6f}", f"{opt.param_groups[0]['lr']:.2e}",
                                     f"{segundos:.1f}", int(es_mejor)])
        guardar_atomico({"epoca": epoca, "mejor_dice": mejor, "sin_mejorar": sin_mejorar, "terminada": terminada,
                         "huella_particion": particion["huella_sha256"], "modelo": modelo.state_dict(),
                         "optimizador": opt.state_dict(), "planificador": planificador.state_dict(),
                         "escalador": escalador.state_dict(), "aleatorios": estados_aleatorios()}, ruta_last)
        registrar(f"época {epoca:>3} · pérdida {np.mean(perdidas):.4f} / {perdida_val:.4f} · Dice val {dice_val:.4f}"
                  f" · caja {iou_cabeza:.3f} · raza {acierto:.3f}{' ★' if es_mejor else ''} · {segundos:.0f} s")

        if terminada:
            break
        sesion += 1
        if max_epocas_sesion is not None and sesion >= max_epocas_sesion:
            registrar(f"Sesión detenida tras {sesion} épocas; vuelve a llamar a entrenar_multitarea() para reanudar.")
            return carpeta

    best = torch.load(ruta_best, map_location="cpu", weights_only=True)
    with open(carpeta / "notas.md", "a", encoding="utf-8") as fh:
        fh.write(f"- {datetime.now():%Y-%m-%d %H:%M} · terminada en la época {epoca} · "
                 f"mejor Dice de validación {mejor:.4f} (época {best['epoca']})\n")
    registrar(f"Terminada. Mejor Dice de validación {mejor:.4f} en la época {best['epoca']}")
    return carpeta
