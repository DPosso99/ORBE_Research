"""Análisis de lo que aprende la U-Net por dentro (sección 8.2 y bloque B de la investigación v2.0).

Dos fuentes, dos preguntas:

1. **Evolución** (`cargar_registros`, `evolucion`): los RepresentationRecord que guardó el
   entrenamiento en las épocas 0, 10 y del mejor modelo, sobre 32 imágenes fijas de
   validación. Pregunta: ¿cómo cambia cada capa mientras la red aprende?

2. **Modelo entrenado** (`medir_representaciones`): pasa toda la validación por `best.pt`,
   captura los mapas completos con hooks y los resume sin guardarlos. Pregunta: ¿qué
   tan redundantes son los canales y qué tan bien separa cada capa perro, fondo y frontera?

Medidas (para una capa con C canales; A_c = mapa del canal c):

    canal muerto        varianza de A_c ≈ 0 en todas las posiciones de todas las imágenes
    correlación         Pearson entre canales, sobre todas las posiciones válidas de todas
                        las imágenes (sin el relleno)
    rango efectivo      exp(entropía de los autovalores normalizados de esa matriz de
                        correlación) (Roy y Vetterli, 2007). Va de 1 (todos los canales dicen
                        lo mismo) a C (todos independientes). Se reporta también como % de C.
    pares redundantes   % de pares de canales con |r| > 0,9
    activación por zona media de |A| en las celdas de perro, fondo y frontera. Una celda de la
                        capa cubre s × s píxeles (s = 1, 8 o 16 según la capa). Es perro o fondo
                        si esa zona ocupa al menos la mitad; si no, y el contorno (frontera del
                        trimap) pasa por ella, es frontera. Las celdas con más de la mitad de
                        relleno no se usan. Así, en las capas gruesas la "frontera" son las
                        celdas mezcladas por donde cruza el contorno.
    selectividad        por canal, d' = (μ_perro − μ_fondo) / sqrt((σ²_perro + σ²_fondo) / 2).
                        |d'| > 1 = el canal distingue perro de fondo con claridad.

Ninguna medida dice qué "significa" un canal: dicen cuánta información distinta hay y
dónde la red empieza a separar al perro del fondo.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.losses import IGNORAR
from src.representations.hooks import modo_evaluacion

ZONAS = {"fondo": 0, "animal": 1, "frontera": 2}


# ------------------------------------------------------------------ utilidades
def rango_efectivo(matriz_corr: np.ndarray) -> float:
    """exp(entropía) de los autovalores normalizados de una matriz de correlación."""
    lam = np.clip(np.linalg.eigvalsh(matriz_corr), 0, None)
    if lam.sum() <= 0:
        return 0.0
    p = lam / lam.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def resumen_correlacion(cov: np.ndarray, umbral_muerto: float = 1e-10, umbral_redundante: float = 0.9) -> dict:
    """Desde una matriz de covarianza C × C: canales muertos, rango efectivo y redundancia."""
    var = np.diag(cov)
    vivos = var > umbral_muerto
    c = int(vivos.sum())
    fila = {"canales": len(var), "canales_muertos": int((~vivos).sum()),
            "rango_efectivo": np.nan, "rango_efectivo_pct": np.nan, "pares_redundantes_pct": np.nan,
            "abs_r_medio": np.nan}
    if c >= 2:
        sub = cov[np.ix_(vivos, vivos)]
        d = np.sqrt(np.diag(sub))
        corr = np.clip(sub / np.outer(d, d), -1, 1)
        fuera = ~np.eye(c, dtype=bool)
        fila.update(rango_efectivo=rango_efectivo(corr),
                    pares_redundantes_pct=100 * float((np.abs(corr[fuera]) > umbral_redundante).mean()),
                    abs_r_medio=float(np.abs(corr[fuera]).mean()))
        fila["rango_efectivo_pct"] = 100 * fila["rango_efectivo"] / len(var)
    return fila


def matriz_correlacion(cov: np.ndarray, umbral_muerto: float = 1e-10) -> np.ndarray:
    """Correlación de los canales vivos (los muertos se quitan)."""
    vivos = np.diag(cov) > umbral_muerto
    sub = cov[np.ix_(vivos, vivos)]
    d = np.sqrt(np.diag(sub))
    return np.clip(sub / np.outer(d, d), -1, 1)


def etiquetas_por_celda(mascara: torch.Tensor, tamano_red, forma) -> torch.Tensor:
    """Zona de cada celda de un mapa de activación.

    mascara: H × W de la entrada de la red, con {0, 1, 255}; el relleno también vale 255,
    por eso se usa tamano_red (alto, ancho sin relleno) para separar relleno de frontera.
    Regla de cada celda: perro o fondo si ocupa la mitad o más; si no, frontera si el
    contorno pasa por ella; −1 si más de la mitad es relleno.
    forma: (H', W') del mapa. Devuelve H' × W' con 0 fondo, 1 perro, 2 frontera, −1 sin zona.
    """
    H, W = mascara.shape[-2:]
    h, w = (int(v) for v in tamano_red)
    s = H // forma[0]
    valido = torch.zeros(H, W, dtype=torch.bool, device=mascara.device)
    valido[:h, :w] = True
    capas = torch.stack([(mascara == 0) & valido, (mascara == 1) & valido, (mascara == IGNORAR) & valido]).float()
    frac = F.avg_pool2d(capas[None], s)[0] if s > 1 else capas
    etiquetas = torch.full(frac.shape[1:], -1, dtype=torch.long, device=mascara.device)
    dentro = frac.sum(0) >= 0.5                                   # al menos media celda es foto, no relleno
    etiquetas[dentro & (frac[2] > 0)] = 2                         # el contorno pasa por la celda…
    etiquetas[dentro & (frac[0] >= 0.5)] = 0                      # …salvo que el fondo o el perro
    etiquetas[dentro & (frac[1] >= 0.5)] = 1                      #    ocupen la mitad o más
    return etiquetas


# ------------------------------------------------------------------ 1 · evolución
_MOMENTO = re.compile(r"(final_)?epoca_(\d+)")


def cargar_registros(carpeta_corrida: str | Path):
    """Junta los RepresentationRecord de una corrida en un DataFrame con la columna `momento`."""
    import pandas as pd

    tablas = []
    for f in sorted((Path(carpeta_corrida) / "representaciones").glob("*epoca_*.*")):
        m = _MOMENTO.search(f.stem)
        if not m or f.suffix not in (".parquet", ".jsonl"):
            continue
        t = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_json(f, lines=True)
        final = bool(m.group(1))
        t["momento"] = f"final (época {int(m.group(2))})" if final else f"época {int(m.group(2))}"
        t["es_final"] = final
        tablas.append(t)
    if not tablas:
        raise FileNotFoundError(f"No hay representaciones en {carpeta_corrida}")
    return pd.concat(tablas, ignore_index=True)


def evolucion(registros, umbral_muerto: float = 0.99):
    """Una fila por momento y capa.

    activacion_media    media de las activaciones (todas las imágenes y canales)
    dispersion_media    desviación espacial media de cada canal
    frac_apagada        fracción media de píxeles en cero (después de ReLU)
    canales_muertos_pct canales en cero en al menos el 99 % de los píxeles, en promedio de las 32 imágenes
    similitud_con_final correlación media (entre imágenes) del perfil de medias por canal con el del
                        modelo final: 1 = la capa ya representa la imagen como al final
    """
    import pandas as pd

    filas = []
    finales = registros[registros.es_final]
    ref = {(r.image_id, r.layer): np.asarray(r.mean) for r in finales.itertuples()}
    for (momento, epoca, es_final, capa), g in registros.groupby(["momento", "epoch", "es_final", "layer"], sort=False):
        medias = np.stack(g["mean"].map(np.asarray).values)
        casi_cero = np.stack(g["frac_casi_cero"].map(np.asarray).values)
        sim = [np.corrcoef(np.asarray(r.mean), ref[(r.image_id, capa)])[0, 1] for r in g.itertuples()
               if (r.image_id, capa) in ref and np.std(r.mean) > 0 and np.std(ref[(r.image_id, capa)]) > 0]
        filas.append({"momento": momento, "epoca": int(epoca), "es_final": bool(es_final), "capa": capa,
                      "canales": medias.shape[1], "imagenes": len(g),
                      "activacion_media": float(medias.mean()),
                      "dispersion_media": float(np.stack(g["std"].map(np.asarray).values).mean()),
                      "frac_apagada": float(casi_cero.mean()),
                      "canales_muertos_pct": 100 * float((casi_cero.mean(0) >= umbral_muerto).mean()),
                      "similitud_con_final": float(np.mean(sim)) if sim else np.nan})
    t = pd.DataFrame(filas)
    return t.sort_values(["es_final", "epoca"]).reset_index(drop=True)


# ------------------------------------------------------------------ 2 · modelo entrenado
def medir_representaciones(modelo, ds, capas=None, dispositivo=None, progreso: bool = True,
                           umbral_selectivo: float = 1.0):
    """Pasa cada imagen de `ds` (OxfordPerros en modo "eval") por el modelo y resume sus mapas.

    Devuelve (por_imagen, por_capa, covarianzas):
      por_imagen   una fila por imagen y capa: activación por zona, selectividad, canales apagados
      por_capa     una fila por capa: canales muertos, rango efectivo, redundancia, activación
                   por zona y selectividad, sobre todas las imágenes
      covarianzas  {capa: matriz C × C} para dibujar las correlaciones
    """
    import time

    import pandas as pd

    dispositivo = torch.device(dispositivo or next(modelo.parameters()).device)
    capas = list(capas or getattr(modelo, "puntos_hook"))
    modulos = dict(modelo.named_modules())
    capturas: dict[str, torch.Tensor] = {}
    handles = [modulos[c].register_forward_hook(lambda _m, _e, s, c=c: capturas.__setitem__(c, s.detach()))
               for c in capas]
    acum = {c: None for c in capas}         # Σ x, Σ x xᵀ, n y Σ |x| por zona, para las medidas globales
    filas = []
    t0 = time.time()
    try:
        with modo_evaluacion(modelo):
            for k in range(len(ds)):
                item = ds[k]
                modelo(item["imagen"][None].to(dispositivo))
                mascara = item["mascara"].to(dispositivo)
                for c in capas:
                    a = capturas[c][0].double()                                  # C × H' × W'
                    et = etiquetas_por_celda(mascara, item["tamano_red"], a.shape[-2:])
                    x = a.reshape(a.shape[0], -1)
                    e = et.reshape(-1)
                    validos = x[:, e >= 0]
                    if acum[c] is None:
                        C = a.shape[0]
                        acum[c] = {"s": torch.zeros(C, dtype=torch.float64, device=dispositivo),
                                   "ss": torch.zeros(C, C, dtype=torch.float64, device=dispositivo), "n": 0,
                                   "zona_abs": torch.zeros(3, dtype=torch.float64, device=dispositivo),
                                   "zona_n": torch.zeros(3, dtype=torch.float64, device=dispositivo),
                                   "paso": item["imagen"].shape[-2] // a.shape[-2]}
                    g = acum[c]
                    g["s"] += validos.sum(1)
                    g["ss"] += validos @ validos.T
                    g["n"] += validos.shape[1]
                    fila = {"image_id": item["image_id"], "capa": c}
                    for zona, cod in ZONAS.items():
                        z = x[:, e == cod]
                        g["zona_abs"][cod] += z.abs().sum() / x.shape[0]
                        g["zona_n"][cod] += z.shape[1]
                        fila[f"act_{zona}"] = float(z.abs().mean()) if z.shape[1] else np.nan
                    pa, pf = x[:, e == 1], x[:, e == 0]
                    if pa.shape[1] >= 2 and pf.shape[1] >= 2:
                        d = (pa.mean(1) - pf.mean(1)) / torch.sqrt((pa.var(1) + pf.var(1)) / 2 + 1e-12)
                        fila["selectividad"] = float(d.abs().mean())
                        fila["canales_selectivos_pct"] = 100 * float((d.abs() > umbral_selectivo).double().mean())
                    else:
                        fila["selectividad"] = fila["canales_selectivos_pct"] = np.nan
                    fila["canales_apagados_pct"] = 100 * float((validos.abs().amax(1) <= 1e-6).double().mean())
                    filas.append(fila)
                if progreso and ((k + 1) % 100 == 0 or k + 1 == len(ds)):
                    print(f"  {k + 1}/{len(ds)} imágenes · {time.time() - t0:.0f} s")
    finally:
        for h in handles:
            h.remove()

    por_imagen = pd.DataFrame(filas)
    resumen, covs = [], {}
    for c in capas:
        g = acum[c]
        media = g["s"] / g["n"]
        cov = (g["ss"] / g["n"] - torch.outer(media, media)).cpu().numpy()
        covs[c] = cov
        za = torch.where(g["zona_n"] > 0, g["zona_abs"] / g["zona_n"].clamp(min=1), torch.nan).cpu().numpy()
        pi = por_imagen[por_imagen.capa == c]
        resumen.append({"capa": c, "resolucion": f"1/{g['paso']}" if g["paso"] > 1 else "completa",
                        **resumen_correlacion(cov),
                        "act_animal": za[1], "act_fondo": za[0], "act_frontera": za[2],
                        "frontera_sobre_fondo": za[2] / za[0] if za[0] > 0 else np.nan,
                        "selectividad_mediana": float(pi.selectividad.median()),
                        "canales_selectivos_pct": float(pi.canales_selectivos_pct.mean())})
    return por_imagen, pd.DataFrame(resumen), covs
