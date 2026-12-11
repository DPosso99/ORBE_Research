"""Medidas de la minería digital D3 (cuaderno 03 del proyecto).

Autoría: todas las funciones de medición de este archivo (de `cargar` a `medir_imagen`)
son las de la minería digital, copiadas de su cuaderno (transcritas de la
versión en PDF). No se cambió la lógica ni ningún parámetro: así, una medida de aquí
significa lo mismo que en la minería digital. Lo único nuevo está al final (`medir_lista` y
`agregar_contraste`): recorre una lista de imágenes y calcula el ΔE76 y los grupos
de contraste igual que su sección 2.

Para qué lo usamos: la minería digital midió 400 fotos del entrenamiento de la partición de
ORBE-Research. Aquí se miden las fotos de VALIDACIÓN de nuestra partición, donde la
U-Net tiene predicciones honestas, para cruzarlas con su error (cuaderno 05).

Ojo con el trimap: estas funciones esperan los valores ORIGINALES del archivo
(1 = animal, 2 = fondo, 3 = frontera), no la máscara recodificada {1, 0, 255} que usa
el entrenamiento. Por eso se lee con `cargar`, no con src.data.oxford.cargar_mascara.

Resumen de las medidas (detalle en el cuaderno 03):
    bor_*   respuesta de Sobel, LoG y Canny por zona y AUC animal/fondo
    cont_*  qué tanto del contorno anotado encuentra Canny (cobertura, precisión, alineación)
    dir_*   entropía y orientación dominante del gradiente
    col_*   media de cada canal (RGB, gris, HSV, Lab) por zona
    sep_*   separación animal/fondo: distancia entre histogramas (0 = iguales, 1 = sin solape)
    tex_*   desviación local, Gabor y LBP por zona
    fft_*   fracción de potencia por banda y pendiente del espectro
    frec_*  energía de las bandas alta y media por zona
    d_*     descriptores del animal (histogramas) que la minería digital usa para reconocer la raza
"""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import rankdata
from skimage import color, feature, filters, morphology

# Trimap (README oficial): 1 = animal, 2 = fondo, 3 = no clasificado / frontera
TRIMAP = {"animal": 1, "fondo": 2, "frontera": 3}
SIGMA_LOG, SIGMA_CANNY = 2.0, 1.0


# ------------------------------------------------------------------ datos
def cargar(root, image_id):
    """Devuelve (rgb float en [0,1], trimap int) al tamaño original."""
    rgb = np.asarray(Image.open(os.path.join(root, "images", image_id + ".jpg")).convert("RGB"), dtype=float) / 255.0
    tri = np.asarray(Image.open(os.path.join(root, "annotations", "trimaps", image_id + ".png")))
    if tri.ndim == 3:
        tri = tri[..., 0]
    return rgb, tri.astype(int)


def zonas(tri):
    return {z: tri == v for z, v in TRIMAP.items()}


# ------------------------------------------------- medidas de separación
def auc(a, b, k=2000, rng=None):
    """AUC de que un valor de a sea mayor que uno de b (0,5 = no distingue)."""
    rng = rng or np.random.default_rng(0)
    a = rng.choice(a, size=min(k, a.size), replace=False)
    b = rng.choice(b, size=min(k, b.size), replace=False)
    rangos = rankdata(np.concatenate([a, b]))
    return (rangos[: a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size)


def tv(x, y, rango=None, bins=32):
    """Distancia entre los histogramas de x e y: 0 = iguales, 1 = sin ningún solape."""
    if rango is None:
        lo, hi = np.percentile(np.concatenate([x[::3], y[::3]]), [0.5, 99.5])
        if not hi > lo:
            return 0.0
        rango = (lo, hi)
    hx = np.histogram(np.clip(x, *rango), bins, rango)[0].astype(float)
    hy = np.histogram(np.clip(y, *rango), bins, rango)[0].astype(float)
    return 0.5 * np.abs(hx / hx.sum() - hy / hy.sum()).sum()


def hist_norm(x, rango, bins=16):
    h = np.histogram(np.clip(x, *rango), bins, rango)[0].astype(float)
    return h / max(h.sum(), 1.0)


def hist_orient(gx, gy, mascara, bins=8):
    """Histograma de orientaciones del gradiente (0 a 180 grados), ponderado por la magnitud."""
    ang = np.mod(np.arctan2(gy[mascara], gx[mascara]), np.pi)
    w = np.hypot(gx[mascara], gy[mascara])
    h = np.histogram(ang, bins, (0, np.pi), weights=w)[0]
    return h / max(h.sum(), 1e-12)


def entropia_norm(h):
    """Entropía de un histograma normalizada a [0, 1] (1 = todas las direcciones por igual)."""
    p = h[h > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(h)))


def logm(x):
    return np.log10(x + 1e-4)


# -------------------------------------------------------------- filtros
def a_gris(rgb):
    """Gris con los pesos del motor ORBE-U (0,299 R + 0,587 G + 0,114 B), en [0, 1]."""
    return rgb @ np.array([0.299, 0.587, 0.114])


def miniatura(gris, maximo=256):
    """Miniatura del gris de como máximo 256 por 256 píxeles, como hace el motor ORBE-U
    para el LBP y la FFT. Devuelve la miniatura en uint8 y su tamaño (ancho, alto)."""
    h, w = gris.shape
    tam = (min(maximo, w), min(maximo, h))
    img = Image.fromarray(np.clip(gris * 255, 0, 255).astype(np.uint8)).resize(tam)
    return np.asarray(img), tam


def sobel_magnitud(gris):
    return filters.sobel(gris)


def log_abs(gris, sigma=2.0):
    return np.abs(ndi.gaussian_laplace(gris, sigma))


def canny_mapa(gris, sigma=1.0):
    return feature.canny(gris, sigma=sigma)


def desv_local(gris, t=7):
    m = ndi.uniform_filter(gris, t)
    m2 = ndi.uniform_filter(gris ** 2, t)
    return np.sqrt(np.maximum(m2 - m * m, 0))


GABOR = [(lam, th) for lam in (4, 8) for th in (0, 45, 90, 135)]


def _nucleo_gabor(lam, th, fase):
    sigma = 0.56 * lam
    k = int(6 * sigma) | 1
    n = cv2.getGaborKernel((k, k), sigma, np.deg2rad(th), lam, 1.0, fase, ktype=cv2.CV_32F)
    n -= n.mean()
    return n / np.abs(n).sum()


NUCLEOS = {(lam, th): (_nucleo_gabor(lam, th, 0), _nucleo_gabor(lam, th, np.pi / 2)) for lam, th in GABOR}


def energia_gabor(g32, lam, th):
    """Magnitud de la respuesta de un filtro de Gabor (par en cuadratura) de longitud de onda lam y orientación th."""
    kr, ki = NUCLEOS[(lam, th)]
    re = cv2.filter2D(g32, cv2.CV_32F, kr, borderType=cv2.BORDER_REFLECT)
    im = cv2.filter2D(g32, cv2.CV_32F, ki, borderType=cv2.BORDER_REFLECT)
    return np.hypot(re, im)


def espectro(gris, curva_bins=30):
    """Espectro de potencia 2D (ventana de Hann). Devuelve fracciones de potencia por banda,
    pendiente del espectro radial y la curva radial (frecuencia en ciclos por píxel)."""
    h, w = gris.shape
    v = (gris - gris.mean()) * np.outer(np.hanning(h), np.hanning(w))
    P = np.abs(np.fft.fft2(v)) ** 2
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    tot = P[f > 0].sum()
    bandas = {"baja": (0, 0.05), "media": (0.05, 0.15), "alta": (0.15, 10)}
    frac = {k: P[(f > lo) & (f <= hi)].sum() / tot for k, (lo, hi) in bandas.items()}
    bordes = np.logspace(np.log10(0.01), np.log10(0.5), curva_bins + 1)
    idx = np.digitize(f.ravel(), bordes) - 1
    ok = (idx >= 0) & (idx < curva_bins)
    suma = np.bincount(idx[ok], weights=P.ravel()[ok], minlength=curva_bins)
    cuenta = np.bincount(idx[ok], minlength=curva_bins)
    curva = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan)
    centros = np.sqrt(bordes[:-1] * bordes[1:])
    sel = (centros >= 0.02) & (centros <= 0.25) & np.isfinite(curva) & (curva > 0)
    pend = np.polyfit(np.log10(centros[sel]), np.log10(curva[sel]), 1)[0]
    return frac, -pend, curva / curva[np.isfinite(curva)][0], centros


# ------------------------------------------------------------- medición
RANGOS = {"R": (0, 1), "G": (0, 1), "B": (0, 1), "gris": (0, 1), "H": (0, 1), "S": (0, 1), "V": (0, 1),
          "L": (0, 100), "a": (-80, 80), "b": (-80, 80)}


def medir_imagen(rgb, tri, rng_auc):
    z = zonas(tri)
    A, Fr, B = z["animal"], z["frontera"], z["fondo"]
    ok = A.sum() > 0 and B.sum() > 0
    gris = a_gris(rgb)
    g32 = gris.astype(np.float32)
    fila = {"alto": rgb.shape[0], "ancho": rgb.shape[1], "area_animal": A.mean(), "area_frontera": Fr.mean()}
    desc = {}

    # --- bordes: respuesta por zona, AUC animal/fondo y separación de histogramas
    sob, lg = sobel_magnitud(gris), log_abs(gris, SIGMA_LOG)
    can = canny_mapa(gris, SIGMA_CANNY)
    for nombre, mapa in (("Sobel", sob), ("LoG", lg), ("Canny", can.astype(float))):
        for zn, m in z.items():
            if m.sum():
                fila["bor_%s_%s" % (nombre, zn)] = mapa[m].mean()
        if ok:
            fila["bor_%s_auc" % nombre] = auc(mapa[A], mapa[B], rng=rng_auc)

    # --- contorno y dirección del gradiente
    sm = ndi.gaussian_filter(gris, 1.0)
    gy, gx = np.gradient(sm)
    mag = np.hypot(gx, gy)
    esq = morphology.skeletonize(Fr) if Fr.sum() else np.zeros_like(Fr)
    if esq.sum() > 20:
        d_can = ndi.distance_transform_edt(~can)
        d_esq = ndi.distance_transform_edt(~esq)
        fila["cont_cobertura"] = (d_can[esq] <= 2).mean()
        fila["cont_cobertura_azar"] = (d_can <= 2).mean()
        fila["cont_precision"] = (d_esq[can] <= 2).mean() if can.sum() else np.nan
        fila["cont_precision_azar"] = (d_esq <= 2).mean()
        m = ndi.gaussian_filter((tri != 2).astype(float), 3.0)
        my, mx = np.gradient(m)
        mm = np.hypot(mx, my)
        sel = Fr & (mm > 0.02) & (mag > 1e-4)
        if sel.sum() > 50:
            cosang = np.abs(gx * mx + gy * my)[sel] / (mag * mm)[sel]
            fila["cont_alineacion"] = np.average(cosang, weights=mag[sel])
    for zn, m in (("animal", A), ("fondo", B)):
        if m.sum():
            h = hist_orient(gx, gy, m)
            fila["dir_entropia_%s" % zn] = entropia_norm(h)
            fila["dir_dominante_%s" % zn] = h.max()
            if zn == "animal":
                desc["gradiente"] = list(hist_norm(logm(sob[m]), (-4, -0.3), 12)) + list(h)

    # --- color
    hsv, lab = color.rgb2hsv(rgb), color.rgb2lab(rgb)
    canales = {"R": rgb[..., 0], "G": rgb[..., 1], "B": rgb[..., 2], "gris": gris,
               "H": hsv[..., 0], "S": hsv[..., 1], "V": hsv[..., 2],
               "L": lab[..., 0], "a": lab[..., 1], "b": lab[..., 2]}
    for c, mapa in canales.items():
        for zn, m in (("animal", A), ("fondo", B)):
            if not m.sum():
                continue
            if c == "H":
                ang = 2 * np.pi * mapa[m]
                fila["col_H_media_%s" % zn] = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi)) / (2 * np.pi)
            else:
                fila["col_%s_media_%s" % (c, zn)] = mapa[m].mean()
        if ok:
            fila["sep_%s" % c] = tv(mapa[A], mapa[B], RANGOS[c])
    if A.sum():
        croma = np.hypot(lab[..., 1], lab[..., 2])
        fila["col_croma_animal"] = croma[A].mean()
        fila["col_croma_fondo"] = croma[B].mean() if B.sum() else np.nan
        desc["RGB"] = [v for c in "RGB" for v in hist_norm(canales[c][A], RANGOS[c])]
        desc["gris"] = list(hist_norm(gris[A], (0, 1)))
        desc["HSV"] = [v for c in "HSV" for v in hist_norm(canales[c][A], RANGOS[c])]
        desc["Lab"] = [v for c in ("L", "a", "b") for v in hist_norm(canales[c][A], RANGOS[c])]

    # --- bordes en la separación de histogramas
    if ok:
        fila["sep_Sobel"] = tv(logm(sob[A]), logm(sob[B]))
        fila["sep_LoG"] = tv(logm(lg[A]), logm(lg[B]))
        fila["sep_Canny"] = abs(can[A].mean() - can[B].mean())
    if A.sum():
        can2 = canny_mapa(gris, 2.0)
        desc["bordes"] = [can[A].mean(), can2[A].mean()] + list(hist_orient(gx, gy, A & can))

    # --- textura: desviación local, Gabor y LBP
    dl = desv_local(gris)
    gab = {th: [] for _, th in GABOR}
    gl = {}
    for lam in (4, 8):
        mapas = {th: energia_gabor(g32, lam, th) for th in (0, 45, 90, 135)}
        gl[lam] = np.mean(list(mapas.values()), axis=0)
        if A.sum():
            for th, mp in mapas.items():
                gab[th].append(mp[A].mean())
    thumb8, tam = miniatura(gris)
    tri_t = np.asarray(Image.fromarray(tri.astype(np.uint8)).resize(tam, Image.NEAREST)).astype(int)
    zt = zonas(tri_t)
    lbp = feature.local_binary_pattern(thumb8, 8, 1, "uniform")
    nouni = (lbp == 9).astype(float)
    for zn, m in z.items():
        if not m.sum():
            continue
        fila["tex_desvloc_%s" % zn] = dl[m].mean()
        fila["tex_gab4_%s" % zn] = gl[4][m].mean()
        fila["tex_gab8_%s" % zn] = gl[8][m].mean()
        if zt[zn].sum():
            fila["tex_lbp_nouniforme_%s" % zn] = nouni[zt[zn]].mean()
    if ok:
        fila["sep_desvloc"] = tv(logm(dl[A]), logm(dl[B]))
        fila["sep_gab4"] = tv(logm(gl[4][A]), logm(gl[4][B]))
        fila["sep_gab8"] = tv(logm(gl[8][A]), logm(gl[8][B]))
        if zt["animal"].sum() and zt["fondo"].sum():
            fila["sep_lbp"] = tv(lbp[zt["animal"]], lbp[zt["fondo"]], (-0.5, 9.5), 10)
    if A.sum() and zt["animal"].sum():
        hl = np.bincount(lbp[zt["animal"]].astype(int), minlength=10)[:10].astype(float)
        desc["textura"] = list(hl / hl.sum()) + [np.log10(np.mean(v) + 1e-4) for th in (0, 45, 90, 135) for v in [gab[th]]] \
            + [np.log10(dl[A].mean() + 1e-4)]

    # --- frecuencia: espectro global y bandas locales
    frac, pend, curva, centros = espectro(thumb8 / 255.0)
    fila.update({"fft_baja": frac["baja"], "fft_media": frac["media"], "fft_alta": frac["alta"], "fft_pendiente": pend})
    g2, g8 = ndi.gaussian_filter(gris, 2), ndi.gaussian_filter(gris, 8)
    b_alta, b_media = (gris - g2) ** 2, (g2 - g8) ** 2
    for zn, m in z.items():
        if m.sum():
            fila["frec_alta_%s" % zn] = b_alta[m].mean()
            fila["frec_media_%s" % zn] = b_media[m].mean()
    if ok:
        fila["sep_banda_alta"] = tv(logm(b_alta[A]), logm(b_alta[B]))
        fila["sep_banda_media"] = tv(logm(b_media[A]), logm(b_media[B]))
    if A.sum():
        la, lm = np.log10(b_alta[A].mean() + 1e-6), np.log10(b_media[A].mean() + 1e-6)
        desc["frecuencia"] = [la, lm, la - lm, frac["baja"], frac["media"], frac["alta"], pend]

    for rep, v in desc.items():
        for i, x in enumerate(v):
            fila["d_%s_%d" % (rep, i)] = x
    return fila, curva, centros


# ------------------------------------------------- lo nuevo
def medir_lista(root, ids, semilla: int = 42, progreso: bool = True):
    """Mide cada imagen de `ids` con medir_imagen. Devuelve un DataFrame indexado por image_id.

    Igual que en el cuaderno de la minería digital, un solo generador (semilla 42) recorre las imágenes
    en orden; se ordenan los ids para que el resultado no dependa del orden de entrada.
    """
    import time

    import pandas as pd

    rng_auc = np.random.default_rng(semilla)
    ids = sorted(ids)
    filas, t0 = [], time.time()
    for k, image_id in enumerate(ids, 1):
        rgb, tri = cargar(root, image_id)
        fila, _, _ = medir_imagen(rgb, tri, rng_auc)
        filas.append(fila)
        if progreso and (k % 50 == 0 or k == len(ids)):
            print(f"  {k}/{len(ids)} imágenes · {time.time() - t0:.0f} s")
    med = pd.DataFrame(filas, index=pd.Index(ids, name="image_id"))
    med.insert(0, "raza", [i.rsplit("_", 1)[0] for i in ids])
    return agregar_contraste(med)


def agregar_contraste(med):
    """ΔE76 entre las medias Lab del animal y del fondo, y tres grupos del mismo tamaño
    (bajo, medio, alto), como en la sección 2 de la minería digital. Los cortes son los terciles de
    ESTA muestra, así que no son los mismos números que los suyos (21,6 y 35,6)."""
    import pandas as pd

    med = med.copy()
    med["deltaE"] = np.sqrt((med.col_L_media_animal - med.col_L_media_fondo) ** 2
                            + (med.col_a_media_animal - med.col_a_media_fondo) ** 2
                            + (med.col_b_media_animal - med.col_b_media_fondo) ** 2)
    q = med.deltaE.quantile([1 / 3, 2 / 3]).values
    med["contraste"] = pd.cut(med.deltaE, [-np.inf, q[0], q[1], np.inf], labels=["1 bajo", "2 medio", "3 alto"])
    med.attrs["cortes_deltaE"] = [float(q[0]), float(q[1])]
    return med
