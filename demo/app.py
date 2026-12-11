"""Demo de la exposición: el mejor modelo del proyecto marcando el perro, su cabeza y su raza en vivo.

Se abre desde la carpeta del proyecto (ORBE_Research_entrega_final):
    python -m streamlit run demo/app.py
Funciona sin GPU y sin internet. Usa las fotos de prueba de demo/ejemplos o una foto propia.
"""
import base64
import io
import json
import random
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

DEMO = Path(__file__).resolve().parent
MODELO = DEMO.parent / "modelo"
sys.path.insert(0, str(MODELO))
from src.data.oxford import cargar_imagen, cargar_mascara  # noqa: E402
from src.metrics import metricas_pixel  # noqa: E402
from src.models.unet import contar_parametros  # noqa: E402
from src.multitarea import cargar_multitarea, predecir_foto  # noqa: E402

EJEMPLOS = DEMO / "ejemplos"
CORRIDA = MODELO / "runs" / "multitarea_resnet34_perros_256_s0"
LISTA = json.loads((EJEMPLOS / "lista.json").read_text(encoding="utf-8"))
LADO_MAX = 1024          # las fotos del celular se reducen para que la red responda en menos de un segundo
UMBRALES = [round(0.05 * k, 2) for k in range(1, 20)]

# colores de las capas sobre la foto (los mismos del cuaderno de la demo: rojo de más, azul de menos, gris franja)
VERDE, ROJO, AZUL, GRIS, VELO = (60, 240, 122), (240, 68, 58), (58, 123, 255), (154, 163, 171), (30, 34, 38)
AMBAR = (255, 196, 0)   # caja de la cabeza
RAMPA = [(0.0, (30, 34, 38)), (0.45, (14, 138, 71)), (0.8, (60, 240, 122)), (1.0, (236, 255, 241))]

st.set_page_config(page_title="¿Dónde está el perro?", page_icon=":material/pets:", layout="wide",
                   initial_sidebar_state="collapsed")


def coma(valor, decimales=3):
    return f"{valor:.{decimales}f}".replace(".", ",")


# nombres en español de las 25 razas de perro de Oxford (el dataset las trae en inglés)
ESPANOL = {
    "american_bulldog": "Bulldog americano", "american_pit_bull_terrier": "Pit bull terrier americano",
    "basset_hound": "Basset hound", "beagle": "Beagle", "boxer": "Bóxer", "chihuahua": "Chihuahua",
    "english_cocker_spaniel": "Cocker spaniel inglés", "english_setter": "Setter inglés",
    "german_shorthaired": "Braco alemán de pelo corto", "great_pyrenees": "Gran pirineo",
    "havanese": "Bichón habanero", "japanese_chin": "Chin japonés", "keeshond": "Keeshond",
    "leonberger": "Leonberger", "miniature_pinscher": "Pinscher miniatura", "newfoundland": "Terranova",
    "pomeranian": "Pomerania", "pug": "Pug", "saint_bernard": "San Bernardo", "samoyed": "Samoyedo",
    "scottish_terrier": "Terrier escocés", "shiba_inu": "Shiba inu",
    "staffordshire_bull_terrier": "Staffordshire bull terrier", "wheaten_terrier": "Terrier de pelo suave",
    "yorkshire_terrier": "Yorkshire terrier",
}


def bonito(nombre_raza):
    return ESPANOL.get(nombre_raza, nombre_raza.replace("_", " ").capitalize())


def raza(image_id):
    return bonito(image_id.rsplit("_", 1)[0])


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_modelo():
    # best.pt trae todos los pesos: se arma sin bajar ImageNet (83 MB) para que no haga falta internet
    red, cfg = cargar_multitarea(CORRIDA)
    norm = json.loads((MODELO / "salidas" / "particion" / "splits.json").read_text(encoding="utf-8"))["normalizacion"]
    razas = json.loads((CORRIDA / "razas.json").read_text(encoding="utf-8"))
    datos = {"parametros": contar_parametros(red), "lado": cfg["datos"]["lado"]}
    return red, norm["media"], norm["desv"], razas, datos


@st.cache_data(show_spinner=False, max_entries=64)
def predecir(imagen, volteo):
    """Probabilidad de perro por píxel, caja de la cabeza, top 3 de razas y los segundos que tardó la red."""
    red, media, desv, razas, datos = cargar_modelo()
    t0 = time.perf_counter()
    p, caja, probs = predecir_foto(red, imagen, media, desv, datos["lado"], tta=volteo)
    probs = probs * np.array(razas["es_perro"])          # se entrenó solo con perros: compiten las 25 razas de perro
    probs = probs / probs.sum()
    top = [(razas["nombres"][i], float(probs[i])) for i in np.argsort(probs)[::-1][:3]]
    return p, caja, top, time.perf_counter() - t0


def abrir_foto(datos):
    with Image.open(io.BytesIO(datos)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")   # respeta la orientación de las fotos del celular
        im.thumbnail((LADO_MAX, LADO_MAX))
        return np.asarray(im, dtype=np.uint8).copy()


# ---------- capas que se dibujan sobre la foto ----------

def borde(capa, pred):
    contornos, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    grosor = max(2, round(max(pred.shape) / 220))
    cv2.drawContours(capa, contornos, -1, (*VELO, 230), grosor + 3, lineType=cv2.LINE_AA)
    cv2.drawContours(capa, contornos, -1, (*VERDE, 255), grosor, lineType=cv2.LINE_AA)
    return capa


def capa_contorno(pred):
    capa = np.zeros((*pred.shape, 4), np.uint8)
    capa[~pred] = (*VELO, 150)                         # el fondo se oscurece, el perro queda limpio
    return borde(capa, pred)


def capa_probabilidad(p):
    xs = [s for s, _ in RAMPA]
    lut = np.stack([np.interp(np.linspace(0, 1, 256), xs, [c[i] for _, c in RAMPA]) for i in range(3)], 1)
    rgb = lut.astype(np.uint8)[(p * 255).clip(0, 255).astype(np.uint8)]
    return np.dstack([rgb, np.full(p.shape, 238, np.uint8)])


def capa_errores(pred, real):
    capa = np.zeros((*pred.shape, 4), np.uint8)
    capa[...] = (*VELO, 150)
    capa[(real == 1) & pred] = 0                       # acierto en el perro: se ve la foto
    capa[(real == 0) & pred] = (*ROJO, 215)            # fondo marcado como perro
    capa[(real == 1) & ~pred] = (*AZUL, 215)           # perro que no se marcó
    yy, xx = np.mgrid[:pred.shape[0], :pred.shape[1]]
    capa[(real == 255) & (((xx + yy) // 5) % 2 == 0)] = (*GRIS, 205)   # franja del trimap: no se evalúa
    return capa


def con_caja(capa, caja):
    if caja is not None:
        grosor = max(2, round(max(capa.shape[:2]) / 220))
        x0, y0, x1, y1 = caja
        cv2.rectangle(capa, (x0, y0), (x1 - 1, y1 - 1), (*VELO, 230), grosor + 3, lineType=cv2.LINE_AA)
        cv2.rectangle(capa, (x0, y0), (x1 - 1, y1 - 1), (*AMBAR, 255), grosor, lineType=cv2.LINE_AA)
    return capa


def a_base64(arreglo, formato):
    buf = io.BytesIO()
    Image.fromarray(arreglo).save(buf, format=formato, **({"quality": 90} if formato == "JPEG" else {}))
    return base64.b64encode(buf.getvalue()).decode()


# ---------- piezas de la página ----------

CSS = """
<style>
:root {
  --tinta: #1F252B; --tinta-2: #4A545D; --linea: #C3CBD1; --escenario: #1E2226;
  --verde: #0B7A3E; --verde-luz: #3CF07A; --rojo: #F0443A; --azul: #3A7BFF; --gris: #9AA3AB;
  --letra: Bahnschrift, 'DIN Alternate', 'Roboto Condensed', 'Arial Narrow', sans-serif;
}
header[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"] { padding-top: 1.8rem; padding-bottom: 2.4rem; max-width: 1500px; }
@media (max-width: 1400px) {
  [data-testid="stMainBlockContainer"] { padding-inline: 2rem; }
  [data-testid="stButtonGroup"] button { padding-inline: .7rem; }
}
.detalle dt { white-space: nowrap; }
.visor { user-select: none; -webkit-user-select: none; }   /* arrastrar la línea no selecciona texto */

.titulo { font-family: var(--letra); font-weight: 700; font-stretch: 75%; font-variation-settings: "wdth" 75;
  font-size: clamp(2.6rem, 4.6vw, 4.4rem); line-height: .9; letter-spacing: -.012em; color: var(--tinta); margin: 0; }
.bajada { font-family: var(--letra); font-size: 1.18rem; line-height: 1.4; color: var(--tinta-2); margin: .6rem 0 0; max-width: 64ch; text-wrap: balance; }
[data-testid="stButtonGroup"] button { min-height: 2.6rem; padding-inline: 1rem; }
[data-testid="stButtonGroup"] button p, [data-testid="stButton"] button p { font-size: 1.02rem; }
[data-testid="stButton"] button { min-height: 2.8rem; padding-inline: 1.25rem; }
[data-testid="stWidgetLabel"] p, [data-testid="stCheckbox"] p { font-size: 1rem; }

@property --x { syntax: '<percentage>'; inherits: true; initial-value: 100%; }
.visor { background: var(--escenario); border-radius: 12px; padding: clamp(12px, 1.5vw, 22px); }
.marco { position: relative; margin: 0 auto; width: min(100%, calc(58vh * var(--ar))); aspect-ratio: var(--ar);
  touch-action: none; cursor: ew-resize; user-select: none; -webkit-user-select: none; }
.marco img { position: absolute; inset: 0; width: 100%; height: 100%; display: block; pointer-events: none; }
.marco .capa { clip-path: inset(0 calc(100% - var(--x)) 0 0); }
.linea { position: absolute; top: -8px; bottom: -8px; left: var(--x); width: 3px; margin-left: -1.5px;
  background: #F2F5F6; border-radius: 2px; outline: none; }
.linea::after { content: ""; position: absolute; top: 50%; left: 50%; width: 32px; height: 32px; margin: -16px 0 0 -16px;
  border-radius: 50%; box-shadow: 0 2px 8px rgba(10, 14, 18, .5);
  background: linear-gradient(90deg, transparent 12px, #1E2226 12px 14px, transparent 14px 18px, #1E2226 18px 20px, transparent 20px)
              center / 100% 12px no-repeat, #F2F5F6; }
.linea:focus-visible::after { box-shadow: 0 0 0 3px var(--verde-luz), 0 2px 8px rgba(10, 14, 18, .5); }
.marco.entra { animation: barrido 1.2s cubic-bezier(.22, .8, .24, 1) both; }
@keyframes barrido { from { --x: 0%; } to { --x: 100%; } }
@media (prefers-reduced-motion: reduce) { .marco.entra { animation: none; } }
.visor.vacio { display: grid; place-items: center; min-height: 56vh; }
.visor.vacio p { font-family: var(--letra); color: #C9D2D8; font-size: 1.25rem; max-width: 34ch; text-align: center; line-height: 1.45; margin: 0; }

.leyenda { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1.6rem; margin-top: .85rem;
  font-family: var(--letra); font-size: 1rem; color: var(--tinta-2); }
.leyenda span { display: inline-flex; align-items: center; gap: .5rem; }
.leyenda .pista { color: var(--tinta); }
.m { display: inline-block; width: 14px; height: 14px; border-radius: 3px; flex: none; }
.m.verde { width: 24px; height: 5px; border-radius: 3px; background: var(--verde-luz); box-shadow: 0 0 0 1.5px #1E2226; }
.m.rojo { background: var(--rojo); } .m.azul { background: var(--azul); }
.m.rayas { background: repeating-linear-gradient(45deg, var(--gris) 0 3px, #1E2226 3px 6px); }
.m.ambar { background: transparent; box-shadow: inset 0 0 0 3px #FFC400, 0 0 0 1.5px #1E2226; }
.razas { margin-top: .7rem; padding-top: .7rem; border-top: 1px solid var(--linea); }
.razas p { margin: 0; }
.razas .top { display: flex; flex-wrap: wrap; align-items: baseline; gap: .3rem .7rem; font-size: 1.35rem; }
.razas .top small { flex-basis: 100%; font-size: .95rem; color: var(--tinta-2); }
.razas .top b { font-weight: 600; }
.razas .top span { font-variant-numeric: tabular-nums; color: var(--tinta-2); }
.razas em { font-style: normal; font-size: .95rem; font-weight: 600; padding: .1rem .55rem; border-radius: 999px; }
.razas em.si { background: #DDF3E5; color: var(--verde); } .razas em.no { background: #FBE1DF; color: #A8261D; }
.razas .siguen { font-size: .95rem; color: var(--tinta-2); margin-top: .2rem; }
.rampa { width: 170px; height: 10px; border-radius: 5px; background: linear-gradient(90deg, #1E2226, #0E8A47 45%, #3CF07A 80%, #ECFFF1); }

.ficha { font-family: var(--letra); color: var(--tinta); }
.ficha .raza { font-size: 2rem; font-weight: 600; font-stretch: 87.5%; font-variation-settings: "wdth" 87.5; line-height: 1.05; margin: 0; }
.ficha .origen { color: var(--tinta-2); margin: .35rem 0 1rem; font-size: 1.02rem; line-height: 1.4; max-width: 40ch; }
.cifra .num { display: block; font-size: clamp(3.6rem, 6.2vw, 5.8rem); font-weight: 700; font-stretch: 75%;
  font-variation-settings: "wdth" 75; line-height: .84; letter-spacing: -.02em; font-variant-numeric: tabular-nums; }
.cifra .rotulo { display: block; margin-top: .55rem; color: var(--tinta-2); font-size: 1.02rem; }
.detalle { display: grid; grid-template-columns: repeat(3, auto); justify-content: start; gap: 1.8rem;
  margin: 1.1rem 0 .3rem; padding-top: .9rem; border-top: 1px solid var(--linea); }
.detalle dt { font-size: .95rem; color: var(--tinta-2); display: flex; align-items: center; gap: .45rem; }
.detalle dd { margin: .2rem 0 0; font-size: 1.5rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.pie { font-family: var(--letra); color: var(--tinta-2); font-size: .98rem; line-height: 1.5; margin-top: 2.4rem;
  padding-top: 1rem; border-top: 1px solid var(--linea); max-width: 100ch; }
</style>
"""

SCRIPT_VISOR = """
<script>
(() => {
  const v = document.getElementById("%s");
  if (!v) return;
  const marco = v.querySelector(".marco"), linea = v.querySelector(".linea");
  const memoria = window.__visor || (window.__visor = {});
  const poner = (x) => {
    x = Math.max(0, Math.min(100, x));
    marco.classList.remove("entra");
    v.style.setProperty("--x", x + "%%");
    linea.setAttribute("aria-valuenow", Math.round(x));
    memoria[v.dataset.foto] = x;
  };
  if (memoria[v.dataset.foto] !== undefined) poner(memoria[v.dataset.foto]);
  const seguir = (e) => { const r = marco.getBoundingClientRect(); poner((e.clientX - r.left) / r.width * 100); };
  marco.addEventListener("pointerdown", (e) => { marco.setPointerCapture(e.pointerId); seguir(e); marco.onpointermove = seguir; });
  marco.addEventListener("pointerup", () => { marco.onpointermove = null; });
  linea.addEventListener("keydown", (e) => {
    const x = memoria[v.dataset.foto] ?? 100;
    if (e.key === "ArrowLeft") { poner(x - 4); e.preventDefault(); }
    if (e.key === "ArrowRight") { poner(x + 4); e.preventDefault(); }
  });
})();
</script>
"""


def visor(foto, capa, clave, animar):
    """Foto con la capa de la red encima; la línea blanca se arrastra para comparar."""
    h, w = foto.shape[:2]
    uid = "v" + uuid.uuid4().hex[:10]
    st.html(f"""
<div class="visor" id="{uid}" data-foto="{clave}" style="--ar: {w} / {h};">
  <div class="marco{' entra' if animar else ''}">
    <img class="foto" src="data:image/jpeg;base64,{a_base64(foto, 'JPEG')}" alt="La foto original">
    <img class="capa" src="data:image/png;base64,{a_base64(capa, 'PNG')}" alt="Lo que marca la red sobre la foto">
    <div class="linea" tabindex="0" role="slider" aria-label="Línea para comparar la red con la foto"
         aria-valuemin="0" aria-valuemax="100" aria-valuenow="100"></div>
  </div>
</div>
{SCRIPT_VISOR % uid}""", unsafe_allow_javascript=True)


def leyenda(vista):
    caja = '<span><i class="m ambar"></i>Cabeza según la red</span>'
    piezas = caja + {
        "Contorno": '<span><i class="m verde"></i>Borde de lo que la red marca como perro</span>'
                    '<span>Fondo oscurecido</span>',
        "Probabilidad": '<span>0</span><span class="rampa"></span><span>1</span>'
                        '<span>Probabilidad de perro en cada píxel</span>',
        "Errores": '<span><i class="m rojo"></i>Fondo marcado como perro</span>'
                   '<span><i class="m azul"></i>Perro que no marcó</span>'
                   '<span><i class="m rayas"></i>Franja del borde que no se evalúa</span>',
    }[vista]
    st.html(f'<div class="leyenda">{piezas}<span class="pista">Arrastra la línea hacia la izquierda para ver la foto original</span></div>')


def ficha(nombre, origen, cifra, rotulo, detalle, top, real=None):
    filas = "".join(f'<div><dt>{marca}{dt}</dt><dd>{dd}</dd></div>' for marca, dt, dd in detalle)
    (n1, q1), *otras = top
    veredicto = "" if real is None else ('<em class="si">acierta</em>' if n1 == real
                                         else f'<em class="no">se equivoca: es {bonito(real)}</em>')
    siguen = " y ".join(f"{bonito(n)} ({coma(q * 100, 0)} %)" for n, q in otras)
    razas = f'<p class="top"><small>Raza según la red</small><b>{bonito(n1)}</b><span>{coma(q1 * 100, 0)} %</span>{veredicto}</p>'
    if q1 < 0.9:                                         # solo si duda: las que le siguen
        razas += f'<p class="siguen">Le siguen {siguen}.</p>'
    st.html(f"""
<div class="ficha">
  <p class="raza">{nombre}</p>
  <p class="origen">{origen}</p>
  <div class="cifra"><span class="num">{cifra}</span><span class="rotulo">{rotulo}</span></div>
  <dl class="detalle">{filas}</dl>
  <div class="razas">{razas}</div>
</div>""")


# ---------- página ----------

st.markdown(CSS, unsafe_allow_html=True)   # st.html quita las etiquetas <style>
_, _, _, _, DATOS = cargar_modelo()
ss = st.session_state
ss.setdefault("foto_prueba", random.choice(LISTA["al_azar"]))
ss.setdefault("animada", None)


def otra_foto():
    ss.foto_prueba = random.choice([i for i in LISTA["al_azar"] if i != ss.foto_prueba])


cab_izq, cab_der = st.columns([1.6, 1], gap="large", vertical_alignment="bottom")
with cab_izq:
    st.html('<h1 class="titulo">¿Dónde está el perro?</h1>'
            '<p class="bajada">Una sola red, una U-Net con encoder ResNet-34, marca píxel a píxel qué parte de la foto es '
            'perro, encuadra su cabeza y dice su raza.</p>')
with cab_der:
    modo = st.segmented_control("Fotos", ["Fotos de prueba", "Las difíciles", "Tu foto"], default="Fotos de prueba",
                                required=True, key="modo", label_visibility="collapsed")

st.html('<div style="height: .6rem"></div>')
izq, der = st.columns([1.6, 1], gap="large")
with der:
    caja_ficha, caja_fuente, caja_ajustes = st.container(), st.container(), st.container()

imagen = real = clave = None
with caja_fuente:
    if modo == "Fotos de prueba":
        clave = ss.foto_prueba
        imagen, real = cargar_imagen(EJEMPLOS, clave), cargar_mascara(EJEMPLOS, clave)
        nombre, origen = raza(clave), "Foto de prueba elegida al azar. La red no la vio al entrenar."
        st.button("Otra foto", type="primary", on_click=otra_foto, icon=":material/shuffle:")
    elif modo == "Las difíciles":
        clave = st.pills("Foto difícil", LISTA["dificiles"], default=LISTA["dificiles"][0], required=True,
                         format_func=raza, key="dificil", label_visibility="collapsed")
        imagen, real = cargar_imagen(EJEMPLOS, clave), cargar_mascara(EJEMPLOS, clave)
        nombre, origen = raza(clave), "Una de las seis fotos de prueba donde la red saca el Dice más bajo."
    else:
        if st.toggle("Usar la cámara", key="camara"):
            archivo = st.camera_input("Tomar una foto", label_visibility="collapsed")
        else:
            archivo = st.file_uploader("Sube una foto de un perro", type=["jpg", "jpeg", "png", "webp"], key="subida")
        if archivo is not None:
            datos = archivo.getvalue()
            try:
                imagen = abrir_foto(datos)
                clave = "subida-" + str(abs(hash(datos)))
                nombre, origen = "Tu foto", ("Sin anotación no hay Dice: se ve qué marca la red y con cuánta seguridad. "
                                                "Solo conoce las 25 razas de perro del dataset.")
            except (UnidentifiedImageError, OSError):
                st.error("Ese archivo no se pudo abrir como imagen. Prueba con un JPG o un PNG.")

with caja_ajustes:
    st.html('<div style="height: .6rem"></div>')
    vistas = ["Contorno", "Probabilidad"] + (["Errores"] if real is not None else [])
    vista = st.segmented_control("Vista", vistas, default="Contorno", required=True,
                                 key="vista_con" if real is not None else "vista_sin", disabled=imagen is None)
    umbral = st.select_slider("Umbral de decisión", options=UMBRALES, value=0.5, key="umbral",
                              format_func=lambda v: coma(v, 2), disabled=imagen is None,
                              help="Desde qué probabilidad un píxel cuenta como perro. El modelo se evaluó con 0,50.")
    volteo = st.toggle("Promediar con la foto volteada", value=True, key="volteo", disabled=imagen is None,
                       help="La red mira la foto y su espejo y promedia. Así se midieron el Dice de 0,988 y la raza en la prueba.")

if imagen is None:
    with izq:
        st.html('<div class="visor vacio"><p>Sube una foto de un perro en el panel de la derecha, '
                'o tómala con la cámara. Sirve cualquier JPG o PNG, también del celular.</p></div>')
    with caja_ficha:
        st.html('<div class="ficha"><p class="raza">Tu foto</p><p class="origen">La red marca el perro en cualquier '
                'foto. Sin anotación no hay Dice, pero se ve qué marca y con cuánta seguridad.</p></div>')
else:
    p, caja, top, segundos = predecir(imagen, volteo)
    pred = p >= umbral
    if vista == "Errores":
        capa = capa_errores(pred, real)
    elif vista == "Probabilidad":
        capa = capa_probabilidad(p)
    else:
        capa = capa_contorno(pred)
    capa = con_caja(capa, caja)
    animar = ss.animada != clave
    ss.animada = clave
    with izq:
        visor(imagen, capa, clave, animar)
        leyenda(vista)
    tiempo = ("", "Tiempo en CPU", f"{coma(segundos, 2)} s")
    with caja_ficha:
        if real is not None:
            m = metricas_pixel(torch.from_numpy(pred), torch.from_numpy(real.astype(np.int64)))
            validos = max(1, int((real != 255).sum()))
            de_mas = ((real == 0) & pred).sum() / validos * 100
            falto = ((real == 1) & ~pred).sum() / validos * 100
            ficha(nombre, origen, coma(m["dice"]), "Dice contra la anotación del dataset",
                  [('<i class="m rojo"></i>', "Marcó de más", f"{coma(de_mas, 1)} %"),
                   ('<i class="m azul"></i>', "Le faltó", f"{coma(falto, 1)} %"), tiempo],
                  top, clave.rsplit("_", 1)[0])
        else:
            dudosos = ((p > 0.2) & (p < 0.8)).mean() * 100
            ficha(nombre, origen, f"{coma(pred.mean() * 100, 0)} %", "de la foto marcada como perro",
                  [("", "Píxeles dudosos", f"{coma(dudosos, 1)} %"), tiempo], top)

st.html(f'<p class="pie">U-Net con encoder ResNet-34 preentrenado en ImageNet y tres salidas (máscara, caja de la cabeza '
        f'y raza), de {coma(DATOS["parametros"] / 1e6, 1)} millones de parámetros, entrenada con 2.101 perros a '
        f'{DATOS["lado"]} píxeles. En las 2.481 fotos de prueba: Dice medio 0,988 y raza correcta en el 91 %. '
        'La caja de la cabeza coincide con la anotada con un IoU de 0,87 en validación (la prueba de Oxford no trae cajas). '
        'Grupo 15, Deep Learning 2026-2, Universidad Nacional de Colombia.</p>')
