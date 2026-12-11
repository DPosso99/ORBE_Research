# ORBE-Research

Grupo 15 · Deep Learning 2026-2 · Universidad Nacional de Colombia, Facultad de Minas

¿Qué condiciones visuales hacen difícil separar a un perro del fondo, y pesan igual para los métodos clásicos de segmentación que para las redes neuronales? El proyecto lo estudia con las fotos de perros del dataset Oxford-IIIT Pet (Parkhi et al., 2012), siguiendo las diez fases del documento guía. Al final, una sola red segmenta al perro, encuadra su cabeza y dice su raza.

## Por dónde empezar

Para quien abre el repositorio por primera vez, este es el orden sugerido:

1. Leer el informe, `informe/D10_informe_ORBE_Research.pdf`. Tiene la pregunta, los datos, los métodos, los resultados y las conclusiones.
2. Ver la presentación, `presentacion/D11_presentacion_ORBE_Research.pdf`, que resume el trabajo en 18 diapositivas.
3. Probar el modelo. En Windows basta con doble clic en `abrir_demo.bat`; la sección [Demo](#demo) explica los detalles y cómo hacerlo en otro sistema.
4. Ver cómo se hizo cada fase en los cuadernos de `cuadernos/`, del 01 al 06. Ya traen guardadas sus salidas, así que se pueden leer sin correrlos.
5. Ver cómo se entrenaron las redes en `modelo/notebooks/`, del 01 al 11, y el código en `modelo/src/`.

La tabla [Dónde está cada entregable](#dónde-está-cada-entregable) dice en qué archivo está cada uno de los entregables D1 a D11.

## Resultados principales

Dice medio sin la franja ambigua del trimap. Validación: 367 imágenes. Prueba: 2.481 imágenes, usada una sola vez al final.

| Método | Dice | Dónde |
|---|---|---|
| GrabCut, el mejor de siete métodos clásicos | 0,765 (validación) | `cuadernos/04_segmentacion_clasica_y_deep_learning.ipynb` |
| U-Net de referencia | 0,960 (prueba, 5 semillas) | `modelo/` |
| U-Net con compuertas de atención (ORBE-U) | 0,959 (prueba, 5 semillas) | `modelo/` |
| U-Net con ResNet-34 sin preentrenar | 0,957 (prueba, 5 semillas) | `modelo/` |
| U-Net con ResNet-34 preentrenada en ImageNet | 0,980 (prueba, 5 semillas) | `modelo/` |
| La misma, con foto volteada, gatos y 384 px | 0,983 (prueba, 1 semilla) | `modelo/notebooks/10_mejora_colab_l4.ipynb` |
| La misma a 256 px, con las capas de ImageNet aprendiendo 10 veces más lento | 0,988 (prueba, 1 semilla) | `modelo/notebooks/11_multitarea_control_colab_l4.ipynb` |
| Una sola red con tres tareas: máscara, caja de la cabeza y raza | 0,988 (prueba, 1 semilla) | `modelo/notebooks/11_multitarea_colab_l4.ipynb` |

El hallazgo central: el contraste de color entre perro y fondo explica buena parte del desempeño de los métodos clásicos y casi nada del de las redes. Lo que les queda a las redes son zonas del fondo que se parecen al pelo, y un experimento con parches muestra que lo que las confunde es la estructura del pelo, no el color ni la cantidad de textura.

Al final, la misma red aprendió dos tareas más con etiquetas que trae Oxford: la caja de la cabeza (archivos `annotations/xmls`) y la raza (25 de perro). Con una sola pasada segmenta igual de bien (Dice 0,988), encuadra la cabeza con un IoU de 0,87 frente a la caja anotada (validación, porque la prueba de Oxford no trae cajas) y acierta la raza en el 91 % de las fotos de prueba. Un control con la misma receta y solo la máscara también llega a 0,988: la mejora frente a 0,983 viene de entrenar las capas de ImageNet más lento, y las tareas extra no le cuestan nada a la segmentación. A 384 px no mejora (raza 91,4 %, Dice 0,9875).

## Qué hay en cada carpeta

```
ORBE_Research_entrega_final/
├── README.md
├── abrir_demo.bat   instala lo necesario y abre la demo en Windows (doble clic)
├── requirements.txt
├── .streamlit/     tema de la app de la demo
├── informe/        D10: informe científico (.docx y .pdf)
├── presentacion/   D11: presentación en PDF (exportada de Canva)
├── demo/           demostración del modelo
│   ├── app.py              la app de Streamlit
│   ├── demo_modelo.ipynb   la misma demo en un cuaderno (respaldo)
│   ├── ejemplos/   56 fotos de la prueba con su trimap: 50 al azar y las 6 más difíciles
│   └── mi_foto.jpg foto de ejemplo para el cuaderno de respaldo
├── cuadernos/      análisis por fase (D1 a D9), en orden
│   ├── 01_datos_auditoria_y_mascaras.ipynb
│   ├── 02_caracterizacion.ipynb
│   ├── 03_mineria_digital.ipynb
│   ├── 04_segmentacion_clasica_y_deep_learning.ipynb
│   ├── 05_experimento_textura.ipynb
│   ├── 06_errores_relaciones_y_atlas.ipynb
│   ├── resultados/                   tablas por imagen que escribe cada cuaderno
│   ├── splits_equipo.json            partición del equipo
│   └── particion_equipo_perros.json  la misma, en el formato que leen los cuadernos
├── modelo/         código de las redes (D7 y D8)
│   ├── src/        datos, aumento, U-Net y variantes, pérdida, métricas, entrenamiento, predicción, multitarea
│   ├── configs/    base.yaml: el protocolo de entrenamiento completo
│   ├── notebooks/  01 a 11: piloto, corridas, análisis, prueba final, mejora y multitarea (con su control y su versión a 384 px)
│   ├── runs/       pesos (best.pt) y métricas de la semilla 0 de cada red
│   ├── salidas/    partición, predicciones, prueba final, comparaciones
│   └── tests/      pruebas automáticas (pytest)
├── docs/           documento guía (PDF): la propuesta de investigación que sigue el proyecto
└── datos/          aquí se descarga el dataset (no se entrega)
```

## Dónde está cada entregable

| Código | Entregable | Archivo |
|---|---|---|
| D1 | Auditoría del dataset | `cuadernos/01_datos_auditoria_y_mascaras.ipynb` |
| D2 | Caracterización | `cuadernos/02_caracterizacion.ipynb` |
| D3 | Minería digital | `cuadernos/03_mineria_digital.ipynb` |
| D4 | Atlas visual | `cuadernos/06_errores_relaciones_y_atlas.ipynb` |
| D5 | Análisis de máscaras | `cuadernos/01_datos_auditoria_y_mascaras.ipynb` |
| D6 | Segmentación clásica | `cuadernos/04_segmentacion_clasica_y_deep_learning.ipynb`, parte A |
| D7 | Experimento Deep Learning | `modelo/` y `cuadernos/04_segmentacion_clasica_y_deep_learning.ipynb`, parte B |
| D8 | Evaluación | `cuadernos/04_segmentacion_clasica_y_deep_learning.ipynb`, parte B, y `modelo/notebooks/09_lo_que_falta.ipynb` |
| D9 | Análisis estadístico | `cuadernos/06_errores_relaciones_y_atlas.ipynb` |
| D10 | Informe científico | `informe/D10_informe_ORBE_Research.pdf` |
| D11 | Presentación | `presentacion/D11_presentacion_ORBE_Research.pdf` y [Canva](https://www.canva.com/design/DAHdDiS4yoc/view) |

## Demo

La demo es una app de Streamlit que usa en vivo el mejor modelo, el multitarea: marca el perro, encuadra su cabeza y dice su raza. Funciona en cualquier computador con Python 3.12, sin GPU, sin internet y sin descargar el dataset. En Windows basta con doble clic en `abrir_demo.bat`: la primera vez busca Python 3.12 (y ofrece instalarlo si no está), instala en un entorno aparte solo las librerías de la demo y la abre en el navegador; las siguientes veces la abre directo. Si Windows avisa que protegió el equipo, se elige Más información y Ejecutar de todas formas. Sin el .bat, se instalan las librerías una sola vez con `pip install -r requirements.txt` y después, desde la carpeta del proyecto:

```
python -m streamlit run demo/app.py
```

Se abre sola en el navegador, en http://localhost:8501. Si es la primera vez que se usa Streamlit en ese computador, la terminal puede pedir un correo: basta con presionar Enter. Tiene tres secciones:

- **Fotos de prueba:** una de las 50 fotos al azar de `demo/ejemplos/`, con su Dice. El botón Otra foto cambia de foto.
- **Las difíciles:** las seis fotos de la prueba donde la red saca el Dice más bajo.
- **Tu foto:** cualquier foto subida desde el computador o tomada con la cámara.

La capa de la red se compara con la foto original arrastrando la línea blanca. El recuadro amarillo es la cabeza según la red, y al lado aparece la raza que dice con su probabilidad (en las fotos de prueba, si acierta o no). Solo conoce las 25 razas de perro de Oxford. La vista Contorno muestra el borde que marca la red; Probabilidad, lo que da la red en cada píxel; Errores, en rojo el fondo marcado como perro y en azul el perro que no marcó. El umbral y el promedio con la foto volteada se cambian en vivo. Cada foto tarda menos de un segundo en CPU.

Si la app falla, `demo/demo_modelo.ipynb` muestra la segmentación en un cuaderno, con el modelo del cuaderno 10 (Dice 0,983), (Ejecutar todo una vez) y ya trae guardados sus resultados. Ese cuaderno también corre en Colab desde Drive; la app de Streamlit es solo para un computador.

## Cómo correr todo

**Desde Google Drive.** La carpeta se sube a Mi unidad con su nombre exacto, `ORBE_Research_entrega_final`. Cualquier cuaderno se abre con Colab: la primera celda pide permiso para conectar Drive, se ubica en la carpeta e instala lo que falte. El dataset se descarga en el disco de la sesión de Colab, no en Drive. La demo y los cuadernos de `modelo/` usan esa ruta fija; los de `cuadernos/` además buscan la carpeta en otro lugar de Drive si no la encuentran ahí.

**En un computador.** Python 3.12 y las librerías de `requirements.txt`:

```
pip install -r requirements.txt
```

**Dataset.** Los cuadernos buscan Oxford-IIIT Pet en `datos/oxford-iiit-pet` y lo descargan si no está (unos 800 MB; en Colab, en el disco de la sesión). Para usar una copia que ya esté en otro lado, se define la variable de entorno `ORBE_PETS_ROOT` con su ruta.

**Análisis.** Los cuadernos de `cuadernos/` se corren en orden, del 01 al 06: cada uno escribe sus tablas en `cuadernos/resultados/` y el siguiente las lee. No entrenan redes: el 04, el 05 y el 06 leen los pesos y las predicciones de `modelo/`.

**Entrenamiento.** Está en `modelo/notebooks/`. Se corrió en Colab y Kaggle con GPU (T4 y L4). Para volver a correrlo en Colab, la carpeta se sube a Mi unidad como `ORBE_Research_entrega_final` y se abre el cuaderno; la primera celda monta Drive y encuentra el código. Cada corrida guarda su configuración, la huella de la partición y un checkpoint por época, así que retoma sola si la sesión se corta.

Los cuadernos 05 a 08 de `modelo/notebooks/` comparan las 5 semillas de cada red. Como aquí solo están los pesos de la semilla 0, se detienen con un aviso antes de escribir nada; para repetirlos hay que reentrenar las semillas con el 09. Sus resultados ya están guardados en los propios cuadernos y en `modelo/salidas/`.

**Pruebas del código.**

```
cd modelo
python -m pytest -q tests
```

## Reproducibilidad

- Una sola partición para todo el proyecto, sin casi duplicados entre conjuntos: 2.101 imágenes de entrenamiento, 367 de validación y 2.481 de prueba. Se identifica por su huella SHA-256 (empieza por `8a0dd2ab59c12224`), que todos los cuadernos y todas las corridas comprueban.
- Semillas 0 a 4 para las redes y 42 para todo lo demás.
- Las hipótesis de las redes se escribieron antes de entrenar, y la prueba se usó una sola vez para la comparación final. La mejora del cuaderno 10 y la multitarea del 11 se hicieron después y se informan aparte.
- La métrica principal es el Dice sin la franja ambigua del trimap; el informe muestra cómo cambia con otras reglas.

## Lo que no se incluye

- El dataset, que se descarga de la fuente oficial.
- Los checkpoints de reanudación (`last.pt`) y los pesos de las semillas 1 a 4, que se entrenaron en Kaggle. Sus predicciones y métricas sí están en `modelo/salidas/`.
