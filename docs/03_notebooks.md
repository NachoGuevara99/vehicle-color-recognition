# Notebooks: qué hace cada uno y en qué orden

**Versión:** 1.1 · **Fecha:** 2026-09-24

Todos los notebooks corren en Google Colab y leen/escriben en
`MyDrive/Proyecto_final`. Este documento existe para poder **reconstruir todo
desde cero** sin depender de ninguna conversación.

---

## Reglas comunes a todos

- **Configuración:** todos leen `configs/base.yaml`. La taxonomía de color no se
  escribe en el código de ningún notebook salvo el 01, que es el que la genera.
- **Los datasets se descomprimen al disco de sesión** (`/content/...`), nunca a
  Drive. Drive es lentísimo con decenas de miles de archivos chicos. La
  extracción es efímera y se rehace en minutos; el zip en Drive es la fuente de
  verdad.
- **A Drive solo vuelve lo derivado y costoso:** etiquetas parseadas, splits,
  checkpoints, tablas y figuras.
- Cada notebook detecta si ya extrajo los datasets en esta sesión y no repite.

---

## Orden de ejecución

```
RAMA COLOR      01 ─→ 02 ─→ 04 ─→ 05 ─→ 08
                      03 ─┘        │     09 ──────────┐
                      06 (obsoleto)│                  │
                      07 ──────────┘                  │
                                                      v
RAMA VIDEO                        11 ─→ 12 ─→ 13 ─→ 14   (10: inventario AI City)
                                                      │
MEJORAS (aparte)                                      └─→ 15 ─→ 16 ─→ 17 (matrices, junta todos) ─→ 18 (DETRAC limpio)
```

**Desde cero, el camino mínimo del color es: 01 → 02 → 03 → 04 → 05 → 09.**
**Para el sistema completo, seguir con: 11 → 12 → 13 → 14.**

Los notebooks 06, 07 y 08 son diagnósticos y un primer entrenamiento: no hacen
falta para reconstruir el estado, pero sus conclusiones ya están incorporadas en
los documentos. El 10 quedó cerrado con el cambio de alcance (el conteo pasó a
opcional). El 15 es la línea de mejoras y **no forma parte del resultado**.

---

## 01 — `01_setup_e_inventario.ipynb`

**Prepara el terreno. No procesa datos.**

| | |
|---|---|
| Lee | Nada (autodetecta la carpeta del proyecto en Drive) |
| Escribe | La estructura de carpetas, **`configs/base.yaml`** |
| Dura | Segundos |

Genera `base.yaml` con la semilla (42), las rutas y la **taxonomía de color
congelada**: las 10 clases y los mapeos desde VeRi y desde VCoR. Verifica que el
mapeo no produzca clases fuera de la taxonomía y que las 10 sean alcanzables.

También inventaría los archivos comprimidos que encuentre en Drive.

> **Para cambiar la taxonomía** hay que editar el diccionario `CONFIG` de este
> notebook y volver a correrlo. Editar `base.yaml` a mano no sirve: la próxima
> corrida lo sobrescribe.

---

## 02 — `02_veri_exploracion.ipynb`

**Explora VeRi-776 y extrae sus etiquetas.**

| | |
|---|---|
| Lee | `Datasets/*veri*.zip`, `configs/base.yaml` |
| Escribe | **`data/processed/veri_labels.csv`**, figura de distribución |
| Dura | ~5 min |

Las etiquetas de color viven en `train_label.xml` y `test_label.xml`, no en el
nombre del archivo. **Esos XML están declarados en `gb2312`**, lo que hace fallar
a los parsers de XML estándar: se extraen los atributos por expresión regular
sobre bytes decodificados en `latin-1`.

Incluye un chequeo de coherencia que cruza `vehicleID` y `cameraID` del XML
contra los del nombre del archivo, y corta si no coinciden.

---

## 03 — `03_vcor_exploracion.ipynb`

**Explora VCoR y detecta fuga de datos.**

| | |
|---|---|
| Lee | `Datasets/*vcor*.zip`, `configs/base.yaml` |
| Escribe | **`data/processed/vcor_labels.csv`** |
| Dura | ~5 min |

VCoR viene ya particionado en `train/val/test`, y esos splits **se respetan**.

Su aporte crítico es el **control de duplicados por hash** en tres niveles:
duplicados exactos, duplicados que **cruzan splits** (fuga de datos), y la misma
imagen con etiquetas distintas (ruido de etiqueta).

---

## 04 — `04_indice_y_splits.ipynb`

**Cierra la Fase 1B. Es el notebook que congela las decisiones de datos.**

| | |
|---|---|
| Lee | los dos `*_labels.csv`, `configs/base.yaml` |
| Escribe | **`data/splits/indice_unificado.csv`**, **`data/splits/folds_camaras.yaml`** |
| Dura | ~1 min |

- **Re-aplica el mapeo desde `base.yaml`**, sin confiar en la columna `color` que
  traían los notebooks 02 y 03. Así `base.yaml` es la única fuente de verdad de la
  taxonomía y cambiarla no obliga a rehacer la exploración.
- Elimina los duplicados que cruzan splits (la copia del lado de train).
- Excluye las cámaras `c018` y `c020`.
- Define los **5 folds** y verifica con aserciones que los conjuntos sean
  disjuntos y que la cámara de test no aparezca en entrenamiento.

---

## 05 — `05_pipeline_y_arquitectura.ipynb`

**Construye el `Dataset` y la red. No entrena.**

| | |
|---|---|
| Lee | el índice, los dos zips |
| Escribe | **`src/data.py`**, **`src/color_cnn.py`** |
| Dura | ~10 min |

Es el **dueño del código**: los notebooks 08 y 09 importan de `src/` y no
redefinen nada. Para corregir el modelo o el pipeline se edita **acá** y se
vuelve a correr desde la sección 5.

Termina en una batería de verificaciones: rutas, etiqueta contra imagen en una
grilla visual, los 7 canales, codificación circular del tono, atención
normalizada, el epsilon del desvío, gradientes, determinismo, variación de la
aumentación por época y conjuntos disjuntos.

> La sección 10 escribe los módulos desde **texto explícito**, y la 11 verifica
> que no se hayan desincronizado respecto de las clases definidas arriba. Si
> editás una sola de las dos versiones, esa celda corta.

---

## 06 — `06_diagnostico_clases.ipynb` — **OBSOLETO**

Se conserva solo como registro. Midió las distancias entre clases usando el
**tono HSV** y dio resultados sin sentido: marcó `brown` y `golden` como
incoherentes, con todas las entradas de VeRi cayendo en el mismo rango angular
que `black`, `white` y `gray`.

**La causa:** el tono no existe cuando la saturación es baja, y ahí el promedio
angular es ruido. Reemplazado por el 07.

---

## 07 — `07_diagnostico_cielab.ipynb`

**El diagnóstico de clases hecho bien.**

| | |
|---|---|
| Lee | los dos `*_labels.csv`, los zips |
| Escribe | tablas de CIELAB y de brecha, 4 figuras |
| Dura | ~10 min |

Dos correcciones de método respecto del 06:

1. **CIELAB en lugar de tono HSV.** En LAB, `a*` y `b*` tienden a 0 en los
   neutros: no hay ángulo indefinido.
2. **Las fusiones se miden dentro de cada dataset.** Mezclarlos hace que la
   brecha de croma entre VeRi y VCoR (2×) domine la dispersión y marque como
   incoherentes clases que no tienen ninguna fusión.

De acá salió el descarte de `gold` y la cuantificación de la brecha de dominio.

---

## 08 — `08_entrenamiento.ipynb`

**Primer entrenamiento (fold 1). Superado por el 09, se conserva.**

| | |
|---|---|
| Lee | `src/`, el índice, los folds |
| Escribe | `models/fold1_completa*.pt`, curvas, matrices de confusión |
| Dura | ~41 min (40 épocas) |

Sus números son válidos pero **sus etiquetas no**: llamaba `test_dominio` a algo
que no mide cambio de dominio, porque el modelo se entrena con los dos datasets.
Ver el estado del proyecto.

Lo que sí aporta y no está en el 09: las **matrices de confusión**, la
**verificación de la predicción sobre `golden`/`gray`**, y los **mapas de
atención**.

---

## 09 — `09_transferencia_dominios.ipynb`

**El experimento que mide transferencia de verdad.**

| | |
|---|---|
| Lee | `src/`, el índice, los folds |
| Escribe | `models/{A,B,C}*.pt`, `results/tables/transferencia_dominios.csv` |
| Dura | 3–4 h, **reanudable** |

Corre tres configuraciones desde una lista: entrenar solo con VCoR, solo con
VeRi, y con ambos. Las tres se evalúan sobre los **mismos dos conjuntos de test**.

Tres propiedades que conviene conocer:

- **Cada configuración valida con su propio dominio.** Hacer early stopping
  mirando el dominio destino sería espiarlo.
- **Checkpoint por época con reanudación.** Si Colab corta, se vuelve a correr la
  misma celda y sigue.
- **Detecta un cambio de presupuesto de épocas** y empieza de cero en vez de
  reanudar, porque el planificador coseno guardado corresponde a otra curva.

> Está escrito como un **corredor de experimentos genérico**: las seis ablaciones
> internas de la arquitectura son más entradas en la lista `EXPERIMENTOS`, sin
> tocar nada más.

---

## 10 — `10_aicity_inventario.ipynb`

**Inventario de AI City Track 1. Cerrado con el cambio de alcance.**

| | |
|---|---|
| Lee | `Datasets/AICity21_Track1_Vehicle_Counting.zip` (solo el índice del zip) |
| Escribe | `data/processed/aicity_contenido_zip.csv` |
| Dura | segundos |

Resultado: solo hay Dataset A (31 clips = 20 cámaras + 11 variantes de `dawn`,
`rain` y `snow`), con ROI y descripción de movimientos de las 20 cámaras, pero
**sin conteos de ground truth** salvo un minuto de ejemplo. Como el conteo pasó a
opcional, el notebook quedó ahí. Ver sección 8.10 del estado.

---

## 11 — `11_deteccion_detrac.ipynb`

**Fase 2: el detector, medido sobre UA-DETRAC.**

| | |
|---|---|
| Lee | `Datasets/UA-DETRAC.zip` |
| Escribe | `data/processed/detrac_gt.parquet`, `detrac_ignoradas.csv`, `detrac_frames.csv`, `detrac_det_yolov8m.parquet` (+ `_parametros.json`); `results/tables/detrac_ap.csv`, `detrac_punto_operacion.csv`, `detrac_recall_tamano.csv`, **`detrac_umbral.json`** |
| Dura | ~15 min (GPU) |

YOLOv8m preentrenado en COCO, sin re-entrenar, sobre 1 de cada 10 frames de test
y 1 de cada 20 de train. **El umbral de confianza (0,413) se elige en train** y
queda en `detrac_umbral.json`: los notebooks 12, 13 y 14 lo leen de ahí.

> Lo que cae en una **región ignorada** se saca de los **dos lados**, detecciones
> y cajas reales. Filtrar solo un lado subestimaba el recall (ver sección 12 del
> estado).

Resultado: AP de test 0,912 (IoU 0,5) y 0,854 (IoU 0,7); recall 0,95 en cajas
grandes. Sección 8.9 del estado.

---

## 12 — `12_recortes_color.ipynb`

**Integración: recorte → clasificador de color, sobre las cajas reales.**

| | |
|---|---|
| Lee | `src/`, `models/C_ambos_mejor.pt`, las tablas del 11 |
| Escribe | `data/processed/detrac_test_color_cajas_reales.parquet` (+ **`_parametros.json`, que fija el filtro de calidad**); `results/figures/galeria_detrac_cajas_reales.png`, `galeria_detrac_atencion.png` |
| Dura | ~10 min (GPU) |

Define el **filtro de calidad** que usa todo lo que sigue: lado ≥ 64 px, a más de
2 px del borde, IoU < 0,3 con otra caja, fuera de regiones ignoradas. Clasifica
con `C_ambos`, usando el preprocesamiento de evaluación **importado de
`src/data.py`**, y mide dónde mira la atención. Sección 8.10 del estado.

---

## 13 — `13_anotacion_color.ipynb`

**Las etiquetas de color sobre video real, y la evaluación. Es el notebook con
los números centrales del sistema.**

| | |
|---|---|
| Lee | lo del 11 y el 12 |
| Escribe | `data/annotations/muestra_anotacion.csv`, **`color_detrac.csv`** (las etiquetas), `eval_detrac_cajas_reales.csv`, `eval_detrac_pipeline.csv`; `results/tables/color_detrac_accuracy.csv`, `color_detrac_confusion_{dia,noche}.csv`, `color_detrac_pipeline.csv` |
| Dura | 40 min de anotación a mano + minutos de cómputo (sin GPU) |

Secciones: 1 muestra (400 vehículos, 100 por clima) · 2 herramienta de anotación
con botones · 3 ronda principal · 4 repetición de 40 (error propio) · 5 estado ·
6 evaluación contra C · **7 gray-world, opcional y sin correr** · 8 pipeline
completo con las detecciones de YOLO.

Resultados: acuerdo propio 97,5%; accuracy 0,61 (día 0,72, noche 0,28); con las
cajas de YOLO, 0,606 — el detector no agrega error de color. Secciones 8.11 y
8.12 del estado.

> La anotación se guarda **una fila por clic**: se puede cortar y retomar.

---

## 14 — `14_video_color.ipynb`

**El sistema completo sobre un video: caja, ID y color por vehículo.**

| | |
|---|---|
| Lee | `Datasets/videos/<video>`, `src/`, el checkpoint de C, `detrac_umbral.json` y el `_parametros.json` del 12 |
| Escribe | `results/videos/<video>/`: `<video>_color.mp4`, `<video>_atencion.mp4`, `vehiculos.csv`, `detecciones.parquet`, `atencion.npy`, `parametros.json` |
| Dura | ~2 pasadas a 20–30 frames/s (GPU) |

YOLOv8m + **ByteTrack** (ID por vehículo) → filtro de calidad → color. El color se
decide **por vehículo**: promedio de las probabilidades de sus frames aptos. La
sección 0.b arma un video a partir de una secuencia de DETRAC test; la sección 5
genera el video con el mapa de atención superpuesto.

> El tracker corre con confianza 0,10 para no perder IDs; el **color** solo usa
> detecciones con confianza ≥ 0,413.

---

## 15 — `15_dinov2_color.ipynb` — **línea de mejoras, no es el resultado**

**Mejora 1: features de DINOv2 congeladas + cabeza de color** (sección 8.13 del
estado). Pone a prueba la decisión de entrenar desde cero.

| | |
|---|---|
| Lee | VeRi, VCoR, el índice, los 397 recortes anotados del 13 |
| Escribe | `data/processed/features/dinov2_vitb14_*.npz`; `models/dino_{lineal,mlp}_mejor.pt`; `results/tables/dinov2_color*.csv`, `dinov2_barrido_lr.csv`; `data/annotations/eval_detrac_dinov2.csv` |
| Dura | Paso 1 ~15 min (GPU); paso 2 ~5 min (sin GPU) |

**Estado: corrido (2026-09-26).** Resultado: empate con C, queda C (sección 8.14
del estado). El paso 2 (secciones 3–6) es autocontenido.

---

## 16 — `16_clip_color.ipynb` — **línea de mejoras, no es el resultado**

**El 15 con CLIP ViT-B/16 (OpenAI) en vez de DINOv2**, más un zero-shot con
prompts de texto (sección 7). Es el caso opuesto a DINOv2: un preentrenamiento
que nombra los colores en vez de enseñar a ignorarlos. Umbral de Bonferroni por
cuatro backbones: p < 0,0125. Carga CLIP con `force_quick_gelu=True`: sin eso, las
features salen mal (sección 12 del estado).

| | |
|---|---|
| Lee | VeRi, VCoR, el índice, los 397 recortes anotados del 13 |
| Escribe | `data/processed/features/clip_vitb16_qg_*.npz` (los `clip_vitb16_*.npz` sin `_qg` son de la corrida inválida, sin QuickGELU); `models/clip_{lineal,mlp}_mejor.pt`; `results/tables/clip_color*.csv`, `clip_barrido_lr.csv`, `clip_zero_shot_detrac.csv`; `data/annotations/eval_detrac_clip.csv` |
| Dura | Paso 1 ~15 min (GPU, estimado); paso 2 pocos minutos (sin GPU) |

**Estado: escrito, sin correr.**

---

## 17 — `17_matrices_confusion.ipynb` — **línea de mejoras, comparación**

**Matrices de confusión de todos los modelos**, con los mismos ejes y la misma
escala. Una figura por conjunto: VeRi `c014`, VCoR test, DETRAC día y DETRAC
noche, con los modelos lado a lado. Los modelos son C, la cabeza elegida por
validación de cada backbone y el zero-shot de CLIP. Color = proporción de la fila
(recall); número = conteo; n por clase. No entrena nada. Chequea que cada modelo
reproduzca los números de su notebook.

| | |
|---|---|
| Lee | Features y cabezas de los notebooks 15/16; `C_ambos_mejor.pt`; VeRi y VCoR (solo la primera vez, para C); `eval_detrac_cajas_reales.csv` |
| Escribe | `results/predicciones/C_ambos_mejor_{veri_c014,vcor_test}.csv` (los `C_ambos_*.csv` sin `_mejor` son de una corrida con la red sin pesos: no usar); `results/figures/confusion/<modelo>_<conjunto>.png` (una imagen por matriz, sin barra de color; conjuntos: `veri_c014`, `vcor_test`, `detrac_total`, `detrac_dia`, `detrac_noche`; las mismas matrices se imprimen también en texto); `results/tables/confusion_<modelo>_<conjunto>.csv`, `resumen_modelos.csv` |
| Dura | La primera vez, lo que tarde descomprimir VeRi y VCoR; después, un minuto (sin GPU) |

Los backbones que todavía no se corrieron se saltean. DINOv3 y ResNet se agregan
a la lista `BACKBONES`.

**Estado: corrido (2026-09-26).** Sección 8.16 del estado.

---

## 18 — `18_anotacion_detrac_limpia.ipynb` — **segunda anotación, sin taxis ni buses**

Muestra **nueva e independiente** de DETRAC test: 150 vehículos válidos de noche
y 150 de día (50 por clima), ninguno de los 400 del 13. Los buses quedan afuera
por el tipo de DETRAC; los taxis se descartan con un botón al anotar; los
camiones se mantienen. Se anota a ciegas, una fila por clic. Después evalúa los
cuatro modelos. Chequea primero que su pipeline reproduzca los 397 viejos, y
prueba **dos hipótesis pre-registradas**: H1, de noche DINOv2 > C; H2, de día
C > DINOv2 (McNemar, p < 0,025). La sección 6 evalúa además A (solo VCoR) y B
(solo VeRi) del 09 sobre DETRAC, en las dos muestras (exploratorio).

| | |
|---|---|
| Lee | `detrac_test_color_cajas_reales.parquet` (12), `muestra_anotacion.csv` y `eval_detrac_cajas_reales.csv` (13), el zip de DETRAC, los modelos y features de 09/15/16 |
| Escribe | `data/annotations/cola_anotacion_2.csv`, **`color_detrac_2.csv`**, `eval_detrac_2.csv`; `results/tables/detrac2_accuracy.csv`, `detrac2_hipotesis.csv`, `confusion_detrac2_*.csv`; `results/figures/confusion_detrac2/` |
| Dura | La anotación, lo que tarde quien anota (~300 válidos más los descartes); la evaluación, unos minutos con GPU |

**Estado: corrido (2026-09-26).** Secciones 8.17 y 8.18 del estado.

---

## 19 — `19_ablacion_solo_rgb.ipynb` — **ablación: solo RGB (modelo H)**

C con solo R, G y B: el mismo tensor de 7 canales recortado a los 3 primeros, así
que datos, remuestreo, aumentación, semilla e hiperparámetros son idénticos (se
verifica antes de entrenar). No toca `src/`. Evalúa en VeRi `c014` y VCoR test
(pareado contra las predicciones de C del 17) y en DETRAC (397 y 300, día y
noche). Pre-registro: McNemar de H contra C en el total de cada muestra de
DETRAC, p < 0,025.

| | |
|---|---|
| Lee | VeRi, VCoR, el índice, `C_ambos_mejor.pt`, `results/predicciones/C_ambos_mejor_*.csv` (17), las dos muestras anotadas de DETRAC (13 y 18), el zip de DETRAC |
| Escribe | `models/H_solo_rgb.pt`, `H_solo_rgb_mejor.pt`; `results/tables/historia_H_solo_rgb.csv`, `ablacion_rgb_*.csv`, `confusion_h_solo_rgb_*.csv`; `results/figures/confusion_ablacion_rgb/`; `data/annotations/eval_detrac_rgb_{397,300}.csv` |
| Dura | ~1 h (GPU T4), reanudable |

**Estado: corrido (2026-09-27).** Sin diferencia significativa contra C (sección
8.19 del estado).

---

## 20 — `20_galeria_por_color.ipynb` — **galería: 10 vehículos por color**

VeRi (10 vehículos distintos por color) y VCoR (15 clases originales, con su
mapeo o "descartada") con las etiquetas tal como vienen, más DETRAC anotado (13 y
18) de día y de noche. Lee directo de los zips, sin GPU ni extracción. Escribe
`results/figures/galeria_{veri,vcor,detrac_dia,detrac_noche}.png`.

**Estado: corrido (2026-10-05).**

---

## 21 — `21_taxonomia_cielab.ipynb` — **las etiquetas originales, medidas y a la vista**

Todas las etiquetas originales tal cual vienen: VeRi 10, VCoR 15 (lee VCoR
directo del zip, con `pink` y `purple`). Para cada una mide el color de la
carrocería (CIELAB, recorte central 40%, un punto por vehículo) y su etiqueta
más cercana dentro del dataset, con intervalo bootstrap. Arma una galería de 10
imágenes por etiqueta, con una muestra del color medido. No fusiona nada. Sin
GPU; lee de los zips.

| | |
|---|---|
| Escribe | `results/tables/clases_originales_lab_por_imagen.csv`, `clases_originales_centroides.csv`, `clases_originales_distancias_{veri,vcor}.csv`; `results/figures/clases_originales_{veri,vcor}.png` |

**Estado: corrido (2026-10-05).** La muestra de color medio no representa a los
autos (vidrios, cancelación de tonos), así que sus distancias no se usan. Las
clases se decidieron mirando la galería.

---

## `notebooks_v2/`: segunda línea, taxonomía v2

**Carpeta aparte.** Todo lo que escriben va a **`resultados2/`**, con las
subcarpetas `datos`, `features`, `modelos`, `predicciones`, `tablas` y `figuras`.
No tocan `results/`, `models/` ni `data/splits/`.

Se corren **en orden**. La taxonomía v2 tiene 12 clases. Es la de v1 con `golden`
renombrada a `beige`, más `pink` y `purple` de VCoR; `gold` sigue descartada.
Las imágenes de las 10 clases viejas son las mismas de v1.

| Notebook | GPU | Qué hace | Escribe en `resultados2/` |
|---|---|---|---|
| `01_taxonomia_v2` | no | Pasa el índice v1 a v2 y le agrega `pink` y `purple`, leídas del zip con hash MD5 y deduplicadas. Pasa a v2 las anotaciones de DETRAC (397 y 300). Arma una galería de 10 imágenes por clase v2 | `datos/indice_v2.csv`, `taxonomia_v2.yaml`, `detrac_{397,300}_v2.csv`; `figuras/galeria_v2_{veri,vcor}.png` |
| `02_red_propia_C2_H2` | T4, ~2 h | Re-entrena C (7 canales) y H (solo RGB) con 12 clases, con los hiperparámetros de `C_ambos_mejor.pt`. Es reanudable. Evalúa en VeRi `c014` y VCoR test, y compara contra v1 sobre las imágenes de las 10 clases viejas | `modelos/C2_7canales*.pt`, `H2_solo_rgb*.pt`; `tablas/red_propia_*.csv`; matrices; predicciones |
| `03_dinov2_clip_v2` | T4 (paso 1) | Paso 1: features de DINOv2 y CLIP. Reusa las de v1 por ruta, con chequeo de coseno, y suma las de DETRAC. Paso 2: cabezas lineal/MLP con barrido de lr, elegidas por validación, y comparación contra v1 | `features/`, `modelos/{dino,clip}_{lineal,mlp}_mejor.pt`, `tablas/cabezas_elegidas.csv`, `backbones_*.csv` |
| `04_evaluacion_detrac_v2` | no | Los 4 modelos v2 y sus 4 versiones v1 sobre los 397 y los 300 de DETRAC. **Pre-registro:** v2 contra v1 por modelo y muestra, McNemar p < 0,05/8. También día y noche, los modelos contra C2 y 24 matrices | `tablas/detrac_*.csv`, `figuras/confusion_detrac/`, `predicciones/detrac_*_predicciones.csv` |

| `05_video_color` | T4 | El 14 con un modelo a elegir (C/H, v1 o v2): video de color (`ID color`) y video de atención. **Sin probabilidad en las cajas**, por decisión de diseño (2026-10-05): una versión calibrada con DETRAC se armó y se descartó porque no le daba confianza | `videos/<video>_<modelo>/`: los dos mp4, `vehiculos.csv`, `detecciones.parquet`, `parametros.json` |

| `06_matrices_confusion_finales` | no | Las 24 matrices finales de los 4 modelos v2 (VeRi, VCoR, VeRi+VCoR y DETRAC 697 total/día/noche), más el resumen de accuracy, macro-F1 y F1 por clase. Lee las predicciones guardadas y verifica que reproduzcan las accuracies de 02–04 | `figuras/matrices_finales/`, `tablas/matriz_final_*.csv`, `matrices_finales_*.csv` |

| `07_imagenes_presentacion` | no | Junta el material visual de la presentación (`docs/presentacion.md`): frames de los videos del 05, una imagen por clase de VeRi y VCoR, un auto de VeRi en 4 cámaras, frames de DETRAC con cajas reales y de YOLO, los 7 canales de entrada, ejemplos de noche (red propia contra DINOv2), copia de las matrices del 06 y de las tablas, y una réplica de la herramienta de anotación para sacarle captura | `presentacion/` |

**Estado:** 01–07 corridos.

---

## Cómo reconstruir todo desde cero

1. Subir los zips a `Datasets/` en Drive.
2. Correr **01** → genera `configs/base.yaml`.
3. Correr **02** y **03** → generan los `*_labels.csv`.
4. Correr **04** → genera el índice y los folds.
5. Correr **05** → genera `src/data.py` y `src/color_cnn.py`.
6. Correr **09** → entrena y produce la tabla de transferencia y `models/C_ambos_mejor.pt`.
7. Correr **11** → detector medido y `detrac_umbral.json`.
8. Correr **12** → filtro de calidad y color sobre las cajas reales.
9. Correr **13** → anotación (a mano) y los números del sistema.
10. Correr **14** → el video anotado.

El 06, 07, 08 y 10 son opcionales: sus conclusiones ya están en los documentos.
El 15 es la línea de mejoras y va aparte.

---

## Registro de cambios

| Versión | Fecha | Cambio |
|---|---|---|
| 1.5 | 2026-10-05 | 20 y 21 corridos. Nueva carpeta `notebooks_v2/` (01–04) para la taxonomía v2 de 12 clases, con resultados en `resultados2/` |
| 1.4 | 2026-09-26 | 18 corrido (con su sección 6: A y B sobre DETRAC). Notebook 19 (ablación solo RGB) escrito |
| 1.3 | 2026-09-26 | 17 corrido. Notebook 18 (segunda anotación de DETRAC, sin taxis ni buses, con dos hipótesis pre-registradas) escrito |
| 1.2 | 2026-09-26 | 15 corrido (empate con C). Notebook 16 (CLIP + zero-shot) escrito. Notebook 17 (matrices de confusión de todos los modelos, DETRAC separado en día y noche) escrito |
| 1.1 | 2026-09-24 | Notebooks 10 a 15 (inventario de AI City, detección, recortes y color, anotación y evaluación, video, DINOv2). Orden de ejecución actualizado con la rama de video y la línea de mejoras |
| 1.0 | 2026-09-19 | Versión inicial |
