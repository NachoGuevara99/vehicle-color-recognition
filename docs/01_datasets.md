# Datasets del proyecto — selección, rol y uso

**Proyecto:** Conteo de vehículos y clasificación de color en intersección
**Versión:** 1.2
**Fecha:** 2026-09-19

Este documento fija **qué datasets se usan, para qué, en qué fase, y con qué
regla de partición**. Es el complemento de `00_definiciones_operativas.md`: ahí
se define *qué se mide*, acá *con qué datos*.

---

## Resumen: cinco datasets, cinco roles distintos

Ningún dataset cubre el proyecto entero. Cada uno aporta algo que a los otros
les falta, y la clave es no confundir los roles.

| Dataset | Rol | Fases | Estado |
|---|---|---|---|
| **VCoR** | **Diversidad de vehículos** para el clasificador de color, y uno de los dos dominios del estudio de transferencia | 1B, 4 | Descarga directa |
| **VeRi-776** | **Estudio de generalización del color entre cámaras** | 1B, 4, 6.8 | Requiere solicitud por mail |
| **AI City Challenge 2021 — Track 1** | Rama de video: las 4 cámaras del conteo | 1A, 2, 3, 5, 6, 7 | Requiere solicitud |
| **UA-DETRAC** | Auxiliar: cajas e IDs de ground truth para métricas de detector y tracker | 2, 3, 6.8.5 | Descarga directa |
| **MIO-TCD** | Reserva: recortes reales de cámara de tránsito | 4 (opcional), 5.6 | Descarga directa |
| *Video propio (celular)* | Opcional: cámara de dominio extremo | 1A, 6.8 | A producir |
| ~~BDD100K~~ | **Descartado** | — | — |

### La lógica de la selección, en tres frases

1. **VCoR entrena, VeRi generaliza.** VCoR tiene muchas imágenes etiquetadas por
   color pero **no tiene identificador de cámara**, así que sobre VCoR el estudio
   de generalización entre cámaras es literalmente imposible. VeRi tiene 20
   cámaras etiquetadas.
2. **AI City da diversidad de sensor, DETRAC da cajas.** Las 100 secuencias de
   DETRAC se filmaron con **una sola cámara física**, así que no sirven para
   estudiar el eje cromático; AI City son 20 instalaciones reales distintas. Pero
   AI City no tiene bounding boxes y DETRAC tiene 1,21 millones.
3. **MIO-TCD queda de reserva** porque VeRi hace lo mismo y además viene con las
   etiquetas de color ya puestas.

---

# 1. VCoR (Vehicle Color Recognition)

**Rol: aportar diversidad de vehículos al clasificador de color, y ser uno de los
dos dominios del estudio de transferencia.**

> Corrección respecto de la v1.0 de este documento: ahí decía "entrenamiento base
> del clasificador", redactado **antes de saber que VeRi tenía etiquetas de
> color**. VeRi tiene ~50.000 imágenes pero solo **775 vehículos distintos**;
> VCoR tiene 8.610 imágenes de 8.610 vehículos distintos. Para aprender qué es un
> auto rojo hacen falta **muchos autos rojos distintos**, no sesenta fotos del
> mismo. Ése es su aporte.

| Ítem | Valor |
|---|---|
| Contenido | Imágenes de vehículos etiquetadas por color |
| Clases | 15 (`beige`, `black`, `blue`, `brown`, `gold`, `green`, `grey`, `orange`, `pink`, `purple`, `red`, `silver`, `tan`, `white`, `yellow`) |
| Fuente | Kaggle, descarga directa sin formulario |
| Identificador de cámara | **No tiene** |

### Dónde se usa

| Fase | Uso |
|---|---|
| 1B.1–1B.4 | Descarga, análisis exploratorio, mapeo de clases, splits estratificados |
| 4.1 | Evaluación del baseline HSV no aprendido |
| 4.6 | Entrenamiento del clasificador CNN |
| 4.7 | Evaluación aislada: accuracy, macro-F1, matriz de confusión, top-2 |
| 4.9 | Grad-CAM sobre muestras de cada clase |
| 5.6 | Referencia para documentar la caída al pasar a recortes reales |

### Por qué aporta diversidad y no cámaras

Sus imágenes son fotos de web: una por vehículo, limpias y grandes. Eso le da
**diversidad de etiqueta** —miles de autos distintos— que es justo lo que a VeRi
le falta.

Pero no tienen metadato de origen, así que **no admite leave-one-camera-out**: no
hay instalaciones identificables. Por eso el estudio entre cámaras se hace sobre
VeRi y VCoR entra como el **segundo dominio** de la comparación.

Además está **curado y balanceado**, al revés que el parque real: blanco y negro
son de sus clases más chicas. Combinado con VeRi, los dos sesgos se compensan y el
desbalance por vehículos baja de 31× a 2,1×.

### Limitaciones a declarar

- Desbalance fuerte (blanco/negro/gris dominan) → macro-F1 obligatorio.
- Dominio distinto al de operación: fotos limpias vs. recortes de video chicos y
  borrosos. Es la brecha que la Fase 5.6 mide.
- Sin `camera_id` → **no admite leave-one-camera-out**.

---

# 2. VeRi-776

**Rol: el estudio de generalización del clasificador de color entre cámaras.
Es la pieza clave de todo el segundo eje del trabajo.**

| Ítem | Valor |
|---|---|
| Contenido | ~50.000 imágenes de **776 vehículos** capturados por **20 cámaras** |
| Cobertura | Área de 1,0 km², 24 horas, escena de vigilancia real sin restricciones |
| Anotaciones | ID de vehículo, **ID de cámara**, bounding boxes, tipo, **color**, marca, patente (caja y texto), timestamps, distancias entre cámaras vecinas |
| Multiplicidad | Cada vehículo aparece en **2 a 18 cámaras**, con distinto punto de vista, iluminación, resolución y oclusión |
| Acceso | Solo investigación no comercial. Hay que enviar nombre y afiliación por mail al contacto del proyecto |
| Cita obligatoria | Liu et al., trabajos de VeRi / PROVID |

### Por qué es la pieza clave

Tres capacidades que ningún otro dataset del proyecto tiene:

**a) Leave-one-camera-out real, con 20 cámaras.** La Fase 0.5.1 exige que los
splits se hagan por cámara. Sobre VCoR eso no se puede hacer. Sobre VeRi sí, y
además se puede **rotar** cuál cámara queda afuera y reportar media y
dispersión, que es exactamente lo que pide la advertencia estadística de la Fase
6.8.7. Sin VeRi, esa advertencia solo se podía declarar como limitación; con
VeRi se resuelve.

**b) El mismo vehículo visto por varias cámaras.** Esto habilita una medición
que no depende de ningún modelo: tomar un vehículo de color conocido y medir
**cuánto cambia su color aparente al cambiar de cámara**. Es la cuantificación
directa del problema central del trabajo — *en clasificación de color, el eje que
varía entre cámaras es el eje que define la etiqueta*.

**c) Validación limpia de la normalización de color.** La pregunta "¿gray-world
acerca los recortes del mismo vehículo entre cámaras?" se responde midiendo
dispersión intra-vehículo inter-cámara, con y sin normalización. Es una
validación de la técnica **independiente del clasificador**, lo cual es un
argumento mucho más fuerte que una diferencia de accuracy.

### Dónde se usa

| Fase | Uso |
|---|---|
| 1B | Descarga, verificación de la taxonomía de color, construcción de los splits por cámara |
| 4.3 | Validación directa de la normalización de color (dispersión intra-vehículo inter-cámara) |
| 4.4 | Calibración de la magnitud del jitter de temperatura de color, usando la variación real medida entre cámaras en vez de un valor inventado |
| 4.6–4.7 | Entrenamiento y evaluación con protocolo leave-one-camera-out |
| 4.9.3 | Grad-CAM: comparación de mapas entre cámara vista y cámara no vista |
| 5.6 | Dominio real de vigilancia: referencia de la caída respecto de VCoR |
| 6.8.4 | **Tabla de resultados principal del estudio de generalización** |
| 6.8.5 | Análisis de causas: qué clases de color se degradan más |
| 6.8.7 | Media y dispersión entre folds rotativos |

### Limitaciones y trampas

- **Son 776 vehículos, no 50.000 muestras independientes.** Las imágenes están
  fuertemente correlacionadas. La diversidad efectiva de etiquetas es del orden
  de los cientos, no de las decenas de miles.
- **Superposición de identidades: es del 100%, y se acepta.** Todo vehículo de
  cualquier cámara aparece también en otra — VeRi es un dataset de
  re-identificación, construido para eso. Una regla del tipo "excluir del
  entrenamiento los vehículos de la cámara reservada" **eliminaría el 100% de los
  datos de entrenamiento**: se planteó en la v1.1 de este documento y se **retiró**
  en la v1.3 de las definiciones operativas. La solución no es eliminar la
  superposición sino **no depender de ella**: el número principal de
  generalización sale del test de VCoR, donde no hay ningún vehículo compartido.
  Ver `00_definiciones_operativas.md` sección 0.5.6.
- **20 cámaras en 1 km² de una sola ciudad**, probablemente de un mismo sistema
  de vigilancia. La diversidad de sensor es real pero menor que la de un conjunto
  de instalaciones independientes.
- **Verificado (2026-09-16): no distingue `silver` de `gray`.** Sus 10 clases de
  color son `yellow`, `orange`, `green`, `gray`, `red`, `blue`, `white`,
  `golden`, `brown`, `black`. Los vehículos plata existen pero están repartidos
  entre `gray` y `white`, probablemente de forma inconsistente, así que las
  etiquetas acromáticas están **contaminadas**: es una fuente de ruido en el
  ground truth del estudio y se declara en la Fase 8.2.
  **Estas 10 clases son ahora la taxonomía de color de todo el proyecto**
  (ver `00_definiciones_operativas.md` 0.3.2–0.3.3): el espacio de etiquetas lo
  fija el dataset que sostiene el estudio de generalización, no al revés.

---

# 2.bis Lo que se midió sobre estos dos datasets (2026-09-19)

Resultados del notebook 07, ya incorporados a las decisiones. Están acá porque
son **datos sobre los datasets**, no sobre el modelo.

### La brecha de dominio entre VeRi y VCoR

| Medición | Valor |
|---|---|
| Croma de VCoR respecto de VeRi | **2,05× a 2,44×**, estable en todas las fracciones de recorte |
| Desplazamiento mediano de una clase entre datasets | **19,3** unidades CIELAB |
| Distancia mediana entre clases vecinas | **14,5** unidades CIELAB |

**Cambiar de dominio mueve un vehículo más de lo que lo movería cambiarle el
color.** Es el argumento central del trabajo, medido antes de entrenar.

Referencia perceptual: en CIELAB, 2,3 es el umbral apenas perceptible para un ojo
humano y ~10 es claramente otro color.

### El recorte central

El croma **sube** al achicar el recorte: el centro es carrocería, el borde es
fondo, asfalto y sombra.

| Recorte | VCoR | VeRi |
|---|---|---|
| 40% | 22,02 | 9,02 |
| 60% | 18,99 | 8,65 |
| 80% | 15,97 | 7,78 |
| 100% | 13,46 | 6,56 |

Adelanta la Fase 5.1 del plan: recortar el centro daría ~37% más señal de color
que usar la imagen completa. Queda como hiperparámetro a evaluar.

### Coherencia de las fusiones de clases

Medido en CIELAB, **dentro de cada dataset** (mezclarlos hace que la brecha de
croma domine la dispersión):

| Par | Distancia | Lectura |
|---|---|---|
| `beige` ↔ `tan` | **0,8** | Bajo el umbral de percepción: **son el mismo color** |
| `gold` ↔ `beige` | 17,7 | Más que `white` ↔ `gray` (13,0) |
| `grey` ↔ `silver` | 13,0 | Igual que `white` ↔ `gray` |

De acá salió el descarte de `gold` (definiciones v1.4) y la cuantificación de la
fusión `gray`, que se mantiene porque VeRi no distingue plata.

---

# 3. AI City Challenge 2021 — Track 1

**Rol: la rama de video. Aporta las cuatro cámaras del estudio de conteo.**

| Ítem | Valor |
|---|---|
| Tarea original | Conteo multiclase de vehículos por movimiento (*Multi-Class Multi-Movement Vehicle Counting*) |
| Contenido | 31 clips, ~9 horas, **20 vistas de cámara únicas** |
| Resolución | 960p o mejor |
| Frecuencia | **Mayormente 10 fps** (requisito del challenge: algoritmos online sobre hardware de borde) |
| Ground truth | **Conteos solamente** (no hay bounding boxes), creados manualmente y validados de forma cruzada por múltiples anotadores |
| Documentación | Cada vista trae un documento con la región de interés (ROI) y los movimientos de interés (MOI), redactado para que distintos anotadores humanos produzcan el mismo conteo |
| Estructura | Dataset A (~5 h) público con instrucciones y etiquetas; Dataset B reservado para la evaluación final del challenge |
| Extra | Varias cámaras aportan múltiples clips con **distinta iluminación y clima** |
| Acceso | Requiere solicitud / acuerdo de uso de datos |

### Por qué es la elección para el video

- **Veinte instalaciones de tránsito reales distintas** → sensores distintos,
  balances de blancos distintos. Es lo único que aporta diversidad cromática
  genuina en la rama de video, cosa que DETRAC no puede dar.
- **La tarea del benchmark es la tarea del proyecto.** No hay que adaptar un
  dataset de detección a un problema de conteo.
- **El ground truth de conteo ya existe.** La Fase 6.8.1 identifica la anotación
  manual como el costo real del estudio y el factor que limita cuántas cámaras
  se pueden incluir. Si el ground truth publicado cubre lo necesario, ese cuello
  de botella se alivia mucho.
- **Los documentos de ROI y MOI son una referencia externa validada** para las
  definiciones de la Fase 0.1. Permiten escribir en el informe que el protocolo
  de conteo sigue el de un benchmark establecido, en lugar de ser una convención
  propia. Conviene leerlos aunque no se use el dataset.
- **Los clips múltiples por cámara** habilitan descomponer el desplazamiento de
  dominio en dos ejes separados: *misma cámara, distintas condiciones* frente a
  *cámaras distintas*. Eso es más fino que reportar una sola degradación.

### Dónde se usa

| Fase | Uso |
|---|---|
| 1A.3–1A.5 | Selección de las 4 vistas, metadatos, partición por cámara |
| 2 | Baseline del detector sobre el clip de desarrollo, ROI, umbrales |
| 3 | Tracking, lógica de conteo, homografía y velocidad |
| 5 | Integración: recortes de vehículos para el clasificador de color |
| 6.1–6.7 | Ground truth, métricas de conteo, ablaciones |
| 6.8 | Degradación del conteo en la cámara no vista |
| 7 | Análisis temporal y cinemático |

### Riesgos, en orden de gravedad

**1. Los 10 fps son el riesgo técnico principal del proyecto.** A 10 fps, un
vehículo a 50 km/h se desplaza unos **1,4 metros entre frames consecutivos**.
ByteTrack asocia detecciones principalmente por solapamiento de cajas, y con
desplazamientos así el IoU entre dos detecciones del mismo vehículo puede ser
cercano a cero: la asociación falla, los tracks se fragmentan, y cada
fragmentación infla el conteo.

Mitigaciones previstas:

- Preferir, al seleccionar vistas, los clips de **mayor frecuencia** (la
  descripción dice "mayormente 10 fps", lo que implica que hay otros).
- **BoT-SORT en lugar de ByteTrack** (Fase 3.1): incorpora apariencia, que no
  depende del solapamiento. Deja de ser una alternativa opcional y pasa a ser
  probablemente necesaria.
- Aumentar buffer de track y umbral de asociación (Fase 3.2), aceptando más
  tracks fantasma.
- El filtro de plausibilidad física de la Fase 3.12 gana valor real.
- Efecto colateral positivo: la ablación *tracker A vs. tracker B* de la Fase
  6.7 pasa a tener contenido sustantivo en vez de ser un trámite.

Nota: la histéresis de tres zonas de la Fase 0.1.3 **no** se ve afectada. Un
vehículo que atraviesa la banda muerta completa en un solo frame igual
transiciona de `LADO_NEG` a `LADO_POS` y se cuenta una vez.

**2. No hay bounding boxes.** No aporta mAP del detector, ni IDF1 del tracker, ni
las cajas de ground truth que necesita la descomposición de la Fase 6.8.5. Para
eso está DETRAC.

**3. El conteo del ground truth es por movimiento, no por línea.** Su protocolo
cuenta giros e itinerarios, determinados por región de entrada y de salida; la
Fase 0.1 definió una única línea con cruce por cambio de signo y dos sentidos.
No son equivalentes.

**Resolución adoptada:** al seleccionar las vistas, **priorizar aquellas cuya
estructura de movimientos sea simple** —un tramo de vía, o una intersección
donde el movimiento dominante es "directo"— de modo que una línea sea
equivalente a un movimiento y el conteo propio y el del ground truth midan lo
mismo. Este criterio se aplica leyendo los documentos de MOI **antes** de elegir
las cámaras.

**4. Clima y noche incluidos.** Filtrar a diurno estable por el criterio 1A.1.
Los clips nocturnos y con lluvia se guardan igual: son material gratuito para la
galería de fallos de la Fase 8.1.

**5. La métrica de eficiencia del challenge (Jetson, ejecución online) es
irrelevante** para este trabajo y se ignora. Sirve solo como referencia externa
para la ablación *tamaño de modelo vs. FPS vs. error* de la Fase 6.7.

---

# 4. UA-DETRAC

**Rol: auxiliar. No aporta cámaras al estudio; aporta el ground truth de
detección y tracking que ningún otro dataset del proyecto tiene.**

| Ítem | Valor |
|---|---|
| Contenido | 100 secuencias, más de 140.000 frames anotados |
| Anotaciones | **1,21 millones de bounding boxes**, **8.250 vehículos con ID de track**, atributos de iluminación, tipo de vehículo, **oclusión** y **ratio de truncamiento** |
| Ubicaciones | **24 ubicaciones** distintas (Beijing y Tianjin) |
| Cámara | **Una sola: Canon EOS 550D** |
| Formato | Secuencias de imágenes JPEG, 960×540, 25 fps — **no es video** |
| Split original | 60 secuencias de entrenamiento, 40 de test (fácil / medio / difícil) |
| Acceso | Descarga directa (Google Drive) |

### Por qué es auxiliar y no principal

**Porque las 100 secuencias se filmaron con un único cuerpo de cámara.** El eje
que la Fase 1A.3 marca como **crítico** —balance de blancos y respuesta
cromática del sensor— prácticamente no varía. Hay diversidad de ángulo, altura,
iluminación y densidad, pero no de sensor. Usarlo como fuente de las cuatro
cámaras del estudio dejaría a la ablación de normalización de color de la Fase
6.7 sin nada que corregir, y esa ablación es una contribución central declarada
del trabajo.

Además es una DSLR sobre trípode, no una cámara de vigilancia instalada: mejor
óptica y menos artefactos que el escenario de operación real.

### Para qué sí se usa — y vale mucho

| Fase | Uso | Qué cambia |
|---|---|---|
| 2 | **mAP del detector** contra ground truth real | Sin esto, la única medición del detector sería el error de conteo, que mezcla detección con tracking y con lógica |
| 3.3–3.4 | **IDF1 y cambios de identidad** del tracker contra IDs anotados | Reemplaza el procedimiento manual de "seguir 10 vehículos a ojo" por una métrica sobre cientos de vehículos |
| 6.6 | Descomposición del error cruzada contra los **atributos de oclusión y truncamiento** anotados | Permite demostrar estadísticamente que los falsos negativos se concentran en vehículos ocluidos, en vez de afirmarlo |
| 6.8.5 | Evaluación del clasificador de color sobre **cajas de ground truth** en lugar de detecciones automáticas | Es el mecanismo que separa la degradación del detector de la del clasificador. Con DETRAC sale gratis |
| 6.8.2 | Habilita el nivel **ambicioso** (fine-tuning del detector) | Lo que lo hacía inviable era la anotación de cajas, no el cómputo |

### Trampas

- **Hay varias secuencias por ubicación** (100 secuencias, 24 ubicaciones). La
  unidad de partición es la **ubicación**, no la secuencia. Mandar dos secuencias
  de la misma esquina a splits distintos es exactamente la fuga que prohíbe la
  Fase 0.5.1.
- **Es secuencia de imágenes, no video.** Hay que reensamblar a `.mp4`. El JPEG
  ya está aplicado, así que hay que codificar con calidad alta (CRF bajo) para no
  sumar una segunda generación de artefactos, y anotarlo en los metadatos.
- Incluye secuencias nocturnas y con lluvia; filtrar con el atributo de
  iluminación.
- Taxonomía `car` / `bus` / `van` / `others`, **sin clase de moto**.
- Tráfico de Beijing y Tianjin: parque automotor distinto al local.

---

# 5. MIO-TCD (Miovision Traffic Camera Dataset)

**Rol: reserva. Cubierto por VeRi, se mantiene documentado por si hace falta.**

| Ítem | Valor |
|---|---|
| Contenido | 786.702 imágenes: 648.959 de clasificación (recortes) + 137.743 de localización |
| Clases | 11: `articulated truck`, `bicycle`, `bus`, `car`, `motorcycle`, `non-motorized vehicle`, `pedestrian`, `pickup truck`, `single unit truck`, `work van`, `background` |
| Origen | Miles de cámaras de tránsito de Canadá y Estados Unidos, a distintas horas del día y épocas del año |
| Etiquetas de color | **No tiene** |
| Licencia | Creative Commons Attribution-NonCommercial-ShareAlike 4.0. Cita obligatoria de Luo et al., IEEE TIP 2018 |

### Qué aportaría

Son recortes de cámara de tránsito reales, ya cortados, de miles de
instalaciones distintas. Eso es exactamente el dominio de operación del sistema
—recortes chicos, comprimidos, desde arriba— y por lo tanto el material ideal
para la extensión opcional de la Fase 5.6 (etiquetar algunos cientos de recortes
del dominio real y hacer un fine-tuning corto). Y al venir de miles de cámaras,
introduce diversidad de sensor **en el entrenamiento**, que es justamente lo que
ataca la degradación en la cámara no vista.

Es además el único de los cinco con clases de **moto** y **bicicleta**.

### Por qué queda en reserva

**Porque no tiene etiquetas de color y VeRi sí.** Usar MIO-TCD exigiría etiquetar
manualmente unos cientos de recortes (un par de horas), y VeRi entrega lo mismo
—recortes de vigilancia real, multi-cámara— con el color ya anotado y con el
identificador de cámara que MIO-TCD no expone de forma utilizable.

**Se activa si:** la solicitud de acceso a VeRi no se concreta, o si al
verificarlo resulta que su taxonomía de color no sirve (por ejemplo, si no
distingue plata de gris).

También hay una versión reducida en Kaggle (~50.000 imágenes de clasificación).
Para etiquetar unos cientos de recortes alcanza igual.

---

# 6. Video propio (opcional)

**Rol: cámara de desplazamiento de dominio extremo.**

Celular apoyado en una ventana o balcón, 20–30 minutos de una calle, ángulo
picado, diurno. No requiere permisos y no involucra rostros.

**Qué aporta que ningún dataset puede dar:**

- Sensor, país y parque automotor completamente distintos → la brecha de dominio
  más grande posible, sobre el eje que importa.
- Es la **única cámara donde se pueden medir distancias reales con cinta
  métrica**, que es la mejor fuente posible para los puntos de referencia de la
  homografía (Fase 3.9).
- Habilita una sección de "evaluación en dominio real" con mucho valor por muy
  poco costo.

**Costo:** su ground truth de conteo hay que anotarlo a mano, completo.

**Decisión:** opcional, y se decide después de ver si el ground truth publicado
de AI City alcanza. Si sobra presupuesto de anotación, se agrega como cámara no
vista adicional, dando **dos niveles de desplazamiento de dominio** en lugar de
uno: *AI City → AI City* (cambia ángulo e iluminación, no el sensor) y
*AI City → celular* (cambia todo). Dos puntos permiten **atribuir** cuánto de la
caída es geometría y cuánto es cromática, que es lo que pide la Fase 6.8.5.

---

# 7. Reglas de partición, por dataset

Las reglas de la Fase 0.5 se instancian distinto en cada dataset. Esta tabla es
la que hay que consultar antes de escribir cualquier `train_test_split`.

| Dataset | Unidad de partición | Regla | Qué pasa si se ignora |
|---|---|---|---|
| **VCoR** | Imagen | Split estratificado por clase final, 70/15/15, semilla 42, control de duplicados por hash | Fuga por imágenes duplicadas con nombres distintos |
| **VeRi-776** | **Cámara** | Leave-one-camera-out con 5 folds rotativos. La superposición de identidades es del 100% y se acepta (ver sección 2) | Nada: el número principal de generalización sale del test de VCoR |
| **AI City Track 1** | **Vista de cámara** | Cámaras de desarrollo vs. cámara reservada. Dentro de desarrollo, clips distintos para `dev` y `eval` | Fuga de fondo: el modelo memoriza la escena |
| **UA-DETRAC** | **Ubicación**, no secuencia | Agrupar las 100 secuencias en sus 24 ubicaciones y particionar por ubicación | Dos secuencias de la misma esquina en splits distintos = misma escena en train y test |
| **MIO-TCD** | Recorte | Estratificado; sin identificador de cámara utilizable | — |

**La regla general, que ninguna de estas instancias contradice:** la unidad de
partición es **la instalación física** (cámara o ubicación), nunca el frame ni la
imagen individual, salvo en datasets que no tienen instalaciones identificables
(VCoR, MIO-TCD) — y esos, por eso mismo, **no pueden sostener un estudio de
generalización entre cámaras**.

---

# 8. Descartado: BDD100K

El plan maestro lo lista entre las fuentes posibles. **Queda descartado.**

**Motivo:** es material de cámara embarcada en vehículos en movimiento. Una
cámara que se mueve invalida simultáneamente la línea de conteo, la región de
interés y la homografía. El criterio 1A.1 exige cámara fija y verificación de
estabilidad; BDD100K falla por construcción, no por calidad.

---

# 9. Impacto sobre el documento de definiciones

La elección de datasets fuerza dos cambios en
`00_definiciones_operativas.md`, incorporados en su versión 1.1:

**a) Taxonomía de vehículos (sección 0.2).** Ninguno de los datasets con ground
truth de conteo tiene clase de moto: DETRAC usa `car`/`bus`/`van`/`others` y AI
City usa vehículos de cuatro ruedas y camiones de carga. La categoría `moto` del
sistema no se puede validar contra ground truth en la rama de conteo. Ver la
nueva sección 0.2.4 con los mapeos por dataset.

**b) Taxonomía de color (sección 0.3).** **La taxonomía del proyecto son las 10
clases de VeRi-776**, y VCoR se mapea a ellas. VeRi es el único dataset que
sostiene el estudio de generalización, así que fija el espacio de etiquetas.
Consecuencia: desaparece la clase `silver` (VCoR `silver` → `gray`), `golden` y
`brown` quedan separadas en lugar de fusionadas en `beige_marron`, `orange` se
mantiene separada, y `pink` y `purple` se descartan. Se pierde la frontera de
tres vías blanco/plata/gris; se conserva la de dos vías blanco ↔ gris, que es la
que se desplaza con el balance de blancos. Congelado en la v1.2 del documento de
definiciones.

---

# 10. Estado de los accesos

Los dos datasets que requieren trámite eran los que estaban en el camino
crítico. **Ambos están resueltos**: ya no hay ninguna dependencia externa con
demora que el proyecto no controle.

> **Pendiente de verificar en el inventario de AI City**, antes de darlo por
> cerrado: cuántas vistas de cámara únicas hay realmente, los fps y la
> resolución clip por clip, y cuáles traen el documento de ROI/MOI y los
> conteos de ground truth. En el Dataset B del challenge el ground truth
> normalmente **no** es público: si así fuera, el conjunto reservado del
> estudio tiene que salir de vistas del Dataset A.

| Dataset | Trámite | Estado | Bloquea |
|---|---|---|---|
| **VeRi-776** | **Resuelto**: descargado desde la copia de Kaggle (`abhyudaya12/veri-vehicle-re-identification-dataset`). Es una redistribución de terceros; igual corresponde citar los papers originales | ☑ Hecho | — |
| **AI City 2021 Track 1** | Solicitud / acuerdo de uso de datos | ☑ **Hecho (2026-09-19)**. Un solo zip, `Datasets/AICity21_Track1_Vehicle_Counting.zip` (5,4 GB). Qué trae adentro (¿A y B?) lo dice el inventario (notebook 10) | — |
| VCoR | Descarga directa | ☑ Hecho. En uso desde el notebook 03 | — |
| UA-DETRAC | Descarga directa | ☐ Pendiente | — |
| MIO-TCD | Descarga directa | No requerido aún | — |

**Trucos de descarga para Colab gratuito:**

- DETRAC y AI City se distribuyen como archivos grandes en Google Drive.
  Agregarlos al Drive propio con "Añadir acceso directo" y **descomprimir desde
  Colab**, sin bajarlos a la PC. Drive a Drive es rápido y no consume disco local
  ni conexión.
- No descargar datasets completos cuando alcanza con un subconjunto (Anexo B del
  plan).
- Todo va a Drive, nunca al disco de sesión.

---

# 11. Citas y licencias

Cada dataset exige atribución. Van todas al informe.

| Dataset | Condición |
|---|---|
| VCoR | Atribución a los autores del dataset en Kaggle |
| VeRi-776 | **Solo investigación no comercial.** Cita de los trabajos de VeRi / PROVID (Liu et al.) |
| AI City 2021 Track 1 | Acuerdo de uso de datos del challenge; cita del paper del 5th AI City Challenge (Naphade et al., CVPRW 2021) |
| UA-DETRAC | Cita de Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking*, CVIU 2020 |
| MIO-TCD | **CC BY-NC-SA 4.0**: no comercial, atribución, misma licencia. Cita de Luo et al., IEEE TIP 2018 |

Nota sobre el alcance: todas las licencias involucradas permiten uso académico
no comercial, que es el de este trabajo. Ninguna permitiría un despliegue
comercial, y eso conviene mencionarlo en la sección de limitaciones (Fase 8.2).

---

# Registro de cambios

| Versión | Fecha | Cambio |
|---|---|---|
| 1.0 | 2026-09-16 | Versión inicial. Selección de los cinco datasets, asignación de roles, reglas de partición y estado de accesos |
| 1.2 | 2026-09-19 | Nueva sección 2.bis con lo medido sobre los datasets: brecha de dominio (2,05–2,44× de croma; 19,3 CIELAB de desplazamiento contra 14,5 entre clases vecinas), efecto del recorte, y coherencia de las fusiones. Rol de VCoR corregido en el resumen |
| 1.1 | 2026-09-16 | VeRi-776 descargado. Verificada su taxonomía de color: 10 clases, **sin `silver`**. Esas 10 clases pasan a ser la taxonomía de todo el proyecto |
