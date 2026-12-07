# Plan de fases — Conteo de vehículos y clasificación de color en intersección

**Proyecto final — Aprendizaje Profundo aplicado a Visión Artificial**

---

## Alcance del proyecto

Sistema de visión que, sobre video de una intersección, detecta vehículos, los sigue en el tiempo, los cuenta por dirección de circulación, clasifica el color de cada uno mediante un modelo entrenado, y produce estadísticas de flujo temporal.

**Segundo eje del trabajo: estudio de generalización cruzada entre cámaras.** El sistema se desarrolla sobre un conjunto de cámaras y se evalúa sobre una cámara nunca vista, para cuantificar cuánto se degrada y por qué. Esto eleva el trabajo de "sistema implementado" a "sistema implementado y caracterizado", y es lo que lo distingue de un trabajo práctico.

**Dos extensiones incorporadas**, elegidas por su relación entre costo y valor:

- **Calibración homográfica** (Fase 3, hitos 3.8–3.12; análisis en Fase 7.2). Convierte píxeles en metros y habilita velocidades, densidades y la validación del sistema contra teoría de tráfico consolidada.
- **Grad-CAM sobre el clasificador de color** (Fase 4.9; aplicación en Fase 6.8.5). Permite *explicar* la degradación entre cámaras en lugar de solo constatarla.

**Fuera de alcance (decisión explícita, justificada en Fase 8):** detección de cruce con luz roja, identificación de patentes, clasificación de marca/modelo, detección de eventos anómalos (contramano, giro prohibido) y re-identificación entre cámaras. Las dos primeras exclusiones de esta lista y la de eventos anómalos comparten la misma causa: son eventos demasiado raros para evaluarse estadísticamente con el volumen de video disponible.

## Distinción fundamental: lo aprendido y lo calibrado

El sistema tiene dos tipos de componentes, y solo uno de ellos puede generalizar:

| Componente | Naturaleza | ¿Transfiere a cámara nueva? |
|---|---|---|
| Detector | Aprendido | Sí, con degradación |
| Clasificador de color | Aprendido | Sí, con degradación mayor |
| Línea de conteo, ROI, umbrales de tamaño | **Calibrado** | **No. Requiere reconfiguración manual** |
| Homografía píxel → metro | **Calibrado** | **No. Requiere 4 puntos de referencia por cámara** |

Esta distinción no es una limitación del trabajo: es una de sus conclusiones. El informe debe poder afirmar algo del tipo *"los modelos transfieren con una degradación de X%, pero desplegar en una cámara nueva requiere N minutos de calibración geométrica manual"*. Eso es una conclusión de ingeniería legítima.

## Estructura del trabajo

El proyecto tiene **dos ramas independientes** que convergen recién en la Fase 5:

```
Fase 0 (definiciones)
        |
        +-- RAMA VIDEO ---> Fase 1A --> Fase 2 --> Fase 3 --+
        |                                                    |
        +-- RAMA COLOR ---> Fase 1B --------> Fase 4 -------+
                                                             |
                                                             v
                                          Fase 5 (integración)
                                                             |
                                                             v
                                          Fase 6 (evaluación)
                                            |            |
                                            |            +--> 6.8 generalización
                                            |                 entre cámaras
                                            v
                                   Fase 7 (análisis) --> Fase 8 (informe)
```

Consecuencias prácticas de esta estructura:

- Si una rama se traba, se avanza en la otra.
- Si la integración falla, los dos componentes se presentan evaluados por separado y el trabajo sigue siendo defendible.
- La Fase 4 puede arrancar apenas termina la Fase 1B, sin esperar a que el video funcione.

**Regla transversal:** cada fase termina en un artefacto verificable — un número, una tabla, un video anotado o una imagen. "Escribí el código" no es criterio de finalización.

---

# FASE 0 — Definiciones operativas

**Objetivo:** dejar cerrado, por escrito y antes de programar, qué se mide exactamente y cómo se sabrá si funciona. Es la fase que se suele saltear y la que después imposibilita evaluar el sistema.

**Sin código.**

## 0.1 Definir el evento de conteo

Hay que decidir y documentar:

- **Geometría de conteo:** línea virtual o polígono de región. Una línea es más simple y suficiente.
- **Punto de referencia del bounding box:** se recomienda el **punto medio del borde inferior** en lugar del centroide. Aproxima el punto de contacto del vehículo con el pavimento, y por lo tanto es mucho menos sensible a la altura del vehículo (un colectivo y un auto cruzan la línea "en el mismo lugar").
- **Condición de cruce:** cambio de signo de la distancia con signo del punto de referencia a la línea, entre el frame *t-1* y el frame *t*.
- **Direccionalidad:** el signo del cruce determina el sentido. Definir qué sentido es cuál.
- **Anti-doble-conteo:** cada ID de track se cuenta una sola vez (conjunto de IDs ya contados).
- **Ubicación de la línea:** en una intersección los vehículos **se detienen**. Si la línea cae en la zona de frenado, el jitter del bounding box hace que el punto de referencia oscile alrededor de la línea y genere conteos múltiples. Hay que ubicar la línea lejos de la zona de detención, y/o exigir un desplazamiento mínimo (histéresis) para validar el cruce.

## 0.2 Definir la taxonomía de vehículos

- Qué clases del detector se usan (típicamente `car`, `motorcycle`, `bus`, `truck` en COCO).
- Si se reportan agrupadas o por separado.
- Qué se hace con bicicletas, peatones y vehículos estacionados.

## 0.3 Definir la taxonomía de color

- VCoR trae 15 clases. Decidir el mapeo a un conjunto reducido (típicamente 8–9) y **congelarlo**. Cambiar la taxonomía a mitad del proyecto invalida todos los resultados previos.
- Criterio para el colapso: fusionar o descartar clases con muy pocas muestras (beige/dorado/marrón suelen ser las críticas).
- **Decisión importante:** conviene **mantener separadas** blanco, plata y gris, aunque sea la frontera más difícil. Es justamente donde el trabajo tiene algo interesante que mostrar; fusionarlas esconde el resultado más informativo.

## 0.4 Definir las métricas

| Componente | Métrica |
|---|---|
| Conteo | Error absoluto, error porcentual, desagregado por dirección |
| Conteo (fino) | Falsos positivos y falsos negativos por separado, no solo el total |
| Color (aislado) | Accuracy global, **macro-F1** (obligatorio por el desbalance), matriz de confusión |
| Color (en sistema) | Accuracy condicionada a vehículos correctamente contados |
| Velocidad | Error absoluto en km/h contra ground truth manual sobre una muestra de vehículos |
| Rendimiento | FPS y tiempo de inferencia por frame |

Nota sobre el conteo: comparar solamente los totales es engañoso, porque un falso positivo y un falso negativo se cancelan entre sí y el total parece perfecto. La métrica tiene que hacer correspondencia evento a evento.

## 0.5 Definir el protocolo de datos

- Separar **clip de desarrollo** (donde se calibran línea, umbrales y parámetros) de **clip de evaluación**.
- El clip de evaluación se congela y no se mira hasta la Fase 6. Si se ajustan parámetros mirando el clip de evaluación, los resultados finales no significan nada.

### 0.5.1 Regla crítica: los splits se hacen POR CÁMARA, nunca por frame

Este es el error metodológico que invalida por completo un estudio de generalización, y es fácil de cometer sin darse cuenta.

Si se juntan todos los frames de todas las cámaras y se hace una partición aleatoria, frames de la **misma cámara y la misma secuencia** caen simultáneamente en entrenamiento y en test. Con una cámara fija, dos frames separados por medio segundo son prácticamente idénticos: el modelo memoriza el fondo y devuelve una métrica altísima que no mide absolutamente nada.

El protocolo correcto es **leave-one-camera-out**: se entrena con las cámaras A, B y C, y se evalúa sobre D, que el modelo nunca vio. Si el tiempo lo permite, se rota cuál cámara queda afuera y se reporta media y dispersión entre folds.

Definir y documentar en esta fase:

- Identificador de cámara para cada clip y cada recorte derivado.
- Qué cámaras forman el conjunto de desarrollo y cuál queda reservada como cámara no vista.
- La cámara reservada **no se mira** hasta la Fase 6 — ni para ajustar umbrales, ni para elegir hiperparámetros, ni para calibrar la línea de conteo (la calibración geométrica de esa cámara se hace en Fase 6, y el tiempo que lleva se cronometra, porque es un resultado en sí mismo).

**Entregable de la fase:** documento de definiciones.

**Criterio de finalización:** ante cualquier situación del video ("este auto frenó sobre la línea", "esta camioneta está medio tapada") se puede responder sin dudar si se cuenta o no, consultando el documento.

---

# FASE 1 — Adquisición y curado de datos

**Objetivo:** tener todos los datos en disco, inspeccionados y particionados, antes de escribir una sola línea de modelo.

## RAMA A — Video

### 1A.1 Criterios de selección del clip

- **Cámara fija.** Una cámara que se mueve o hace zoom (PTZ) invalida la línea de conteo. Verificar estabilidad antes de aceptar un clip.
- Ángulo picado o cenital, de modo que los vehículos se solapen poco entre sí.
- Resolución suficiente para que un vehículo lejano siga siendo reconocible.
- Iluminación diurna estable (evitar amanecer/atardecer/nocturno en una primera versión).
- Densidad de tráfico media: congestión total hace el tracking inviable.

### 1A.2 Fuentes

- Datasets públicos de tráfico (UA-DETRAC, AI City Challenge, BDD100K). **No descargar el dataset completo**: con unas pocas secuencias alcanza y el resto solo consume disco y tiempo.
- Cámaras de tráfico públicas.
- **Video propio**: celular apoyado en una ventana o balcón filmando una calle durante 20–30 minutos. No requiere permisos, no involucra rostros, y aporta una sección de "evaluación en dominio real" de mucho valor por muy poco costo.

### 1A.3 Selección del conjunto de cámaras

El estudio de generalización necesita **al menos 3 cámaras distintas** (con 2 no hay estudio; con más de 4, el costo de anotación se vuelve inmanejable en el tiempo disponible).

Criterio de selección del conjunto: que las cámaras difieran en los ejes que provocan el desplazamiento de dominio, para que el estudio tenga algo que mostrar.

| Eje de variación | Por qué importa |
|---|---|
| Ángulo y altura de montaje | Cambia la escala aparente y el grado de oclusión mutua |
| Resolución y compresión | Artefactos de codificación que el modelo puede haber memorizado |
| **Balance de blancos y respuesta cromática del sensor** | **Eje crítico para el clasificador de color** |
| Iluminación, hora del día, clima | Sombras, contraste, saturación |
| Distancia focal y distorsión de lente | Deformación geométrica de los vehículos |

El eje en negrita merece atención especial: en el problema de clasificación de color, **el eje que varía entre cámaras es exactamente el eje que define la etiqueta**. Un vehículo plata bajo una cámara con balance de blancos cálido se ve beige. Por eso el detector tolera bastante bien el cambio de cámara y el clasificador de color mucho menos.

### 1A.4 Extracción de metadatos

Registrar por clip: identificador de cámara, FPS, resolución, duración, condiciones de iluminación, densidad aproximada, ángulo aproximado. Esta tabla va al informe y es la que justifica que las cámaras sean efectivamente distintas entre sí.

### 1A.5 Partición

- **Por cámara**, según la regla de la Fase 0.5.1. Cámaras de desarrollo vs. cámara reservada.
- Dentro de las cámaras de desarrollo, separar además tramos temporales distintos para desarrollo y validación interna.
- Guardar la asignación en un archivo, no regenerarla en cada ejecución.

## RAMA B — Color

### 1B.1 Descarga

VCoR (Vehicle Color Recognition), disponible en Kaggle. Descarga directa, sin formularios de solicitud.

### 1B.2 Análisis exploratorio

- Conteo de imágenes por clase (graficarlo; va al informe como justificación del colapso de clases).
- Distribución de tamaños de imagen.
- Inspección visual de una muestra por clase — verificar que las etiquetas sean razonables.

### 1B.3 Aplicar el mapeo de clases

Ejecutar el colapso definido en la Fase 0.3 y volver a graficar la distribución.

### 1B.4 Particiones

- Splits **estratificados** train / validación / test.
- Verificar ausencia de duplicados entre splits (fuga de datos).
- Fijar semilla aleatoria y guardar los splits en disco, no regenerarlos en cada ejecución.

**Riesgos de la fase:**

- El disco de la sesión de Colab se borra al reconectar. Guardar datasets y checkpoints en Drive desde el primer momento.
- Descargar datasets enteros innecesariamente consume horas.

**Entregable:** datos en disco, splits fijos y versionados, gráfico de distribución de clases, tabla de metadatos de los clips.

---

# FASE 2 — Detección: baseline verificado

**Objetivo:** confirmar que un detector preentrenado funciona razonablemente sobre *este* video concreto. No es una fase de entrenamiento, es de validación de supuestos.

## 2.1 Selección del modelo

Elegir familia y tamaño (variantes n / s / m). Registrar el criterio: en Colab gratuito, el tamaño del modelo afecta directamente el tiempo total de procesamiento del video.

## 2.2 Inferencia sobre el clip de desarrollo

Correr la detección y guardar el video con las cajas dibujadas.

## 2.3 Inspección visual sistemática

No basta con "se ve bien". Tomar entre 20 y 30 frames distribuidos a lo largo del clip y revisarlos uno por uno, anotando los modos de falla:

- Vehículos lejanos no detectados.
- Vehículos parcialmente ocluidos.
- Falsos positivos (reflejos, carteles, vehículos estacionados).
- Cajas inestables entre frames consecutivos.

## 2.4 Definición de la región de interés (ROI)

Enmascarar las zonas del frame que no interesan: vereda, vehículos estacionados, carriles que no se están midiendo, fondo lejano. Esto elimina de golpe una gran cantidad de falsos positivos y acelera todo lo que viene después.

## 2.5 Ajuste de umbrales

- Barrido del umbral de confianza, observando el compromiso entre falsos positivos y falsos negativos.
- Umbral de IoU para la supresión de no-máximos.
- Registrar los valores elegidos y por qué.

## 2.6 Medición de rendimiento

Registrar FPS y tiempo de procesamiento del clip completo. Este número condiciona cuántos experimentos se pueden hacer después.

**Criterio de avance:** si el detector falla de forma sistemática sobre este video (no puntual), la decisión correcta es **cambiar de clip o de modelo ahora**, no arrastrar el problema hasta la Fase 6.

**Entregable:** video anotado, tabla de configuración elegida, lista documentada de modos de falla.

---

# FASE 3 — Tracking y lógica de conteo

**Objetivo:** pasar de detecciones por frame a entidades persistentes en el tiempo, y de ahí a un conteo.

Dos hitos internos, **en este orden**. Intentar depurar el conteo antes de tener identidades estables es perder tiempo: los errores de conteo van a ser en realidad errores de tracking.

## Hito 1 — Identidad persistente

### 3.1 Selección del tracker

ByteTrack como opción por defecto (buen compromiso, no requiere modelo de re-identificación). BoT-SORT si se quiere incorporar apariencia. Registrar el criterio de elección.

### 3.2 Ajuste de parámetros

- Buffer de track / edad máxima: cuántos frames se mantiene vivo un track sin detección. Muy bajo → se pierde el auto tras una oclusión y se cuenta dos veces. Muy alto → tracks fantasma.
- Umbral de asociación.
- Mínimo de detecciones para confirmar un track (filtra falsos positivos esporádicos).

### 3.3 Validación visual de identidades

Procedimiento concreto: generar el video con los IDs dibujados, elegir 10 vehículos y seguirlos manualmente de punta a punta, contando cuántas veces cambian de ID. Es una medición manual, rápida, y es la que dice si el tracking sirve.

### 3.4 Métrica cruda de sanidad

Sobre un tramo corto: cantidad de IDs únicos generados contra cantidad real de vehículos. Una diferencia grande indica fragmentación de tracks y anticipa un conteo inflado.

## Hito 2 — Lógica de conteo

### 3.5 Implementación del cruce

Función de distancia con signo a la línea, detección del cambio de signo entre frames consecutivos, determinación del sentido.

### 3.6 Registro de eventos

Cada cruce genera un registro con: ID de track, número de frame, timestamp, dirección, clase de vehículo, coordenadas del bounding box. Este registro es la salida real de la fase, y es lo que consume todo lo que viene después.

### 3.7 Manejo de casos borde

Estos son los que generan los bugs sutiles:

- **Vehículo detenido sobre la línea:** el jitter del bounding box hace oscilar el punto de referencia y dispara cruces repetidos. Solución: histéresis, o desplazamiento mínimo acumulado exigido para validar el cruce, o reubicación de la línea fuera de la zona de frenado.
- **Vehículo que retrocede** y vuelve a cruzar.
- **Track que se pierde justo sobre la línea** y reaparece del otro lado con un ID nuevo: no se cuenta, o se cuenta dos veces según el caso.
- **Vehículo que aparece o desaparece dentro del frame** (entra desde un garage, o el clip empieza con él a mitad de camino).

## Hito 3 — Calibración homográfica y estimación de velocidad

**Objetivo:** dejar de medir en píxeles y empezar a medir en metros. Es la extensión que más transforma la salida del sistema, porque habilita magnitudes físicas en lugar de conteos crudos.

### 3.8 Fundamento

El pavimento es aproximadamente un plano. Una homografía es la transformación proyectiva que relaciona ese plano físico con el plano de la imagen, y queda determinada por **cuatro pares de puntos correspondientes**. Una vez estimada, cualquier punto de la imagen que esté sobre el pavimento se convierte en coordenadas del mundo real.

Nota importante: la homografía es válida **solo para puntos sobre el plano del suelo**. Por eso la elección del punto medio del borde inferior del bounding box (Fase 0.1) deja de ser una preferencia y pasa a ser un requisito: es el único punto del bounding box que aproxima el contacto del vehículo con el pavimento.

### 3.9 Obtención de los puntos de referencia

Hay que conseguir cuatro puntos coplanares en el pavimento con distancias reales conocidas entre sí. Fuentes posibles, en orden de preferencia:

- **Marcas viales de dimensiones normalizadas:** líneas de carril, sendas peatonales, líneas de detención. Las dimensiones están reguladas y son consultables.
- **Ancho de carril**, que tiene un rango normativo estrecho y conocido.
- **Imágenes satelitales** del cruce con herramienta de medición, para obtener distancias entre elementos fijos identificables (esquinas, postes, bocas de tormenta).
- **Medición in situ** con cinta métrica, si es una intersección accesible y filmaste vos el video.

Documentar de dónde salió cada distancia y con qué incertidumbre. Ese error se propaga a todas las velocidades reportadas.

### 3.10 Estimación y verificación de la homografía

- Calcular la matriz de homografía a partir de las correspondencias.
- **Verificación obligatoria:** proyectar una grilla regular del mundo real sobre la imagen y comprobar visualmente que sigue el pavimento. Una homografía mal estimada produce velocidades verosímiles pero incorrectas, y sin esta verificación el error pasa desapercibido.
- Verificación cuantitativa: medir con la homografía una distancia conocida que **no** se haya usado para estimarla, y reportar el error.

### 3.11 Cálculo de velocidad

- Transformar la trayectoria completa de cada track a coordenadas del mundo.
- Calcular el desplazamiento entre posiciones consecutivas y dividir por el intervalo temporal real (derivado del FPS).
- **Suavizar antes de derivar.** La derivada numérica amplifica el ruido del bounding box de forma brutal: sin suavizado vas a obtener velocidades oscilantes y valores absurdos. Filtro de media móvil sobre la trayectoria, o ajuste por mínimos cuadrados sobre una ventana temporal.
- Descartar los tramos de trayectoria cercanos a los bordes del frame, donde el bounding box se recorta y el punto de contacto se desplaza.
- Registrar por vehículo: velocidad media, velocidad máxima y perfil de velocidad a lo largo de la trayectoria.

### 3.12 Beneficio colateral sobre el tracking

Con velocidades en unidades físicas se pueden descartar asociaciones **físicamente imposibles** (un vehículo no acelera de 0 a 80 km/h entre dos frames). Es un filtro de sanidad barato que reduce cambios de identidad, y por lo tanto mejora el conteo.

**Entregable:** archivo CSV de eventos de cruce con velocidad asociada + video anotado con IDs, línea, contador y velocidad en pantalla + imagen de verificación de la grilla proyectada.

---

# FASE 4 — Clasificación de color

*(Rama paralela: puede arrancar apenas termina la Fase 1B, sin depender de las Fases 2 y 3.)*

**Objetivo:** un clasificador de color entrenado, evaluado contra un baseline no aprendido.

## 4.1 Baseline no aprendido (primero, siempre)

Sin baseline, la red no demuestra nada: no hay contra qué comparar el resultado.

Implementación sugerida:

- Recorte de la región central del vehículo.
- Separación acromático / cromático por saturación: píxeles de baja saturación son blanco/gris/negro, y se distinguen entre sí por el valor (brillo).
- Para los cromáticos, histograma de tono (hue) y asignación por rangos.
- Voto mayoritario de píxeles.

Evaluar este baseline sobre el split de test de VCoR y guardar los resultados.

## 4.2 Diseño del modelo

- Arquitectura chica preentrenada en ImageNet (ResNet18, MobileNetV3 o similar), reemplazando la capa de clasificación.
- Justificar el tamaño: tiene que entrenar en una sesión de Colab gratuito y correr rápido en inferencia sobre miles de recortes.

## 4.3 Preprocesamiento: normalización de color

**Este es el componente de mayor retorno por esfuerzo de todo el proyecto.**

El razonamiento es directo: si el principal obstáculo para generalizar a una cámara nueva es el balance de blancos del sensor, entonces corresponde neutralizarlo antes de clasificar. Eso es exactamente el problema clásico de **constancia cromática** (color constancy), y tiene soluciones de unas pocas líneas de código:

- **Gray-world:** asume que el promedio de la escena es acromático y reescala cada canal para forzarlo.
- **White-patch / Retinex:** asume que el píxel más brillante es blanco y normaliza respecto de él.

Implementar la normalización como un paso de preprocesamiento **opcional y conmutable**, porque la comparación con y sin normalización es una de las ablaciones centrales de la Fase 6. Si la normalización cierra parte de la brecha en la cámara no vista sin costar rendimiento en las cámaras vistas, se tiene una contribución concreta, medida y explicable en una frase.

## 4.4 Aumentación de datos

**Punto crítico:** en este problema el color *es* la etiqueta. Una aumentación de tono (hue jitter) agresiva destruye la etiqueta y el modelo aprende ruido. Es un error fácil de cometer copiando una receta estándar de clasificación.

- **Seguras y útiles:** flip horizontal, recorte aleatorio, variaciones de brillo y contraste, jitter **leve** de balance de blancos.
- **Peligrosas:** rotación de tono, conversión a escala de grises, saturación extrema.

### Aumentación orientada al dominio

Dado que el objetivo declarado es generalizar a una cámara nueva, la aumentación debe **simular deliberadamente** los ejes de variación identificados en la Fase 1A.3:

| Aumentación | Qué desplazamiento de dominio simula |
|---|---|
| Jitter leve de temperatura de color | Distinto balance de blancos entre sensores |
| Reescalado a resoluciones menores | Cámaras de menor resolución o vehículos lejanos |
| Compresión JPEG con calidad variable | Artefactos de codificación de video |
| Desenfoque gaussiano y de movimiento | Vehículos en movimiento, óptica peor |
| Ruido gaussiano | Sensores de menor calidad, poca luz |
| Variación fuerte de brillo y contraste | Distinta hora del día y exposición |

El jitter de temperatura de color camina sobre una línea fina: es la aumentación más pertinente para el problema y a la vez la que puede destruir la etiqueta si se exagera. Conviene tratar su magnitud como un hiperparámetro y verificar visualmente que las imágenes aumentadas siguen siendo del color que dice la etiqueta.

## 4.5 Manejo del desbalance

Las clases de color están fuertemente desbalanceadas (blanco/negro/gris dominan). Opciones: ponderación de clases en la función de pérdida, o muestreo balanceado. Elegir una y documentarla. Y reportar **macro-F1**, porque la accuracy global se puede ver bien prediciendo solo las clases mayoritarias.

## 4.6 Entrenamiento

- Estrategia en dos etapas: congelar el backbone y entrenar solo la cabeza, luego descongelar con tasa de aprendizaje reducida.
- Early stopping sobre validación.
- **Checkpoints guardados en Drive**, no en el disco de la sesión.
- Registrar curvas de pérdida y métrica.

## 4.7 Evaluación aislada

- Accuracy global, macro-F1, accuracy por clase.
- Matriz de confusión.
- Accuracy top-2 (informativa: muestra si el error es "casi correcto").
- **Tabla comparativa baseline HSV vs. CNN.**

## 4.8 Análisis cualitativo

Identificar y documentar dónde se confunde el modelo. Las confusiones esperables:

- Blanco / plata / gris claro.
- Negro / azul oscuro / verde oscuro, especialmente en sombra.
- Rojo / naranja / bordó.
- Efecto de reflejos especulares y de la sombra propia del vehículo.

## 4.9 Interpretabilidad: Grad-CAM

**Objetivo:** responder qué región de la imagen usa el modelo para decidir el color. La pregunta concreta es: **¿mira la carrocería, o aprendió a mirar el fondo?**

### 4.9.1 Por qué importa en este proyecto

No es interpretabilidad decorativa. Si el modelo se apoya en el fondo, el asfalto o la sombra, entonces aprendió un **atajo espurio** (*shortcut learning*), y eso **explica** por qué se degrada en la cámara nueva: el fondo es justamente lo que cambia entre cámaras.

La diferencia en el informe es sustancial. Sin Grad-CAM se reporta *"la accuracy cae 18% en la cámara no vista"*. Con Grad-CAM se reporta *"la accuracy cae 18% en la cámara no vista porque el modelo atiende parcialmente al fondo, que es el elemento que más cambia entre instalaciones"*. Lo segundo es una explicación causal, no una observación.

### 4.9.2 Implementación

- Grad-CAM sobre la última capa convolucional del backbone.
- Generar mapas de activación para muestras de cada clase de color.
- Superponer el mapa de calor sobre la imagen original.

### 4.9.3 Análisis sistemático

No alcanza con mostrar tres imágenes lindas. Comparar mapas entre situaciones y buscar patrones:

| Comparación | Qué se busca |
|---|---|
| Aciertos vs. errores | ¿Los errores coinciden con atención fuera de la carrocería? |
| Cámara vista vs. cámara no vista | ¿Se dispersa la atención al cambiar de dominio? |
| Con y sin normalización de color | ¿La normalización concentra la atención en el vehículo? |
| Recortes amplios vs. recortes centrales | Evidencia empírica para la decisión de recorte de la Fase 5.1 |
| Clases fáciles vs. la frontera blanco/plata/gris | ¿El modelo mira otra cosa cuando la clase es ambigua? |

### 4.9.4 Cuantificación (opcional, si sobra tiempo)

Los mapas de calor son cualitativos. Se pueden convertir en un número: calcular qué **fracción de la activación cae dentro del bounding box del vehículo** frente a fuera de él. Eso da una métrica de "atención al objeto" que se puede comparar entre configuraciones y entre cámaras, y convierte una figura bonita en una tabla defendible.

**Entregable:** pesos del modelo, tablas de métricas, matriz de confusión, tabla comparativa contra el baseline, galería de mapas Grad-CAM. **A esta altura ya existe un resultado presentable aunque el resto del proyecto falle.**

---

# FASE 5 — Integración

**Objetivo:** unir las dos ramas. Los problemas que aparecen acá no son de modelo sino de **desplazamiento de dominio**: el clasificador fue entrenado con fotos limpias y grandes de vehículos, y ahora recibe recortes chicos, borrosos y tomados desde arriba.

## 5.1 Definición del recorte

El bounding box completo incluye asfalto, sombra proyectada, vidrios y neumáticos. Conviene recortar una fracción central (por ejemplo, 60% del ancho y 50% del alto, desplazado hacia la parte superior para evitar la sombra bajo el vehículo). Vale la pena probar dos o tres variantes y quedarse con la mejor: es una decisión medible, no estética.

## 5.2 Filtro de calidad de frame

No todos los frames de un track sirven para clasificar color. Descartar aquellos donde:

- El área del bounding box está por debajo de un mínimo (vehículo demasiado lejano).
- El bounding box toca el borde del frame (vehículo parcialmente fuera).
- La confianza de detección es baja.
- Hay solapamiento significativo con otro bounding box (oclusión).

## 5.3 Selección de frames

Quedarse con los *k* mejores frames del track según el criterio de calidad. El valor de *k* es un hiperparámetro a barrer en la Fase 6.

## 5.4 Agregación temporal

Combinar las predicciones de los *k* frames en un único color por vehículo.

- Voto mayoritario sobre la clase predicha.
- **Promedio de las distribuciones de probabilidad** (softmax) antes de tomar el máximo — generalmente superior, porque conserva la información de confianza.

Esta agregación no es un detalle de implementación: es una de las contribuciones medibles del trabajo, y da lugar a una ablación directa (con votación vs. sin votación) en la Fase 6.

## 5.5 Salida integrada

Un registro por vehículo: ID, timestamp, dirección, clase de vehículo, color asignado, confianza del color.

## 5.6 Documentar el desplazamiento de dominio

Comparar la accuracy del clasificador sobre VCoR contra su comportamiento sobre recortes reales del video. La caída esperable es significativa y **reportarla honestamente vale más que ocultarla**. Extensión opcional si sobra tiempo: etiquetar manualmente unos cientos de recortes propios y hacer un fine-tuning corto sobre el dominio real.

**Entregable:** CSV final de vehículos con color + video anotado con color en pantalla.

---

# FASE 6 — Ground truth y evaluación cuantitativa

**Esta fase va antes del análisis temporal, no después.** Si el conteo tiene un error alto, las estadísticas por franja horaria son ruido bien presentado. Hay que saberlo antes de construirlas.

## 6.1 Protocolo de anotación manual

- Reproducir el clip de evaluación a velocidad reducida.
- Registrar cada cruce: timestamp, dirección, clase de vehículo.
- Anotar el color para un subconjunto (es más lento; no hace falta anotarlo todo).
- **Aplicar las definiciones de la Fase 0 al pie de la letra.** Si al anotar surgen casos no contemplados, volver a la Fase 0, agregarlos, y re-anotar.

## 6.2 Volumen de anotación

Entre 3 y 5 minutos de video, o del orden de 100–200 vehículos. Suficiente para que los porcentajes tengan sentido, manejable en tiempo.

## 6.3 Estimación del error de anotación propio

Anotar dos veces un tramo corto, con separación temporal entre pasadas, y comparar consigo mismo. Esto da el piso de error. **Si el ground truth tiene un 2% de error, no se pueden afirmar mejoras del 1%.** Es un detalle que casi nadie hace y que un jurado nota.

## 6.4 Métricas de conteo

Error absoluto y porcentual, global y por dirección.

### 6.4.1 Validación de la estimación de velocidad

La velocidad es la métrica más fácil de reportar mal, porque el sistema produce números verosímiles aunque la homografía esté mal estimada. Hace falta validarla contra algo externo.

**Procedimiento de ground truth manual** (no requiere radar):

1. Elegir dos marcas fijas del pavimento con distancia real conocida, separadas lo suficiente.
2. Tomar una muestra de 15–20 vehículos.
3. Para cada uno, identificar cuadro por cuadro el frame en que cruza la primera marca y el frame en que cruza la segunda.
4. Calcular la velocidad real como distancia sobre tiempo transcurrido, derivando el tiempo del FPS del video.
5. Comparar contra la velocidad estimada por el sistema.

Reportar error absoluto medio en km/h y error porcentual. Verificar además que **no haya sesgo sistemático**: un error que crece con la distancia a la cámara indica una homografía mal estimada, no ruido.

**Prueba de sanidad adicional:** la distribución de velocidades debe ser físicamente plausible para el tipo de vía (una avenida urbana no tiene una moda en 15 km/h ni en 120 km/h). Si no lo es, el problema está en la calibración, no en los datos.

## 6.5 Correspondencia evento a evento

Emparejar los eventos detectados con los anotados por proximidad temporal, para separar:

- **Falsos positivos:** eventos detectados sin correspondencia real (doble conteo, falsos positivos del detector).
- **Falsos negativos:** vehículos reales no detectados (oclusión, tamaño, fallo de tracking).

Sin este paso, un falso positivo y un falso negativo se cancelan en el total y el sistema parece perfecto siendo que falló dos veces.

## 6.6 Descomposición del error por causa

Atribuir cada error a su origen: cambio de identidad del track, oclusión, vehículo parcialmente fuera del frame, fallo del detector, caso borde de la lógica de conteo.

**Esta descomposición es probablemente el aporte más valioso del informe.** Demuestra comprensión del sistema, no solo capacidad de ejecutarlo.

## 6.7 Ablaciones

Experimentos comparativos, cada uno cambiando una sola cosa:

| Ablación | Qué muestra |
|---|---|
| Agregación temporal de color sí / no | Valor de la contribución propia |
| Número *k* de frames agregados | Sensibilidad del método |
| Variantes de recorte del vehículo | Impacto del desplazamiento de dominio |
| Umbral de confianza del detector | Compromiso FP / FN |
| Tamaño de modelo vs. FPS vs. error | Viabilidad en tiempo real |
| Tracker A vs. tracker B | Impacto del tracking sobre el conteo |
| CNN vs. baseline HSV **sobre recortes reales** | Distinto del resultado sobre VCoR |
| **Normalización de color activada / desactivada** | **Contribución central del estudio de generalización** |

## 6.8 Estudio de generalización cruzada entre cámaras

Es el segundo eje del trabajo y lo que lo distingue de un trabajo práctico. Se ejecuta enteramente en esta fase, sobre la cámara que se reservó en la Fase 0.5.1 y que no se miró hasta ahora.

### 6.8.1 Costo real: la anotación, no el entrenamiento

Conviene tenerlo presente antes de decidir el alcance. **Cada cámara que se agrega al estudio necesita su propio ground truth manual** para poder medir la degradación, y eso son horas de trabajo por cámara. El entrenamiento, en comparación, es barato. El número de cámaras del estudio lo determina el presupuesto de anotación disponible, no el de cómputo.

### 6.8.2 Tres niveles de alcance

Elegir uno de antemano y no improvisar:

| Nivel | Qué incluye | Costo |
|---|---|---|
| **Mínimo** | Correr el pipeline ya entrenado sobre 3 cámaras y reportar la degradación. Sin entrenamiento adicional. | Solo anotación |
| **Recomendado** | Lo anterior más la ablación de normalización de color sobre la cámara no vista | Anotación + entrenamientos cortos |
| **Ambicioso** | Leave-one-camera-out completo con fine-tuning del detector, rotando la cámara reservada | Requiere anotar cajas en todas las cámaras |

El nivel mínimo **ya constituye un estudio de generalización cruzada** y es defendible por sí solo. El nivel ambicioso exige anotación de detección en varias cámaras y difícilmente entre en el tiempo disponible.

### 6.8.3 Calibración de la cámara nueva

Al llegar a esta fase hay que calibrar desde cero la geometría de la cámara reservada: línea de conteo, ROI, umbrales de tamaño mínimo.

**Cronometrar ese tiempo y reportarlo.** Es la medición directa de la parte del sistema que *no* generaliza, y convierte la limitación en un resultado cuantificado.

### 6.8.4 Tabla de resultados principal del estudio

Es la tabla que vertebra esta parte del informe:

| Configuración | Cámaras vistas | Cámara NO vista | Degradación |
|---|---|---|---|
| Conteo (error %) | | | |
| Color — baseline HSV | | | |
| Color — CNN sin normalización | | | |
| Color — CNN con normalización | | | |
| Color — CNN con aumentación de dominio | | | |

### 6.8.5 Análisis de las causas de la degradación

No basta con reportar que el rendimiento cae: hay que atribuir la caída.

- ¿Cuánto de la degradación proviene del detector y cuánto del clasificador de color? Se separa evaluando el clasificador sobre recortes de ground truth (cajas anotadas a mano) en vez de sobre detecciones automáticas.
- ¿Qué clases de color son las que más se degradan? La hipótesis esperable es que la frontera blanco/plata/gris se desplace con el balance de blancos de la cámara nueva.
- ¿La degradación del conteo se explica por el ángulo (más oclusión) o por la resolución (vehículos más chicos)?
- **Evidencia visual de la causa vía Grad-CAM (Fase 4.9):** comparar los mapas de activación entre cámaras vistas y cámara nueva. Si la atención se dispersa fuera de la carrocería en la cámara nueva, queda demostrado que el modelo se apoyaba en señales del fondo específicas del dominio de entrenamiento. Esta es la pieza que convierte la degradación observada en una degradación **explicada**.

### 6.8.6 Resultado contraintuitivo a vigilar

**El fine-tuning puede empeorar la generalización.** Un detector ajustado a tres ángulos de cámara específicos puede sobreajustarse a ellos y rendir *peor* en la cuarta cámara que el modelo preentrenado original.

Si ocurre, no hay que esconderlo: es exactamente el tipo de hallazgo que justifica el trabajo. La comparación a reportar es *preentrenado vs. fine-tuneado*, evaluados ambos sobre la cámara no vista.

### 6.8.7 Advertencia estadística obligatoria

Con tres o cuatro cámaras, la varianza entre folds es grande. **Una sola cámara de test da una anécdota, no una estadística.**

Si el tiempo lo permite, rotar cuál cámara queda afuera y reportar media y dispersión. Si no, dejar explícitamente asentada la limitación en el informe. Anticiparse a esta objeción vale más que esperar a que la formule el jurado.

**Entregable:** tabla de resultados principal del trabajo + tabla de ablaciones + tabla de descomposición de errores + tabla de generalización cruzada entre cámaras.

---

# FASE 7 — Análisis temporal y salida del sistema

**Objetivo:** convertir el CSV de eventos en información. Es la fase más vistosa y la más rápida, porque a esta altura todos los datos ya están calculados.

## 7.1 Agregaciones

- Flujo de vehículos por intervalo de tiempo.
- Desagregado por dirección de circulación.
- Desagregado por clase de vehículo.
- Distribución de colores del parque circulante observado.
- **Distribución de velocidades**, global y desagregada por dirección, clase de vehículo y franja horaria.

## 7.2 Análisis cinemático y validación contra teoría de tráfico

Habilitado por la calibración homográfica de la Fase 3. Es la parte que convierte el trabajo de "un contador" en "un instrumento de medición".

### 7.2.1 Magnitudes derivadas

Con velocidad en unidades físicas se pueden calcular las tres magnitudes fundamentales de la ingeniería de tráfico:

| Magnitud | Unidad | Cómo se obtiene |
|---|---|---|
| **Flujo** (q) | vehículos/hora | Conteo por intervalo, escalado |
| **Velocidad media espacial** (v) | km/h | Media armónica de las velocidades individuales |
| **Densidad** (k) | vehículos/km | Se deriva de la relación q = k · v |

La velocidad media a usar es la **media armónica**, no la aritmética. Es un detalle técnico pero es el correcto para velocidad media espacial, y usar la aritmética introduce un sesgo sistemático.

### 7.2.2 El diagrama fundamental

Graficar las relaciones flujo–densidad, velocidad–densidad y flujo–velocidad, agregando por intervalos de tiempo.

**Por qué es el resultado más valioso de esta fase:** la forma de estas curvas está predicha por modelos teóricos consolidados (Greenshields y sucesores). Si tus mediciones reproducen la forma esperada, tenés una **validación completamente externa** de todo el pipeline: detección, tracking, conteo y homografía funcionando en conjunto, contrastados contra teoría que no proviene de tus datos.

Es un argumento mucho más fuerte que cualquier métrica interna, porque no depende de tu propio ground truth.

Advertencia honesta: si el video cubre solo condiciones de flujo libre, vas a poblar apenas un extremo de la curva y no vas a poder verificar la rama congestionada. Decilo en vez de forzar un ajuste sobre cuatro puntos.

### 7.2.3 Análisis complementarios

- Perfil de velocidad a lo largo de la intersección: dónde desaceleran los vehículos (debería coincidir con la zona de detención, lo cual es otra verificación de sanidad).
- Relación entre clase de vehículo y velocidad media.
- Proporción de vehículos por encima del límite de velocidad de la vía, si se conoce.

## 7.3 Visualizaciones

Serie temporal de flujo, distribución de colores, distribución de velocidades, diagrama fundamental, comparación entre direcciones, mapa de calor de trayectorias si el tracking lo permite.

## 7.4 Propagación de la incertidumbre

**Todas las cifras se reportan con el margen de error obtenido en la Fase 6.** "Pasaron 412 vehículos ±5%" es sustancialmente más sólido que "pasaron 412", y demuestra que el trabajo entendió su propio alcance.

## 7.5 Advertencia metodológica

Si el clip cubre una ventana temporal corta, no se pueden extrapolar conclusiones sobre "el horario de mayor tráfico" del día completo. Dejarlo dicho explícitamente en vez de que lo señale el jurado.

## 7.6 Extensión opcional

Panel de visualización, si sobra tiempo. No es lo que define la nota.

**Entregable:** gráficos finales y tablas de estadísticas.

---

# FASE 8 — Análisis de fallos, limitaciones e informe

## 8.1 Galería de fallos

Entre 8 y 10 casos concretos donde el sistema falla, cada uno con su imagen y una hipótesis fundamentada de la causa. Es barato de producir y demuestra criterio técnico.

## 8.2 Limitaciones explícitas

- Condiciones en que el sistema se degrada: nocturno, lluvia, congestión, cámara móvil.
- Dependencia del ángulo de cámara y de la calibración de la línea — **cuantificada** en la Fase 6.8.3.
- Desplazamiento de dominio del clasificador de color — **cuantificado** en la Fase 6.8.4.
- Número reducido de cámaras en el estudio de generalización, y la varianza que eso implica.
- Validez estadística limitada por la duración del video analizado.

Nótese que dos de estas limitaciones dejaron de ser advertencias cualitativas para convertirse en mediciones. Esa es la diferencia que introduce el estudio de generalización.

## 8.3 Justificación del alcance descartado

Argumentar por qué **no** se implementó la detección de cruce con luz roja:

1. **Geometría:** desde una cámara fija en la esquina, el semáforo que gobierna el carril medido frecuentemente se ve de espaldas o de perfil, lo que hace irrecuperable su estado.
2. **Parpadeo de LEDs:** los semáforos LED funcionan por modulación de ancho de pulso y pueden generar aliasing con el obturador de la cámara, produciendo frames donde la luz aparece apagada.
3. **Evento raro:** las infracciones son tan poco frecuentes que un video de pocas horas aporta un puñado de casos positivos, insuficiente para cualquier evaluación estadísticamente significativa.

Presentado así no es una carencia: es una decisión de diseño fundamentada, y demuestra mejor criterio que una implementación que no se puede evaluar.

## 8.4 Reproducibilidad

Semillas fijadas, versiones de librerías, splits guardados, configuración de hiperparámetros documentada, instrucciones de ejecución.

## 8.5 Trabajo futuro

Fine-tuning del detector en el dominio propio, calibración homográfica para obtener velocidades y densidades en unidades físicas, re-identificación entre cámaras, despliegue en hardware de borde.

En la línea del estudio de generalización: **adaptación de dominio** (aprovechar video sin etiquetar de la cámara nueva para adaptar el modelo, vía pseudo-etiquetado o entrenamiento adversarial), **generalización de dominio** explícita en el entrenamiento, y automatización de la calibración geométrica para reducir el costo de despliegue en una cámara nueva.

---

# Anexo A — Criterios de corte

Definidos de antemano para no improvisar bajo presión:

| Si se complica | Recorte |
|---|---|
| Fase 3 (tracking/conteo) | Contar una sola dirección en lugar de las dos |
| Fase 5 (integración) | Presentar las dos ramas evaluadas por separado |
| Fase 6 (anotación) | Reducir el volumen de ground truth, nunca eliminar la fase |
| Fase 6.8 (generalización) | Bajar del nivel recomendado al mínimo: 3 cámaras sin fold rotativo |
| Fase 3.8–3.12 (homografía) | Calibrar una sola cámara en vez de todas; el análisis cinemático se reporta solo para esa |
| Fase 4.9 (Grad-CAM) | Galería cualitativa sin la cuantificación de 4.9.4 |
| Fase 7 (análisis) | Gráficos estáticos en lugar de panel interactivo |

Ninguno de estos recortes invalida el trabajo. Lo que sí lo invalida es llegar sin evaluación cuantitativa.

**Orden de sacrificio si el tiempo aprieta:** primero el panel interactivo, después la cuantificación de Grad-CAM, después el diagrama fundamental, después el fold rotativo del estudio de generalización, después el conteo bidireccional. **Nunca** la anotación de ground truth ni la evaluación sobre la cámara no vista: son las dos cosas que sostienen todo el trabajo.

Las dos extensiones tienen una propiedad conveniente: **Grad-CAM es independiente de la homografía y viceversa**. Si una se complica, la otra sigue en pie.

# Anexo B — Riesgos técnicos recurrentes

| Riesgo | Mitigación |
|---|---|
| Desconexión de sesión de Colab | Checkpoints y datos en Drive desde el inicio |
| Disco de sesión lleno | No descargar datasets completos |
| Cámara con movimiento o zoom | Verificar estabilidad en Fase 1A antes de aceptar el clip |
| Aumentación que destruye la etiqueta de color | Prohibido el jitter de tono agresivo (Fase 4.3) |
| Doble conteo por vehículo detenido | Histéresis y ubicación de la línea fuera de la zona de frenado (Fase 0.1) |
| Ajuste de parámetros sobre el clip de evaluación | Congelar el clip de test desde la Fase 1 |
| Conclusiones sobre totales que ocultan errores | Correspondencia evento a evento (Fase 6.5) |
| **Fuga de datos por split aleatorio de frames** | **Splits por cámara, nunca por frame (Fase 0.5.1)** |
| Mirar la cámara reservada antes de tiempo | Congelarla desde Fase 1, incluida su calibración geométrica |
| Aumentación de temperatura de color excesiva | Verificar visualmente que la etiqueta sobreviva (Fase 4.4) |
| Concluir sobre generalización con una sola cámara de test | Rotar folds, o declarar la limitación (Fase 6.8.7) |
| **Homografía mal estimada: velocidades verosímiles pero falsas** | **Verificar con grilla proyectada y con una distancia no usada en el ajuste (Fase 3.10)** |
| Velocidades ruidosas por derivar sin suavizar | Suavizar la trayectoria antes de derivar (Fase 3.11) |
| Aplicar la homografía a puntos fuera del plano del suelo | Usar solo el punto medio del borde inferior del bounding box |
| Grad-CAM como figura decorativa sin conclusión | Comparación sistemática entre condiciones (Fase 4.9.3) |

# Anexo C — Estructura sugerida del repositorio

```
Proyecto_final/
├── data/
│   ├── raw/
│   │   ├── cam_A/        # un directorio por cámara, desde el inicio
│   │   ├── cam_B/
│   │   ├── cam_C/
│   │   ├── cam_D/        # cámara reservada, NO mirar hasta Fase 6
│   │   └── vcor/
│   ├── processed/        # recortes, etiquetados con su cámara de origen
│   └── annotations/      # ground truth manual, por cámara
├── notebooks/            # exploración, entrenamiento
├── src/
│   ├── detection.py
│   ├── tracking.py
│   ├── counting.py
│   ├── color_baseline.py
│   ├── color_normalize.py   # gray-world / white-patch
│   ├── color_cnn.py
│   ├── homography.py        # calibración píxel → metro, velocidades
│   ├── gradcam.py           # mapas de activación del clasificador
│   └── pipeline.py
├── configs/              # hiperparámetros + geometría de línea, ROI
│                         # y matriz de homografía POR CÁMARA
├── models/               # checkpoints
├── results/              # tablas, figuras, videos anotados
└── docs/                 # definiciones operativas, informe
```
