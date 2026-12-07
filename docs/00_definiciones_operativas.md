# Definiciones operativas — Fase 0

**Proyecto:** Conteo de vehículos y clasificación de color en intersección
**Materia:** Aprendizaje Profundo aplicado a Visión Artificial
**Autor:** Ignacio Guevara
**Versión:** 1.4 — **APROBADA**
**Fecha:** 2026-09-19
**Documento complementario:** `01_datasets.md` (qué datos se usan y con qué regla
de partición). Este documento define *qué se mide*; ese otro, *con qué datos*.

---

## Cómo se usa este documento

Este documento es **normativo**, no descriptivo. Ante cualquier duda durante la
implementación, la anotación manual o la evaluación, la respuesta se busca acá.
Si la respuesta no está, se agrega acá primero y **después** se resuelve el caso.

Tres reglas sobre el documento mismo:

1. **Todo cambio se registra** en el "Registro de cambios" al final, con fecha y
   motivo. Un cambio de taxonomía o de métrica invalida los resultados obtenidos
   con la versión anterior, y hay que saber cuáles.
2. **Los valores marcados `[A CONGELAR EN FASE 1]`** son decisiones cuyo criterio
   ya está fijado acá, pero cuyo valor concreto requiere ver los datos. Se
   completan una sola vez, en la fase indicada, y desde ese momento son
   inmutables.
3. **Este documento se escribe antes de programar.** Su función es impedir que
   las definiciones se acomoden a lo que el código hace.

---

## Entorno de ejecución (contexto que condiciona varias decisiones)

| Ítem | Valor |
|---|---|
| Plataforma | Google Colab (nivel gratuito), GPU T4 |
| Almacenamiento persistente | Google Drive, montado en cada sesión |
| Trabajo individual | Sí — el presupuesto de anotación manual es de una sola persona |
| Consecuencia 1 | Datos, splits y checkpoints **nunca** en el disco de sesión |
| Consecuencia 2 | El tamaño de los modelos se elige por tiempo de inferencia, no por precisión máxima |
| Consecuencia 3 | El número de cámaras del estudio lo fija el costo de anotación (Fase 6.8.1), no el de cómputo |

**Nivel de alcance elegido para el estudio de generalización (Fase 6.8.2):
RECOMENDADO** — pipeline entrenado corrido sobre 3 cámaras de desarrollo + 1
cámara no vista, más la ablación de normalización de color sobre la cámara no
vista. Sin *leave-one-camera-out* rotativo (se declara como limitación en la
Fase 6.8.7).

---

# 0.1 Definición del evento de conteo

## 0.1.1 Geometría

**Decisión: línea virtual**, definida como un segmento orientado por dos puntos
en coordenadas de píxel: `A = (xA, yA)`, `B = (xB, yB)`.

Justificación: una línea es suficiente para el conteo direccional y tiene una
condición de cruce trivialmente verificable (cambio de signo). Un polígono de
región exige decidir además qué significa "entrar" (¿el punto de referencia
dentro? ¿qué fracción del área?) y agrega parámetros sin agregar capacidad.

Se define **una línea por cámara**, atravesando ambos sentidos de circulación,
no una por sentido. El sentido se deduce del signo del cruce (0.1.4), no de qué
línea se cruzó.

## 0.1.2 Punto de referencia del bounding box

**Decisión: punto medio del borde inferior.** Para un bounding box
`(x1, y1, x2, y2)` con origen arriba-izquierda:

```
p = ( (x1 + x2) / 2 ,  y2 )
```

Justificación doble:

- Aproxima el **punto de contacto del vehículo con el pavimento**, por lo que es
  mucho menos sensible a la altura del vehículo que el centroide. Un colectivo y
  un auto cruzan la línea "en el mismo lugar físico". Con el centroide, el
  colectivo cruzaría antes.
- Es el **único punto del bounding box que está sobre el plano del suelo**, y por
  lo tanto el único al que se le puede aplicar legítimamente la homografía de la
  Fase 3.8. Esta decisión deja de ser una preferencia y pasa a ser un requisito
  del cálculo de velocidad.

**Limitación conocida y aceptada:** cuando el vehículo está parcialmente fuera
del frame, `y2` se recorta y el punto de referencia se desplaza hacia arriba.
Mitigación: descartar los tramos de trayectoria cercanos al borde del frame
(Fase 3.11) y filtrar los bounding boxes que tocan el borde para la
clasificación de color (Fase 5.2).

## 0.1.3 Condición de cruce con histéresis

La condición ingenua —cambio de signo de la distancia entre `t-1` y `t`— es
correcta en teoría y **falla en una intersección**, porque los vehículos se
detienen y el jitter del bounding box hace oscilar el punto de referencia
alrededor de la línea, generando conteos múltiples del mismo vehículo.

**Decisión: máquina de estados de tres zonas por track (disparador de Schmitt).**

Distancia con signo del punto `p` a la línea `AB` (producto vectorial 2D
normalizado):

```
d(p) = [ (Bx - Ax)·(py - Ay) - (By - Ay)·(px - Ax) ] / ‖B - A‖
```

El resultado está en píxeles y su signo indica el lado. Se define una **banda
muerta** de semiancho `δ` píxeles y tres estados:

| Estado | Condición |
|---|---|
| `LADO_NEG` | `d < -δ` |
| `BANDA` | `-δ ≤ d ≤ +δ` |
| `LADO_POS` | `d > +δ` |

El conteo se dispara cuando el estado **confirmado** de un track pasa de
`LADO_NEG` a `LADO_POS` o viceversa. El estado `BANDA` no confirma nada: el
track conserva su último estado confirmado mientras esté dentro de la banda.

Un vehículo detenido sobre la línea oscila dentro de `BANDA` sin cambiar nunca
de estado confirmado, y por lo tanto **no genera cruces repetidos**. Cuando
finalmente arranca y sale de la banda por el otro lado, se cuenta una vez.

**Condiciones adicionales para validar el cruce:**

| Condición | Valor | Motivo |
|---|---|---|
| Semiancho de la banda `δ` | `[A CONGELAR EN FASE 3]`, valor inicial 10 px | Debe superar la amplitud típica del jitter del bounding box, medida sobre el clip de desarrollo |
| Edad mínima del track | 5 frames confirmados | Descarta detecciones espurias de 1–2 frames |
| Proyección del segmento | El pie de la perpendicular de `p` sobre `AB` debe caer **dentro** del segmento | La recta infinita cruza zonas irrelevantes del frame |

La tercera condición es importante y fácil de olvidar: la fórmula de `d(p)` usa
la **recta** infinita, no el segmento. Sin restringir la proyección, un vehículo
que circula por una calle lateral, muy lejos de la línea dibujada, puede
disparar un cruce.

## 0.1.4 Direccionalidad

El signo determina el sentido:

| Transición | Sentido | Etiqueta en el CSV |
|---|---|---|
| `LADO_NEG → LADO_POS` | `[A CONGELAR EN FASE 3, por cámara]` | `dir_1` |
| `LADO_POS → LADO_NEG` | `[A CONGELAR EN FASE 3, por cámara]` | `dir_2` |

El valor concreto (p. ej. "hacia el norte" / "hacia el sur", o el nombre de la
calle) depende de la orientación de cada cámara y se completa al calibrar. La
asignación queda documentada con **una captura del primer frame de la cámara**
con la línea, los puntos `A` y `B`, y las flechas de sentido dibujadas encima.
Esa imagen va al informe: es la única forma no ambigua de comunicar la
convención.

Nota sobre la convención de coordenadas: como el eje `y` de la imagen crece
hacia abajo, el signo del producto vectorial es el opuesto al de la convención
matemática habitual. No importa cuál sea, pero hay que fijarlo una vez y
verificarlo empíricamente con un vehículo cuyo sentido se conozca por
inspección visual.

## 0.1.5 Anti-doble-conteo

**Decisión: un ID de track se cuenta exactamente una vez.** Se mantiene un
conjunto `ids_contados`; un track ya presente en el conjunto no vuelve a generar
un evento de conteo.

Pero los cruces descartados **no se tiran**: se registran en un log separado
(`cruces_descartados.csv`) con el motivo del descarte. Ese log es insumo directo
de la descomposición del error por causa de la Fase 6.6, que el plan identifica
como probablemente el aporte más valioso del informe. Sin el log, la
descomposición hay que reconstruirla a mano.

## 0.1.6 Ubicación de la línea

**Criterio de ubicación (en orden de prioridad):**

1. **Fuera de la zona de detención.** La línea se ubica donde ningún vehículo se
   detiene: aguas arriba de la cola máxima observada, o aguas abajo del cruce,
   donde los vehículos ya retomaron velocidad. Verificación obligatoria: revisar
   el clip de desarrollo completo y confirmar que **ningún** vehículo queda
   detenido sobre la línea.
2. **Donde los vehículos se solapan poco.** Evitar la zona de máxima oclusión
   mutua (típicamente la más lejana a la cámara).
3. **Donde el bounding box es estable y de tamaño razonable.** Muy lejos de la
   cámara, el vehículo es chico y el jitter relativo es grande.
4. **Perpendicular al flujo,** para que el cruce sea nítido y no rasante.

La histéresis de 0.1.3 es una red de seguridad, no un sustituto de una buena
ubicación. Si la línea está mal puesta, ningún valor de `δ` la salva.

---

# 0.2 Taxonomía de vehículos

## 0.2.1 Clases del detector que se usan

De las 80 clases de COCO se retienen cuatro:

| ID COCO | Clase | Se usa |
|---|---|---|
| 2 | `car` | Sí |
| 3 | `motorcycle` | Sí |
| 5 | `bus` | Sí |
| 7 | `truck` | Sí |
| 1 | `bicycle` | **No** |
| 0 | `person` | **No** |

Todo lo demás se descarta en la etapa de detección, antes del tracking.

## 0.2.2 Agrupación para el reporte

COCO confunde sistemáticamente dos pares de clases en este dominio:
`bus` / `truck` (ambos son "algo grande y rectangular" visto desde arriba) y
`car` / `truck` (las camionetas y pick-ups caen en cualquiera de las dos según
el ángulo). Reportar cuatro clases separadas sería reportar el ruido del
detector como si fuera una medición.

**Decisión: tres categorías de reporte.**

| Categoría | Clases COCO agrupadas |
|---|---|
| `liviano` | `car` |
| `moto` | `motorcycle` |
| `pesado` | `bus` + `truck` |

**La métrica principal de conteo es el total de vehículos motorizados**, sin
desagregar por categoría. El desagregado por categoría se reporta como
resultado secundario y **con la advertencia explícita** de la confusión
`car`/`truck` en camionetas. Esto es honesto y evita que una limitación del
detector preentrenado se lea como un error del sistema.

Esta decisión se refuerza por un hecho de los datos: **ningún dataset con ground
truth de conteo tiene clase de moto** (ver 0.2.4), así que el total es además la
única métrica que se puede validar de forma homogénea contra todas las fuentes.

## 0.2.4 Mapeo de las taxonomías de los datasets de ground truth

Cada dataset etiqueta vehículos con su propio esquema. Para comparar
predicciones del sistema contra ground truth hay que mapear todo a las tres
categorías de 0.2.2. Los mapeos se fijan acá y no se negocian por fase.

| Categoría del proyecto | COCO (detector) | UA-DETRAC | AI City Track 1 |
|---|---|---|---|
| `liviano` | `car` | `car`, `van` | vehículos de cuatro ruedas |
| `moto` | `motorcycle` | *(no existe)* | *(no existe)* |
| `pesado` | `bus`, `truck` | `bus` | camiones de carga |
| *(excluido del desagregado)* | — | `others` | — |

**Consecuencia de la ausencia de clase moto en el ground truth:** el sistema
**sí** detecta y **sí** cuenta motos —entran en el total, que es la métrica
principal— pero **no se reporta métrica desagregada para la categoría `moto`**
en la rama de conteo, porque no hay contra qué compararla. Esto se declara
explícitamente en el informe; no se omite ni se disimula reportando un número
sin validar.

**Nota sobre `van` de DETRAC:** se mapea a `liviano`. Es discutible —una van
comercial está más cerca de un vehículo pesado que un auto— pero la confusión
`car`/`truck` de COCO en camionetas ya vuelve poco fiable esa frontera, y el
mapeo solo afecta a la métrica secundaria. La decisión queda documentada por si
hay que revisarla.

## 0.2.3 Casos particulares

| Caso | Decisión | Motivo |
|---|---|---|
| Vehículo estacionado | No se cuenta | Nunca cruza la línea, y además la ROI (Fase 2.4) enmascara las zonas de estacionamiento |
| Bicicleta | No se cuenta | Excluida del detector. VCoR no la cubre y su color es mayormente el del ciclista |
| Peatón | No se cuenta | Excluido del detector |
| Vehículo que se detiene y luego cruza | **Se cuenta** (una vez) | El evento es el cruce, no la velocidad al cruzar |
| Vehículo remolcado / con remolque | Se cuenta como **una** unidad | Un ID de track = un vehículo. Si el detector genera dos cajas, es un falso positivo y se registra como tal en la Fase 6.5 |
| Vehículo que cruza parcialmente y retrocede | No se cuenta | La histéresis exige salir de la banda por el otro lado |
| Vehículo que aparece dentro del frame (sale de un garage) del lado `POS` | No se cuenta | Nunca tuvo estado confirmado `LADO_NEG`. Se registra en `cruces_descartados.csv` |
| Vehículo de emergencia / especial | Se cuenta según la clase que devuelva el detector | Sin tratamiento especial |

---

# 0.3 Taxonomía de color

## 0.3.1 Punto de partida

VCoR (Vehicle Color Recognition) trae **15 clases**: `beige`, `black`, `blue`,
`brown`, `gold`, `green`, `grey`, `orange`, `pink`, `purple`, `red`, `silver`,
`tan`, `white`, `yellow`.

Están fuertemente desbalanceadas (blanco, negro y gris dominan el parque
automotor real) y varias son fronteras perceptuales discutibles incluso para un
anotador humano.

## 0.3.2 Decisión: la taxonomía del proyecto es la de VeRi-776

**Se adoptan las 10 clases de VeRi-776 como taxonomía única del proyecto**, en
los tres contextos (entrenamiento sobre VCoR, predicción del sistema, anotación
manual). VCoR se mapea a ellas.

**Justificación.** El segundo eje del trabajo es el estudio de generalización
entre cámaras, y VeRi es el único dataset del proyecto que lo permite (tiene
identificador de cámara). Una taxonomía que no se pueda evaluar entre cámaras
dejaría sin sustento la contribución principal. Por lo tanto el espacio de
etiquetas lo fija el dataset que sostiene el estudio, y no al revés.

El beneficio es que **ambos datasets comparten un espacio de etiquetas
idéntico**: no hay dos protocolos de evaluación, ni advertencias sobre
taxonomías incompatibles, ni predicciones que no tengan correspondencia en el
ground truth.

**Lo que se pierde, y hay que declararlo.** VeRi no tiene clase `silver`, de modo
que la frontera de tres vías blanco / plata / gris —que el plan señalaba como el
resultado más informativo— no se puede estudiar. Los vehículos plata existen en
VeRi pero están etiquetados como `gray` o `white`, probablemente de forma
inconsistente, así que sus etiquetas acromáticas son más gruesas y están
contaminadas con plata.

**Lo que se conserva, y es la mayor parte.** El fenómeno de interés no es la
palabra "plata": es que **la frontera acromática se desplaza con el balance de
blancos de la cámara**. Para observar eso bastan dos clases. La frontera
**blanco ↔ gris** sigue siendo estudiable entre cámaras, y sigue siendo la que se
corre con la respuesta cromática del sensor.

## 0.3.2.bis Reglas de colapso

Las reglas que generan el mapeo de VCoR a las 10 clases finales:

| Regla | Enunciado | Justificación |
|---|---|---|
| **R1** | `white` y `grey` **nunca** se fusionan entre sí. `silver` de VCoR se mapea a `grey` | La frontera acromática es la que se desplaza con el balance de blancos, y es donde el trabajo tiene algo que mostrar. Se conserva como frontera de dos vías porque VeRi no distingue plata (ver 0.3.2) |
| **R2** | `golden` y `brown` se mantienen **separadas** entre sí. De VCoR: `beige` y `tan` → `golden`; `brown` → `brown`; **`gold` se descarta** | Medido en CIELAB (v1.4): `beige` y `tan` están a **0,8**, por debajo del umbral de percepción humana (2,3) — son el mismo color. `gold` está a **17,7** de ambos, más de lo que separa a `white` de `gray` (13,0), porque tiene croma 25,7 contra 7–9: es un color saturado, no un neutro cálido pálido |
| **R3** | Una clase con menos del **2 %** del total y con una vecina cromática natural se fusiona con ella | Umbral de viabilidad de entrenamiento |
| **R4** | Una clase con menos del **1 %** del total y **sin** vecina cromática natural se **descarta** (no se fusiona en una clase "otros") | Una clase "otros" es visualmente incoherente: el modelo no puede aprender un concepto que no tiene apariencia común. Descartar es más honesto que crear una clase basura, y se declara en el informe cuántas muestras se descartaron |
| **R5** | El mapeo se aplica **antes** de generar los splits | Si se aplica después, las proporciones estratificadas dejan de corresponder a las clases finales |

## 0.3.3 Taxonomía final: 10 clases

**Congelada.** Es la lista de `list_color.txt` de VeRi-776, verificada sobre el
dataset descargado.

| # | Clase final | Origen en VeRi | Origen en VCoR | Regla |
|---|---|---|---|---|
| 1 | `white` | `white` | `white` | R1 |
| 2 | `gray` | `gray` | `grey` + **`silver`** | R1 |
| 3 | `black` | `black` | `black` | — |
| 4 | `red` | `red` | `red` | — |
| 5 | `blue` | `blue` | `blue` | — |
| 6 | `green` | `green` | `green` | — |
| 7 | `yellow` | `yellow` | `yellow` | — |
| 8 | `orange` | `orange` | `orange` | Separada: VeRi la distingue |
| 9 | `golden` | `golden` | `beige` + `tan` | R2 |
| 10 | `brown` | `brown` | `brown` | R2 |
| — | *(descartadas)* | — | `pink`, `purple`, **`gold`** | R4 / R2 |

**Se adopta la ortografía de VeRi** (`gray`, no `grey`) para que las etiquetas
sean idénticas entre datasets y no haya que traducir en ningún punto del código.

Tres decisiones que quedaban pendientes y que este mapeo resuelve:

- **`orange` se mantiene separada.** VeRi la distingue, así que fusionarla
  rompería la compatibilidad. Además evita contaminar `red`, que es una clase
  mayoritaria y bien definida.
- **`pink` y `purple` se descartan** por R4: no existen en VeRi y no tienen
  vecina cromática natural. Se declara el volumen descartado de VCoR.
- **`silver` de VCoR va a `gray`**, por R1 y por la ausencia de la clase en VeRi.

**Salvedad que sigue abierta.** La taxonomía está congelada, pero la regla **R3**
todavía puede dispararse: si los conteos de VCoR dejan a `golden`, `brown` u
`orange` con muy pocas muestras, hay que revisar si son entrenables. Esa
verificación se hace en la Fase 1B.2 y, si obliga a una fusión, se documenta como
una desviación explícita de la taxonomía de VeRi, con su consecuencia sobre la
comparabilidad entre datasets.

## 0.3.3.ter Verificación perceptual de las fusiones (CIELAB)

**Hecha el 2026-09-19** (notebook 07). Motivo: en la inspección visual del
notebook 05, `golden` no parecía dorado. La sospecha resultó correcta.

**Nota de método, que importa.** Un primer intento (notebook 06) midió las
distancias usando el **tono HSV** y dio resultados sin sentido: marcó `brown` y
`golden` como incoherentes, con todas las entradas de VeRi cayendo en el mismo
rango angular que `black`, `white` y `gray`. La causa es que **el tono no existe
cuando la saturación es baja**, y ahí el promedio angular es ruido. Se rehízo en
**CIELAB**, donde `a*` y `b*` tienden a 0 en los neutros sin ángulo espurio.

Segunda corrección: las fusiones se miden **dentro de cada dataset**. Mezclarlos
hace que la brecha de croma entre VeRi y VCoR (2×) domine la dispersión y marque
como incoherentes clases que no tienen ninguna fusión.

### Resultado

| Par | Distancia CIELAB | Lectura |
|---|---|---|
| `beige` ↔ `tan` | **0,8** | Por debajo del umbral de percepción (2,3): **son el mismo color** |
| `gold` ↔ `beige` | 17,7 | Claramente distinto |
| `gold` ↔ `tan` | 18,4 | Claramente distinto |
| *(referencia)* `white` ↔ `gray` | 13,0 | Dos clases que mantenemos separadas |
| *(referencia)* `orange` ↔ `red` | 15,3 | Ídem |

Lo que separa a `gold` es el **croma**, no el matiz: 25,7 contra 7–9 de
`beige`/`tan` y 5,1 de `veri:golden`. Las cuatro tienen claridad parecida (52–57).

**Decisión: `gold` se descarta** (300 imágenes, 3,4% de VCoR). La clase `golden`
queda como `beige` + `tan` + `golden` de VeRi: neutros cálidos pálidos, coherente.

### Dos consecuencias a declarar en el informe

**1. El nombre `golden` es engañoso.** La clase agrupa beige, crema y champán —
no dorado metálico. Se conserva el nombre porque es el vocabulario de VeRi
(sección 0.3.2), pero el informe debe aclararlo.

**2. Predicción falsable, enunciada antes de entrenar:** `golden` se va a
confundir con `gray` **en VeRi**, porque ahí su croma es 5,1 — prácticamente
acromático. Se verifica en la matriz de confusión de la Fase 4.7.

### La otra fusión: `gray` = `grey` + `silver`

Distancia **13,0**, exactamente lo mismo que separa a `white` de `gray`. Es decir:
esa fusión también junta colores perceptualmente distintos.

Se mantiene porque **no hay alternativa**: VeRi no distingue plata (0.3.3.bis),
así que una clase `silver` separada no podría evaluarse entre datasets. La
diferencia con `gold` es que ahí sí había alternativa. Queda **cuantificada** en
la Fase 8.2 en lugar de declarada cualitativamente.

## 0.3.3.bis Registro de la verificación de VeRi

**Hecha el 2026-09-16** sobre el archivo `list_color.txt` del dataset descargado.
Queda asentado el resultado, porque condiciona el alcance del estudio:

| Verificación | Resultado |
|---|---|
| Clases de color en VeRi-776 | **10**: `yellow`, `orange`, `green`, `gray`, `red`, `blue`, `white`, `golden`, `brown`, `black` |
| ¿Distingue `silver` de `gray`? | **No.** No existe clase `silver` |
| ¿Tiene `pink` / `purple`? | No |
| ¿Mantiene `orange` separado? | Sí |
| ¿Separa `golden` de `brown`? | Sí |

**Consecuencias, ya incorporadas en 0.3.2 y 0.3.3:**

- La frontera de tres vías blanco/plata/gris **no es estudiable**. Se reduce a la
  frontera de dos vías **blanco ↔ gris**, que conserva el fenómeno de interés (el
  desplazamiento de la frontera acromática con el balance de blancos).
- Las etiquetas acromáticas de VeRi están **contaminadas con plata**, distribuida
  entre `gray` y `white` de forma probablemente inconsistente. Esto es una fuente
  de ruido en el ground truth del estudio de generalización y **se declara en la
  Fase 8.2** como limitación.
- No hace falta activar MIO-TCD como respaldo: la taxonomía de VeRi es utilizable.

## 0.3.4 Alcance de la taxonomía

Las mismas clases finales se usan en los tres contextos, sin excepción:

- Entrenamiento y evaluación del clasificador sobre VCoR (Fase 4).
- Predicción del sistema integrado sobre recortes de video (Fase 5).
- **Anotación manual del ground truth de color** (Fase 6.1).

Si al anotar el video aparece un color que no entra en ninguna clase, **no se
agrega una clase**: se marca el vehículo como `no_anotable` y se excluye del
denominador de la métrica de color, declarando cuántos fueron.

---

# 0.4 Métricas

## 0.4.1 Tabla maestra

| Componente | Métrica primaria | Métricas secundarias |
|---|---|---|
| Conteo | **F1 de eventos** (correspondencia evento a evento) | Precisión, recall, FP y FN por separado |
| Conteo | Error absoluto y porcentual del total, **global y por sentido** | Error absoluto medio por intervalo de 1 min |
| Color (aislado, VCoR) | **Macro-F1** | Accuracy global, accuracy por clase, accuracy top-2, matriz de confusión |
| Color (en sistema) | Accuracy y macro-F1 **condicionados a vehículos correctamente contados** | Matriz de confusión sobre recortes reales |
| Velocidad | **Error absoluto medio en km/h** | Error porcentual medio, test de sesgo vs. distancia a la cámara |
| Rendimiento | **FPS end-to-end** en Colab T4 | Tiempo por etapa (detección / tracking / color), tiempo total del clip |
| Generalización | **Degradación relativa** entre cámaras vistas y cámara no vista, por métrica | Tiempo de calibración manual de la cámara nueva (Fase 6.8.3) |

## 0.4.2 Por qué el total no alcanza

Comparar solamente los totales es engañoso: un falso positivo y un falso
negativo se cancelan y el total parece perfecto habiendo fallado dos veces. Por
eso la métrica primaria de conteo es la **correspondencia evento a evento**.

## 0.4.3 Protocolo de correspondencia evento a evento

Define qué cuenta como acierto. Es la definición más importante de toda la Fase
0 después de la del evento de cruce.

| Parámetro | Valor | Motivo |
|---|---|---|
| Ventana temporal de emparejamiento | **± 1,0 s** | A 25–30 FPS son ~25–30 frames. Tolera el desfasaje entre el frame en que el sistema dispara el cruce y el frame que el anotador humano marcó, sin llegar a emparejar dos vehículos distintos en tráfico de densidad media |
| Restricción de sentido | El emparejamiento **solo** se permite entre eventos del mismo sentido | Un evento del sentido correcto emparejado con uno del sentido contrario sería un acierto falso que oculta dos errores |
| Restricción de categoría | **Ninguna** | La clase es un resultado secundario (0.2.2). Un vehículo contado con la categoría equivocada es un acierto de conteo y un error de clasificación, y se mide aparte |
| Algoritmo | Emparejamiento **de costo mínimo** (Hungarian) sobre la diferencia temporal absoluta, dentro de la ventana | Un emparejamiento voraz por orden temporal produce resultados distintos según el orden de recorrido. El óptimo global es reproducible y no depende del orden |
| Cardinalidad | Uno a uno estricto | Un evento anotado empareja con a lo sumo un evento detectado |

Con eso quedan definidos:

- **TP**: evento detectado emparejado con un evento anotado.
- **FP**: evento detectado sin emparejar → doble conteo, falso positivo del
  detector, o cruce espurio de la lógica.
- **FN**: evento anotado sin emparejar → vehículo no detectado, oclusión, o
  fallo del tracking.

Y las métricas: `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`,
`F1 = 2·P·R/(P+R)`.

## 0.4.4 Nota sobre el macro-F1 en color

El macro-F1 es **obligatorio** y no opcional: con blanco, negro y gris cubriendo
la mayoría del dataset, un modelo que ignore por completo las clases
minoritarias puede exhibir una accuracy global alta y ser inútil. El macro-F1
promedia el F1 por clase sin ponderar por frecuencia, y por lo tanto penaliza
ese comportamiento. Se reportan **ambos**, y cuando difieran mucho se comenta
por qué.

## 0.4.5 Piso de error

Ninguna diferencia menor que el error de anotación propio (medido en la Fase
6.3) se reporta como mejora. Si el ground truth tiene un 2 % de error, una
mejora del 1 % es ruido. El valor medido en 6.3 se cita explícitamente cada vez
que se comparan dos configuraciones.

---

# 0.5 Protocolo de datos

## 0.5.1 Regla crítica: los splits se hacen POR CÁMARA, nunca por frame

Este es el error metodológico que invalida por completo un estudio de
generalización.

Con una cámara fija, dos frames separados por medio segundo son prácticamente
idénticos. Si se juntan todos los frames de todas las cámaras y se hace una
partición aleatoria, frames de la misma cámara y la misma secuencia caen
simultáneamente en entrenamiento y en test: el modelo memoriza el fondo y
devuelve una métrica altísima que no mide nada.

**Protocolo obligatorio: leave-one-camera-out.** Se desarrolla con un conjunto
de cámaras y se evalúa sobre una cámara nunca vista.

## 0.5.2 Asignación de cámaras

| Identificador | Rol | Cuándo se puede mirar |
|---|---|---|
| `cam_A` | Desarrollo | Siempre |
| `cam_B` | Desarrollo | Siempre |
| `cam_C` | Desarrollo | Siempre |
| `cam_D` | **Reservada — no vista** | **Fase 6 y no antes** |

Las características concretas de cada cámara se completan en la Fase 1A.4
`[A CONGELAR EN FASE 1A]`. El criterio de selección del conjunto es que las
cámaras **difieran** en los ejes que provocan el desplazamiento de dominio —
ángulo y altura, resolución y compresión, y sobre todo **balance de blancos y
respuesta cromática del sensor**— porque si son todas parecidas el estudio no
tiene nada que mostrar.

Sobre ese último eje conviene tener presente el punto que da sentido a todo el
trabajo: **en clasificación de color, el eje que varía entre cámaras es
exactamente el eje que define la etiqueta.** Un vehículo plata bajo una cámara
con balance de blancos cálido se ve beige. Por eso se espera que el detector
tolere el cambio de cámara razonablemente bien y el clasificador de color mucho
peor.

## 0.5.3 Alcance de la reserva de `cam_D`

La cámara reservada no se mira. En concreto, **antes de la Fase 6 está prohibido**:

- Ajustar umbrales de confianza, IoU o tamaño mínimo mirando `cam_D`.
- Elegir hiperparámetros del clasificador mirando `cam_D`.
- **Calibrar la línea de conteo, la ROI o la homografía de `cam_D`.**
- Inspeccionar visualmente sus frames "solo para ver si el detector anda".

La última es la tentación real y la más fácil de racionalizar. La calibración
geométrica de `cam_D` se hace en la Fase 6.8.3, **cronometrada**, porque el
tiempo que lleva es la medición directa de la parte del sistema que no
generaliza, y eso es un resultado en sí mismo.

**Qué sí está permitido en la Fase 1.** Hay una tensión real: para aceptar
`cam_D` como cámara válida hay que verificar que cumple los criterios de
calidad, y eso exige mirarla. Se resuelve así:

| Permitido en Fase 1 | Prohibido hasta Fase 6 |
|---|---|
| Verificar estabilidad de cámara | Correr el detector sobre ella |
| Medir su huella cromática (ratios R/G, B/G) | Dibujar la línea de conteo |
| Registrar metadatos | Definir la ROI |
| Confirmar iluminación y densidad | Elegir umbrales de confianza, IoU o tamaño |
| Recortar los clips | Medir puntos para la homografía |
| | Inspeccionar frames "para ver si va a andar" |

**El criterio que separa las dos columnas es la intención:** *caracterizar* la
cámara está bien; *adaptar el sistema a ella* es la fuga. Todo lo de la columna
derecha es precisamente lo que se cronometra en la Fase 6.8.3 como medida de lo
que el sistema **no** generaliza.

**Mecanismo de cumplimiento:** `cam_D` vive en una carpeta separada en Drive
(`data/raw/cam_D/`) que no se monta ni se lista en los notebooks de las Fases
1–5. El archivo `configs/splits_camaras.yaml` declara la asignación y es la
única fuente de verdad.

## 0.5.4 Partición dentro de las cámaras de desarrollo

Para cada cámara de desarrollo se separan **tramos temporales disjuntos**, no
frames sueltos:

| Split | Uso | Separación mínima |
|---|---|---|
| `dev` | Calibrar línea, ROI, umbrales, `δ`, parámetros del tracker | — |
| `eval` | Evaluación cuantitativa de la Fase 6 | ≥ 5 min de separación temporal respecto de `dev` |

El split `eval` se **congela desde la Fase 1** y no se mira hasta la Fase 6. Si
se ajustan parámetros mirando `eval`, los resultados finales no significan nada.

La separación de 5 minutos no es arbitraria: dos tramos contiguos comparten
condiciones de iluminación, densidad de tráfico y hasta vehículos individuales.

## 0.5.5 Partición de VCoR

| Parámetro | Valor |
|---|---|
| Proporción | 70 % train / 15 % validación / 15 % test |
| Estratificación | Por clase final (post-mapeo de 0.3), obligatoria |
| Semilla | **42**, fijada globalmente |
| Persistencia | `data/vcor/splits.csv` con columnas `ruta_relativa, clase_final, split` |
| Regeneración | **Prohibida.** El CSV se genera una vez y se versiona |
| Verificación de fuga | Control de duplicados por hash del archivo de imagen entre splits |

El control de duplicados por hash no es paranoia: los datasets de imágenes
recolectados de la web suelen contener la misma imagen repetida con nombres
distintos, y si una copia cae en train y otra en test, el test está contaminado.

## 0.5.6 Instanciación de la regla por dataset

La regla 0.5.1 se aplica distinto en cada dataset, porque cada uno expone (o no)
la instalación física de origen. La tabla completa con las trampas de cada uno
está en `01_datasets.md`, sección 7. Resumen normativo:

| Dataset | Unidad de partición |
|---|---|
| VCoR | Imagen (estratificado). **No admite estudio entre cámaras** |
| VeRi-776 | **Cámara** (leave-one-camera-out, 5 folds rotativos) |
| AI City Track 1 | **Vista de cámara** |
| UA-DETRAC | **Ubicación**, no secuencia (100 secuencias en 24 ubicaciones) |

**Regla general:** la unidad de partición es la **instalación física**, nunca el
frame ni la imagen individual. Los datasets que no identifican instalaciones
(VCoR, MIO-TCD) por eso mismo **no pueden sostener un estudio de generalización
entre cámaras**, y no se los usa para eso.

### Superposición de identidades en VeRi: por qué se acepta

En VeRi el mismo vehículo aparece en 2 a 18 cámaras, y **medido sobre el dataset
el solapamiento es del 100%**: todo vehículo de cualquier cámara aparece también
en otra. No es casualidad, es construcción: VeRi es un dataset de
re-identificación, hecho para que cada auto se vea desde varias cámaras.
Identidad y cámara están completamente cruzadas.

Consecuencia: una regla del tipo "excluir del entrenamiento los vehículos
presentes en la cámara reservada" **eliminaría el 100% de los datos de
entrenamiento**. Es inaplicable sobre este dataset.

**La solución no es eliminar la superposición sino no depender de ella**, con
tres conjuntos de test que responden preguntas distintas:

| Conjunto de test | Qué mide | Superposición de identidades |
|---|---|---|
| Cámara reservada de VeRi (5 folds) | Cambio de **cámara** dentro de la misma red de instalaciones | Sí, y es aceptable: lo que se aísla es el sensor |
| Split de test de **VCoR** | Cambio de **dominio** completo — otro país, otro parque automotor, otro pipeline de captura | **Ninguna**, por construcción |
| Recortes reales anotados (Fase 5.6) | El número realista de despliegue | Ninguna |

**El número principal de generalización sale del test de VCoR**, donde no hay
ningún vehículo compartido. Con eso, la superposición dentro de VeRi deja de ser
un problema: no sostiene ninguna afirmación central.

Precisión que el informe debe respetar: testear en otro dataset **no mide cambio
de cámara**, mide cambio de dominio, que empaqueta cámara + país + flota +
captura. Son dos afirmaciones distintas y se reportan separadas; se espera que la
segunda degrade más, y la diferencia entre ambas es informativa.

**Disciplina de splits de VCoR:** su split de `train` puede entrar al
entrenamiento y su split de `test` es siempre conjunto de test. Son disjuntos, así
que no hay contradicción — pero no se mezclan nunca.

## 0.5.7 Riesgos de plataforma y mitigación

| Riesgo | Mitigación |
|---|---|
| El disco de la sesión de Colab se borra al reconectar | Datos, splits y checkpoints en Drive **desde el primer momento** |
| Descargar datasets públicos completos consume horas y llena el disco | Bajar **solo las secuencias necesarias**, nunca el dataset entero |
| Desconexión durante el entrenamiento | Checkpoint por época en Drive, con reanudación |

---

# 0.6 Convenciones del proyecto

Decisiones sin contenido científico pero que evitan horas de retrabajo.

## 0.6.1 Semilla global

`SEED = 42`, fijada en NumPy, Python `random`, PyTorch (CPU y CUDA) y en el
generador de los `DataLoader`. Se declara en `configs/base.yaml`.

## 0.6.2 Identificación de cámara

Toda muestra derivada de video —frame, recorte de vehículo, evento de cruce,
fila de anotación— **arrastra su `camera_id`**. Sin esa columna, el estudio de
generalización no se puede hacer a posteriori, y reconstruirla es imposible.

## 0.6.3 Esquema del CSV de eventos de cruce

Salida de la Fase 3 y entrada de las Fases 5, 6 y 7. Congelado acá para que las
fases no negocien el formato entre sí:

| Columna | Tipo | Descripción |
|---|---|---|
| `camera_id` | str | `cam_A` … `cam_D` |
| `clip_id` | str | Identificador del clip de origen |
| `split` | str | `dev` / `eval` |
| `track_id` | int | ID asignado por el tracker |
| `frame` | int | Número de frame del cruce |
| `timestamp_s` | float | `frame / fps` |
| `direction` | str | `dir_1` / `dir_2` |
| `coco_class` | str | `car` / `motorcycle` / `bus` / `truck` |
| `category` | str | `liviano` / `moto` / `pesado` |
| `bbox_x1,y1,x2,y2` | int | Bounding box en el frame del cruce |
| `det_conf` | float | Confianza de la detección |
| `speed_kmh_mean` | float | Velocidad media (Fase 3.11); vacío si no hay homografía |
| `speed_kmh_max` | float | Velocidad máxima |
| `color_pred` | str | Clase de color asignada (Fase 5); vacío en Fase 3 |
| `color_conf` | float | Confianza del color agregado |
| `n_frames_color` | int | Cuántos frames se agregaron para decidir el color |

Los campos de las fases posteriores existen desde el principio, vacíos. Agregar
columnas más tarde rompe todo lo que ya leía el archivo.

## 0.6.4 Nomenclatura de archivos

```
{camera_id}_{clip_id}_{split}.mp4          video
{camera_id}_{clip_id}_{split}_events.csv   eventos de cruce
{camera_id}_{clip_id}_{split}_gt.csv       ground truth manual
{camera_id}_crops/{clase}/{track_id}_{frame}.jpg   recortes
```

## 0.6.5 Geometría por cámara

Un archivo por cámara en `configs/geometry/{camera_id}.yaml`, conteniendo línea
de conteo, ROI, umbrales de tamaño mínimo, `δ`, y matriz de homografía con los
puntos de referencia y sus distancias reales. **Nunca hardcodeado en el
código**: la reconfiguración por cámara es uno de los resultados del trabajo y
tiene que ser visible como dato, no enterrada en un script.

---

# Criterio de finalización de la Fase 0

El plan lo define así: ante cualquier situación del video se puede responder sin
dudar si se cuenta o no, consultando el documento. La verificación es esta
tabla — si alguna fila no se puede responder, la Fase 0 no está terminada.

| Situación | Respuesta | Referencia |
|---|---|---|
| Un auto frena exactamente sobre la línea, espera el semáforo y avanza | Se cuenta **una** vez, al salir de la banda por el otro lado | 0.1.3 |
| Un auto frena sobre la línea y el bounding box tiembla 15 frames | No genera cruces: oscila dentro de `BANDA` sin cambiar el estado confirmado | 0.1.3 |
| Una camioneta está tapada a medias por un colectivo al cruzar | Si el tracker mantiene el ID y el punto de referencia cruza, se cuenta. Si el track se parte, será FP o FN en la Fase 6.5 y se atribuye en 6.6 | 0.1.5, 0.4.3 |
| Un vehículo cruza, retrocede y vuelve a cruzar | Se cuenta una vez: el ID ya está en `ids_contados`. El segundo cruce va a `cruces_descartados.csv` | 0.1.5 |
| El track se pierde sobre la línea y reaparece del otro lado con ID nuevo | El ID nuevo no tiene estado confirmado `LADO_NEG`, así que no se cuenta → FN | 0.1.3, 0.2.3 |
| Una pick-up: ¿`car` o `truck`? | Lo que diga el detector. Ambas caen en el conteo total; la categoría se reporta con la advertencia de confusión | 0.2.2 |
| Un auto estacionado sobre la línea durante todo el clip | No se cuenta: nunca cambia de estado confirmado. Además la ROI debería enmascararlo | 0.2.3, 0.1.3 |
| Una moto circula entre dos autos y se ve 4 frames | Edad mínima 5 frames → no se cuenta → FN, atribuido a oclusión en 6.6 | 0.1.3 |
| Un auto plata | Se anota `gray`. No existe clase `silver` en la taxonomía del proyecto | 0.3.3 |
| Un auto que parece plata pero podría ser blanco | Se anota lo que se ve, entre `white` y `gray`. Es la frontera difícil por definición y no se fusionan esas dos clases | 0.3.2 R1 |
| Un auto envuelto en publicidad multicolor | `no_anotable`, excluido del denominador de color y declarado | 0.3.4 |
| Un vehículo circula por la calle lateral, lejos de la línea | La proyección cae fuera del segmento → no se cuenta | 0.1.3 |
| Un colectivo y un auto cruzan juntos | El punto medio del borde inferior hace que ambos cruzasen "en el mismo lugar" pese a la diferencia de altura | 0.1.2 |
| El detector marca dos cajas sobre un camión con remolque | Un ID = un vehículo. La caja extra es FP y se registra como tal | 0.2.3 |
| Quiero ver rápido si el detector anda en `cam_D` | **Prohibido** hasta la Fase 6 | 0.5.3 |
| El macro-F1 de color es 0,52 y la accuracy 0,81 | Se reportan ambos y se comenta que la brecha indica mal desempeño en clases minoritarias | 0.4.4 |
| El sistema mejora 1,2 % con una ablación | No se reporta como mejora si el error de anotación de 6.3 es mayor | 0.4.5 |

---

# Registro de cambios

| Versión | Fecha | Cambio | Motivo | Resultados invalidados |
|---|---|---|---|---|
| 1.4 | 2026-09-19 | **`gold` de VCoR se descarta** (nueva 0.3.3.ter). `golden` = `beige` + `tan` + `golden` de VeRi. Queda cuantificada la fusión `gray` = `grey` + `silver` | Medición en CIELAB (notebook 07): `beige` ↔ `tan` = 0,8 (bajo el umbral de percepción), `gold` a 17,7 de ambos — más que `white` ↔ `gray` (13,0). Lo separa el croma: 25,7 contra 7–9 | Ninguno (no había resultados aún). Obliga a regenerar `configs/base.yaml` y `data/splits/indice_unificado.csv` |
| 1.3 | 2026-09-17 | Reescrita la 0.5.6: se **retira** la regla de excluir del entrenamiento los vehículos de la cámara reservada, y se reemplaza por el esquema de **tres conjuntos de test**. Añadida la disciplina de splits de VCoR | Medido sobre VeRi, la superposición de identidades entre cámaras es del **100%** — la regla eliminaría todos los datos de entrenamiento. La solución es que el número principal de generalización salga del test de VCoR, donde no hay superposición, en lugar de intentar eliminarla dentro de VeRi | Ninguno (no había resultados aún) |
| 1.2 | 2026-09-16 | **Taxonomía de color congelada en las 10 clases de VeRi-776** (0.3.2, 0.3.3). `silver` desaparece (VCoR `silver` → `gray`); `golden` y `brown` quedan separadas; `orange` se mantiene separada; `pink` y `purple` descartadas. Se adopta la ortografía `gray`. Registro de la verificación de VeRi en 0.3.3.bis | El estudio de generalización entre cámaras solo es posible sobre VeRi, así que el espacio de etiquetas lo fija el dataset que lo sostiene. La compatibilidad entre datasets vale más que la granularidad de la frontera acromática | Ninguno (no había resultados aún). **Invalidaría** cualquier resultado previo con 9 clases o con `beige_marron` |
| 1.1 | 2026-09-16 | Nueva 0.2.4 (mapeo de taxonomías de los datasets de GT); nueva 0.3.3.bis (clases finales aplicables a VeRi-776 + verificación `silver`/`grey`); tabla de permitido/prohibido sobre `cam_D` en 0.5.3; nueva 0.5.6 (instanciación de la regla de partición por dataset, incluida la fuga por ID de vehículo en VeRi); 0.5.6 anterior renumerada a 0.5.7 | Selección de datasets (ver `01_datasets.md`). Ninguna definición previa se modificó: solo se agregaron instanciaciones concretas | Ninguno |
| 1.0 | 2026-09-15 | Aprobada sin cambios. Fase 0 cerrada | Revisión completa del autor | — |
| 0.1 | 2026-09-15 | Versión inicial | — | — |

---

# Valores pendientes de congelar

Inventario de control. Cada fila se completa una vez, en la fase indicada, y
después es inmutable.

| Ítem | Fase | Referencia |
|---|---|---|
| Semiancho de la banda `δ`, por cámara | 3 | 0.1.3 |
| Asignación de `dir_1` / `dir_2` por cámara, con captura | 3 | 0.1.4 |
| Coordenadas de la línea, ROI y umbrales, por cámara | 2–3 (`cam_D` en 6.8.3) | 0.6.5 |
| ~~Mapeo de las clases de color~~ | ~~1B.3~~ | **CONGELADO en v1.2** — 0.3.3 |
| ~~Verificación `silver` / `gray` en VeRi~~ | ~~1B~~ | **HECHA** — 0.3.3.bis |
| ~~Decisión sobre `orange`, `pink`, `purple`~~ | ~~1B.3~~ | **RESUELTA en v1.2** — 0.3.3 |
| ~~Control R3 y coherencia de las fusiones~~ | ~~1B.2~~ | **HECHO en v1.4** — 0.3.3.ter |
| Metadatos de las 4 cámaras y asignación de roles | 1A.4–1A.5 | 0.5.2 |
| Puntos de referencia de la homografía y sus distancias reales | 3.9 | 0.6.5 |
| Error de anotación propio | 6.3 | 0.4.5 |
