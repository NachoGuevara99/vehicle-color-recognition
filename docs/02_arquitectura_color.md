# Arquitectura propia para clasificación de color

**Proyecto:** Conteo de vehículos y clasificación de color en intersección
**Versión:** 1.0
**Fecha:** 2026-09-16
**Documentos relacionados:** `00_definiciones_operativas.md` (taxonomía y métricas),
`01_datasets.md` (datos)

---

## Decisión

**Se diseña e implementa una red propia para la clasificación de color**, en lugar
de usar únicamente un backbone preentrenado con la cabeza reemplazada.

Esto modifica la Fase 4.2 del plan maestro, que preveía "arquitectura chica
preentrenada en ImageNet, reemplazando la capa de clasificación". El backbone
preentrenado **no se descarta**: pasa de ser el modelo principal a ser el punto
de comparación.

---

## 1. Por qué el color es un caso donde tiene sentido entrenar desde cero

No es una decisión pedagógica: hay tres razones técnicas.

**1.1 El color es una característica de bajo nivel.** ImageNet enseña bordes,
texturas, formas y semántica. Casi nada de eso hace falta acá: no se necesita
entender que el objeto es un automóvil para decidir que es rojo. La mayor parte
de la capacidad de un backbone preentrenado es, para esta tarea, capacidad
desperdiciada — y capacidad desperdiciada es sobreajuste.

**1.2 El preentrenamiento puede ser activamente contraproducente.** Muchas
recetas estándar de entrenamiento en ImageNet incluyen *jitter* de color como
aumentación, es decir, entrenan al modelo para que sea **invariante al color**.
Partir de esos pesos significa partir de una representación deliberadamente
entrenada para descartar la señal que acá *es* la etiqueta. Es el mismo problema
que la Fase 4.4 advierte sobre la aumentación, pero heredado del
preentrenamiento.

**1.3 Es computacionalmente barato.** El color no requiere resolución espacial.
Con recortes de 64×64 y una red de tres bloques convolucionales, el
entrenamiento es de minutos en la T4 gratuita de Colab, lo que permite iterar y
correr las ablaciones internas de la sección 5.

---

## 2. Principio de diseño

**Cada decisión de arquitectura tiene que salir de una propiedad del problema, y
cada una tiene que ser verificable con una ablación.** Una CNN genérica chica no
es una contribución; una CNN cuyas decisiones se justifican y se miden, sí.

Las cuatro decisiones son: la representación de entrada, la profundidad, la
forma del pooling, y el mecanismo de atención espacial.

---

## 3. Especificación

### 3.1 Entrada: 7 canales

```
R, G, B, sin(H), cos(H), S, V        →  64 × 64 × 7
```

**Justificación.** El tono (*hue*) es literalmente el eje que define la etiqueta.
Darlo explícitamente le ahorra a la red aprender la transformación no lineal de
RGB a HSV, que es información disponible de forma gratuita. Se conserva RGB
porque HSV se degrada mal con baja saturación, y las clases acromáticas
(`white`, `gray`, `black`) son las mayoritarias.

**Detalle crítico: el tono es circular.** El hue va de 0 a 360 y *envuelve*: el
rojo está tanto en 0 como en 359. Alimentar el hue crudo como un canal escalar
le presenta a la red dos valores máximamente distintos para el mismo color. Por
eso se descompone en **`sin(H)` y `cos(H)`**, que es la codificación correcta de
una variable angular. Es un error fácil de cometer y que degradaría justamente la
clase `red`.

**Segundo detalle de implementación:** las aumentaciones de brillo, contraste y
balance de blancos se aplican **antes** de calcular HSV, no después. Si se
aplican después, los canales RGB y HSV de la misma muestra dejan de ser
coherentes entre sí.

### 3.2 Tronco convolucional: poco profundo

| Bloque | Operaciones | Salida |
|---|---|---|
| 1 | Conv 3×3 (32) → BN → ReLU → Conv 3×3 (32) → BN → ReLU → MaxPool 2 | 32×32×32 |
| 2 | Conv 3×3 (64) → BN → ReLU → Conv 3×3 (64) → BN → ReLU → MaxPool 2 | 16×16×64 |
| 3 | Conv 3×3 (128) → BN → ReLU → Conv 3×3 (128) → BN → ReLU → MaxPool 2 | 8×8×128 |

**Justificación.** Tres bloques bastan para una tarea de bajo nivel. Más
profundidad agrega parámetros que la tarea no necesita y datos que no tenemos
(VeRi aporta solo 776 vehículos distintos, ver `01_datasets.md` sección 2).

### 3.3 Rama de atención espacial

Del mapa de características `F ∈ R^(8×8×128)` sale un mapa de pesos:

```
A = Conv 1×1 (128 → 1)  sobre F        →  8×8×1
W = sigmoid(A) / Σ sigmoid(A)           →  8×8×1,  Σ W = 1
```

**Justificación, y es la decisión más importante.** El recorte de un vehículo
incluye asfalto, sombra proyectada, vidrios y neumáticos — todo ello sin
información de color de la carrocería, y todo ello *dependiente de la cámara*.
La Fase 4.9.1 del plan identifica exactamente este riesgo: si el modelo se apoya
en el fondo, aprendió un atajo espurio, y eso explica la degradación en una
cámara nueva porque el fondo es lo que más cambia entre instalaciones.

La rama de atención le da a la red un **mecanismo explícito para no mirar el
fondo**: aprende qué posiciones cuentan y recién después promedia. En lugar de
descubrir a posteriori con Grad-CAM que el modelo miraba donde no debía, la
arquitectura tiene una vía para evitarlo.

**Beneficio colateral:** `W` es directamente visualizable. Se puede superponer
sobre el recorte y comparar contra los mapas de Grad-CAM del modelo
preentrenado. Eso conecta la arquitectura con la Fase 4.9.3 sin trabajo extra.

**Riesgo conocido: colapso del mapa.** Un mapa de atención puede degenerar y
concentrarse en un único píxel, lo que anula el pooling y hace la predicción
frágil. Por eso se usa **sigmoid con normalización L1 en lugar de softmax
espacial**: produce mapas más suaves y menos propensos a colapsar. Si aun así
colapsa, la mitigación es agregar un premio a la entropía del mapa en la
pérdida. Hay que **verificar visualmente** que los mapas no sean picudos, en las
primeras corridas.

### 3.4 Pooling global ponderado: media y desvío

```
μ    = Σ_ij  W_ij · F_ij                        →  128
σ    = sqrt( Σ_ij  W_ij · (F_ij − μ)²  + ε )    →  128
z    = [μ ; σ]                                  →  256
```

**Justificación.** El color es una propiedad **global** del objeto, no
localizada: no importa *dónde* está el rojo, importa que la distribución de
valores sea roja. Un pooling global es la operación correcta, y descartar la
estructura espacial en ese punto es deliberado, no una simplificación.

**Por qué también el desvío.** La media sola no distingue un vehículo de color
uniforme de uno con reflejos especulares fuertes. El desvío captura esa
dispersión, y los reflejos especulares son una de las confusiones que la Fase
4.8 anticipa explícitamente. Es un canal de información que el pooling promedio
estándar tira a la basura.

El `ε` dentro de la raíz no es cosmético: sin él, el gradiente de la raíz
cuadrada explota cuando la varianza tiende a cero, que es exactamente el caso de
un vehículo de color plano.

### 3.5 Cabeza

```
Linear 256 → 128 → ReLU → Dropout(p) → Linear 128 → 10
```

### 3.6 Tamaño del modelo

| Componente | Parámetros aprox. |
|---|---|
| Bloque 1 | 11 k |
| Bloque 2 | 55 k |
| Bloque 3 | 221 k |
| Atención | 0,1 k |
| Cabeza | 34 k |
| **Total** | **≈ 320 k** |

Para comparar: ResNet18 tiene del orden de 11 M de parámetros, **unas 35 veces
más**. Si nuestra red queda competitiva con 35× menos parámetros, eso es un
resultado en sí mismo y refuerza el argumento 1.1.

---

## 4. Protocolo de entrenamiento

| Ítem | Valor | Nota |
|---|---|---|
| Semilla | 42 | De `configs/base.yaml` |
| Entrada | 64×64 | Ablación de resolución pendiente |
| Pérdida | Entropía cruzada **con ponderación de clases** | Fase 4.5. El desbalance es fuerte |
| Optimizador | AdamW | |
| Tasa de aprendizaje | ~3e-3, decaimiento cosenoidal | Más alta que en fine-tuning: la red parte de cero |
| Batch | 128 | Recortes chicos, entra cómodo en la T4 |
| Early stopping | Sobre macro-F1 de validación, **no** sobre accuracy | Coherente con 0.4.4 |
| Checkpoints | En Drive, por época, con reanudación | Anexo B del plan |
| Aumentaciones seguras | Flip horizontal, recorte aleatorio, brillo/contraste, jitter **leve** de balance de blancos | Fase 4.4 |
| Aumentaciones prohibidas | **Rotación de tono**, escala de grises, saturación extrema | Destruyen la etiqueta |

**No hay estrategia de dos etapas** (congelar backbone y después descongelar):
eso aplica a transfer learning y acá no hay nada preentrenado que congelar.

---

## 5. Ablaciones

### 5.1 Internas — validan cada decisión de diseño

Sin estas, las justificaciones de la sección 3 son retórica. Con estas, son
empíricas. Cada fila cambia **una sola cosa**.

| Ablación | Qué decisión valida |
|---|---|
| RGB solo vs. RGB + HSV | 3.1 — la entrada de 7 canales |
| Hue crudo vs. `sin(H)`/`cos(H)` | 3.1 — la codificación circular del tono |
| Sin atención (pooling uniforme) vs. con atención | **3.3 — la decisión central** |
| Solo media vs. media + desvío | 3.4 — el pooling de estadísticas |
| 2 / 3 / 4 bloques | 3.2 — la profundidad |
| Resolución 32 / 64 / 96 | Cuánta resolución necesita el color |

### 5.2 Comparación principal

| Modelo | Rol | Parámetros |
|---|---|---|
| Baseline HSV (no aprendido, Fase 4.1) | Piso. Sin esto la red no demuestra nada | 0 |
| **Nuestra CNN** | **La contribución** | ≈ 320 k |
| ResNet18 preentrenado, cabeza reemplazada | Techo de referencia | ≈ 11 M |

Las tres se evalúan con el mismo protocolo: accuracy, macro-F1, accuracy por
clase, matriz de confusión y top-2 (definiciones 0.4.1).

### 5.3 Ablaciones de generalización

Las que ya estaban previstas, ahora aplicadas a los tres modelos:

- Normalización de color gray-world activada / desactivada.
- Aumentación de dominio activada / desactivada.
- **Leave-one-camera-out sobre VeRi-776**, con folds rotativos: la tabla
  principal del estudio (Fase 6.8.4).

La pregunta interesante, y que solo se puede responder teniendo las tres:
**¿degrada menos nuestra red que el preentrenado al pasar a una cámara nueva?**
Si la rama de atención efectivamente evita el fondo, debería degradar menos,
aunque su accuracy en dominio sea algo más baja. Ese sería el resultado más
fuerte del trabajo, y es una hipótesis falsable enunciada antes de medir.

---

## 6. Riesgos

| Riesgo | Probabilidad | Mitigación / lectura |
|---|---|---|
| La red pierde contra el preentrenado | Media | Es un resultado reportable. Con las ablaciones de 5.1 se puede explicar *por qué*, que es más valioso que ganar sin entender |
| El mapa de atención colapsa a un píxel | Media | Sigmoid + L1 en lugar de softmax; verificación visual temprana; premio a la entropía si hace falta |
| Sobreajuste por poca diversidad de etiquetas | Media-alta | VeRi tiene 776 vehículos distintos. Mitiga: sumar VCoR (miles de vehículos), dropout, aumentación de dominio |
| Las clases minoritarias no se aprenden | Alta | Ponderación de clases; early stopping sobre macro-F1; reportar accuracy por clase |
| Gradiente inestable en el desvío ponderado | Baja | El `ε` dentro de la raíz |
| Incoherencia RGB/HSV por aumentar después de convertir | Media | Aumentar **antes** de calcular HSV. Verificar con una muestra visual |

---

## 7. Qué queda congelado y qué queda abierto

**Congelado** (cambiarlo invalida resultados previos):

- La taxonomía de 10 clases y los mapeos (definiciones 0.3.3).
- El protocolo de evaluación y las métricas (definiciones 0.4).
- Leave-one-camera-out sobre VeRi con exclusión de IDs de vehículo
  (definiciones 0.5.6).

**Abierto** (son hiperparámetros, se barren y se documentan):

- Resolución de entrada, cantidad de bloques y de canales.
- `p` de dropout, tasa de aprendizaje, tamaño de batch.
- Si hace falta el premio a la entropía del mapa de atención.
- Si se suma VCoR al entrenamiento (es la ablación de `01_datasets.md`).

---

## Registro de cambios

| Versión | Fecha | Cambio |
|---|---|---|
| 1.0 | 2026-09-16 | Versión inicial. Reemplaza la Fase 4.2 del plan maestro: arquitectura propia en lugar de backbone preentrenado como modelo principal |
