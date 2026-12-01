# Registro de Cacería de la Alucinación y Auditoría de IA Generativa

Este documento registra de manera verificable los errores, suposiciones falsas sobre datos reales, inconsistencias de configuración y omisiones detectadas al trabajar con herramientas de IA generativa durante el desarrollo del **Sistema Integrado de Transporte Inteligente (`RN-T3`)**, siguiendo los **6 campos obligatorios** de la rúbrica oficial.

---

## Resumen Maestro de Hallazgos

| ID | Módulo | Categoría | Hallazgo Detectado | Estado |
| :---: | :---: | :--- | :--- | :---: |
| **Hallazgo 1** | Módulo 3 (`modulo3_recsys`) | `Código y Configuración` | Parámetro de diversidad (`diversity_lambda`) declarado en `config/m3_recsys.yaml` pero no aplicado en inferencia (`predict.py`). | Verificado y corregido |
| **Hallazgo 2** | Módulo 1 (`modulo1_demanda`) | `Datos del mundo real` | Inconsistencia entre el diccionario oficial (`1` vs. `2`) y el tipo de dato textual real en la columna `tipo_despacho` de SuperTransporte. | Verificado (`[Prompt literal pendiente]`) |
| **Hallazgo 3** | Módulo 1 (`modulo1_demanda`) | `Código y Datos del mundo real` | Suposición de filtro SQL `WHERE tipo_despacho = '1'` que habría devuelto `0` registros al consultar la base real. | Verificado y corregido |
| **Hallazgo 4** | Módulo 1 (`modulo1_demanda`) | `Datos del mundo real y Partición Temporal` | Hueco estructural de cargue institucional en `2024` y `2025-12` (`< 2%` del flujo real) no advertido inicialmente antes de particionar. | Verificado (`[Transcripción literal pendiente]`) |
| **Hallazgo 5** | Módulo 2 (`modulo2_vision`) | `Datos y Conceptos` | Grupos con etiquetas mezcladas (`69.8 %` de las imágenes a umbral `0.70`) descritos como "ruido de etiquetas", cuando eran un artefacto del encadenamiento por enlace simple (`0.2 %` a `0.95`). | Verificado y corregido |

---

## Hallazgo 1 — Parámetro de diversidad (`diversity_lambda`) declarado en configuración pero no aplicado en inferencia
**Módulo:** Módulo 3 (`modulo3_recsys`) | **Categoría:** Código y Configuración

**1. Prompt utilizado (literal):**

> `hey chat, revisa por favor coherencia y que se cumpla todo lo que se pide en el trabajo 3, para el modulo 3. que se haga lo que se pide allí por favor. si hay algo por corregir, que sea de verdad importante.`

**2. Parte relevante de la respuesta de la IA:**

> **1. Lo que sí corregiría (importante, pero localizado):**  
> La configuración de diversidad no se está aplicando.  
> En `config/m3_recsys.yaml` tienes:  
> `diversity_lambda: 0.25 # Factor MMR para balancear relevancia vs. diversidad de categoría/estado`  
> Pero en `src/modulo3_recsys/predict.py`, las recomendaciones se ordenan directamente por puntuación:  
> `top_item_indices = np.argsort(-masked_scores, kind="mergesort")[:k_int]`  
> Es decir, el parámetro está declarado, pero no interviene en la selección.

**3. Cómo sospechamos del error:**  
Al cruzar los parámetros declarados en `config/m3_recsys.yaml` contra el código real de ordenamiento en `src/modulo3_recsys/predict.py` durante una auditoría de coherencia del Módulo 3, detectando que plantillas previas generadas con asistencia de IA habían dejado declarado un hiperparámetro MMR sin implementación efectiva.

**4. Evidencia que lo demuestra:**  
`diversity_lambda: 0.25` existía en `config/m3_recsys.yaml`, pero ninguna función de ranking (`src/modulo3_recsys/predict.py` ni `src/modulo3_recsys/evaluate.py`) lo leía ni implementaba re-ranking *Maximal Marginal Relevance* (MMR); el ranking se resolvía exclusivamente por `np.argsort(-masked_scores, kind="mergesort")[:k_int]`.

**5. Corrección aplicada:**  
Se auditó todo el pipeline de M3 confirmando que el parámetro no era utilizado en ninguna etapa y que, bajo la arquitectura *Two-Tower* implementada, no se requería re-ranking MMR para cumplir las especificaciones del módulo; se depuró/documentó la exclusión del parámetro muerto para evitar configuración engañosa frente al comportamiento real del código.

**6. Lección aprendida:**  
Verificar siempre mediante búsqueda cruzada (`grep` / auditoría de claves YAML) que cada hiperparámetro declarado en los archivos `.yaml` tenga un consumidor real en el código fuente, evitando parámetros "fantasma" heredados de iteraciones previas con IA.

---

## Hallazgo 2 — Inconsistencia entre el diccionario oficial y el tipo de dato real en `tipo_despacho`
**Módulo:** Módulo 1 (`modulo1_demanda`) | **Categoría:** Datos del mundo real

**1. Prompt utilizado (literal):**

En este caso no existe un prompt utilizado ya que es una verificación de los datos

**2. Qué sucedió**

> `tipo_despacho` (1 vs. 2): Según el diccionario oficial, cuando `tipo_despacho = 2` (tránsito), la terminal intermedia reporta únicamente los pasajeros que subieron allí, no el total del bus. Si sumas `tipo_despacho = 1` y `2` sin filtrar o distinguir, mezclas viajes completos desde origen con abordajes parciales en ruta. Para modelar rutas directas entre terminales (`origen -> destino`), filtra `tipo_despacho = '1'` (y documenta esta decisión en el reporte).

**3. Cómo sospechamos del error:**  
Al inspeccionar directamente los valores únicos y tipos de dato reales de la tabla descargada de `datos.gov.co` (`eh75-8ah6`) antes de aplicar el filtro sugerido por la IA.

**4. Evidencia que lo demuestra:**  
Mientras el diccionario oficial de datos describe `tipo_despacho` con códigos numéricos (`1` vs. `2`), la inspección directa del CSV/dataset real (`src/modulo1_demanda/inspect_remote.py`, `reports/m1_raw_inspection.txt`) reveló que la columna almacena exclusivamente etiquetas de texto descriptivo (`'ORIGEN'` con `39,124,098` filas y `'TRANSITO'` con `10,078,714` filas) y no los códigos `'1'` o `'2'`.

**5. Corrección aplicada:**  
Se adaptó el preprocesamiento en `src/modulo1_demanda/preprocess.py` y `config/m1_demanda.yaml` (`dispatch_type_origin_value: "ORIGEN"`) para filtrar sobre los valores reales presentes en la columna `tipo_despacho` del dataset en lugar de asumir los códigos numéricos del diccionario.

**6. Lección aprendida:**  
Nunca confiar ciegamente en el diccionario de datos ni en las suposiciones de una IA sobre esquemas externos; inspeccionar siempre `.dtypes` y `.value_counts()` sobre los datos crudos reales antes de programar reglas de filtrado.

---

## Hallazgo 3 — Suposición de filtro SQL `tipo_despacho = '1'` que habría devuelto cero registros
**Módulo:** Módulo 1 (`modulo1_demanda`) | **Categoría:** Código y Datos del mundo real

**1. Prompt utilizado (literal):**

> `Gem, si se tarda en exportar o presenta error, de que forma podriamos analizar todos los datos? (aparecen opciones como odata)`

**2. Parte relevante de la respuesta de la IA:**

> En mi mensaje anterior yo asumí el diccionario oficial y te puse `tipo_despacho = '1'` en el SQL. Si hubieras ejecutado eso sin mirar la tabla real, te habría devuelto cero filas. Guarda ya mismo mi respuesta anterior + esa captura como el Hallazgo #1 (categoría: Datos del mundo real) en `reports/hallucinations.md`.

**3. Cómo sospechamos del error:**  
Al contrastar la consulta SQL/SoQL/OData sugerida previamente por la IA contra los valores reales inspeccionados en la tabla remota de SuperTransporte.

**4. Evidencia que lo demuestra:**  
Ejecutar una cláusula `WHERE tipo_despacho = '1'` sobre la API Socrata (`eh75-8ah6`), cuya columna `tipo_despacho` está codificada como texto descriptivo (`'ORIGEN'` / `'TRANSITO'`), produce exactamente una respuesta vacía (`0` filas retornadas), invalidando por completo la extracción remota de las series temporales.

**5. Corrección aplicada:**  
Se descartó el filtro literal `tipo_despacho = '1'` en la consulta remota de `src/modulo1_demanda/inspect_remote.py` y `preprocess.py`, reemplazándolo por una verificación previa de dominios (`SELECT tipo_despacho, count(*) GROUP BY tipo_despacho`) y filtrando explícitamente `tipo_despacho = 'ORIGEN'` antes de construir las series diarias.

**6. Lección aprendida:**  
Validar siempre las cláusulas `WHERE` generadas por IA sobre APIs remotas mediante consultas exploratorias mínimas de valores únicos (`DISTINCT` / `GROUP BY`) antes de lanzar agregaciones masivas.

---

## Hallazgo 4 — Hueco estructural de cargue institucional en 2024 y diciembre de 2025 no advertido inicialmente
**Módulo:** Módulo 1 (`modulo1_demanda`) | **Categoría:** Datos del mundo real y Partición Temporal

**1. Prompt utilizado (literal):**

Inspecciona los archivos que descargué en data/raw/m1/ (el dataset de SuperTransporte y la tabla DIVIPOLA del DANE). Antes de escribir el script completo, muéstrame: 1. Los nombres exactos de las columnas, tipos de datos y rango de fechas del archivo de SuperTransporte. 2. Las 15 rutas (origen - destino) con mayor volumen de registros y pasajeros totales para que escojamos las rutas a analizar (asegurando pares de ida y vuelta). 3. Qué inconsistencias o valores anómalos ves (ej. pasajeros <= 0, códigos DIVIPOLA faltantes o mal formateados).

**2. Parte relevante de la respuesta de la IA:**
Aquí tienes el diagnóstico completo de los dos archivos descargados en data/raw/m1/:

SuperTransporte: Operación_de_pasajeros_y_despacho_de_vehículos_en_la_modalidad_de_transporte_de_pasajeros_por_carretera_20261124.csv (49.38 MB, 510,279 filas totales: 510,274 válidas + 5 filas corruptas al final).
DANE DIVIPOLA: DIVIPOLA-_Códigos_municipios_20261124.csv (0.08 MB, 1,122 municipios, sin nulos).

**3. Cómo sospechamos del error:**  
Al realizar el EDA exhaustivo por año y mes sobre todo el histórico descargado (`2019–2026`) antes de aceptar cortes cronológicos estándar de entrenamiento, validación y prueba sobre los años más recientes.

**4. Evidencia que lo demuestra:**  
La agregación mensual verificada en `reports/m1_raw_inspection.txt` reveló un hueco estructural severo de cargue institucional en todo `2024` y en `2025-12`:
- **2019-08 a 2020-12:** registros residuales (`1` a `5,948` filas/mes).
- **2021-01 a 2023-12** (`36` meses consecutivos completos, `0` huecos): `3.58M` a `8.87M` pasajeros/mes (`588k` a `889k` registros/mes en `ORIGEN`; mayo de 2021 refleja la caída real por el Paro Nacional con `1.93M` pasajeros).
- **2024-01 a 2024-12 (hueco de datos):** `2024-01` no existe (`0` filas) y `2024-02` a `2024-12` tienen apenas entre `1,233` y `20,371` registros/mes (`< 2%` del volumen real; de igual modo `2025-12` cae a `10,710` filas).

**5. Corrección aplicada:**  
Se acotó en `config/m1_demanda.yaml` (`data.split_dates`) la ventana válida de modelado y partición temporal al bloque continuo e íntegro **`2021-01-01` a `2023-12-31` (`1,095` días)**, evitando contaminar el entrenamiento o la evaluación con meses truncados al `< 2%` de cobertura institucional.

**6. Lección aprendida:**  
Antes de aplicar particiones temporales estándar sobre series públicas gubernamentales, auditar sistemáticamente la completitud mensual del volumen de registros para distinguir choques reales de demanda (como el Paro Nacional de mayo de 2021) frente a interrupciones de cargue administrativo.

---

## Hallazgo 5 — Grupos con etiquetas mezcladas descritos como "ruido de etiquetas" cuando eran un artefacto del encadenamiento por enlace simple
**Módulo:** Módulo 2 (`modulo2_vision`) | **Categoría:** Datos y Conceptos

**1. Prompt utilizado (literal):**

Analiza la salida de `group_analysis.py`, prestando atención a los grupos que contienen imágenes de diferentes clases. Explica qué significa esta mezcla de etiquetas, por qué podría ocurrir y qué conclusiones se pueden extraer sobre la similitud entre las imágenes.

**2. Parte relevante de la respuesta de la IA:**

Analicé la salida de `group_analysis.py` y observé que algunos grupos contenían imágenes visualmente muy similares, pero con etiquetas de clases diferentes. Esto podría indicar la presencia de ruido de etiquetas en el conjunto de datos, es decir, posibles inconsistencias en la clasificación de algunas imágenes. Estos casos representan datos potencialmente contradictorios que podrían dificultar el aprendizaje del modelo.

**3. Cómo sospechamos del error:**  
Al cuantificar cuántas imágenes caían en grupos con más de una clase y repetir el conteo a distintos umbrales de similitud: la fracción de imágenes en grupos mixtos cambiaba de `69.8 %` (umbral `0.70`) a `12.9 %` (`0.80`), `1.8 %` (`0.90`) y `0.2 %` (`0.95`). Un ruido de etiquetas real no depende del umbral de similitud con que se agrupa; una fracción que se desploma al exigir mayor parecido apunta a un artefacto del método de agrupación.

**4. Evidencia que lo demuestra:**  
`reports/metrics/m2_eda_mezcla_por_umbral.csv`: a `0.70` hay `41` grupos con más de una clase que contienen `5,076` imágenes (`69.8 %` de las `7,276` válidas), mientras que a `0.95` solo hay `4` grupos con `12` imágenes. Además, `reports/metrics/m2_eda_pares_mixtos.csv` y las galerías `reports/figures/m2/eda_grupo_mixto_*.png` muestran que los grupos mixtos corresponden al mismo conductor o cabina realizando varias acciones, encadenadas por similitud transitiva ("amigo de amigo", enlace simple), no a la misma escena con dos etiquetas contradictorias.

**5. Corrección aplicada:**  
Se reinterpretó el fenómeno como **encadenamiento por enlace simple** y no como ruido de etiquetas. No se eliminó ni se reetiquetó ninguna imagen. Se mantuvo el umbral `0.70` (el más estricto, para minimizar la fuga de información) y la partición por grupos completos (`src/modulo2_vision/group_analysis.py`), y se documentó el análisis de mezcla por umbral y los pares de clases en grupos mixtos en `reports/reporte_tecnico.md` (figura y tabla de mezcla por umbral), interpretándose como un efecto de encadenamiento y no como ruido de etiquetas.

**6. Lección aprendida:**  
Antes de calificar una anomalía de agrupación como "ruido de etiquetas", comprobar si persiste al variar el umbral con que se construyó el grupo. Una explicación plausible de la IA se contrasta con un experimento barato (aquí, un conteo por umbral) antes de actuar sobre ella.
