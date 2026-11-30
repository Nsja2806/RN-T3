# Reporte Técnico — Módulo 3: Sistema Neuronal de Recomendación Personalizada de Destinos Turísticos, Mitigación de Cold-Start y Optimización de Campañas Comerciales

**Proyecto:** Sistema Integrado de Transporte Inteligente (RN-T3) — Módulo 3 (`modulo3_recsys`)  
**Alcance:** Unificación auditada sin fuga de información, diagnóstico estadístico de generación sintética, comparación bajo presupuesto simétrico entre Popularidad, Factorización de Matrices (MF) y arquitectura neuronal híbrida *Two-Tower* sobre 30 semillas independientes, evaluación complementaria por Macro-Destino y simulación operativa/comercial 100% *offline*.  
**Fuentes de artefactos auditados:** `reports/m3_preprocess_summary.json`, `reports/metrics/m3_eda_summary.json`, `reports/metrics/m3_hpo_results.json`, `reports/metrics/m3_two_tower_history.json`, `reports/metrics/m3_mf_history.json`, `reports/metrics/m3_eval30.json`, `reports/metrics/m3_metrics.json`, `reports/metrics/m3_ablation_unification.json`, `reports/metrics/m3_macro_eval.json` y `reports/metrics/m3_business_summary.json`.

---

## Tabla de Contenidos

1. [Caso de Uso y Alcance Operativo](#1-caso-de-uso-y-alcance-operativo)
2. [Auditoría de Datos, Carácter Sintético y Análisis Descriptivo (EDA)](#2-auditoría-de-datos-carácter-sintético-y-análisis-descriptivo-eda)
3. [Partición sin Fuga de Información y Estudio de Ablación](#3-partición-sin-fuga-de-información-y-estudio-de-ablación)
4. [Fundamentación Matemática del Módulo 3](#4-fundamentación-matemática-del-módulo-3)
5. [Entrenamiento, Regla de Comparación Justa y Resultados](#5-entrenamiento-regla-de-comparación-justa-y-resultados)
6. [Respuestas Cuantitativas a las 3 Preguntas de Negocio](#6-respuestas-cuantitativas-a-las-3-preguntas-de-negocio)
7. [Discusión Crítica, Aprendizajes y Consideraciones Éticas](#7-discusión-crítica-aprendizajes-y-consideraciones-éticas)
8. [Referencias Bibliográficas (APA 7.ª Edición)](#8-referencias-bibliográficas-apa-7ª-edición)

---

## 1. Caso de Uso y Alcance Operativo

### 1.1 Momento y Canal de Recomendación
Como extensión comercial del Sistema Integrado de Transporte Inteligente (**RN-T3**), la compañía de transporte terrestre de pasajeros ha lanzado una unidad de negocio de **paquetes turísticos internacionales hacia India**, articulando traslados hacia terminales/aeropuertos con circuitos receptivos en cinco regiones estratégicas de dicho país (*Uttar Pradesh*, *Goa*, *Rajasthan*, *Kerala* y *Jammu and Kashmir*). El motor de recomendación opera en dos puntos de contacto digitales completamente *offline* respecto a servicios de terceros (`app/pages/3_Recomendador_Viajes.py` sobre `src/modulo3_recsys/predict.py`):

1. **Recomendación personalizada en sesión activa (portal web y aplicación móvil):** cuando un viajero inicia sesión o completa el cuestionario inicial de preferencias de viaje, el sistema despliega un carrusel principal con **$K = 5$ destinos recomendados** (`default_k: 5` en `config/m3_recsys.yaml`). El valor operativo $K = 5$ responde al espacio visual estándar de una fila de tarjetas en escritorio y móvil sin saturar cognitivamente al comprador, mientras que el desempeño técnico se audita sistemáticamente en los cortes $K \in \{1, 3, 5, 10, 20\}$ para cubrir desde notificaciones *push* de un único destino ($K = 1$) hasta boletines de correo electrónico ampliados ($K = 10, 20$).
2. **Segmentación saliente de campañas promocionales (*outbound marketing*):** dado un destino prioritario con capacidad disponible o acuerdos mayoristas, el equipo comercial puntúa la propensión de todos los prospectos elegibles del catálogo y focaliza los contactos promocionales sobre los cuantiles superiores de afinidad (Top 10% y Top 20%).

### 1.2 Información Disponible según el Tipo de Cliente
El sistema distingue explícitamente dos regímenes de información en inferencia:
- **Clientes recurrentes (*warm users*, $798$ usuarios con historial en `train`):** se conoce su identificador único `UserID` (que indexa su vector latente colaborativo e historial previo de destinos visitados, los cuales se enmascaran con $-\infty$ para no recomendar destinos ya visitados en entrenamiento), además de sus atributos demográficos y declarativos (`Gender`, `NumberOfAdults`, `NumberOfChildren`, grupo inferido `TravelGroup` y preferencias temáticas `Preferences`).
- **Clientes nuevos (*cold-start users*, $60$ usuarios apartados en `cold_start_test` para evaluación y cualquier visitante nuevo en producción):** carecen de interacciones previas en `train` (o aún no poseen `UserID` histórico). Para ellos solo están disponibles las variables declaradas en el registro rápido: preferencias de categoría (`Beach`, `Historical`, `Nature`, `Adventure`, `City`), género y composición del grupo viajero (`NumberOfAdults`, `NumberOfChildren` $\rightarrow$ `Solo`, `Pareja` o `Familia`). Siguiendo el paradigma de torres desacopladas para recuperación neuronal (Covington et al., 2016; Yi et al., 2019), nuestra red *Two-Tower* entrena con apagado estocástico del identificador de usuario (`user_id_dropout = 0.20`), permitiendo proyectar usuarios nuevos fijando `Embedding(UserID) = 0` sin reentrenar ni recurrir a reglas heurísticas externas.

---

## 2. Auditoría de Datos, Carácter Sintético y Análisis Descriptivo (EDA)

### 2.1 Estructura del Catálogo y Matriz Usuario-Destino
El conjunto de datos primario proviene del repositorio público *Personalized Travel Recommendations* publicado por Mehra (2024) en Kaggle y almacenado localmente en `data/raw/m3/`. Consta de cuatro tablas relacionales: catálogo de usuarios (`Final_Updated_Expanded_Users.csv`), catálogo de destinos (`Expanded_Destinations.csv`), bitácora de viajes realizados (`Final_Updated_Expanded_UserHistory.csv`) y reseñas calificadas (`Final_Updated_Expanded_Reviews.csv`).

Durante el preprocesamiento (`src/modulo3_recsys/preprocess.py`), se verificó mediante aserciones estrictas (`assert`) que `UserHistory` ($999$ registros) y `Reviews` ($999$ registros) poseen **exactamente $0$ duplicados internos** y **$0$ pares `(UserID, DestinationID)` solapados entre sí**, consolidándose en una única matriz implícita/explícita de **$1,998$ interacciones únicas** (`reports/m3_preprocess_summary.json`). La **Tabla 3.1** sintetiza las dimensiones y métricas de dispersión auditadas en `src/modulo3_recsys/eda.py`.

**Tabla 3.1.** *Resumen estructural del catálogo turístico y dispersión de la matriz usuario-destino.*

| Dimensión / Indicador | Valor Exacto | Detalle Estructural Verificado |
| :--- | ---: | :--- |
| Usuarios en catálogo (`Users`) | `999` | `UserID` contiguos `1..999` (`0` valores nulos) |
| Usuarios activos ($\ge 1$ interacción unificada) | `858` (`85.89%`) | `141` usuarios (`14.11%`) tienen `0` interacciones en ambas fuentes |
| Destinos en catálogo (`Destinations`) | `1,000` | `DestinationID` contiguos `1..1000` (`0` valores nulos) |
| Destinos visitados ($\ge 1$ interacción unificada) | `866` (`86.60%`) | `134` destinos (`13.40%`) carecen de interacciones registradas |
| Celdas posibles de la matriz ($|\mathcal{U}| \times |\mathcal{I}|$) | `999,000` | Espacio total de recomendación usuario $\times$ destino |
| Interacciones en `UserHistory` / Densidad aislada | `999` (`0.1000%`) | Dispersión aislada del `99.9000%` (`642` usuarios activos) |
| Interacciones en `Reviews` / Densidad aislada | `999` (`0.1000%`) | Dispersión aislada del `99.9000%` (`624` usuarios activos) |
| **Interacciones unificadas / Densidad consolidada** | **`1,998` (`0.2000%`)** | **`0` pares solapados; dispersión del `99.8000%`** |
| Interacciones por usuario ($N = 999$) | `2.0000 ± 1.4078` | Mín `0`, P25 `1.0`, Mediana `2.0`, P75 `3.0`, P90 `4.0`, Máx `7` |
| Interacciones por destino ($M = 1,000$) | `1.9980 ± 1.3993` | Mín `0`, P25 `1.0`, Mediana `2.0`, P75 `3.0`, P90 `4.0`, Máx `7` |
| Grupos de viaje inferidos (`TravelGroup`) | `999` | `Familia`: `661` (`66.17%`), `Solo`: `174` (`17.42%`), `Pareja`: `164` (`16.42%`) |
| `InBestTime` en `UserHistory` ($N = 999$) | `729` `True` / `270` `False` | `999` `NA` en `Reviews` por ausencia de columna `VisitDate` |

*Fuente: Elaboración propia a partir de `reports/m3_preprocess_summary.json` y `reports/metrics/m3_eda_summary.json`.*

### 2.2 Evidencia Cuantitativa de Generación Sintética e Implicaciones sobre el Techo de Desempeño
Una inspección superficial del catálogo sugeriría la existencia de $1,000$ destinos turísticos independientes. Sin embargo, la auditoría programática implementada en `src/modulo3_recsys/eda.py` demostró de forma concluyente que el dataset de Mehra (2024) fue generado de manera **sintética y modular**. Como documenta la **Tabla 3.2**, los $1,000$ `DestinationID` son exactamente **5 plantillas base clonadas $200$ veces cada una** mediante la operación aritmética exacta `DestinationID % 5`, añadiendo únicamente ruido continuo uniforme sobre `Popularity` en el intervalo $[7.5045, 9.4998]$ (media global $8.5139 \pm 0.5668$).

**Tabla 3.2.** *Auditoría cuantitativa de patrones deterministas y clonación sintética del dataset.*

| Artefacto Sintético Auditado | Regla / Subconjunto | Conteo Exacto | Evidencia Cuantitativa en `m3_eda_summary.json` |
| :--- | :--- | ---: | :--- |
| Plantilla destino `DestinationID % 5 == 0` | `Leh Ladakh` (*Jammu and Kashmir*) | `200` clones | `Type = Adventure`, `BestTime = Apr-Jun`, `Pop` $\in [7.5282, 9.4813]$ ($\mu = 8.5041$) |
| Plantilla destino `DestinationID % 5 == 1` | `Taj Mahal` (*Uttar Pradesh*) | `200` clones | `Type = Historical`, `BestTime = Nov-Feb`, `Pop` $\in [7.5099, 9.4839]$ ($\mu = 8.5495$) |
| Plantilla destino `DestinationID % 5 == 2` | `Goa Beaches` (*Goa*) | `200` clones | `Type = Beach`, `BestTime = Nov-Mar`, `Pop` $\in [7.5045, 9.4998]$ ($\mu = 8.4952$) |
| Plantilla destino `DestinationID % 5 == 3` | `Jaipur City` (*Rajasthan*) | `200` clones | `Type = City`, `BestTime = Oct-Mar`, `Pop` $\in [7.5114, 9.4969]$ ($\mu = 8.5303$) |
| Plantilla destino `DestinationID % 5 == 4` | `Kerala Backwaters` (*Kerala*) | `200` clones | `Type = Nature`, `BestTime = Sep-Mar`, `Pop` $\in [7.5267, 9.4901]$ ($\mu = 8.4905$) |
| Combinaciones de `Preferences` (`UserID % 3`) | Ciclo determinista módulo 3 | `3` únicas | `"Beaches, Historical"` (`333`), `"City, Historical"` (`333`), `"Nature, Adventure"` (`333`) |
| Identidades recicladas en `Users` | `Name` y `Email` | `20` únicas | Las mismas `20` cadenas se repiten entre los `999` `UserID` distintos |
| Fechas discretas en `UserHistory` | `VisitDate` | `3` únicas | `2024-01-01` (`333`), `2024-02-15` (`333`) y `2024-03-20` (`333`) |
| Textos prefabricados en `Reviews` | `ReviewText` | `3` únicos | `"A historical wonder"` (`333`), `"Incredible monument!"` (`333`), `"Loved the beaches!"` (`333`) |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_eda_summary.json`.*

Adicionalmente, como se observa en la **Figura 3.1** (paneles A y B), tanto la distribución del número de interacciones por usuario (`{0: 141, 1: 252, 2: 280, 3: 195, 4: 79, 5: 31, 6: 17, 7: 4}`) como por destino (`{0: 134, 1: 271, 2: 270, 3: 184, 4: 89, 5: 37, 6: 11, 7: 4}`) siguen casi exactamente una **distribución de Poisson homogénea con $\lambda \approx 2.00$** ($999 \cdot e^{-2} \approx 135.2$ ceros teóricos; $999 \cdot 2 e^{-2} \approx 270.4$ unos y doses teóricos). En el panel D de la **Figura 3.1** se comprueba la ausencia total de una ley de potencias real (*Pareto long-tail*): el Top 20% de los destinos más visitados acumula apenas el **$40.6\%$** de las interacciones (frente al $>80\%$ típico en sistemas reales de comercio electrónico o *streaming*).

**Implicación directa sobre el techo teórico de desempeño:** cuando un usuario visita en `test` un clon arbitrario dentro de una plantilla de $200$ copias casi indistinguibles (por ejemplo, `Taj Mahal` con `DestinationID = 941` frente a otros $199$ `DestinationID` idénticos de `Taj Mahal`), ningún modelo libre de fuga puede adivinar determinísticamente cuál de los $200$ identificadores idénticos fue sorteado. Bajo selección aleatoria uniforme sobre $\sim 999$ destinos no vistos en `train`, la esperanza matemática de `Recall@5` es $\approx 5 / 999 = 0.0050$ ($0.50\%$) y `Precision@5` $\approx 0.0010$ ($0.10\%$). Incluso un oráculo perfecto que conociera con certeza la macro-categoría exacta del usuario pero no el índice del clon alcanzaría como máximo $\text{Recall@5} \approx 5 / 200 = 0.0250$ ($2.50\%$). Documentar este techo físico evita interpretar magnitudes absolutas de $\text{NDCG@5} \in [0.003, 0.008]$ como fallos de implementación y motiva nuestra evaluación complementaria por Macro-Destino en la Sección 5.4.

![Figura 3.1. Dispersión de la matriz usuario-destino, ajuste Poisson y estratos de actividad](figures/m3/fig_m3_01_cola_larga.png)
**Figura 3.1.** *Distribución empírica de interacciones por usuario (Panel A) y por destino (Panel B) frente a la referencia teórica $\text{Poisson}(\lambda = 2.00)$, estratos de partición por rango de usuario (Panel C) y curva de concentración acumulada del catálogo (Panel D).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/eda.py` (`reports/figures/m3/fig_m3_01_cola_larga.png`).*

### 2.3 Contraste Estadístico de Hipótesis de Dominio
Antes de entrenar modelos, se contrastaron formalmente al nivel de significancia $\alpha = 0.05$ tres hipótesis de negocio habituales en turismo receptivo, junto con dos chequeos estructurales adicionales (`reports/metrics/m3_eda_summary.json`). La **Tabla 3.3** reporta los estadísticos sobre el conjunto consolidado ($N = 1,998$; $N = 999$ en `UserHistory` para H2), verificados también en el subconjunto anti-fuga `train + val` ($N = 1,332$).

**Tabla 3.3.** *Contraste estadístico de hipótesis de dominio (H1–H3) y chequeos estructurales de señal.*

| Hipótesis / Chequeo | Prueba Estadística | Estadístico | Grados de Libertad | Valor-$p$ | Tamaño de Efecto / Métrica Clave | Veredicto Estadístico ($\alpha = 0.05$) |
| :--- | :--- | ---: | :---: | ---: | :--- | :--- |
| **H1a:** `TravelGroup` vs. `Type` de destino | $\chi^2$ de independencia de Pearson | $\chi^2 = 13.9041$ | $\text{gl} = 8$ | $0.0843$ | $V\text{ de Cramér} = 0.0590$ (en `train+val`: $\chi^2 = 3.9601, p = 0.8607$) | **Refutada** (no se rechaza $H_0$: grupo de viaje independiente de la categoría visitada). |
| **H1b:** `TravelGroup` vs. `Rating` | ANOVA de una vía (+ Kruskal-Wallis) | $F = 4.8472$ ($KW = 9.7329$) | $\text{gl} = (2,\; 1995)$ | $0.0079$ ($0.0077$) | $\eta^2 = 0.0048$ (`Pareja`: $3.0871$, `Familia`: $2.9810$, `Solo`: $2.7615$) | Diferencia estadísticamente detectable pero **irrelevante en la práctica** ($<0.5\%$ de varianza explicada). |
| **H2:** `InBestTime` vs. `ExperienceRating` (`UserHistory`, $N=999$) | $t$ de Student bilateral / Mann-Whitney $U$ | $t = -1.0028$ / $U = 94,614.5$ | $\text{gl} = 997$ / $n_1=729, n_2=270$ | $0.3162$ / $0.3380$ | Media `True`: $2.8779 \pm 1.3809$ vs. `False`: $2.9778 \pm 1.4427$ (Welch $p = 0.3262$) | **Refutada** (viajar en la temporada recomendada no incrementa la calificación). |
| **H3:** `HasChildren` vs. `Type` de destino | $\chi^2$ de independencia de Pearson | $\chi^2 = 6.1314$ | $\text{gl} = 4$ | $0.1895$ | $V\text{ de Cramér} = 0.0554$; proporciones planas $\in [17.57\%, 22.40\%]$ | **Refutada** (viajar con niños no altera la distribución entre las 5 categorías). |
| **Extra 1:** Alineación `Preferences` vs. `Type` visitado | Prueba exacta binomial vs. azar ($2/5 = 40\%$) | $846 / 1,998$ ($z = 2.1372$) | Exacta binomial | $0.0337$ (bilateral) | Tasa observada **`42.34%`** vs. `40.00%` azar (`+2.34 pp`; en `train+val`: `41.44%`, $p = 0.289$) | Señal de contenido **muy débil** (apenas $+2.34$ puntos porcentuales sobre asignación uniforme). |
| **Extra 2a:** `Popularity` vs. frecuencia de visitas ($M=1,000$) | Correlación lineal de Pearson | $r = -0.0033$ | $\text{gl} = 998$ | $0.9171$ | $r^2 = 1.09 \times 10^{-5}$ | **Ausencia total de correlación** entre popularidad de catálogo y volumen de visitas. |
| **Extra 2b:** `Popularity` vs. `Rating` individual / medio por destino | Correlación lineal de Pearson | $r_{\text{inter}} = 0.0331$ / $r_{\text{dest}} = 0.0715$ | $\text{gl} = 1996$ / $\text{gl} = 864$ | $0.1395$ / $0.0355$ | $r^2_{\text{dest}} = 0.0051$ | Sin correlación por interacción y efecto prácticamente nulo ($0.5\%$ de varianza) por destino. |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_eda_summary.json`.*

En particular, en **H3** las proporciones por fila para viajeros sin niños ($n=683$: `Adventure 22.40%`, `Nature 20.64%`, `Beach 20.50%`, `City 18.89%`, `Historical 17.57%`) y con niños ($n=1,315$: `Historical 21.90%`, `Nature 20.61%`, `Adventure 20.46%`, `City 18.78%`, `Beach 18.25%`) confirman que el generador sintético muestreó destinos de forma casi uniforme e independiente de las covariables demográficas.

---

## 3. Partición sin Fuga de Información y Estudio de Ablación

### 3.1 Justificación de la Partición Estratificada por Usuario (y Descarte del Split Temporal)
En problemas de recomendación secuencial suele preferirse una partición temporal; sin embargo, en este conjunto de datos una partición por fecha es **metodológicamente inviable** por dos razones verificadas en la Sección 2:
1. El $50.0\%$ de las interacciones (`Reviews`, $999$ filas) **carece por completo de marca temporal** (`VisitDate` es nulo).
2. El $50.0\%$ restante (`UserHistory`, $999$ filas) contiene únicamente **3 fechas artificiales discretas** (`2024-01-01`, `2024-02-15` y `2024-03-20`, con exactamente $333$ registros cada una), sin orden cronológico real intra-usuario.

En consecuencia, `src/modulo3_recsys/preprocess.py` implementó una **partición estratificada por usuario libre de fuga (`user_stratified_leave_out`, `seed = 42`)**, diseñada para garantizar simultáneamente que todo usuario evaluado en `val` o `test` (*warm*) tenga historial en `train`, y que exista un conjunto separado de evaluación *cold-start* puro:
- De los **$252$ usuarios con exactamente $1$ interacción**, se seleccionan aleatoriamente de forma determinista **$60$ usuarios para `cold_start_test`** ($0$ apariciones en `train`, `val` y `test`) y los **$192$ restantes ingresan a `train`**.
- De los **$280$ usuarios con exactamente $2$ interacciones**, se asigna $1$ interacción a `train` y $1$ interacción a `test`.
- De los **$326$ usuarios con $\ge 3$ interacciones** ($195$ con $3$, $79$ con $4$, $31$ con $5$, $17$ con $6$ y $4$ con $7$, sumando $1,186$ interacciones), se retiene $1$ para `test`, $1$ para `val` y las restantes ($534$) ingresan a `train`.

El pipeline ejecuta `assert` automáticos (validados además en `tests/test_m3.py`) que comprueban intersección vacía de pares `(UserID, DestinationID)` entre los cuatro subconjuntos y presencia cero de `cold_start_test` en `train`. La **Tabla 3.4** detalla la partición resultante.

**Tabla 3.4.** *Distribución exacta de los subconjuntos procesados en `data/processed/m3/` (`seed = 42`).*

| Subconjunto (`Parquet`) | Interacciones | % del Total | Usuarios Únicos | Destinos Únicos | `UserHistory` / `Reviews` | Rating Medio | Garantía Anti-Fuga Verificada |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| `train.parquet` | **`1,006`** | `50.35%` | `798` | `624` | `504` / `502` | `2.9950` | Base exclusiva de ajuste de pesos, conteos y *embeddings* |
| `val.parquet` | **`326`** | `16.32%` | `326` | `284` | `155` / `171` | `2.9018` | `100%` de usuarios en `train`; usado solo para *early stopping* y HPO |
| `test.parquet` (*warm*) | **`606`** | `30.33%` | `606` (`475` `train=1`; `131` `train>=2`) | `450` | `313` / `293` | `2.9538` | `100%` de usuarios en `train`; `0` pares compartidos con `train`/`val` |
| `cold_start_test.parquet` | **`60`** | `3.00%` | `60` | `58` | `27` / `33` | `2.8833` | **`0` apariciones de sus `60` `UserID` en `train`, `val` y `test`** |
| **Total (`interactions_all`)** | **`1,998`** | **`100.00%`** | **`858`** (+`141` con `0` int.) | **`866`** (+`134` con `0` int.) | **`999` / `999`** | **`2.9635`** | Unión disjunta exacta de los 4 splits (`0.1737 MB` en disco) |

*Fuente: Elaboración propia a partir de `reports/m3_preprocess_summary.json`.*

### 3.2 Estudio de Ablación: Impacto Empírico de Unificar `UserHistory` y `Reviews`
Para demostrar empíricamente que la fusión de `UserHistory` y `Reviews` es indispensable y no una decisión arbitraria, `src/modulo3_recsys/ablation_unification.py` ejecutó un estudio de ablación autocontenido (`203.41 s`) comparando tres escenarios bajo idéntica regla de partición, mismos hiperparámetros óptimos de `models/m3/best_hparams.json`, enmascaramiento $-\infty$ de ítems vistos en `train` y las mismas **30 semillas independientes (`42..71`)**: (1) `Solo UserHistory` ($999$ filas, densidad $0.10\%$), (2) `Solo Reviews` ($999$ filas, densidad $0.10\%$) y (3) `Unificado` ($1,998$ filas, densidad $0.20\%$). Los resultados se presentan en la **Tabla 3.5** y en la **Figura 3.2**.

**Tabla 3.5.** *Estudio de ablación sobre la unificación de fuentes en `test` ($K = 5$, media ± desviación estándar sobre 30 semillas `42..71`).*

| Escenario | Densidad | `train` (filas / u.) | `val` (u.) | `test` (u. / `train>=2`) | Modelo | `Precision@5` | `Recall@5` | `NDCG@5` | `Coverage@5` | `Gini@5` |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Solo `UserHistory`** | `0.10%` | `603 / 582` | `78` | `258 / 18` | Popularidad | `0.0008 ± 0.0000` | `0.0039 ± 0.0000` | `0.0039 ± 0.0000` | `0.0060 ± 0.0000` | `0.9960 ± 0.0000` |
| **Solo `UserHistory`** | `0.10%` | `603 / 582` | `78` | `258 / 18` | MF (PyTorch) | `0.0009 ± 0.0008` | `0.0047 ± 0.0042` | `0.0028 ± 0.0028` | `0.4352 ± 0.1488` | `0.7427 ± 0.1191` |
| **Solo `UserHistory`** | `0.10%` | `603 / 582` | `78` | `258 / 18` | Two-Tower | `0.0007 ± 0.0006` | `0.0035 ± 0.0031` | `0.0022 ± 0.0022` | `0.0360 ± 0.0155` | `0.9883 ± 0.0052` |
| **Solo `Reviews`** | `0.10%` | `591 / 564` | `79` | `269 / 21` | Popularidad | `0.0015 ± 0.0000` | `0.0074 ± 0.0000` | `0.0056 ± 0.0000` | `0.0060 ± 0.0000` | `0.9960 ± 0.0000` |
| **Solo `Reviews`** | `0.10%` | `591 / 564` | `79` | `269 / 21` | MF (PyTorch) | `0.0010 ± 0.0007` | `0.0050 ± 0.0036` | `0.0028 ± 0.0023` | `0.4391 ± 0.1528` | `0.7406 ± 0.1214` |
| **Solo `Reviews`** | `0.10%` | `591 / 564` | `79` | `269 / 21` | Two-Tower | `0.0010 ± 0.0008` | `0.0051 ± 0.0041` | `0.0030 ± 0.0027` | `0.0462 ± 0.0275` | `0.9831 ± 0.0128` |
| **Unificado (`History + Reviews`)** | **`0.20%`** | **`1,006 / 798`** | **`326`** | **`606 / 131`** | Popularidad | `0.0003 ± 0.0000` | `0.0017 ± 0.0000` | `0.0010 ± 0.0000` | `0.0070 ± 0.0000` | `0.9960 ± 0.0000` |
| **Unificado (`History + Reviews`)** | **`0.20%`** | **`1,006 / 798`** | **`326`** | **`606 / 131`** | MF (PyTorch) | `0.0009 ± 0.0005` | `0.0046 ± 0.0024` | `0.0027 ± 0.0016` | **`0.4834 ± 0.2301`** | **`0.7618 ± 0.1587`** |
| **Unificado (`History + Reviews`)** | **`0.20%`** | **`1,006 / 798`** | **`326`** | **`606 / 131`** | **Two-Tower** | **`0.0011 ± 0.0006`** | **`0.0053 ± 0.0029`** | **`0.0034 ± 0.0019`** | `0.1575 ± 0.1212` | `0.9326 ± 0.0639` |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_ablation_unification.csv` y `reports/metrics/m3_ablation_unification.json`.*

![Figura 3.2. Estudio de ablación sobre la unificación de UserHistory y Reviews en 30 semillas](figures/m3/fig_m3_08_ablacion_unificacion.png)
**Figura 3.2.** *Comparación de `NDCG@5` medio ± desviación estándar en 30 semillas (Panel A) e impacto estructural sobre usuarios evaluables en `val`/`test` y cobertura de catálogo `Coverage@5` (Panel B) a través de los tres escenarios de datos.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/ablation_unification.py` (`reports/figures/m3/fig_m3_08_ablacion_unificacion.png`).*

Los resultados de la **Tabla 3.5** y la **Figura 3.2** fundamentan cuatro conclusiones decisivas:
1. **Colapso severo del tamaño muestral sin unificación:** al operar con una sola fuente ($0.10\%$), los usuarios evaluables en `val` caen un **$-76.1\%$** (`326` $\to$ `78` en `Solo UserHistory` y `79` en `Solo Reviews`), `test` se reduce en más de la mitad (`606` $\to$ `258` / `269`), los usuarios de `test` con $\ge 2$ interacciones en `train` se desploman un **$-86.3\%$** (`131` $\to$ `18` / `21`) y los usuarios completamente ciegos (`0` interacciones) suben de `141` (`14.1%`) a `357–375` (`35.7%–37.5%`).
2. **Explicación de la ilusión aparente de Popularidad en `Solo Reviews`:** en un `test` reducido a $269$ usuarios, apenas **dos coincidencias fortuitas** ($2 / 269 = 0.0074$ en `Recall@5`, `0.0056` en `NDCG@5`) en la lista fija de los 6 destinos más frecuentes inflan artificialmente a Popularidad por ruido de cuantización discreta ($\pm 0.0037$ por cada acierto individual), pese a que dicho baseline colapsa el catálogo recomendando únicamente $6$ de los $1,000$ destinos (`Coverage@5 = 0.60%`, `Gini@5 = 0.9960`). Al estabilizar la muestra en $606$ usuarios (`Unificado`), Popularidad converge a su verdadero nivel basal (`NDCG@5 = 0.0010`), siendo superada claramente tanto por MF (`+156%`) como por Two-Tower (`+223%`).
3. **Mejora de `NDCG@5` y reducción de varianza en `Two-Tower`:** con la matriz unificada, `Two-Tower` eleva su `NDCG@5` medio un **$+52.4\%$** respecto a `Solo UserHistory` (`0.0034` vs. `0.0022`) y un **$+11.4\%$** respecto a `Solo Reviews` (`0.0030`), reduciendo simultáneamente el coeficiente de variación entre las 30 semillas del $100.3\%$ y $89.4\%$ al **$56.5\%$** (mientras en MF la desviación estándar cae un **$-41.8\%$**, de `0.0028` a `0.0016`).
4. **Eliminación del colapso de cobertura en la red neuronal:** con apenas $78\text{–}79$ usuarios en `val`, la parada temprana detiene prematuramente a `Two-Tower` dejando su cobertura media en `3.60%–4.62%` (`Gini@5 > 0.983`). Al duplicar la densidad al $0.20\%$, `Coverage@5` en `Two-Tower` crece **$4.38\times$ / $3.41\times$** hasta **`15.75%`** en media de 30 semillas (`28.40%` en el mejor checkpoint validado).

---

## 4. Fundamentación Matemática del Módulo 3

### 4.1 Modelo de Referencia Colaborativo: Factorización de Matrices (MF)
Sea $\mathcal{U} = \{0, \dots, |\mathcal{U}|-1\}$ ($|\mathcal{U}| = 999$) el conjunto de usuarios e $\mathcal{I} = \{0, \dots, |\mathcal{I}|-1\}$ ($|\mathcal{I}| = 1,000$) el catálogo de destinos. Siguiendo la formulación canónica con sesgos explícitos de Koren et al. (2009), la **Factorización de Matrices** (`MatrixFactorization` en `src/modulo3_recsys/baselines.py`) modela el *logit* de afinidad $\hat{z}^{\text{MF}}_{u,i} \in \mathbb{R}$ empleando exclusivamente los identificadores $(u, i)$:

$$\hat{z}^{\text{MF}}_{u,i} = \mu + m_u b_u + b_i + \big(\text{Dropout}(m_u \mathbf{p}_u)\big)^\top \text{Dropout}(\mathbf{q}_i)$$

donde $\mu \in \mathbb{R}$ es el sesgo global (inicializado en $-\ln K_{\text{neg}}$ para reflejar la proporción previa $1/(1+K_{\text{neg}})$ del muestreo negativo), $b_u, b_i \in \mathbb{R}$ son los sesgos individuales de usuario y destino, $\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^d$ son los vectores de factores latentes e $m_u = \mathbb{I}[\text{count}_{\text{train}}(u) > 0] \in \{0, 1\}$ anula determinísticamente $b_u$ y $\mathbf{p}_u$ cuando el usuario carece de historial en `train` (evitando ruido gaussiano no entrenado y reduciendo limpiamente la predicción *cold-start* a $\mu + b_i$).

### 4.2 Arquitectura Neuronal Híbrida *Two-Tower* con *Cold-Start Dropout*
Inspirada en las arquitecturas neuronales de doble torre para recuperación sobre catálogos con atributos heterogéneos (Covington et al., 2016; He et al., 2017; Yi et al., 2019), la red `TwoTowerModel` (`src/modulo3_recsys/models.py`) proyecta usuarios y destinos a un espacio métrico compartido $\mathbb{R}^d$ mediante dos perceptrones multicapa independientes:

1. **Torre de Usuario con apagado estocástico de ID (`user_id_dropout`):** sean $\mathbf{u}_u \in \mathbb{R}^d$ el vector de `nn.Embedding` asociado a $u$ y $\mathbf{x}_u \in \mathbb{R}^{12}$ el vector de contenido del usuario (`5` *multi-hot* de `Preferences` + `3` *one-hot* de `TravelGroup` + `2` *one-hot* de `Gender` + `2` escalares normalizados `adults_norm`, `children_norm`). Durante el entrenamiento se muestrea por instancia una máscara de Bernoulli $\xi_u \sim \text{Bernoulli}(1 - p_{\text{id}})$ con $p_{\text{id}} = 0.20$ (sin reescalado $(1-p_{\text{id}})^{-1}$ para preservar exactitud con el vector nulo en inferencia *cold-start*):

   $$\tilde{\mathbf{u}}_u = \begin{cases} \xi_u \cdot m_u \cdot \mathbf{u}_u, & \text{en entrenamiento }(\xi_u \in \{0, 1\}) \\ m_u \cdot \mathbf{u}_u, & \text{en evaluación para usuario registrado} \\ \mathbf{0}_d, & \text{en inferencia para usuario nuevo sin } \text{UserID} \end{cases}$$

   La representación latente del usuario $\mathbf{e}_u \in \mathbb{R}^d$ se obtiene mediante:

   $$\mathbf{h}_u = \text{Dropout}_{p}\!\Big(\text{ReLU}\big(\mathbf{W}_{u,1}[\tilde{\mathbf{u}}_u;\, \mathbf{x}_u] + \mathbf{b}_{u,1}\big)\Big), \qquad \mathbf{e}_u = \mathbf{W}_{u,2}\mathbf{h}_u + \mathbf{b}_{u,2}$$

2. **Torre de Destino:** sean $\mathbf{v}_i \in \mathbb{R}^d$ el embedding de `DestinationID` y $\mathbf{z}_i \in \mathbb{R}^{16}$ el vector de atributos del destino (`5` *one-hot* de `Type` + `5` *one-hot* de `State` + `5` *one-hot* de `BestTimeToVisit` + `1` `PopularityNorm` estandarizada por *z-score*):

   $$\mathbf{h}_i = \text{Dropout}_{p}\!\Big(\text{ReLU}\big(\mathbf{W}_{i,1}[\mathbf{v}_i;\, \mathbf{z}_i] + \mathbf{b}_{i,1}\big)\Big), \qquad \mathbf{e}_i = \mathbf{W}_{i,2}\mathbf{h}_i + \mathbf{b}_{i,2}$$

3. **Puntaje de afinidad y desacoplamiento en inferencia:** el *logit* para el par $(u, i)$ viene dado por el producto interno $\hat{z}^{\text{TT}}_{u,i} = \mathbf{e}_u^\top \mathbf{e}_i$, y su probabilidad implícita estimada es $\hat{p}_{u,i} = \sigma(\hat{z}^{\text{TT}}_{u,i}) = (1 + e^{-\hat{z}^{\text{TT}}_{u,i}})^{-1}$. Como $\mathbf{e}_i$ no depende de $u$, los $1,000$ vectores $\{\mathbf{e}_i\}_{i=0}^{999}$ se precalculan y persisten en `models/m3/item_embeddings.npy`, reduciendo la recomendación en línea a una sola pasada de la Torre de Usuario seguida de un producto matriz-vector en $< 0.5\text{ ms}$. La **Tabla 3.6** y la **Figura 3.3** detallan la arquitectura completa capa por capa, dimensiones de entrada/salida, funciones de activación y el conteo exacto de parámetros entrenables de las configuraciones óptimas seleccionadas en validación.

**Tabla 3.6.** *Especificación arquitectónica capa por capa y conteo exacto de parámetros entrenables (`d = 64, hidden_dim = 64`).*

| Modelo / Bloque | Capa / Operación | Dimensión Entrada $\to$ Salida | Función de Activación / Regularización | Parámetros Entrenables |
| :--- | :--- | :---: | :--- | ---: |
| **MF (PyTorch)** | `global_bias` ($\mu$) | $1 \to 1$ | Escalar libre (inicializado en $-\ln 4$) | `1` |
| **MF (PyTorch)** | `user_bias` ($b_u$) + `item_bias` ($b_i$) | $999 \to 1$ y $1,000 \to 1$ | Máscara $m_u$ en usuarios sin `train` | `1,999` (`999 + 1,000`) |
| **MF (PyTorch)** | `user_factors` ($\mathbf{P}$) + `item_factors` ($\mathbf{Q}$) | $999 \times 64$ y $1,000 \times 64$ | `Dropout(0.30)` + regularización `AdamW` (`1e-3`) | `127,936` (`63,936 + 64,000`) |
| **Subtotal MF** | $\hat{z}_{u,i} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$ | Pares $(u, i) \to \mathbb{R}$ | — | **`129,936`** |
| **Two-Tower (Usuario)** | `user_embedding` | $999 \to 64$ | `user_id_dropout = 0.20` + máscara $m_u$ | `63,936` |
| **Two-Tower (Usuario)** | Concatenación $[\tilde{\mathbf{u}}_u;\, \mathbf{x}_u]$ + `Linear_u1` | $(64 + 12) = 76 \to 64$ | `ReLU` + `Dropout(0.20)` | `4,928` (`76×64 + 64`) |
| **Two-Tower (Usuario)** | Proyección `Linear_u2` ($\mathbf{e}_u$) | $64 \to 64$ | Lineal ($\mathbf{e}_u \in \mathbb{R}^{64}$) | `4,160` (`64×64 + 64`) |
| **Two-Tower (Destino)** | `item_embedding` | $1,000 \to 64$ | Inicialización $\mathcal{N}(0, 0.05^2)$ | `64,000` |
| **Two-Tower (Destino)** | Concatenación $[\mathbf{v}_i;\, \mathbf{z}_i]$ + `Linear_i1` | $(64 + 16) = 80 \to 64$ | `ReLU` + `Dropout(0.20)` | `5,184` (`80×64 + 64`) |
| **Two-Tower (Destino)** | Proyección `Linear_i2` ($\mathbf{e}_i$) | $64 \to 64$ | Lineal ($\mathbf{e}_i \in \mathbb{R}^{64}$) | `4,160` (`64×64 + 64`) |
| **Two-Tower (Salida)** | Producto punto $\mathbf{e}_u^\top \mathbf{e}_i$ | $(\mathbb{R}^{64}, \mathbb{R}^{64}) \to \mathbb{R}$ | Sigmoide implícita en `BCEWithLogitsLoss` | `0` |
| **Subtotal Two-Tower** | Torre Usuario (`73,024`) + Torre Destino (`73,344`) | Catálogo híbrido $\to \mathbb{R}$ | `AdamW` (`lr=0.001, wd=5e-4`) | **`146,368`** |

*Fuente: Elaboración propia a partir de `src/modulo3_recsys/models.py`, `src/modulo3_recsys/baselines.py` y `models/m3/best_hparams.json`.*

![Figura 3.3. Diagrama de arquitectura neuronal Two-Tower y referencia colaborativa MF](figures/m3/fig_m3_00_arquitectura.png)
**Figura 3.3.** *Diagrama de la arquitectura neuronal híbrida ganadora `TwoTowerModel` (`146,368` parámetros entrenables: Torre de Usuario con `user_id_dropout = 0.20` y Torre de Destino) frente al baseline colaborativo `MatrixFactorization` (`129,936` parámetros), detallando capas, dimensiones de entrada y salida, funciones de activación y parámetros por bloque.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/evaluate.py` (`reports/figures/m3/fig_m3_00_arquitectura.png`).*

### 4.3 Derivación de la Función de Pérdida desde la Verosimilitud de Bernoulli con Muestreo Negativo
Sea $\mathcal{D}^+_{\text{train}} = \{(u, i)\}$ el conjunto de $|\mathcal{D}^+_{\text{train}}| = 1,006$ interacciones positivas observadas en entrenamiento y sea $\mathcal{I}^-_u = \mathcal{I} \setminus \{j : (u, j) \in \mathcal{D}^+_{\text{train}}\}$ el conjunto de destinos no observados para el usuario $u$. En cada época $e$, por cada par positivo $(u, i^+) \in \mathcal{D}^+_{\text{train}}$ se extraen uniformemente $K_{\text{neg}}$ destinos negativos $i^-_1, \dots, i^-_{K_{\text{neg}}} \sim \text{Uniforme}(\mathcal{I}^-_u)$, conformando el conjunto etiquetado $\mathcal{D}_e = \{(u, i, y_{u,i})\}$ de tamaño $N_e = (1 + K_{\text{neg}})|\mathcal{D}^+_{\text{train}}|$ con $y_{u,i} \in \{0, 1\}$.

Asumiendo observaciones condicionalmente independientes $Y_{u,i} \mid \Theta \sim \text{Bernoulli}\big(\sigma(\hat{z}_{u,i})\big)$ (He et al., 2017), la verosimilitud del lote de época es:

$$L(\Theta \mid \mathcal{D}_e) = \prod_{(u,i,y) \in \mathcal{D}_e} \sigma(\hat{z}_{u,i})^{y}\,\big(1 - \sigma(\hat{z}_{u,i})\big)^{1 - y}$$

Tomando el logaritmo negativo promedio y sustituyendo las identidades numéricamente estables $-\ln\sigma(z) = \ln(1 + e^{-z})$ y $-\ln(1 - \sigma(z)) = z + \ln(1 + e^{-z})$, se obtiene exactamente la **Entropía Cruzada Binaria con Logits (`BCEWithLogitsLoss`)** minimizada mediante **AdamW** con decaimiento de pesos desacoplado (Loshchilov & Hutter, 2019):

$$\mathcal{L}_{\text{BCE}}(\Theta) = -\frac{1}{N_e} \sum_{(u,i,y) \in \mathcal{D}_e} \Big[y \ln \sigma(\hat{z}_{u,i}) + (1 - y)\ln\big(1 - \sigma(\hat{z}_{u,i})\big)\Big] = \frac{1}{N_e}\sum_{(u,i,y) \in \mathcal{D}_e} \Big[\max(\hat{z}_{u,i}, 0) - y\hat{z}_{u,i} + \ln\!\big(1 + e^{-|\hat{z}_{u,i}|}\big)\Big]$$

### 4.4 Métricas Formales de Evaluación Top-$K$, Cobertura e Índice de Gini
Para cada usuario evaluado $u \in \mathcal{U}_{\text{eval}}$ con conjunto de destinos relevantes retenidos $G_u \subset \mathcal{I}$ ($|G_u| = 1$ en `val`, `test` y `cold_start_test`) e historial de entrenamiento $S_u^{\text{train}}$, se enmascaran previamente los ítems conocidos haciendo $\tilde{s}_{u,i} = -\infty$ para todo $i \in S_u^{\text{train}}$ y $\tilde{s}_{u,i} = \hat{z}_{u,i}$ en caso contrario, extrayendo la lista ordenada $R_{u,K} = [i_{u,1}, \dots, i_{u,K}]$. Definimos:

$$\text{Precision@}K = \frac{1}{|\mathcal{U}_{\text{eval}}|} \sum_{u \in \mathcal{U}_{\text{eval}}} \frac{|R_{u,K} \cap G_u|}{K}, \qquad \text{Recall@}K = \frac{1}{|\mathcal{U}_{\text{eval}}|} \sum_{u \in \mathcal{U}_{\text{eval}}} \frac{|R_{u,K} \cap G_u|}{|G_u|}$$

Siguiendo a Järvelin y Kekäläinen (2002), la ganancia acumulada descontada normalizada ($\text{NDCG@}K$) pondera logarítmicamente la posición del acierto:

$$\text{DCG@}K(u) = \sum_{r=1}^{K} \frac{\mathbb{I}[i_{u,r} \in G_u]}{\log_2(r + 1)}, \qquad \text{IDCG@}K(u) = \sum_{r=1}^{\min(K,\, |G_u|)} \frac{1}{\log_2(r + 1)}, \qquad \text{NDCG@}K = \frac{1}{|\mathcal{U}_{\text{eval}}|} \sum_{u \in \mathcal{U}_{\text{eval}}} \frac{\text{DCG@}K(u)}{\text{IDCG@}K(u)}$$

A nivel agregado de catálogo ($M = |\mathcal{I}| = 1,000$), sean $c_i = \sum_{u \in \mathcal{U}_{\text{eval}}} \mathbb{I}[i \in R_{u,K}]$ la frecuencia con que el destino $i$ es recomendado en el Top-$K$ y $c_{(1)} \le c_{(2)} \le \dots \le c_{(M)}$ dichas frecuencias ordenadas de menor a mayor. La **cobertura de catálogo** y el **índice de concentración de Gini** normalizado en $[0, 1]$ se definen como:

$$\text{Coverage@}K = \frac{1}{M}\sum_{i=1}^{M} \mathbb{I}[c_i > 0] = \frac{\left|\bigcup_{u \in \mathcal{U}_{\text{eval}}} R_{u,K}\right|}{M}, \qquad \text{Gini@}K = \frac{\sum_{j=1}^{M} (2j - M - 1)\,c_{(j)}}{(M - 1)\sum_{j=1}^{M} c_{(j)}}$$

donde $\text{Gini@}K = 0$ indica equidad perfecta entre los $1,000$ destinos y $\text{Gini@}K = 1$ indica monopolio absoluto en un único destino.

---

## 5. Entrenamiento, Regla de Comparación Justa y Resultados

### 5.1 Presupuesto Simétrico de Búsqueda de Hiperparámetros (`--mode hpo`) y Curvas de Aprendizaje
Para garantizar una comparación estrictamente justa entre el baseline colaborativo (`MF`) y la arquitectura neuronal (`Two-Tower`), ambos modelos compartieron el mismo generador determinista de negativos por `(semilla, época)`, el mismo tamaño de lote (`batch_size = 256`), recorte de gradiente (`1.0`), optimizador `AdamW`, función de pérdida `BCEWithLogitsLoss` y un **presupuesto idéntico de 12 configuraciones HPO cada uno** (`epochs_max = 45`, `patience = 9`, `seed = 42`), evaluadas **exclusivamente sobre `val`** ($N = 326$ usuarios, cero acceso a `test`). El proceso completo tardó **`109.56 s`** en CPU (`37.97 s` en MF y `69.47 s` en Two-Tower; en modo verificación rápida `--mode demo`, el pipeline completo se ejecuta en **`2.52 s`** internos). La **Tabla 3.7** y la **Figura 3.4** resumen las 24 corridas.

**Tabla 3.7.** *Búsqueda simétrica de hiperparámetros en validación (`--mode hpo`, 12 configuraciones por modelo, semilla 42).*

| Modelo | Cfg # | `embedding_dim` | `hidden_dim` | `dropout` (`id_drop`) | `lr` | `weight_decay` | `neg_ratio` | Parámetros | Mejor Época / Total | Tiempo (s) | `Val NDCG@5` | `Val NDCG@20` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `MF` | 1 | 8 | — | `0.00` (—) | `0.0050` | `1e-4` | 4 | `17,992` | `9 / 18` | `4.03` | `0.0057` | `0.0089` |
| `MF` | 2 | 16 | — | `0.00` (—) | `0.0050` | `5e-4` | 4 | `33,984` | `1 / 10` | `2.05` | `0.0031` | `0.0071` |
| `MF` | 3 | 16 | — | `0.10` (—) | `0.0020` | `5e-4` | 4 | `33,984` | `2 / 11` | `2.27` | `0.0062` | `0.0092` |
| `MF` | 4 | 16 | — | `0.20` (—) | `0.0050` | `1e-3` | 6 | `33,984` | `11 / 20` | `4.50` | `0.0042` | `0.0057` |
| `MF` | 5 | 32 | — | `0.00` (—) | `0.0050` | `1e-4` | 4 | `65,968` | `1 / 10` | `1.99` | `0.0062` | `0.0121` |
| `MF` | 6 | 32 | — | `0.10` (—) | `0.0030` | `5e-4` | 4 | `65,968` | `1 / 10` | `1.87` | `0.0077` | `0.0139` |
| `MF` | 7 | 32 | — | `0.20` (—) | `0.0020` | `1e-3` | 6 | `65,968` | `2 / 11` | `2.74` | `0.0046` | `0.0085` |
| `MF` | 8 | 32 | — | `0.10` (—) | `0.0050` | `5e-4` | 8 | `65,968` | `1 / 10` | `3.38` | `0.0027` | `0.0053` |
| `MF` | 9 | 64 | — | `0.10` (—) | `0.0020` | `5e-4` | 4 | `129,936` | `1 / 10` | `3.16` | `0.0077` | `0.0132` |
| `MF` | 10 | 64 | — | `0.20` (—) | `0.0030` | `1e-3` | 6 | `129,936` | `6 / 15` | `4.77` | `0.0031` | `0.0038` |
| **`MF` ★** | **11** | **64** | **—** | **`0.30` (—)** | **`0.0010`** | **`1e-3`** | **4** | **`129,936`** | **`1 / 10`** | **`3.35`** | **`0.0093`** | **`0.0140`** |
| `MF` | 12 | 8 | — | `0.10` (—) | `0.0100` | `5e-4` | 8 | `17,992` | `6 / 15` | `3.87` | `0.0063` | `0.0091` |
| `Two-Tower` | 1 | 16 | 32 | `0.10` (`0.20`) | `0.0020` | `1e-4` | 4 | `35,024` | `13 / 22` | `4.54` | `0.0033` | `0.0075` |
| `Two-Tower` | 2 | 16 | 64 | `0.20` (`0.20`) | `0.0020` | `5e-4` | 4 | `38,032` | `1 / 11` | `2.52` | `0.0043` | `0.0064` |
| `Two-Tower` | 3 | 16 | 64 | `0.20` (`0.30`) | `0.0030` | `5e-4` | 6 | `38,032` | `1 / 10` | `3.18` | `0.0043` | `0.0069` |
| `Two-Tower` | 4 | 32 | 64 | `0.15` (`0.20`) | `0.0020` | `1e-4` | 4 | `74,144` | `24 / 33` | `7.77` | `0.0107` | `0.0141` |
| `Two-Tower` | 5 | 32 | 64 | `0.20` (`0.20`) | `0.0020` | `5e-4` | 4 | `74,144` | `10 / 19` | `5.38` | `0.0081` | `0.0113` |
| `Two-Tower` | 6 | 32 | 64 | `0.30` (`0.25`) | `0.0010` | `1e-3` | 6 | `74,144` | `1 / 12` | `4.21` | `0.0044` | `0.0075` |
| `Two-Tower` | 7 | 32 | 128 | `0.20` (`0.20`) | `0.0010` | `5e-4` | 4 | `84,256` | `1 / 11` | `3.05` | `0.0057` | `0.0077` |
| `Two-Tower` | 8 | 32 | 128 | `0.30` (`0.30`) | `0.0020` | `1e-3` | 8 | `84,256` | `16 / 25` | `11.75` | `0.0125` | `0.0142` |
| **`Two-Tower` ★** | **9** | **64** | **64** | **`0.20` (`0.20`)** | **`0.0010`** | **`5e-4`** | **4** | **`146,368`** | **`22 / 31`** | **`9.13`** | **`0.0141`** | **`0.0179`** |
| `Two-Tower` | 10 | 64 | 128 | `0.25` (`0.20`) | `0.0010` | `5e-4` | 6 | `164,672` | `2 / 11` | `6.84` | `0.0043` | `0.0092` |
| `Two-Tower` | 11 | 64 | 128 | `0.30` (`0.30`) | `0.0005` | `1e-3` | 4 | `164,672` | `2 / 12` | `6.80` | `0.0044` | `0.0070` |
| `Two-Tower` | 12 | 8 | 32 | `0.10` (`0.15`) | `0.0030` | `5e-4` | 8 | `17,992` | `1 / 10` | `4.29` | `0.0050` | `0.0110` |

*(Referencia `Popularidad` en `Val`: `NDCG@5 = 0.001935`, `NDCG@20 = 0.003557`).*  
*Fuente: Elaboración propia a partir de `reports/metrics/m3_hpo_results.json`.*

![Figura 3.4. Búsqueda justa de hiperparámetros en validación (12 configuraciones por modelo)](figures/m3/fig_m3_02_hpo.png)
**Figura 3.4.** *Desempeño `NDCG@5` en validación para las 12 configuraciones exploradas en MF (izquierda, ganadora Config #11 con `0.0093`) y en Two-Tower (derecha, ganadora Config #9 con `0.0141`), frente a la línea base de Popularidad (`0.0019`).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/train.py` (`reports/figures/m3/fig_m3_02_hpo.png`).*

La **Figura 3.5** ilustra la dinámica de optimización y parada temprana de los mejores checkpoints seleccionados estrictamente según `val` (`seed = 64` en MF: mejor época `23 / 33`, `val_ndcg@5 = 0.0123`; `seed = 42` en Two-Tower: mejor época `22 / 32`, `val_ndcg@5 = 0.0141`). Se aprecia un fenómeno clásico en recomendación implícita sobre matrices ultra-dispersas ($99.80\%$ vacías): mientras la pérdida puntual `Train BCE` desciende monótonamente (de `0.5633` a `0.1704` en Two-Tower) y la pérdida `Val BCE` sobre negativos fijos se incrementa tras las primeras épocas conforme crecen las normas de los *logits*, la métrica ordinal de ranking `Val NDCG@5` mejora hasta alcanzar su máximo en las épocas `22`–`23`, momento en que el *early stopping* restaura los pesos óptimos evitando la degradación posterior.

![Figura 3.5. Curvas de aprendizaje y evolución de NDCG@5 en validación](figures/m3/fig_m3_03_learning_curves.png)
**Figura 3.5.** *Evolución por época de la pérdida `BCEWithLogits` en entrenamiento/validación (izquierda) y de `NDCG@5` en validación con marcador vertical de parada temprana (derecha) para MF y Two-Tower.* *Fuente: Elaboración propia a partir de `reports/metrics/m3_mf_history.json` y `reports/metrics/m3_two_tower_history.json` (`reports/figures/m3/fig_m3_03_learning_curves.png`).*

### 5.2 Evaluación Estadística sobre 30 Semillas Independientes y Curvas vs. $K$
Con las configuraciones ganadoras fijadas en `models/m3/best_hparams.json`, el modo `--mode eval30` entrenó desde cero **30 semillas independientes (`42` a `71`)** para `MF` y `Two-Tower` (`310.38 s` totales). La **Tabla 3.8** y la **Figura 3.6** presentan el resumen estadístico en `test` ($N = 606$, $K = 5$).

**Tabla 3.8.** *Evaluación estadística en `test` ($N = 606, K = 5$) sobre 30 semillas independientes (`42..71`).*

| Modelo | Parámetros | Tiempo / semilla (s) | `Precision@5` (media ± std `[peor, mejor]`) | `Recall@5` (media ± std `[peor, mejor]`) | `NDCG@5` (media ± std `[peor, mejor]`) | `Coverage@5` (media ± std `[peor, mejor]`) | `Gini@5` (media ± std `[mejor, peor]`) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Popularidad** *(determinista)* | `0` | `< 0.01` | `0.0003` | `0.0017` | `0.0010` | `0.0070` (`7/1000`) | `0.9960` |
| **MF (PyTorch, 30 semillas)** | `129,936` | `3.40 ± 1.47` | `0.0009 ± 0.0005`<br>`[0.0000, 0.0020]` | `0.0046 ± 0.0023`<br>`[0.0000, 0.0099]` | `0.0027 ± 0.0016`<br>`[0.0000, 0.0073]` | **`0.4834 ± 0.2301`**<br>`[0.2210, 0.7870]` | **`0.7618 ± 0.1587`**<br>`[0.5385, 0.9303]` |
| **Two-Tower (30 semillas)** | `146,368` | `6.29 ± 3.14` | **`0.0011 ± 0.0006`**<br>**`[0.0000, 0.0026]`** | **`0.0053 ± 0.0029`**<br>**`[0.0000, 0.0132]`** | **`0.0034 ± 0.0019`**<br>**`[0.0000, 0.0081]`** | `0.1575 ± 0.1212`<br>`[0.0350, 0.4340]` | `0.9326 ± 0.0639`<br>`[0.7724, 0.9907]` |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_eval30.json` y `reports/metrics/m3_eval30.csv`.*

![Figura 3.6. Variabilidad estadística sobre 30 semillas independientes en Test (K = 5)](figures/m3/fig_m3_04_comparacion_30_semillas.png)
**Figura 3.6.** *Diagramas de caja y dispersión de las 30 semillas independientes en `test` ($K = 5$) para MF y Two-Tower frente a la línea de referencia de Popularidad en `Precision@5`, `Recall@5`, `NDCG@5` y `Coverage@5`.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/evaluate.py` (`reports/figures/m3/fig_m3_04_comparacion_30_semillas.png`).*

En promedio sobre las 30 semillas, **Two-Tower supera a Popularidad en `+222.8%` en `NDCG@5`** (`0.003361` vs. `0.001041`) y **a MF en `+26.2%`** (`0.003361` vs. `0.002663`), alcanzando también las mayores medias en `Recall@5` (`0.0053`) y `NDCG@20` (`0.0075 ± 0.0021` vs. `0.0070 ± 0.0021` en MF y `0.0046` en Popularidad). Asimismo, al evaluar los checkpoints persistidos en `models/m3/` seleccionados **sin tocar `test`** (`evaluate.py`), la **Figura 3.7** y la parte superior de la **Tabla 3.9** confirman que `Two-Tower` domina uniformemente las curvas de `Precision@K`, `Recall@K` y `NDCG@K` desde $K = 3$ hasta $K = 20$.

![Figura 3.7. Evolución de Precision@K, Recall@K y NDCG@K en función de K en Test](figures/m3/fig_m3_05_metricas_vs_k.png)
**Figura 3.7.** *Curvas comparativas de `Precision@K`, `Recall@K` y `NDCG@K` para $K \in \{1, 3, 5, 10, 20\}$ en `test` ($N = 606$) sobre el catálogo completo de 1,000 destinos.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/business_campaign.py` (`reports/figures/m3/fig_m3_05_metricas_vs_k.png`).*

### 5.3 Desglose Estratificado Obligatorio por Volumen de Historial en `train`
La **Tabla 3.9** consolida tanto el comportamiento por corte $K \in \{1, 3, 5, 10, 20\}$ como el desglose estratificado obligatorio entre usuarios con **exactamente $1$ interacción en `train`** ($N = 475$) y usuarios con **$\ge 2$ interacciones en `train`** ($N = 131$).

**Tabla 3.9.** *Métricas Top-$K$ en `test` global ($N=606$) y evaluación estratificada (`train == 1` vs. `train >= 2`).*

| Ámbito / Estrato | Modelo | $K$ | `Precision@K` | `Recall@K` | `NDCG@K` (ckpt `val`) | `NDCG@5` (`30` semillas) | `Coverage@K` | `Gini@K` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `Test` Global ($N=606$) | Popularidad | 1 / 3 / **5** / 10 / 20 | 0.0000 / 0.0006 / **0.0003** / 0.0007 / 0.0007 | 0.0000 / 0.0017 / **0.0017** / 0.0066 / 0.0149 | 0.0000 / 0.0010 / **0.0010** / 0.0026 / 0.0046 | `0.0010 ± 0.0000` | **0.0070** ($K=5$) | **0.9960** ($K=5$) |
| `Test` Global ($N=606$) | MF (PyTorch) | 1 / 3 / **5** / 10 / 20 | 0.0000 / 0.0000 / **0.0003** / 0.0012 / 0.0010 | 0.0000 / 0.0000 / **0.0017** / 0.0116 / 0.0198 | 0.0000 / 0.0000 / **0.0007** / 0.0039 / 0.0059 | `0.0027 ± 0.0016` | **0.2540** ($K=5$) | **0.9103** ($K=5$) |
| `Test` Global ($N=606$) | **Two-Tower** | 1 / 3 / **5** / 10 / 20 | 0.0000 / **0.0022** / **0.0020** / **0.0015** / **0.0012** | 0.0000 / **0.0066** / **0.0099** / **0.0149** / **0.0231** | 0.0000 / **0.0037** / **0.0051** / **0.0067** / **0.0088** | **`0.0034 ± 0.0019`** | **0.2840** (`0.500` en $K=20$) | **0.8759** (`0.767` en $K=20$) |
| **Pocas int. (`train == 1`, $N=475$)** | Popularidad | **5** (20) | `0.0000` (`0.0006`) | `0.0000` (`0.0126`) | `0.0000` (`0.0033`) | `0.0000 ± 0.0000` | `0.0060` (`0.0210`) | `0.9960` |
| **Pocas int. (`train == 1`, $N=475$)** | MF (PyTorch) | **5** (20) | `0.0004` (`0.0009`) | `0.0021` (`0.0189`) | `0.0009` (`0.0058`) | `0.0026 ± 0.0020` | `0.2320` (`0.3720`) | `0.9142` |
| **Pocas int. (`train == 1`, $N=475$)** | **Two-Tower** | **5** (20) | **`0.0021`** (`0.0009`) | **`0.0105`** (`0.0189`) | **`0.0052`** (**`0.0078`**) | **`0.0027 ± 0.0019`** | **`0.2730`** (`0.4890`) | **`0.8758`** |
| **Más int. (`train >= 2`, $N=131$)** | Popularidad | **5** (20) | `0.0015` (`0.0011`) | `0.0076` (`0.0229`) | `0.0048` (`0.0095`) | `0.0048 ± 0.0000` | `0.0070` (`0.0220`) | `0.9960` |
| **Más int. (`train >= 2`, $N=131$)** | MF (PyTorch) | **5** (20) | `0.0000` (`0.0011`) | `0.0000` (`0.0229`) | `0.0000` (`0.0063`) | `0.0030 ± 0.0035` | `0.1740` (`0.3480`) | `0.9146` |
| **Más int. (`train >= 2`, $N=131$)** | **Two-Tower** | **5** (20) | **`0.0015`** (**`0.0019`**) | **`0.0076`** (**`0.0382`**) | **`0.0048`** (**`0.0124`**) | **`0.0056 ± 0.0048`** | **`0.1900`** (**`0.4160`**) | **`0.8977`** |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_metrics.json` y `reports/metrics/m3_eval30.json`.*

En el promedio estadístico de 30 semillas, cuando el usuario pasa de $1$ interacción a $\ge 2$ interacciones en `train`, **Two-Tower incrementa su `NDCG@5` en un `+106.4%`** (de `0.002732` a `0.005639`, máximo `0.0157`), mientras que en MF la mejora es de solo `+18.8%` (`0.002559` a `0.003040`), demostrando que la fusión de *embeddings* colaborativos con atributos de contenido aprovecha mejor cada señal adicional del historial.

### 5.4 Evaluación Complementaria a Nivel de Macro-Destino (`BaseDestination` / `Type`)
Dado que cada macro-destino posee $200$ clones en el catálogo, `src/modulo3_recsys/eval_macro_destination.py` evaluó si los modelos ya entrenados logran acertar la **categoría / plantilla base real** ($M_{\text{macro}} = 5$, probabilidad uniforme $p = 0.20$), contrastando contra la expectativa analítica exacta al azar ($\text{Macro\_Precision@}K = 0.20$, $\text{Macro\_HitRate@}K = 1 - 0.80^K$ y $\text{Macro\_MRR@}K = \sum_{r=1}^{K} \frac{0.20(0.80)^{r-1}}{r}$). Los resultados se presentan en la **Tabla 3.10** y en la **Figura 3.8**.

**Tabla 3.10.** *Evaluación a nivel de Macro-Destino (5 clases equiprobables) frente a la referencia teórica aleatoria.*

| Subconjunto Evaluado | Modelo / Estrategia | `Macro_HitRate@1` (`== P@1`) | `Macro_HitRate@5` | `Macro_Precision@5` | $\Delta$ `Precision@5` vs. Azar | `Macro_MRR@5` | `Macro_HitRate@20` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Referencia Analítica** | **Azar Uniforme ($p = 0.20$)** | `20.00%` | `67.23%` | `20.00%` | `0.00 pp` | `0.3647` | `98.85%` |
| `Test` Global ($N=606$) | Popularidad | `18.32%` | `59.41%` | `19.34%` | `-0.66 pp` | `0.3526` | `100.00%` |
| `Test` Global ($N=606$) | MF (PyTorch) | `18.32%` | `64.69%` | `19.04%` | `-0.96 pp` | `0.3410` | `98.51%` |
| `Test` Global ($N=606$) | **Two-Tower** | **`21.12%`** (`+1.12 pp`) | `38.61%` | **`20.50%`** | **`+0.50 pp`** | `0.2727` | `63.70%` |
| `Test` (`train == 1`, $N=475$) | Popularidad / MF / **Two-Tower** | `17.26%` / `18.32%` / **`20.21%`** | `59.16%` / `63.16%` / `38.74%` | `19.16%` / `18.86%` / **`20.51%`** | **`+0.51 pp`** (TT) | `0.3445` / `0.3345` / `0.2669` | `100%` / `98.3%` / `63.8%` |
| `Test` (`train >= 2`, $N=131$) | Popularidad | `22.14%` | `60.31%` | `20.00%` | `0.00 pp` | `0.3817` | `100.00%` |
| `Test` (`train >= 2`, $N=131$) | MF (PyTorch) | `18.32%` | **`70.23%`** | `19.69%` | `-0.31 pp` | `0.3644` | `99.24%` |
| `Test` (`train >= 2`, $N=131$) | **Two-Tower** | **`24.43%`** (**`+4.43 pp`**) | `38.17%` | **`20.46%`** | **`+0.46 pp`** | `0.2938` | `63.36%` |
| `Cold-Start` ($N=60$) | Popularidad Global | `18.33%` | `63.33%` | `20.00%` | `0.00 pp` | `0.3639` | `100.00%` |
| `Cold-Start` ($N=60$) | Contenido Puro (`Prefs=Type`) | `18.33%` | `41.67%` | `19.00%` | `-1.00 pp` | `0.2606` | `41.67%` |
| `Cold-Start` ($N=60$) | **Two-Tower Cold-Start (`Emb=0`)** | **`23.33%`** (`+3.33 pp`) | `53.33%` | **`22.33%`** | **`+2.33 pp`** | `0.3422` | `91.67%` |
| `Cold-Start` ($N=60$) | **Híbrido (Contenido + Two-Tower)** | **`25.00%`** (**`+5.00 pp`**) | `35.00%` | `21.33%` | `+1.33 pp` | `0.2875` | `41.67%` |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_macro_eval.json` y `reports/metrics/m3_macro_eval.csv`.*

![Figura 3.8. Evaluación a nivel de Macro-Destino frente a la referencia teórica aleatoria](figures/m3/fig_m3_09_macro_destino.png)
**Figura 3.8.** *Curvas `Macro_HitRate@K` en `Test Global` frente a $1 - 0.8^K$ (Panel A), y comparación por estrato de `Macro_Precision@5` frente al $20.0\%$ aleatorio (Panel B1) y `Macro_HitRate@5` frente al $67.23\%$ aleatorio (Panel B2).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/eval_macro_destination.py` (`reports/figures/m3/fig_m3_09_macro_destino.png`).*

La **Tabla 3.10** y la **Figura 3.8** revelan un *trade-off* geométrico fundamental:
- **Densidad de precisión temática (`Macro_Precision@K` y `Macro_HitRate@1`):** `Two-Tower` es el **único modelo que supera sistemáticamente el techo aleatorio del $20.0\%$ en todos los estratos** (`21.12%` en $K=1$ global, **`24.43%`** en usuarios con `train >= 2`, y **`22.33%`** en `Macro_Precision@5` sobre `cold_start_test`, llegando a **`25.00%`** en `HitRate@1` híbrido).
- **Cohesión de clúster vs. cobertura intra-lista (`Macro_HitRate@5`):** la fórmula aleatoria $1 - 0.8^5 = 67.23\%$ supone 5 extracciones independientes ($\sim 3.36$ categorías distintas por lista Top-5), razón por la cual MF (cuyos vectores carecen de atributos semánticos) se aproxima a la curva teórica (`64.69%`) con `Macro_Precision@5 = 19.04% < 20%`, y Popularidad alcanza `99.8%` en $K=10$ simplemente porque sus 10 ítems fijos incluyen al menos un clon de cada una de las 5 plantillas. En cambio, `Two-Tower` agrupa fuertemente los 200 clones de una misma categoría y concentra el Top-5 de cada usuario en **1 a 2 categorías afines**, maximizando `Macro_Precision@5` a costa de cubrir menos categorías distintas cuando no se aplica post-procesamiento de diversificación tipo *Maximal Marginal Relevance* (MMR).

### 5.5 Estructura Geométrica del Espacio Latente (`t-SNE` 2D) y Análisis de 5 Casos Cualitativos
Para inspeccionar qué aprendió internamente la Torre de Destino, se proyectó `models/m3/item_embeddings.npy` ($1,000 \times 64$) a dos dimensiones mediante **t-SNE** determinista (`perplexity = 30, seed = 42`; van der Maaten & Hinton, 2008). Como muestra la **Figura 3.9**, la representación aprendida alcanza un coeficiente de **Silhouette por categoría `Type` de `0.1338` en $\mathbb{R}^{64}$ y `0.2498` en $\mathbb{R}^2$**, organizando los $1,000$ destinos en dos ejes ortogonales claramente interpretables:
1. **Separación semántica perfecta en las 5 plantillas base:** los cinco tipos turísticos (*Beach / Goa Beaches*, *City / Jaipur City*, *Adventure / Leh Ladakh*, *Historical / Taj Mahal* y *Nature / Kerala Backwaters*) forman nubes compactas y disjuntas.
2. **Separación colaborativa por observabilidad en `train`:** dentro de cada categoría, la red separa limpiamente los **`624` destinos con interacciones positivas en `train`** (círculos sólidos a la izquierda) de los **`376` destinos con cero visitas en `train`** (cruces a la derecha, cuyos *embeddings* de ID solo recibieron gradientes repulsivos del muestreo negativo).

![Figura 3.9. Proyección t-SNE 2D de los embeddings aprendidos para los 1,000 destinos](figures/m3/fig_m3_07_embeddings_2d.png)
**Figura 3.9.** *Proyección t-SNE bidimensional de `models/m3/item_embeddings.npy` ($1,000$ destinos, $d = 64$), coloreada por las 5 categorías / plantillas base (`DestinationID % 5`) y diferenciando destinos vistos en `train` ($n = 624$) frente a no vistos en `train` ($n = 376$).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/business_campaign.py` (`reports/figures/m3/fig_m3_07_embeddings_2d.png`).*

La **Tabla 3.11** complementa esta lectura con la auditoría cualitativa de **5 usuarios reales de `test`** con perfiles contrastantes (`reports/metrics/m3_business_summary.json`).

**Tabla 3.11.** *Auditoría cualitativa de recomendaciones Top-5 de `Two-Tower` para 5 perfiles distintos en `test`.*

| Caso / `UserID` | Perfil Demográfico y `Preferences` | Historial en `train` (Enmascarado) | Destino Real en `test` | Top-5 Recomendado por `Two-Tower` (`ID: Nombre [Type]`) | Coherencia Cualitativa (`Prefs` / `Hist`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **#1 — `UserID 1`** (*Kavya*) | `Solo` (1 ad., 0 niñ.), *Female*<br>`[Beaches, Historical]` | `1` visita: `ID 467` *Goa Beaches* (`Beach`, ★3) | `ID 941` *Taj Mahal* (`Historical`, ★5) | `#1 ID 42 Goa [Beach]` ($p=0.891$), `#2 ID 660 Leh [Adv]`, `#3 ID 302 Goa [Beach]`, `#4 ID 917 Goa [Beach]`, `#5 ID 847 Goa [Beach]` | **`4/5` Prefs, `4/5` Hist.** Excluye `ID 467` y prioriza playas no vistas + 1 exploración. |
| **#2 — `UserID 165`** (*Arjun*) | `Pareja` (2 ad., 0 niñ.), *Male*<br>`[City, Historical]` | `4` visitas: 3 en *Kerala* (`Nature`) + 1 en *Jaipur* (`City`) | `ID 273` *Jaipur City* (`City`, ★2) | `IDs 424, 169, 674, 94, 814` — 5 variantes no vistas de *Kerala Backwaters* (`Nature`, $p \in [0.855, 0.949]$) | **`0/5` Prefs, `5/5` Hist.** El historial colaborativo repetido (3 viajes a *Nature*) domina sobre la preferencia estática declarada. |
| **#3 — `UserID 359`** (*Ishaan*) | `Familia` (2 ad., 1 niñ.), *Male*<br>`[Nature, Adventure]` | `3` visitas: `ID 507` (`Beach`), `ID 678` (`City`), `ID 810` (`Adventure`) | `ID 353` *Jaipur City* (`City`, ★4) | `IDs 113, 878, 258, 668, 118` — 5 variantes de *Jaipur City* (`City`, $p \in [0.931, 0.952]$) | **`0/5` Prefs, `5/5` Hist.** **Acierta exactamente la macro-categoría real de `test` (`City`)**, aunque difiere del clon `ID 353`. |
| **#4 — `UserID 188`** (*Kavya*) | `Solo` (1 ad., 0 niñ.), *Female*<br>`[Nature, Adventure]` | `2` visitas: `IDs 210, 640` *Leh Ladakh* (`Adventure`) | `ID 387` *Goa Beaches* (`Beach`, ★5) | `IDs 805, 880, 765, 565, 520` — 5 variantes de *Leh Ladakh* (`Adventure`, $p \in [0.901, 0.963]$) | **`5/5` Prefs, `5/5` Hist.** Coherencia plena con perfil e historial; el usuario saltó aleatoriamente a `Beach` en `test`. |
| **#5 — `UserID 7`** (*Rohan*) | `Familia` (2 ad., 1 niñ.), *Male*<br>`[Beaches, Historical]` | `1` visita: `ID 670` *Leh Ladakh* (`Adventure`, ★1) | `ID 953` *Jaipur City* (`City`, ★5) | `#1 ID 974 Kerala [Nature]`, `#2 ID 808 Jaipur [City]`, `#3 ID 878 Jaipur [City]`, `#4 ID 441 Taj Mahal [Hist]`, `#5 ID 936 Taj Mahal [Hist]` | **`2/5` Prefs, acierta categoría real de `test` (`City`)** y evita repetir `Adventure` calificada con ★1. |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_business_summary.json`.*

---

## 6. Respuestas Cuantitativas a las 3 Preguntas de Negocio

Todos los escenarios comerciales se ejecutaron de manera reproducible en `src/modulo3_recsys/business_campaign.py` (`python run.py business --module m3`) leyendo supuestos desde `config/m3_recsys.yaml` sin constantes quemadas en código. La **Tabla 3.12** consolida los indicadores numéricos de las tres preguntas.

**Tabla 3.12.** *Síntesis cuantitativa de las tres Preguntas de Negocio del Módulo 3.*

| Pregunta de Negocio | Estrategia / Escenario | Métrica Principal de Eficacia | Cobertura / Equidad (`Gini@5`) | Impacto Operativo o Financiero Clave |
| :--- | :--- | :--- | :---: | :--- |
| **P1: Cold-Start ($N=60$, `train=0`)** | 1. Popularidad Global | `NDCG@5 = 0.0167` (`1/60` hit ID); `Macro_P@5 = 20.00%` | `Cov@5 = 0.50%` (`5` IDs) / `0.9960` | `46.3%` de coincidencia con `Preferences`; lista idéntica para todo usuario nuevo. |
| **P1: Cold-Start ($N=60$, `train=0`)** | 2. Contenido Puro (`Prefs=Type` + Pop.) | `Recall@20 = 0.0333`; `Macro_P@5 = 19.00%` | `Cov@5 = 1.40%` (`14` IDs) / `0.9886` | **`100.0%`** de coincidencia temática con preferencias declaradas. |
| **P1: Cold-Start ($N=60$, `train=0`)** | 3. `Two-Tower` Cold-Start (`UserID Emb=0`) | `eval30 NDCG@5 = 0.0040 ± 0.0064`; **`Macro_P@5 = 22.33%`** | **`Cov@5 = 5.60%` (`56` IDs) / `0.9675`** | Multiplica por **`11.2×`** la diversidad frente a Popularidad; `Macro_HitRate@1 = 23.33%`. |
| **P1: Cold-Start ($N=60$, `train=0`)** | 4. **Híbrido (Filtro Contenido + `Two-Tower`)** | **`Recall@20 = 0.0333` (`NDCG@20 = 0.0086`); `Macro_HR@1 = 25.00%`** | **`Cov@5 = 6.00%` (`60` IDs) / `0.9625`** | **Óptimo operativo para nuevos clientes:** `100%` alineado a `Preferences` + máxima personalización demográfica. |
| **P2: Concentración (`1,000` clientes/mes)** | Popularidad Global (cap. ref. `50` pax/dest) | `199.3` pax/mes en Destino #1 (`ID 417 Goa`) | `Cov@5 = 0.70%` / `Gini = 0.9960` | **`994.1` pax en Top-5; `5` destinos colapsados (`744.1` sobrecupo) y `993` con demanda `0`**. |
| **P2: Concentración (`1,000` clientes/mes)** | MF (PyTorch) | `33.7` pax/mes en Destino #1 (`ID 878 Jaipur`) | `Cov@5 = 25.40%` / `Gini = 0.9103` | `164.4` pax en Top-5; **`0` destinos saturados** y `254` destinos activos (`746` con `0`). |
| **P2: Concentración (`1,000` clientes/mes)** | **`Two-Tower`** | **`23.1` pax/mes en Destino #1 (`ID 805 Leh Ladakh`)** | **`Cov@5 = 28.40%` / `Gini = 0.8759`** | **`101.3` pax en Top-5 (`-89.8%` vs. Pop.); `0` sobrecupos y `284` destinos activos (`500` en $K=20$)**. |
| **P3: Campaña Destino Único (`ID 676`)** | Segmento **Top 10%** (`n = 99` de `993` elegibles) | $\bar{\hat{p}} = 0.8574$ vs. `0.4137` pob. (**`Lift = 2.07x`**) | Costo contacto: `USD 49.50` | **`4.62` conv.** (vs. `2.23` azar); Ingreso neto `USD 470.91`; **Utilidad `USD 421.41` (`ROI = 851.3%` vs. `359.0%`)**. |
| **P3: Campaña Destino Único (`ID 676`)** | Segmento **Top 20%** (`n = 199` de `993` elegibles) | $\bar{\hat{p}} = 0.7905$ vs. `0.4137` pob. (**`Lift = 1.91x`**) | Costo contacto: `USD 99.50` | **`8.56` conv.** (vs. `4.48` azar); Ingreso neto `USD 872.70`; **Utilidad `USD 773.20` (`ROI = 777.1%` vs. `359.0%`)**. |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_business_summary.json` y `reports/metrics/m3_macro_eval.json`.*

### 6.1 Pregunta 1: Estrategia Óptima para Usuarios Nuevos (*Cold-Start*)
Sobre los $60$ usuarios de `cold_start_test.parquet` ($0$ interacciones en `train`), un único acierto exacto de ID equivale a un escalón discreto de $1/60 = 0.0167$. Mientras Popularidad recomienda rígidamente los mismos $5$ IDs a cualquier visitante (`Gini@5 = 0.9960`), `Two-Tower Cold-Start` (`Embedding(UserID) = 0`) aprovecha la regularización `user_id_dropout = 0.20` para elevar `Macro_Precision@5` al **`22.33%`** y expandir la exposición a **$56$ destinos distintos**. En producción, combinar el filtro explícito de `Preferences` con el puntaje latente de `Two-Tower` (**Estrategia Híbrida**) garantiza $100\%$ de respeto a las categorías elegidas en el formulario, alcanza **`25.00%` de `Macro_HitRate@1`** y duplica el `Recall@20` exacto (`3.33%` vs. `1.67%`).

### 6.2 Pregunta 2: Mitigación de la Hiper-Concentración Operativa de la Demanda
Como ilustra la **Figura 3.10**, bajo un recomendador de Popularidad el Top 5% del catálogo acapara el **$100.0\%$** de las impresiones (`Coverage@5 = 0.70%`, `Coverage@20 = 2.20%`). En una operación mensual de $1,000$ viajeros que reservan dentro de su Top-5 recomendado (con capacidad de referencia de $50\text{ pax/mes}$ por operador local), Popularidad enviaría **`199.3` clientes a un único proveedor** (`Goa Beaches ID=417`) y **`994.1` clientes a solo 5 IDs**, generando **`744.1` pasajeros en sobrecupo** y dejando al **$99.3\%$ de los paquetes conveniados (`993` destinos) con cero ventas**. En contraste, `Two-Tower` reduce la concentración del Top 5% al **$54.2\%$** (frente a $67.5\%$ en MF), baja el flujo pico del destino #1 en un **`-88.4%`** (`23.1` pax/mes), elimina totalmente la saturación de rutas (`0` destinos sobre capacidad) y distribuye demanda hacia **$284$ destinos** en Top-5 y **$500$ destinos ($50.0\%$ del catálogo)** en Top-20.

![Figura 3.10. Cobertura del catálogo y curva de concentración de recomendaciones](figures/m3/fig_m3_06_cobertura_concentracion.png)
**Figura 3.10.** *Evolución de `Coverage@K` (%) para $K \in \{1, 3, 5, 10, 20\}$ (Panel A) y curva tipo Lorenz del porcentaje acumulado de recomendaciones Top-5 frente al porcentaje acumulado del catálogo (Panel B).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/business_campaign.py` (`reports/figures/m3/fig_m3_06_cobertura_concentracion.png`).*

### 6.3 Pregunta 3: Campaña Comercial de un Solo Destino y Nota Crítica sobre Calibración Probabilística
Para promocionar el paquete comercial de mayor propensión media en el catálogo —**`Taj Mahal` (`DestinationID = 676`, *Uttar Pradesh*, categoría `Historical`, `Popularity = 9.2636`)**, con $993$ prospectos elegibles tras excluir los $6$ clientes que ya lo visitaron en `train`— se aplicó el embudo explícito de `config/m3_recsys.yaml`: tasa de apertura $r_{\text{open}} = 0.45$, CTR dado apertura $r_{\text{ctr}} = 0.20$, conversión base dado clic $r_{\text{conv}} = 0.25$ (tasa base aleatoria $c_0 = 0.45 \times 0.20 \times 0.25 = 2.25\%$), ticket promedio $\text{USD } 120.00$, descuento promocional $15\%$ (ingreso neto $\text{USD } 102.00$ por reserva) y costo por contacto $\text{USD } 0.50$. Modelando la probabilidad individual de conversión como $P(\text{conv} \mid u, i) = \min\!\big(1,\, c_0 \cdot (\hat{p}_{u,i} / \bar{\hat{p}}_{\cdot, i})\big)$, focalizar el **Top 10% (`99` prospectos)** produce un **Lift de `2.07x`** (`4.62` conversiones esperadas frente a `2.23` al azar) y eleva el ROI proyectado del `359.0%` al **`851.3%`** (`USD 421.41` de utilidad neta), mientras que el **Top 20% (`199` prospectos)** genera un **Lift de `1.91x`** (`8.56` vs. `4.48` conversiones) y una utilidad neta de **`USD 773.20` (`ROI = 777.1%`)**.

> [!WARNING]
> **Nota técnica crítica obligatoria sobre falta de calibración de $\hat{p}_{u,i}$ bajo *negative sampling*:**  
> Las probabilidades crudas $\hat{p}_{u,i} = \sigma(\mathbf{e}_u^\top \mathbf{e}_i)$ (cuya media poblacional para `ID 676` es $\bar{\hat{p}} = 0.4137$ y en el Top 10% alcanza $0.8574$) **no están calibradas como probabilidades reales de compra** por dos motivos matemáticos fundamentales: (1) el modelo fue entrenado bajo muestreo artificial de negativos en proporción $1 : K_{\text{neg}} = 1 : 4$ (prevalencia positiva de entrenamiento del $20.0\%$, frente a la densidad real de la matriz del $0.20\%$), lo cual desplaza el *logit* óptimo por un sesgo log-odds $\Delta \approx +\ln\!\big(\frac{1 - 0.002}{0.002 \cdot 4}\big) \approx +4.82$ respecto a la prevalencia poblacional (Yi et al., 2019); y (2) los datos subyacentes son sintéticos. Por esta razón, en `business_campaign.py` $\hat{p}_{u,i}$ se utiliza **únicamente como razón relativa de propensión $\hat{p}_{u,i} / \bar{\hat{p}}_{\cdot, i}$** anclada a tasas externas de embudo ($c_0 = 2.25\%$). Los valores de conversiones, ingresos y ROI reportados constituyen una **proyección paramétrica de escenario** que en producción real exigiría recalibración isotónica o de Platt sobre registros históricos de campañas enviadas y validación mediante pruebas A/B controladas.

---

## 7. Discusión Crítica, Aprendizajes y Consideraciones Éticas

### 7.1 ¿Qué Aportó Realmente la Red Neuronal *Two-Tower* frente a Popularidad y MF?
Un análisis ingenieril riguroso obliga a sopesar ganancias y límites sin sobrevender la complejidad neuronal:
1. **Desempeño en ranking y solapamiento estadístico en 30 semillas:** `Two-Tower` logra la mejor media en `NDCG@5` (`0.0034 ± 0.0019` vs. `0.0027 ± 0.0016` en MF y `0.0010` en Popularidad) y duplica su eficacia en usuarios con $\ge 2$ interacciones (`0.0056` vs. `0.0027`). No obstante, como evidencia la **Figura 3.6**, existe **solapamiento sustancial entre las distribuciones de las 30 semillas de Two-Tower y MF** debido al altísimo ruido intrínseco del dataset sintético (donde el identificador exacto entre 200 clones es prácticamente indescifrable).
2. **Costo computacional y parsimonia:** el incremento de parámetros frente a MF es moderado (`146,368` vs. `129,936`, $+12.6\%$) y el tiempo de entrenamiento por semilla en CPU pasa de `3.40 s` a `6.29 s`, manteniendo una latencia de inferencia sub-milisegundo gracias a los *embeddings* precalculados (`item_embeddings.npy`).
3. **Donde `Two-Tower` marca una diferencia estructural real:** a diferencia de Popularidad (que colapsa operativamente el $99.4\%$ del tráfico en 5 destinos) y de MF (que es completamente ciego ante usuarios nuevos y carece de estructura semántica en el espacio de ítems), `Two-Tower` (a) resuelve de forma nativa el **Cold-Start** mediante `user_id_dropout`, superando el umbral aleatorio en `Macro_Precision@5` (`22.33%`), (b) organiza el catálogo en clústeres semánticamente coherentes e interpretables (**Figura 3.9**) y (c) equilibra relevancia y descongestión operativa de proveedores (`Gini@5 = 0.8759`, `0` destinos en sobrecupo).

### 7.2 Aprendizajes Clave del Modelamiento
- **Auditar la estructura generativa de los datos antes de escalar arquitecturas:** descubrir en el EDA que los $1,000$ destinos eran $5$ plantillas módulo $5$ y que las hipótesis H1–H3 eran nulas permitió fijar expectativas matemáticas realistas, diseñar la evaluación por Macro-Destino y evitar atribuir a hiperparámetros lo que era una cota entrópica del generador sintético.
- **Unificar fuentes complementarias verificando cero solapamiento:** el estudio de ablación demostró que pasar de $0.10\%$ a $0.20\%$ de densidad multiplicó por $>4\times$ el conjunto de validación y por $>4.3\times$ la cobertura del modelo neuronal, eliminando sesgos de muestra pequeña.
- **Monitorear métricas de ranking (`NDCG@5`) en lugar de solo `Val BCE` bajo *negative sampling*:** las curvas de aprendizaje (**Figura 3.5**) confirmaron que en matrices muy dispersas la pérdida logística puede divergir ligeramente en escala mientras el ordenamiento Top-$K$ continúa mejorando significativamente hasta la época $\sim 22$.
- **Alinear entrenamiento e inferencia en Cold-Start:** apagar el vector completo `Embedding(UserID)` sin factor de escala durante el entrenamiento (`user_id_dropout = 0.20`) garantiza consistencia exacta cuando en producción llega un viajero sin historial (`user_idx = None`).

### 7.3 Consideraciones Éticas, Privacidad y Riesgos en Producción
1. **Privacidad y minimización de datos personales:** el archivo crudo incluye nombres y correos electrónicos (`Email`). Nuestro pipeline excluye estrictamente `Name` y `Email` de todo tensor de entrenamiento (`user_content_columns` solo utiliza preferencias temáticas y composición agregada del grupo viajero). En un despliegue real bajo la Ley 1581 de 2012 (Colombia) y estándares GDPR, los perfiles deben seudonimizarse, requerir consentimiento explícito para comunicaciones comerciales y ofrecer derecho de olvido y exclusión (*opt-out*).
2. **Riesgo de extrapolar conclusiones de negocio desde datasets sintéticos:** dado que este dataset carece de estacionalidad climática real (H2 refutada: visitar *Leh Ladakh* en pleno invierno himalayo obtiene el mismo rating sintético que entre abril y junio) y de restricciones familiares reales (H3 refutada), **desplegar estos pesos directamente sobre viajeros reales sería riesgoso**. En operación real, recomendar alta montaña en temporada de cierre invernal o rutas extremas a familias con niños pequeños afecta la seguridad y satisfacción del pasajero; por ello deben imponerse reglas duras de seguridad estacional antes del re-ranking.
3. **Burbujas de filtro e hiper-concentración turística (*overtourism*):** optimizar exclusivamente clics o popularidad concentra la demanda en pocos monumentos icónicos, degradando ecosistemas locales y saturando operadores pequeños (**Figura 3.10**). Incorporar métricas de equidad de catálogo (`Coverage@K`, `Gini@K`) y re-ranking de diversidad protege tanto la sostenibilidad de los destinos como la red de proveedores regionales.
4. **Validación A/B obligatoria antes de escalar presupuesto comercial:** antes de comprometer presupuesto real de marketing basado en el *Lift* proyectado (`2.07x`), es indispensable ejecutar una prueba controlada aleatoria (A/B *testing*) midiendo conversión incremental neta (*uplift*), tasas de desuscripción y calibración empírica de probabilidades sobre tráfico real.

---

## 8. Referencias Bibliográficas (APA 7.ª Edición)

- Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. In *Proceedings of the 10th ACM Conference on Recommender Systems (RecSys '16)* (pp. 191–198). Association for Computing Machinery. https://doi.org/10.1145/2959100.2959190
- He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. In *Proceedings of the 26th International Conference on World Wide Web (WWW '17)* (pp. 173–182). International World Wide Web Conferences Steering Committee. https://doi.org/10.1145/3038912.3052569
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446. https://doi.org/10.1145/582415.582418
- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer*, 42(8), 30–37. https://doi.org/10.1109/MC.2009.263
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR 2019)*. https://openreview.net/forum?id=Bkg6RiCqY7
- Mehra, A. (2024). *Personalized travel recommendations dataset* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/personalized-travel-recommendations
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9(86), 2579–2605. http://jmlr.org/papers/v9/vandermaaten08a.html
- Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumaran, A., Lichan, E., Chi, E. H., & Sathiamoorthy, M. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. In *Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19)* (pp. 269–277). Association for Computing Machinery. https://doi.org/10.1145/3298689.3346996
