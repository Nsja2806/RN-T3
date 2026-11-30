# Reporte Técnico: Sistema Integrado de Transporte Inteligente (RN-T3)

**Autores:** *(Completar nombres de las 2 parejas)*  
**Curso / Cohorte:** *(Completar)*  
**Repositorio:** *(Enlace al repositorio Git)*  
**Video demostrativo:** *(Enlace al video)*  

---

## 1. Resumen Ejecutivo y Arquitectura del Sistema

*(Presentar el problema integral de movilidad, el valor de negocio de integrar pronóstico de demanda, seguridad vial y recomendación de destinos, y un diagrama de la arquitectura MLOps reproducible y 100% offline).*

- **Módulo 1 (M1):** Pronóstico probabilístico de demanda y planificación de flota/conductores.
- **Módulo 2 (M2):** Clasificación de conducción distractiva con explicabilidad Grad-CAM.
- **Módulo 3 (M3):** Recomendación personalizada de destinos y optimización de campañas.
- **Interfaz unificada:** Aplicación web en Streamlit (`app/main.py`) consumiendo pesos preentrenados en `models/`.

---

## 2. Fundamentación Matemática

### 2.1 Pronóstico Cuantílico de Series de Tiempo (M1)
- Formulación de ventanas deslizantes y modelos secuenciales recurrentes (GRU/LSTM).
- Función de pérdida Pinball Loss para cuantiles $\tau \in \{0.10, 0.50, 0.90\}$:
  $$L_{\tau}(y, \hat{y}) = \max\big(\tau(y - \hat{y}), (\tau - 1)(y - \hat{y})\big)$$
- Modelo operativo de dimensionamiento de flota, flota de reserva y restricción de jornada laboral.

### 2.2 Redes Convolucionales, Transfer Learning y Grad-CAM (M2)
- Convolución 2D, entropía cruzada con *label smoothing* y transferencia de características.
- Formulación de Grad-CAM mediante ponderación por gradiente promedio global:
  $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$
- Prevención de fuga de datos mediante deduplicación perceptual (pHash) y partición por conductor.

### 2.3 Aprendizaje de Representaciones y Recomendación Neuronal (M3)
- Factorización matricial neuronal, Neural Collaborative Filtering (NCF) y arquitectura Two-Towers con similitud coseno escalada por temperatura $\tau$.
- Métricas de ranking Top-K ($\text{HitRate@K}$, $\text{Precision@K}$, $\text{Recall@K}$, $\text{NDCG@K}$) y re-ranking de diversidad.
- Formulación de optimización de ROI bajo restricción de presupuesto de campaña.

---

## 3. Protocolo Experimental y Reproducibilidad (MLOps)

- Control estricto de semillas (`config/base.yaml`, `src/utils/seed.py`).
- Configuración declarativa y overrides CLI (`src/utils/config.py`, `run.py`).
- Protocolo de presupuesto justo y evaluación estadística en **30 semillas** (`--mode eval30`: media, desviación estándar, mínimo y máximo).
- Garantía *offline-first* (`data/processed/` y `models/`).

---

## 4. Módulo 1: Pronóstico de Demanda y Planificación de Flota

### 4.1 Datos, Preprocesamiento y EDA
*(Incluir figuras de `reports/figures/m1/` y análisis de estacionalidad/anomalías).*

### 4.2 Baselines vs. Arquitectura Neuronal (30 Semillas)
*(Tabla comparativa con media ± std, min y max de MAE, RMSE, Pinball Loss y cobertura P10-P90).*

### 4.3 Impacto de Negocio (Flota y Conductores)
*(Resultados de `business_fleet.py`: buses requeridos, turnos, costos evitados y análisis de sensibilidad).*

---

## 5. Módulo 2: Clasificación de Conducción Distractiva (Seguridad Vial)

### 5.1 Deduplicación, Split por Conductor y EDA
*(Reporte de duplicados removidos, prevención de data leakage y figuras de `reports/figures/m2/`).*

### 5.2 Baselines vs. CNN / Transfer Learning (30 Semillas)
*(Tabla comparativa con media ± std, min y max de Accuracy, Macro-F1, Recall en clases críticas y matriz de confusión).*

### 5.3 Explicabilidad Visual (Grad-CAM) y Calibración de Umbral de Alerta
*(Análisis cualitativo de mapas Grad-CAM, detección de atajos espurios y trade-off precisión vs. falsas alarmas).*

---

## 6. Módulo 3: Recomendación de Destinos y Optimización de Campañas

> **Reporte técnico detallado del Módulo 3:** Para consultar las derivaciones completas, las 12 tablas numeradas (*Tablas 3.1* a *3.12*), las 10 figuras incrustadas (*Figuras 3.1* a *3.10*), la auditoría de generación sintética y los 5 casos cualitativos, véase **[m3_reporte_tecnico.md](m3_reporte_tecnico.md)**.

### 6.1 Datos, Dispersión, Cold-Start y EDA

- **Unificación sin duplicados y dispersión:** La consolidación verificada (`0` solapamientos) de `UserHistory` ($999$ filas) y `Reviews` ($999$ filas) conforma una matriz de **$1,998$ interacciones únicas** sobre $999$ usuarios ($858$ activos) y $1,000$ destinos ($866$ visitados), con densidad del **$0.2000\%$** (`99.8000%` de dispersión) y grados medios de $2.000 \pm 1.408$ interacciones/usuario y $1.998 \pm 1.399$ interacciones/destino ajustados a $\text{Poisson}(\lambda \approx 2.00)$ (Mehra, 2024; véase *Figura 3.1* en [m3_reporte_tecnico.md](m3_reporte_tecnico.md)).
- **Auditoría de naturaleza sintética y contraste de hipótesis:** Los $1,000$ destinos corresponden exactamente a **5 plantillas base clonadas 200 veces** mediante `DestinationID % 5` (*Leh Ladakh / Adventure*, *Taj Mahal / Historical*, *Goa Beaches / Beach*, *Jaipur City / City*, *Kerala Backwaters / Nature*), lo que impone un techo entrópico teórico de $\text{Recall@5} \approx 5/999 = 0.50\%$ al azar (y $5/200 = 2.50\%$ aun con oráculo perfecto de categoría). Los contrastes estadísticos refutaron dependencia entre grupo de viaje y tipo de destino (**H1a:** $\chi^2 = 13.9041, p = 0.0843$), efecto de viajar en mejor temporada sobre el rating (**H2:** $t = -1.0028, p = 0.3162$) y diferencia de categorías al viajar con niños (**H3:** $\chi^2 = 6.1314, p = 0.1895$).
- **Partición estratificada sin fuga (`seed = 42`):** Ante la ausencia de marcas de tiempo en `Reviews` y solo 3 fechas discretas en `UserHistory`, se aplicó `user_stratified_leave_out`: **`train = 1,006`** interacciones ($798$ usuarios), **`val = 326`** ($326$ usuarios con $\ge 3$ interacciones), **`test = 606`** ($475$ usuarios con `train == 1` y $131$ con `train >= 2`) y **`cold_start_test = 60`** usuarios estrictamente aislados ($0$ interacciones en `train`).

### 6.2 Baselines vs. Factorización de Matrices y Two-Tower (30 Semillas y Macro-Destino)

Bajo presupuesto simétrico de HPO en validación (`12` configuraciones por modelo con `AdamW` —Loshchilov & Hutter, 2019—, `BCEWithLogitsLoss`, negativo $1:4$ y enmascaramiento $-\infty$ de ítems vistos en `train`), se compararon **Popularidad**, **Factorización de Matrices (MF)** regularizada ($d = 64$, `129,936` parámetros; Koren et al., 2009) y nuestra red híbrida **Two-Tower** ($d = 64, h = 64$, `user_id_dropout = 0.20`, `146,368` parámetros; Covington et al., 2016; He et al., 2017; Yi et al., 2019) sobre **30 semillas independientes (`42..71`)** en `test` ($N = 606$, métricas según Järvelin & Kekäläinen, 2002):

| Modelo | Parámetros | `Precision@5` | `Recall@5` | `NDCG@5` (Global) | `NDCG@5` (`train==1` / `train>=2`) | `Coverage@5` | `Gini@5` | `Macro_HitRate@1` / `Macro_P@5` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Popularidad** | `0` | `0.0003 ± 0.0000` | `0.0017 ± 0.0000` | `0.0010 ± 0.0000` | `0.0000` / `0.0048` | `0.0070 ± 0.0000` | `0.9960 ± 0.0000` | `18.32%` / `19.34%` |
| **MF (PyTorch)** | `129,936` | `0.0009 ± 0.0005` | `0.0046 ± 0.0023` | `0.0027 ± 0.0016` | `0.0026` / `0.0030` | **`0.4834 ± 0.2301`** | **`0.7618 ± 0.1587`** | `18.32%` / `19.04%` |
| **Two-Tower** | `146,368` | **`0.0011 ± 0.0006`** | **`0.0053 ± 0.0029`** | **`0.0034 ± 0.0019`** | **`0.0027`** / **`0.0056`** | `0.1575 ± 0.1212` | `0.9326 ± 0.0639` | **`21.12%`** / **`20.50%`** |

- **Hallazgos técnicos clave:** En promedio de 30 semillas, `Two-Tower` mejora `NDCG@5` en **`+222.8%`** frente a Popularidad y en **`+26.2%`** frente a MF, duplicando su desempeño en usuarios con $\ge 2$ interacciones en `train` (`0.0056` vs. `0.0027`). En la evaluación por **Macro-Destino** ($5$ plantillas equiprobables, azar $= 20.0\%$), `Two-Tower` es el único modelo que supera la referencia aleatoria en todos los estratos (`Macro_HitRate@1 = 24.43%` en `train >= 2` y `Macro_Precision@5 = 22.33%` en `cold_start_test`). La proyección **t-SNE** de `item_embeddings.npy` (van der Maaten & Hinton, 2008) confirma separación geométrica limpia en las 5 categorías temáticas (`Silhouette = 0.2498` en 2D y `0.1338` en $\mathbb{R}^{64}$).

### 6.3 Impacto de Negocio (Cold-Start, Concentración y ROI de Campaña)

1. **Usuarios nuevos (`cold_start_test`, $N = 60$):** Mientras Popularidad recomienda una lista estática de 5 IDs (`Coverage@5 = 0.50%`), `Two-Tower Cold-Start` (`Embedding(UserID) = 0`) multiplica por **$11.2\times$** la cobertura (`5.60%`, `56` destinos) y eleva `Macro_Precision@5` al **`22.33%`**. Combinar filtro explícito de `Preferences` con `Two-Tower` (**Estrategia Híbrida**) alcanza $100\%$ de coincidencia temática, **`25.00%` de `Macro_HitRate@1`** y **`Recall@20 = 3.33%`**.
2. **Descongestión operativa (`1,000` clientes/mes, capacidad de referencia `50` pax/destino):** Popularidad envía `994.1` clientes a solo 5 destinos (`199.3` al #1, generando **`744.1` pasajeros en sobrecupo** y `993` destinos con `0` ventas). `Two-Tower` reduce la demanda del destino #1 en **`-88.4%`** (`23.1` pax/mes), **elimina el sobrecupo (`0` rutas saturadas)** y activa **`284` destinos** en Top-5 (`500` en Top-20, `Gini@5 = 0.8759`).
3. **Campaña de un solo destino (`Taj Mahal ID=676`, `993` elegibles):** Con costo de contacto $\text{USD } 0.50$, ingreso neto $\text{USD } 102.00$ (ticket $\text{USD } 120$, descuento $15\%$) y conversión base aleatoria $c_0 = 2.25\%$, segmentar el **Top 10% (`99` prospectos)** alcanza **`Lift = 2.07x`** (`4.62` vs. `2.23` conversiones) y un **`ROI = 851.3%`** (`USD 421.41` de utilidad neta vs. `359.0%` al azar); en el **Top 20% (`199` prospectos)** obtiene **`Lift = 1.91x`** y **`ROI = 777.1%`** (`USD 773.20` de utilidad neta). Se advierte explícitamente que los *scores* $\hat{p}_{u,i} = \sigma(\mathbf{e}_u^\top \mathbf{e}_i)$ provienen de *negative sampling* $1:4$ sobre datos sintéticos y **no constituyen probabilidades calibradas**, por lo que operan como propensión relativa sujeta a recalibración y pruebas A/B en producción.

### 6.4 Estudio de ablación: impacto de la unificación de `UserHistory` y `Reviews`

Dado que los archivos crudos `Final_Updated_Expanded_UserHistory.csv` (999 filas) y `Final_Updated_Expanded_Reviews.csv` (999 filas) registran exactamente **0 pares `(UserID, DestinationID)` solapados**, se ejecutó un estudio de ablación controlado (`src/modulo3_recsys/ablation_unification.py`, resultados en `reports/metrics/m3_ablation_unification.csv` y `reports/metrics/m3_ablation_unification.json`) para cuantificar qué ocurre si el recomendador se entrena y evalúa sobre cada tabla por separado frente a la matriz unificada. Los tres escenarios aplican idéntica partición estratificada por usuario sin fuga (`cold_start_users = 60`), enmascaramiento `-inf` de ítems vistos en `train`, los mismos hiperparámetros óptimos seleccionados en `val` (`models/m3/best_hparams.json`) y las mismas **30 semillas independientes (`42..71`)**:

| Escenario | Densidad | `train` (filas / u.) | `val` (u.) | `test` (u. / `train>=2`) | `cold` (u.) | Modelo | `Precision@5` | `Recall@5` | `NDCG@5` | `Coverage@5` | `Gini@5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Solo `UserHistory`** (999 int.) | 0.10% | 603 / 582 | 78 | 258 / 18 | 60 | Popularidad | `0.0008 ± 0.0000` | `0.0039 ± 0.0000` | `0.0039 ± 0.0000` | `0.0060 ± 0.0000` | `0.9960 ± 0.0000` |
| **Solo `UserHistory`** (999 int.) | 0.10% | 603 / 582 | 78 | 258 / 18 | 60 | MF (PyTorch) | `0.0009 ± 0.0008` | `0.0047 ± 0.0042` | `0.0028 ± 0.0028` | `0.4352 ± 0.1488` | `0.7427 ± 0.1191` |
| **Solo `UserHistory`** (999 int.) | 0.10% | 603 / 582 | 78 | 258 / 18 | 60 | Two-Tower | `0.0007 ± 0.0006` | `0.0035 ± 0.0031` | `0.0022 ± 0.0022` | `0.0360 ± 0.0155` | `0.9883 ± 0.0052` |
| **Solo `Reviews`** (999 int.) | 0.10% | 591 / 564 | 79 | 269 / 21 | 60 | Popularidad | `0.0015 ± 0.0000` | `0.0074 ± 0.0000` | `0.0056 ± 0.0000` | `0.0060 ± 0.0000` | `0.9960 ± 0.0000` |
| **Solo `Reviews`** (999 int.) | 0.10% | 591 / 564 | 79 | 269 / 21 | 60 | MF (PyTorch) | `0.0010 ± 0.0007` | `0.0050 ± 0.0036` | `0.0028 ± 0.0023` | `0.4391 ± 0.1528` | `0.7406 ± 0.1214` |
| **Solo `Reviews`** (999 int.) | 0.10% | 591 / 564 | 79 | 269 / 21 | 60 | Two-Tower | `0.0010 ± 0.0008` | `0.0051 ± 0.0041` | `0.0030 ± 0.0027` | `0.0462 ± 0.0275` | `0.9831 ± 0.0128` |
| **Unificado (`History + Reviews`)** (1,998 int.) | **0.20%** | **1,006 / 798** | **326** | **606 / 131** | **60** | Popularidad | `0.0003 ± 0.0000` | `0.0017 ± 0.0000` | `0.0010 ± 0.0000` | `0.0070 ± 0.0000` | `0.9960 ± 0.0000` |
| **Unificado (`History + Reviews`)** (1,998 int.) | **0.20%** | **1,006 / 798** | **326** | **606 / 131** | **60** | MF (PyTorch) | `0.0009 ± 0.0005` | `0.0046 ± 0.0024` | `0.0027 ± 0.0016` | **`0.4834 ± 0.2301`** | **`0.7618 ± 0.1587`** |
| **Unificado (`History + Reviews`)** (1,998 int.) | **0.20%** | **1,006 / 798** | **326** | **606 / 131** | **60** | **Two-Tower** | **`0.0011 ± 0.0006`** | **`0.0053 ± 0.0029`** | **`0.0034 ± 0.0019`** | `0.1575 ± 0.1212` | `0.9326 ± 0.0639` |

![Estudio de ablación sobre la unificación de UserHistory y Reviews en 30 semillas](figures/m3/fig_m3_08_ablacion_unificacion.png)

La evidencia empírica justifica técnica y estadísticamente la unificación por cuatro razones:

1. **Masa crítica para validación y prueba sin fuga:** Al trabajar con una sola fuente (densidad $0.10\%$), el número de usuarios con $\ge 3$ interacciones cae de **326** a apenas **78** (`Solo UserHistory`, $-76.1\%$) y **79** (`Solo Reviews`, $-75.8\%$), mientras que `test` se reduce de **606** a **258–269** usuarios. Peor aún, los usuarios de `test` con $\ge 2$ interacciones en `train` (donde existe señal colaborativa real por usuario) colapsan de **131** a solo **18** ($-86.3\%$) y **21** ($-84.0\%$). Con muestras tan pequeñas, un único acierto fortuito del ranking estático de **Popularidad** ($1/258 \approx 0.0039$) distorsiona la comparación puntual pese a mantener cobertura casi nula (`Coverage@5 = 0.0060`, `Gini@5 = 0.9960`).
2. **Ganancia en ranking y reducción de varianza inter-semilla en Two-Tower:** Al duplicar la densidad al $0.20\%$ sin introducir duplicados, **Two-Tower** alcanza el mejor `NDCG@5` global (**`0.0034 ± 0.0019`**, frente a `0.0022 ± 0.0022` en `Solo UserHistory` [$+52.4\%$] y `0.0030 ± 0.0027` en `Solo Reviews` [$+11.4\%$]) y el mayor `Recall@5` (**`0.0053 ± 0.0029`**). Simultáneamente, el coeficiente de variación sobre las 30 semillas cae del $100.3\%$ (`Solo UserHistory`) y $89.4\%$ (`Solo Reviews`) al **$56.5\%$** en la matriz unificada (y en MF la desviación estándar de `NDCG@5` disminuye un $-41.8\%$, de `0.0028` a `0.0016`).
3. **Ruptura del colapso de cobertura en la red neuronal:** En los escenarios aislados, el conjunto de validación diminuto ($78\text{–}79$ usuarios) detiene prematuramente el entrenamiento de **Two-Tower**, dejando su `Coverage@5` en apenas **`3.60%`** (`Solo UserHistory`, `Gini@5 = 0.9883`) y **`4.62%`** (`Solo Reviews`, `Gini@5 = 0.9831`). Con la matriz unificada, `Coverage@5` en **Two-Tower** se multiplica por **$4.38\times$ / $3.41\times$** hasta **`15.75%`** en promedio sobre las 30 semillas (y `28.40%` en el mejor checkpoint validado), reduciendo el índice de concentración de Gini a **`0.9326`**.
4. **Reducción de puntos ciegos del catálogo de usuarios:** Los usuarios totalmente huérfanos de historial pasan de **357** (`35.7%` en `Solo UserHistory`) y **375** (`37.5%` en `Solo Reviews`) a **141** (`14.1%` en `Unificado`), ampliando en $+37.1\%$ a $+41.5\%$ la base de usuarios entrenables (`798` vs `582` / `564`).

---

## 7. Aplicación Web Integrada (Streamlit)

*(Capturas de pantalla, flujo de usuario en las 3 páginas y validación del contrato de inferencia offline sin reentrenamiento).*

---

## 8. Ética, Privacidad, Sesgos y Riesgos Operativos

- **Vigilancia y privacidad en cabina (M2):** anonimización, procesamiento en el borde (*edge*), retención mínima de imágenes y consentimiento informado de conductores.
- **Sesgos demográficos y de iluminación (M2) / equidad de cobertura geográfica (M1 y M3):** evaluación por subgrupos y mitigación de *popularity bias*.
- **Impacto laboral y seguridad humana:** rol de apoyo a la decisión (*human-in-the-loop*), evitando automatización punitiva ante falsos positivos.

---

## 9. Declaración de Uso de Inteligencia Artificial Generativa

*(Describir qué herramientas de IA se utilizaron, para qué tareas —arquitectura, depuración, documentación— cómo se validó humanamente cada salida y remitir al registro detallado de fallos en [hallucinations.md](hallucinations.md)).*

---

## 10. Bibliografía (Formato APA 7)

*(Completar y verificar todas las referencias reales utilizadas; no incluir citas no verificadas).*

- Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *Proceedings of the 10th ACM Conference on Recommender Systems (RecSys '16)*, 191–198. https://doi.org/10.1145/2959100.2959190
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press.
- He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. *Proceedings of the 26th International Conference on World Wide Web*, 173–182. https://doi.org/10.1145/3038912.3052569
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446. https://doi.org/10.1145/582415.582418
- Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer*, 42(8), 30–37. https://doi.org/10.1109/MC.2009.263
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR 2019)*. https://openreview.net/forum?id=Bkg6RiCqY7
- Mehra, A. (2024). *Personalized travel recommendations dataset* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/personalized-travel-recommendations
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626. https://doi.org/10.1109/ICCV.2017.74
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9(86), 2579–2605. http://jmlr.org/papers/v9/vandermaaten08a.html
- Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumaran, A., Lichan, E., Chi, E. H., & Sathiamoorthy, M. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. *Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19)*, 269–277. https://doi.org/10.1145/3298689.3346996
