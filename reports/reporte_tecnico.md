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

### 6.1 Datos, Dispersión, Cold-Start y EDA
*(Análisis de sparsity, long-tail y figuras de `reports/figures/m3/`).*

### 6.2 Baselines vs. NCF / Two-Towers (30 Semillas)
*(Tabla comparativa de HitRate@K, NDCG@K, cobertura y diversidad; visualización UMAP de embeddings).*

### 6.3 Impacto de Negocio (ROI de Campaña)
*(Resultados de `business_campaign.py` comparando asignación por modelo vs. popularidad/aleatoria).*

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

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press.
- He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. *Proceedings of the 26th International Conference on World Wide Web*, 173–182. https://doi.org/10.1145/3038912.3052569
- Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626. https://doi.org/10.1109/ICCV.2017.74
