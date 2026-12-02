# Trabajo 3: Redes Neuronales para Series de Tiempo, Imágenes y Recomendación

**Sistema inteligente integrado para pronóstico de demanda, seguridad vial y recomendación en una empresa de transporte (`RN-T3`)**

- **Institución:** Universidad Nacional de Colombia — Sede Medellín, Facultad de Minas, Departamento de Ciencias de la Computación y de la Decisión
- **Curso:** Redes neuronales y algoritmos bioinspirados — **Semestre 2026-02**
- **Profesor:** Juan David Ospina Arango | **Monitor:** Andrés Mauricio Zapata Rincón
- **Autores (Equipo de Trabajo):** Salome Murillo Gaviria ; Nicolas David Zambrano Murcia ; Oky Ruiz de la Rosa ; Andres Perez Cano


> **Barra de Enlaces Oficiales del Proyecto**
> - **Reporte Técnico publicado (Blog Web):** [https://nsja2806.github.io/RN-T3/](https://nsja2806.github.io/RN-T3/)
> - **Repositorio Git reproducible:** [https://github.com/nsja2806/rn-t3](https://github.com/nsja2806/rn-t3)
> - **Aplicación Web publicada (Streamlit):** [https://pronosticodedemandayseguridadvial.streamlit.app/](https://pronosticodedemandayseguridadvial.streamlit.app/)
> - **Video Promocional (Pitch del Sistema, 2–3 min):** [https://youtu.be/4MeD7MaRfMg](https://youtu.be/4MeD7MaRfMg)
> - **Videos de Contribución Individual (4 integrantes, 2–3 min c/u):** ver desglose completo del Integrante 1 al Integrante 4 en la **Tabla 6.2**

---

## 1. Resumen Ejecutivo y Propósito del Sistema Integrado

Una empresa de transporte intermunicipal de pasajeros enfrenta simultáneamente tres desafíos críticos de ingeniería y gestión que impactan sus costos operativos, la integridad física en carretera y la diversificación de sus ingresos comerciales:

1. **Planeación táctica de capacidad operativa (Módulo 1 — Series de Tiempo):** anticipar con **30 días de antelación** cuántos pasajeros abordarán cada ruta dirigida para programar despachos diarios, dimensionar la flota física acoplada en corredores de ida y vuelta, y asignar la plantilla de conductores cumpliendo la legislación laboral y vial colombiana vigente a 2026 (Congreso de la República de Colombia, 2021, 2025; Ministerio de Transporte de Colombia, 2013, 2022; Presidencia de la República de Colombia, 1970). Subestimar la demanda deja pasajeros sin silla en terminal; sobredimensionarla inmoviliza capital en buses y turnos ociosos.
2. **Prevención activa de siniestralidad en cabina (Módulo 2 — Visión por Computador):** monitorear mediante cámaras en cabina el comportamiento al volante para distinguir conducción atenta frente a maniobras de giro y conductas distractoras de alto riesgo —escribir o hablar por teléfono celular y otras distracciones como somnolencia o ingesta de bebidas— (Afridi et al., 2024, 2025), traduciendo probabilidades calibradas en una política explícita de alerta sensible a costos y auditable visualmente mediante **Grad-CAM** (Selvaraju et al., 2017).
3. **Fidelización comercial y diversificación turística (Módulo 3 — Sistemas de Recomendación):** acompañar el lanzamiento de una nueva línea de paquetes turísticos internacionales en alianza con operadores receptivos (iniciando con destinos en India; Mehra, 2024) mediante un recomendador personalizado capaz de atender tanto a clientes recurrentes con historial como a viajeros nuevos sin registros previos (*Cold-Start*), evitando saturar pocos destinos populares y maximizando el retorno de campañas promocionales focalizadas.

Lejos de asumir dogmáticamente que una red neuronal profunda supera siempre a los métodos estadísticos o lineales clásicos, este trabajo aplica una **regla estricta de comparación justa** sobre los tres módulos: idénticas particiones libres de fuga de información (*data leakage*), presupuestos explícitos y simétricos de búsqueda de hiperparámetros (HPO) evaluados exclusivamente en validación, cuantificación rigurosa de la variabilidad estocástica sobre **30 semillas independientes (`42..71`)** y traducción directa de las métricas técnicas a costos, riesgos y utilidades del negocio. La **Tabla 0.1** sintetiza la arquitectura integral del repositorio y los hallazgos principales auditados.

**Tabla 0.1.** *Síntesis ejecutiva de los tres módulos del Sistema Integrado de Transporte (`RN-T3`).*

| Dimensión | Módulo 1: Demanda y Operación (`m1`) | Módulo 2: Conducción Distractiva (`m2`) | Módulo 3: Recomendación de Destinos (`m3`) |
| :--- | :--- | :--- | :--- |
| **Fuente primaria de datos** | SuperTransporte (`eh75-8ah6`) + DANE DIVIPOLA (`gdxc-w37w`); `8` rutas (`4` corredores), `2021–2023` (`8,760` registros diarios) | *Multi-Class Driver Behavior Dataset* (Afridi et al., 2024, 2025); `7,276` imágenes válidas (`10` corruptas excluidas), `5` clases | *Travel Recommendation Dataset* (Mehra, 2024); `999` usuarios, `1,000` destinos (`5` plantillas $\times 200$), `1,998` interacciones |
| **Esquema anti-fuga** | Corte temporal estricto (`Train 21–22`, `Val 23-S1`, `Test 23-S2`) + *rolling origin* $H=30\text{d}$ sin variables $> t_0$ | Componentes conexas por similitud coseno $\ge 0.70$ (`368` grupos); split por grupo completo (`0.0%` fuga $\ge 0.70$) | `user_stratified_leave_out`: `train=1,006`, `val=326`, `test=606` (*warm*) y `cold_start_test=60` (`0` apariciones en `train`) |
| **Modelos de referencia** | `Seasonal Naive` ($m=7$, `8` params) y `Ridge + Calendario` + `QuantileRegressor` (`88` params) | `B0` Mayoritaria, `B1` Metadatos (`RF`), `B2` Histograma RGB + `LR`, y **`B3` Embeddings ResNet-18 congelados + `LR`** (`2,565` params) | `Popularidad Global` (`0` params) y `Factorización de Matrices (MF)` en PyTorch (`129,936` params) |
| **Redes neuronales evaluadas** | `GlobalMLPForecaster` (`17,756` params) y **`GlobalGRUForecaster`** (`21,442` params, encoder-decoder causal) | `CustomCNN` desde cero (`stem_stride=2`, `1,174,501` params) y **`ResNet-18` fine-tuned** (`11,179,077` params) + `MobileNetV3`/`EfficientNet` | **`TwoTowerModel`** híbrido (contenido + colaborativo + `user_id_dropout = 0.20`, `146,368` params) |
| **Resultado principal (30 semillas en `Test`)** | `GRU`: `MAE = 292.19 ± 8.69` (`-10.32%` vs Ridge `325.80`), `MASE = 1.0780 ± 0.0382`, `Pinball P90 = 66.19 ± 1.97`, Cob. `89.04%` | `ResNet-18`: `Macro-F1 = 0.8129 ± 0.0265` (vs `0.7181 ± 0.0925` en `CustomCNN` y `0.5309` en `B3`; Mann-Whitney $p = 2.2 \times 10^{-7}$) | `Two-Tower`: `NDCG@5 = 0.0034 ± 0.0019` (`+222.8%` vs Pop. `0.0010`, `+26.2%` vs MF `0.0027`); `Macro_HitRate@1 = 24.43%` (`train>=2`) |
| **Decisión e impacto de negocio** | Operar con `GRU P90` requiere `235.93` veh (`553.61` cond. en nómina) y ahorra **COP 262.46 MM/semestre** frente a `Ridge P90` | Agrupación A (`texting`+`talking`) con $T=0.771$ y $\tau^* = 0.167$ ($C_{\text{FN}}/C_{\text{FP}}=5$): **`3.3` omisiones y `36.6` falsas alarmas / 1,000 img** | Estrategia híbrida resuelve *Cold-Start* (`Macro_HR@1 = 25.0%`), elimina sobrecupo (`0` rutas saturadas) y logra `Lift = 2.07x` en Top 10% |

*Fuente: Elaboración propia a partir de los artefactos verificados en `reports/metrics/` y `config/*.yaml`.*

---

## 2. Fundamentación Matemática Común

Esta sección formaliza los bloques matemáticos transversales compartidos por las arquitecturas neuronales de los tres módulos y los vincula de manera explícita con su implementación exacta en PyTorch dentro del repositorio (`src/modulo1_demanda/`, `src/modulo2_vision/` y `src/modulo3_recsys/`). Las derivaciones específicas de cada dominio (celdas recurrentes, pérdidas de conteo/cuantiles, convolución 2D, Grad-CAM, factorización matricial y muestreo negativo) se desarrollan en las secciones propias de cada módulo.

### 2.1 Definición Formal de la Neurona Artificial

Siguiendo la formulación clásica de McCulloch y Pitts (1943), el perceptrón de Rosenblatt (1958) y su generalización diferenciable moderna (Goodfellow et al., 2016), una **neurona artificial** es un operador paramétrico $f_{\mathbf{w}, b}: \mathbb{R}^d \to \mathbb{R}$ que transforma un vector de entrada $\mathbf{x} = [x_1, x_2, \dots, x_d]^\top \in \mathbb{R}^d$ en dos etapas acopladas: una proyección afín (preactivación $z \in \mathbb{R}$) seguida de una función de activación escalar diferenciable (o subdiferenciable) $\varphi: \mathbb{R} \to \mathbb{R}$:

$$z = \mathbf{w}^\top \mathbf{x} + b = \sum_{j=1}^{d} w_j x_j + b, \qquad a = \varphi(z)$$

donde $\mathbf{w} \in \mathbb{R}^d$ es el vector de pesos sinápticos y $b \in \mathbb{R}$ es el sesgo (*bias*). Al agrupar $m$ neuronas en paralelo sobre la misma entrada $\mathbf{x} \in \mathbb{R}^d$, se obtiene una **capa densa** (`torch.nn.Linear(d, m)`), cuya ecuación vectorial para una capa $\ell$ con entrada $\mathbf{a}^{(\ell-1)} \in \mathbb{R}^{d_{\ell-1}}$, matriz de pesos $\mathbf{W}^{(\ell)} \in \mathbb{R}^{d_\ell \times d_{\ell-1}}$ y vector de sesgos $\mathbf{b}^{(\ell)} \in \mathbb{R}^{d_\ell}$ es:

$$\mathbf{z}^{(\ell)} = \mathbf{W}^{(\ell)} \mathbf{a}^{(\ell-1)} + \mathbf{b}^{(\ell)}, \qquad \mathbf{a}^{(\ell)} = \varphi_\ell\!\left(\mathbf{z}^{(\ell)}\right)$$

En capas convolucionales 2D (`torch.nn.Conv2d` en `src/modulo2_vision/models.py`), la misma neurona artificial opera con **pesos compartidos espacialmente** y **conectividad local** sobre vecindades $K_h \times K_w$ del tensor de entrada (sin sesgo explícito $b=0$ cuando va seguida inmediatamente por `BatchNorm2d`, cuyo parámetro $\beta_c$ absorbe el desplazamiento afín).

### 2.2 Funciones de Activación Utilizadas y sus Derivadas

La inspección exhaustiva del código fuente en los tres módulos confirma el uso de **seis funciones de activación principales** en los modelos finales desplegados (más dos funciones adicionales presentes internamente en los *backbones* ligeros evaluados en `single` dentro del Módulo 2). A continuación se presenta la definición exacta, la derivada analítica necesaria para *backpropagation* y el rol funcional de cada una, consolidados en la **Tabla 0.2**.

1. **Identidad (Lineal):** empleada para emitir *logits* sin restricción de rango antes de la función de pérdida o de una transformación de salida:
   $$\varphi_{\text{id}}(z) = z, \qquad \varphi'_{\text{id}}(z) = 1$$

2. **Unidad Lineal Rectificada — ReLU** (Nair & Hinton, 2010): introduce no linealidad evitando el desvanecimiento del gradiente en el semieje positivo ($z > 0$):
   $$\text{ReLU}(z) = \max(0, z) = \begin{cases} z, & z > 0 \\ 0, & z \le 0 \end{cases}, \qquad \frac{d}{dz}\text{ReLU}(z) = \begin{cases} 1, & z > 0 \\ 0, & z < 0 \end{cases}$$
   En el punto no diferenciable $z = 0$, PyTorch asigna el subgradiente convencional $0 \in [0, 1]$.

3. **Sigmoide Logística ($\sigma$):** comprime la recta real al intervalo abierto $(0, 1)$, actuando como compuerta multiplicativa diferenciable o como enlace canónico de Bernoulli:
   $$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \sigma(z)\big(1 - \sigma(z)\big) \in (0, 0.25]$$

4. **Tangente Hiperbólica ($\tanh$):** función impar acotada en $(-1, 1)$ y centrada en cero, utilizada para actualizar estados candidatos acotados en redes recurrentes:
   $$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\sigma(2z) - 1, \qquad \frac{d}{dz}\tanh(z) = 1 - \tanh^2(z) = \text{sech}^2(z) \in (0, 1]$$

5. **Softplus** (Dugas et al., 2001): aproximación suave y estrictamente positiva de ReLU con dominio en $\mathbb{R}$ e imagen en $(0, \infty)$, cuya derivada exacta coincide con la sigmoide logística:
   $$\text{Softplus}(z) = \ln\!\left(1 + e^z\right), \qquad \frac{d}{dz}\text{Softplus}(z) = \frac{e^z}{1 + e^z} = \sigma(z) \in (0, 1)$$
   En `src/modulo1_demanda/models.py` (`decode_outputs`), $\text{Softplus}$ garantiza simultáneamente tasas de conteo estrictamente positivas ($\tilde{\mu}_h = \text{Softplus}(z_{\mu,h}) + 10^{-4} > 0$) y brechas cuantílicas no negativas ($\tilde{q}_{0.90,h} - \tilde{\mu}_h = \text{Softplus}(z_{\Delta,h}) \ge 0$) con gradientes nunca nulos.

6. **Softmax Multiclase:** generalización vectorial $\text{Softmax}: \mathbb{R}^K \to \Delta^{K-1}$ al símplex de probabilidad para $K$ clases mutuamente excluyentes:
   $$p_k = \text{Softmax}(\mathbf{z})_k = \frac{e^{z_k - z_{\max}}}{\sum_{j=1}^{K} e^{z_j - z_{\max}}}, \quad k \in \{1, \dots, K\}, \qquad \frac{\partial p_k}{\partial z_j} = p_k\left(\delta_{kj} - p_j\right)$$
   donde $z_{\max} = \max_\ell z_\ell$ asegura estabilidad numérica frente a desbordamientos exponenciales y $\delta_{kj} = \mathbb{I}(k = j)$ es la delta de Kronecker.

7. **Activaciones internas de *backbones* explorados en M2 (`SiLU` y `Hardswish`):** en las corridas comparativas de una semilla (`m2_efficientnet_b0_single.json` y `m2_mobilenet_v3_small_single.json`), `EfficientNet-B0` (Tan & Le, 2019) utiliza $\text{SiLU}(z) = z\,\sigma(z)$ con derivada $\text{SiLU}'(z) = \sigma(z) + z\,\sigma(z)\big(1 - \sigma(z)\big)$, mientras que `MobileNetV3-Small` (Howard et al., 2019) emplea la aproximación eficiente por tramos $\text{Hardswish}(z) = z \cdot \frac{\min(\max(z + 3, 0), 6)}{6}$, cuya derivada es $0$ si $z < -3$, $\frac{2z + 3}{6}$ si $-3 < z < 3$, y $1$ si $z > 3$.

**Tabla 0.2.** *Mapa exacto de funciones de activación empleadas en el código fuente de los Módulos 1, 2 y 3.*

| Función de Activación | Rango de Salida | Derivada Analítica | Ubicación Exacta en el Repositorio (Módulo, Arquitectura y Capa) |
| :--- | :---: | :---: | :--- |
| **Identidad** ($z$) | $(-\infty, \infty)$ | $1$ | **M1:** salida lineal `head` (`GlobalMLPForecaster`) y `decoder[-1]` (`GlobalGRUForecaster`). **M2:** clasificador final `fc` (`ResNet-18`) y `classifier[-1]` (`CustomCNN`). **M3:** proyecciones finales `user_mlp[-1]`, `item_mlp[-1]` y producto punto $\mathbf{e}_u^\top \mathbf{e}_i$. |
| **ReLU** ($\max(0, z)$) | $[0, \infty)$ | $\mathbb{I}(z > 0)$ | **M1:** capas ocultas de `GlobalMLPForecaster.backbone` y `GlobalGRUForecaster.decoder[1]` (`m1/models.py`). **M2:** los 4 bloques dobles `Conv-BN-ReLU` de `CustomCNN`, bloques residuales de `ResNet-18` (`m2/models.py`) y rectificación espacial de `GradCAM` (`m2/gradcam.py`). **M3:** capas ocultas `user_mlp[1]` e `item_mlp[1]` de `TwoTowerModel` (`m3/models.py`). |
| **Sigmoide** ($\sigma(z)$) | $(0, 1)$ | $\sigma(z)(1-\sigma(z))$ | **M1:** compuertas recurrentes de actualización $\mathbf{z}_\tau$ y reinicio $\mathbf{r}_\tau$ dentro de `nn.GRU` (`m1/models.py`). **M3:** verosimilitud implícita en `BCEWithLogitsLoss` (`m3/train.py`) y probabilidad predicha $\hat{p}_{u,i} = \sigma(\hat{z}_{u,i})$ en inferencia (`m3/predict.py`). |
| **Tangente Hiperbólica** ($\tanh(z)$) | $(-1, 1)$ | $1 - \tanh^2(z)$ | **M1:** activación del estado candidato oculto $\tilde{\mathbf{h}}_\tau$ dentro del encoder `nn.GRU` de `GlobalGRUForecaster` (`m1/models.py`). |
| **Softplus** ($\ln(1+e^z)$) | $(0, \infty)$ | $\sigma(z)$ | **M1:** función `decode_outputs` (`m1/models.py`) en la cabeza dual de `GlobalMLPForecaster` y `GlobalGRUForecaster` para parametrizar $\tilde{\mu}_h = \text{Softplus}(z_{\mu,h}) + 10^{-4}$ y $\tilde{q}_{0.90,h} = \tilde{\mu}_h + \text{Softplus}(z_{\Delta,h})$. |
| **Softmax** ($e^{z_k}/\sum_j e^{z_j}$) | $\Delta^{K-1}$ | $p_k(\delta_{kj} - p_j)$ | **M2:** conversión de *logits* a probabilidades multiclase ($K=5$) en `CrossEntropyLoss`, inferencia (`m2/train.py`) y calibración post-hoc por temperatura $\text{Softmax}(\mathbf{z}/T)$ (`m2/alerts.py`, `m2/predict.py`). |
| **SiLU / Hardswish** | $[-0.278, \infty)$ / $[-0.375, \infty)$ | $\sigma(z)(1+z(1-\sigma(z)))$ / por tramos | **M2 (exploración `single`):** bloques MBConv de `EfficientNet-B0` (`SiLU`) y bloques invertidos de `MobileNetV3-Small` (`Hardswish` / `Hardsigmoid`) en `m2/models.py`. |

*Fuente: Elaboración propia a partir de la auditoría de `src/modulo1_demanda/models.py`, `src/modulo2_vision/models.py`, `src/modulo2_vision/gradcam.py` y `src/modulo3_recsys/models.py`.*

### 2.3 Algoritmo de Backpropagation y Control de Norma de Gradiente

Sea una red neuronal profunda compuesta por $L$ capas parametrizadas por $\Theta = \{\mathbf{W}^{(\ell)}, \mathbf{b}^{(\ell)}\}_{\ell=1}^L$ y una función de pérdida diferenciable por muestra $\mathcal{L}\!\left(\hat{\mathbf{y}}, \mathbf{y}\right)$ donde $\hat{\mathbf{y}} = \mathbf{a}^{(L)}$. El algoritmo de **retropropagación del error (*backpropagation*)** (Rumelhart et al., 1986; Goodfellow et al., 2016) calcula eficientemente el gradiente exacto $\nabla_\Theta \mathcal{L}$ en tiempo $\mathcal{O}(|\Theta|)$ aplicando programación dinámica sobre la regla de la cadena desde la capa de salida $\ell = L$ hasta $\ell = 1$:

1. **Pasada hacia adelante (*forward pass*):** dado $\mathbf{a}^{(0)} = \mathbf{x}$, para $\ell = 1, \dots, L$ se almacenan en caché las preactivaciones $\mathbf{z}^{(\ell)} = \mathbf{W}^{(\ell)}\mathbf{a}^{(\ell-1)} + \mathbf{b}^{(\ell)}$ y las activaciones $\mathbf{a}^{(\ell)} = \varphi_\ell(\mathbf{z}^{(\ell)})$.
2. **Sensibilidad en la capa de salida ($\ell = L$):** se define el vector de error local $\boldsymbol{\delta}^{(L)} \equiv \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(L)}} \in \mathbb{R}^{d_L}$:
   $$\boldsymbol{\delta}^{(L)} = \nabla_{\mathbf{a}^{(L)}} \mathcal{L} \odot \varphi'_L\!\left(\mathbf{z}^{(L)}\right)$$
   *(Cuando $\varphi_L$ y $\mathcal{L}$ forman un par canónico acoplado —como `Softmax + NLL` en M2 o `Sigmoide + BCE` en M3— el jacobiano se simplifica analíticamente a la forma lineal limpia $\boldsymbol{\delta}^{(L)} = \mathbf{p} - \mathbf{q}$, eliminando inestabilidades numéricas).*
3. **Propagación recursiva hacia atrás ($\ell = L-1, \dots, 1$):** aplicando la regla de la cadena multivariable a través de $\mathbf{z}^{(\ell+1)} = \mathbf{W}^{(\ell+1)}\varphi_\ell(\mathbf{z}^{(\ell)}) + \mathbf{b}^{(\ell+1)}$:
   $$\boldsymbol{\delta}^{(\ell)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(\ell)}} = \left(\frac{\partial \mathbf{z}^{(\ell+1)}}{\partial \mathbf{a}^{(\ell)}}\right)^{\!\top} \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(\ell+1)}} \odot \frac{\partial \mathbf{a}^{(\ell)}}{\partial \mathbf{z}^{(\ell)}} = \Big(\big(\mathbf{W}^{(\ell+1)}\big)^\top \boldsymbol{\delta}^{(\ell+1)}\Big) \odot \varphi'_\ell\!\left(\mathbf{z}^{(\ell)}\right)$$
4. **Gradientes de parámetros en mini-lote de tamaño $B$:** promediando sobre las instancias $i = 1, \dots, B$ del mini-lote:
   $$\nabla_{\mathbf{W}^{(\ell)}} \mathcal{L}_{\text{batch}} = \frac{1}{B}\sum_{i=1}^{B} \boldsymbol{\delta}_i^{(\ell)} \left(\mathbf{a}_i^{(\ell-1)}\right)^{\!\top}, \qquad \nabla_{\mathbf{b}^{(\ell)}} \mathcal{L}_{\text{batch}} = \frac{1}{B}\sum_{i=1}^{B} \boldsymbol{\delta}_i^{(\ell)}$$

En el encoder `GRU` del Módulo 1, la retropropagación se extiende a lo largo de los $L_{\text{seq}} = 28$ pasos históricos mediante **Backpropagation Through Time (BPTT)** desenrollando el grafo computacional en el tiempo: $\frac{\partial \mathcal{L}}{\partial \mathbf{h}_\tau} = \left(\frac{\partial \mathbf{h}_{\tau+1}}{\partial \mathbf{h}_\tau}\right)^{\!\top} \frac{\partial \mathcal{L}}{\partial \mathbf{h}_{\tau+1}}$. Para prevenir explosiones ocasionales del gradiente producidas por productos repetidos de jacobianos o por picos extremos de demanda, tanto M1 (`src/modulo1_demanda/train.py`) como M3 (`src/modulo3_recsys/train.py`) aplican **recorte de norma global $L_2$ (*Gradient Norm Clipping*)** con umbral $c = 1.0$ (Pascanu et al., 2013) antes del paso del optimizador:

$$\mathbf{g} \leftarrow \begin{cases} \mathbf{g}, & \text{si } \|\mathbf{g}\|_2 \le c \\[4pt] \dfrac{c}{\|\mathbf{g}\|_2}\,\mathbf{g}, & \text{si } \|\mathbf{g}\|_2 > c \end{cases}, \qquad \|\mathbf{g}\|_2 = \sqrt{\sum_{p \in \Theta} \|\nabla_p \mathcal{L}\|_F^2}$$

### 2.4 Optimizador Empleado en el Repositorio: AdamW y Planificación Coseno

En los tres módulos del repositorio (`m1/train.py`, `m2/train.py` y `m3/train.py`), la totalidad de las redes neuronales se entrena exclusivamente con el optimizador **AdamW** (`torch.optim.AdamW`; Kingma & Ba, 2015; Loshchilov & Hutter, 2019), utilizando los hiperparámetros estándar de momentos $\beta_1 = 0.9$, $\beta_2 = 0.999$ y $\epsilon = 10^{-8}$.

Sea $\mathbf{g}_t = \nabla_{\boldsymbol{\theta}} \mathcal{L}_t(\boldsymbol{\theta}_{t-1})$ el gradiente estocástico de la función de pérdida pura (sin término $L_2$) en la iteración $t$, $\eta_t > 0$ la tasa de aprendizaje y $\lambda \ge 0$ el coeficiente de *weight decay*. AdamW mantiene estimadores exponenciales móviles del primer momento (media $\mathbf{m}_t$) y del segundo momento crudo (varianza no centrada $\mathbf{v}_t$), corrige su sesgo de inicialización en cero y aplica el **decaimiento de pesos de forma desacoplada** directamente sobre los parámetros:

$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\,\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t \odot \mathbf{g}_t$$

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$

$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda\,\boldsymbol{\theta}_{t-1}\right)$$

**Justificación matemática frente a Adam con penalización $L_2$:** como demostraron Loshchilov y Hutter (2019), en métodos adaptativos sumar $\frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2$ a la pérdida modifica $\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\boldsymbol{\theta}_{t-1}$, haciendo que el término regularizador sea dividido por $\sqrt{\hat{\mathbf{v}}_t}$. En consecuencia, pesos con gradientes históricos grandes (como *embeddings* frecuentes en M3 o filtros tempranos en M2) reciben menor regularización efectiva que pesos poco activados. Al desacoplar $-\eta_t\lambda\boldsymbol{\theta}_{t-1}$ fuera del denominador adaptativo, AdamW restaura una contracción isotrópica uniforme y ortogonaliza la búsqueda de $(\eta, \lambda)$ durante el HPO.

Adicionalmente, en el Módulo 2 (`src/modulo2_vision/train.py`), la tasa de aprendizaje $\eta_t$ por época sigue una planificación **Cosine Annealing** sin reinicios (`CosineAnnealingLR`, Loshchilov & Hutter, 2017) desde $\eta_{\max}$ hasta $\eta_{\min} = 0$ a lo largo de $T_{\max}$ épocas, combinada en *Transfer Learning* con grupos paramétricos diferenciados ($\eta_{\text{backbone}, e} = 0.10 \cdot \eta_{\text{head}, e}$):

$$\eta_e = \frac{1}{2}\,\eta_{\max}\!\left(1 + \cos\!\left(\frac{e}{T_{\max}}\pi\right)\right), \quad e \in \{0, 1, \dots, T_{\max}\}$$

En el Módulo 2 también se emplea **entrenamiento en precisión mixta automática (`AMP` FP16/FP32)** con escalado dinámico de pérdida (`GradScaler`) sobre GPU CUDA: la pérdida se multiplica por un factor $S_t$ antes de `.backward()` para evitar subdesbordamiento (*underflow*) de gradientes pequeños en `float16`, y se divide por $S_t$ antes del paso de `AdamW` en `float32`.

### 2.5 Formulación Matemática de las Técnicas de Regularización Utilizadas

Para controlar la capacidad efectiva de las redes y evitar sobreajuste frente a muestras finitas o ruidosas, el repositorio implementa siete mecanismos complementarios de regularización documentados en la **Tabla 0.3**:

1. **Decaimiento de pesos ($L_2$ / $L_1$ y AdamW):** además del término desacoplado $-\eta_t\lambda\boldsymbol{\theta}_{t-1}$ en todas las redes neuronales, los baselines lineales minimizan objetivos convexos penalizados: en M1, `Ridge` resuelve $\min_{\mathbf{w}, b} \sum_i (y_i - \mathbf{w}^\top\mathbf{x}_i - b)^2 + \alpha\|\mathbf{w}\|_2^2$ ($\alpha = 1.0$) y `QuantileRegressor` minimiza $\frac{1}{N}\sum_i \rho_{0.90}(y_i - \mathbf{w}^\top\mathbf{x}_i - b) + \alpha\|\mathbf{w}\|_1$ ($\alpha = 10^{-3}$); en M2, `LogisticRegression` minimiza $\frac{1}{2}\|\mathbf{W}\|_F^2 - C\sum_i \ln p_{i, y_i}$ ($C = 0.01$ en `B3`).
2. **Dropout Invertido** (Srivastava et al., 2014): en cada iteración de entrenamiento con tasa de apagado $p \in [0, 1)$, cada activación intermedia se multiplica por una máscara independiente $\mathbf{m} \sim \text{Bernoulli}(1 - p)^d$ reescalada por $(1 - p)^{-1}$ para mantener invariante la esperanza matemática en inferencia:
   $$\tilde{\mathbf{h}} = \begin{cases} \dfrac{1}{1 - p}\,(\mathbf{m} \odot \mathbf{h}), & \text{en modo } \texttt{train()}, \quad m_j \stackrel{\text{i.i.d.}}{\sim} \text{Bernoulli}(1 - p) \\[8pt] \mathbf{h}, & \text{en modo } \texttt{eval()} \end{cases} \implies \mathbb{E}[\tilde{\mathbf{h}}] = \mathbf{h}$$
3. **User-ID Dropout Estructural sin Reescalado** (Covington et al., 2016; Yi et al., 2019): en `TwoTowerModel.encode_users` (`src/modulo3_recsys/models.py`), el vector completo $\mathbf{u}_u \in \mathbb{R}^d$ del identificador de usuario se multiplica por un escalar $\xi_u \sim \text{Bernoulli}(1 - p_{\text{id}})$ ($p_{\text{id}} = 0.20$) **sin dividir por $1 - p_{\text{id}}$**:
   $$\tilde{\mathbf{u}}_u = \xi_u \cdot m_u \cdot \mathbf{u}_u, \qquad \xi_u \in \{0, 1\}$$
   Esto obliga al perceptrón de usuario a producir representaciones válidas cuando recibe exactamente el vector nulo $\tilde{\mathbf{u}}_u = \mathbf{0}_d$, coincidiendo sin sesgo de escala con la condición de inferencia para clientes *Cold-Start*.
4. **Parada Temprana (*Early Stopping*) con Restauración de Checkpoint** (Prechelt, 1998): dado un criterio escalar de validación $M_{\text{val}}(e)$ evaluado al cierre de cada época $e$ (donde se busca minimizar $M_{\text{val}}$ en M1 o maximizar $M_{\text{val}}$ en M2/M3), se conserva en memoria $\Theta^* = \Theta_{e^*}$ correspondiente a la mejor época $e^*$ y se detiene el entrenamiento si transcurren $P$ épocas consecutivas sin superar $M_{\text{val}}(e^*)$:
   $$e^* = \arg\text{opt}_{1 \le \tau \le e} M_{\text{val}}(\tau), \qquad \text{detener en época } e \text{ si } e - e^* \ge P$$
5. **Normalización por Lotes (*Batch Normalization*)** (Ioffe & Szegedy, 2015): aplicada en los bloques convolucionales de M2 (`nn.BatchNorm2d`), estandariza cada canal $c$ sobre el mini-lote y las coordenadas espaciales $(u, v)$ en entrenamiento ($\mu_c, \sigma_c^2$) aplicando parámetros afines aprendibles $(\gamma_c, \beta_c)$, mientras en evaluación emplea promedios móviles exponenciales $(\hat{\mu}_c, \hat{\sigma}_c^2)$:
   $$\hat{x}_{b,c,u,v} = \frac{x_{b,c,u,v} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}, \qquad y_{b,c,u,v} = \gamma_c\,\hat{x}_{b,c,u,v} + \beta_c$$
   Detalle crítico de implementación en `src/modulo2_vision/train.py`: durante las épocas iniciales con *backbone* congelado (`freeze_backbone_epochs`), las capas `BatchNorm` se fijan explícitamente en `.eval()` para no corromper las estadísticas preentrenadas de ImageNet.
6. **Suavizado de Etiquetas (*Label Smoothing*)** (Szegedy et al., 2016): en M2 (`CrossEntropyLoss(label_smoothing=ε)`), sustituye la distribución objetivo *one-hot* $\mathbf{e}_y$ por una mezcla convexa con la distribución uniforme sobre las $K = 5$ clases:
   $$q_k^{(\varepsilon)} = (1 - \varepsilon)\,\mathbb{I}(k = y) + \frac{\varepsilon}{K}, \qquad \mathcal{L}_{\text{LS}}(\mathbf{z}, y) = -\sum_{k=1}^{K} q_k^{(\varepsilon)} \ln \text{Softmax}(\mathbf{z})_k$$
   Esto acota la norma óptima de los *logits* e impide sobreconfianza extrema ($\hat{p}_y \to 1$); como contrapartida teórica comprime las probabilidades hacia $1/K$, razón por la cual en `src/modulo2_vision/alerts.py` y `predict.py` se aplica **calibración por temperatura** $T$ sobre validación antes de evaluar umbrales de decisión.
7. **Aumento de Datos Dinámico en Entrenamiento (*Data Augmentation*)** (`src/modulo2_vision/train.py`): muestrea en cada época transformaciones continuas afines (rotación $\pm 10^\circ$, zoom $[0.85, 1.00]$, traslación $\pm 5\%$) y fotométricas (brillo y contraste $\pm 20\%$) exclusivamente sobre `train`, aproximando la minimización del riesgo vicario (*Vicinal Risk Minimization*) sin alterar `val` ni `test`, y omitiendo deliberadamente el volteo horizontal para preservar la lateralidad física del volante.

**Tabla 0.3.** *Resumen de técnicas de regularización implementadas y sus valores configurados por módulo.*

| Técnica de Regularización | Módulo 1 (`m1_demanda`) | Módulo 2 (`m2_vision`) | Módulo 3 (`m3_recsys`) |
| :--- | :--- | :--- | :--- |
| **Weight Decay (AdamW)** | `1e-5` en ganadores `GRU` y `MLP` (HPO: `1e-5..1e-3`) | `5.19e-3` en `ResNet-18`; `3.0e-3` en `CustomCNN` | `5e-4` en `Two-Tower`; `1e-3` en `MF` |
| **Dropout Invertido ($p$)** | `0.30` en `GRU` (estado + decoder); `0.20` en `MLP` | `0.20` en cabeza `ResNet-18`; `0.40` en `CustomCNN` | `0.20` en ambas torres `Two-Tower`; `0.30` en `MF` |
| **User-ID / Feature Dropout** | No aplica | No aplica | `user_id_dropout = 0.20` en Torre de Usuario |
| **Early Stopping (criterio / $P$)** | Menor `val_loss` híbrida (`patience = 8`; `6` en HPO) | Mayor `val_macro_f1` (`patience = 5`, tras descongelar) | Mayor `val_ndcg@5` (`patience = 10`; `9` en HPO) |
| **Batch Normalization** | No aplica (usa normalización causal por ventana $s_{r,t_0}$) | `BatchNorm2d` en `CustomCNN` y `ResNet-18` (`.eval()` al congelar) | No aplica |
| **Label Smoothing ($\varepsilon$)** | No aplica (regresión de conteo/cuantil) | `0.10` en `ResNet-18` ganador; `0.05` en `CustomCNN` | No aplica |
| **Data Augmentation / Muestreo** | Ventanas deslizantes causales (`stride = 1`) | Afín (rot. $\pm 10^\circ$, zoom $85\text{–}100\%$, trasl. $\pm 5\%$) + color $\pm 20\%$; **sin flip** | Re-muestreo estocástico de negativos $1:4$ por época |
| **Gradient Clipping / Freeze** | `clip_grad_norm_ = 1.0` | `freeze_backbone_epochs = 3` + $\eta_{\text{back}} = 0.1\eta_{\text{head}}$ | `clip_grad_norm_ = 1.0` |

*Fuente: Elaboración propia a partir de `config/m1_demanda.yaml`, `config/m2_vision.yaml`, `config/m3_recsys.yaml`, `models/m1/best_hparams.json`, `reports/metrics/m2_hpo_*.json` y `models/m3/best_hparams.json`.*

---

## 3. Módulo 1: Pronóstico de Demanda y Planeación de la Operación

### 3.1 Fuentes Oficiales de Datos, Codificación DIVIPOLA e Inconsistencias Empíricas

El transporte intermunicipal de pasajeros por carretera constituye el eje vertebral de la conectividad regional en Colombia. A diferencia de los sistemas urbanos masivos de alta frecuencia, la programación táctica intermunicipal exige decidir con semanas de anticipación cuántas unidades físicas asignar a cada corredor, cuántos conductores mantener en nómina activa respetando los topes legales de jornada y relevos a bordo en rutas largas, y cómo cubrir temporadas altas sin incurrir ni en flota propia ociosa durante los meses valle ni en agotamiento de sillas en fechas críticas.

El estudio integra dos fuentes primarias oficiales de datos abiertos del Estado colombiano:
1. **Superintendencia de Transporte:** conjunto de datos *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* (identificador Socrata `eh75-8ah6` en `datos.gov.co`; SuperTransporte, 2026), alimentado por los reportes operativos de las Terminales de Transporte Terrestre habilitadas en el país. La auditoría remota vía consultas SoQL ejecutada en `src/modulo1_demanda/inspect_remote.py` (`reports/m1_raw_inspection.txt`) confirmó un volumen global de **49,202,812 registros**, equivalentes a **50,839,100 despachos** y **420,494,779 pasajeros** movilizados entre `2019-08-04` y `2026-04-07` (excluyendo 3 registros con años corruptos).
2. **Departamento Administrativo Nacional de Estadística:** catálogo oficial de la *División Político-Administrativa de Colombia — DIVIPOLA* (identificador Socrata `gdxc-w37w`; DANE, 2026), compuesto por **1,122 municipios** únicos codificados mediante cadenas estandarizadas de 5 dígitos (`cod_mpio`: 2 dígitos de departamento + 3 de municipio), empleado para validar integridad geográfica y cruzar nombres oficiales.

El esquema real verificado en la API SODA de SuperTransporte (2026) consta exactamente de **10 variables**: `terminal` (`text`, terminal habilitada que reporta la salida), `clase_vehiculo` (`text`, tipología homologada como `BUS`, `BUSETA`, `MICROBUS`, `CAMIONETA`, `CAMPERO` o `AUTOMOVIL`), `nivel_servicio` (`text`, `LUJO` o `BASICO`), `municipio_origen_ruta` (`text`, código DIVIPOLA de origen), `municipio_destino_ruta` (`text`, código DIVIPOLA de destino), `fecha_despacho` (`floating_timestamp`, fecha calendario de despacho), `hora_despacho` (`text`, hora o franja reportada), `tipo_despacho` (`text`, despacho inicial en origen frente a paso en tránsito), `despachos` (`number`, cantidad de vehículos despachados) y `pasajeros` (`number`, conteo de pasajeros movilizados). Como documenta la **Tabla 1.1**, la auditoría exhaustiva sobre los 49.20 millones de registros reveló siete discrepancias críticas entre el diccionario teórico y los datos reales.

**Tabla 1.1.** *Inconsistencias empíricas detectadas en la auditoría remota de `eh75-8ah6` (49,202,812 registros) y tratamiento aplicado.*

| # | Hallazgo de Auditoría | Evidencia Cuantitativa en `eh75-8ah6` | Implicación y Regla en el Pipeline MLOps |
| :---: | :--- | :--- | :--- |
| 1 | **Codificación textual en `tipo_despacho` y doble conteo por tránsito** | Aunque diccionarios técnicos antiguos refieren códigos numéricos `1`/`2`, la base real contiene únicamente las cadenas `'ORIGEN'` (`39,124,098` filas; `334,120,793` pas) y `'TRANSITO'` (`10,078,714` filas; `86,373,986` pas). | Sumar ambos infla rutas largas al registrar el mismo vehículo en cada terminal intermedia (en `Bogotá → Cali` más del `80%` de registros brutos son pasos en tránsito por Ibagué, Armenia y Tuluá). Se filtra estrictamente `tipo_despacho = 'ORIGEN'`. |
| 2 | **Hueco estructural de cargue en 2024 y diciembre de 2025** | Entre `2021-01` y `2023-12` existen **36 meses continuos** (`588,804` a `889,038` filas/mes en `ORIGEN`). En cambio, `2024-01` tiene **`0` registros**, `2024-02` a `2024-12` caen a `1,233–20,371` filas/mes (`< 2.5%` del flujo real) y `2025-12` cae a `10,710` filas. | Entrenar o evaluar cruzando 2024 introduciría un vacío artificial de 12 meses. Se selecciona el bloque continuo íntegro **`2021-01-01` a `2023-12-31` (`1,095` días)**. |
| 3 | **Fechas imposibles por error de digitación** | `MAX(fecha_despacho)` reporta `6202-04-13`; existen 3 registros en los años `2202-02`, `2222-09` y `6202-04`, además de rezagos marginales en `2019-08..2020-12`. | Acotar el rango temporal válido `[2021-01-01, 2023-12-31]` descarta el `100%` de las marcas temporales corruptas. |
| 4 | **Alta proporción de despachos con `pasajeros = 0`** | No existen negativos (`pasajeros < 0`: `0`; `despachos <= 0`: `0`; nulos: `0`), pero **`6,576,784` filas (`13.367%`)** reportan `despachos >= 1` con `pasajeros = 0`. | Corresponden a salidas de reposicionamiento en vacío o planillas sin conteo de ocupación (`14.38%–16.22%` de los despachos en `Bogotá ↔ Villavicencio`). Se auditan explícitamente sin eliminar despachos reales. |
| 5 | **Códigos de destino fuera de DIVIPOLA (`77xxx`) y bucles locales** | `municipio_origen_ruta` cruza al `100.0%` con DANE (2026) (`369` municipios), pero `municipio_destino_ruta` presenta **`24,364` filas (`0.050%`)** en 6 códigos huérfanos (`77101–77106`, destinos internacionales) y **`319,838` filas (`0.650%`)** con `origen == destino`. | Se excluyen bucles intramunicipales y códigos no pertenecientes a la tabla oficial DIVIPOLA. |
| 6 | **Asimetría terminal y anomalía `Cali → Puebloviejo (47570)`** | Rutas suburbanas masivas (`Medellín → Rionegro`: `4.49M` pas; `Pereira → Santa Rosa`: `2.97M` pas) muestran `0` pasajeros en sentido inverso porque el municipio destino carece de Terminal habilitada. Además, `Cali (76001) → Puebloviejo, Magdalena (47570)` registra `3.80M` pas en un solo sentido (`>1,100 km` sin retorno), atribuible a error local de codificación. | Exigir pares **Ida ↔ Vuelta** verificados en ambos sentidos descarta automáticamente rutas sin terminal de retorno y errores de digitación geográfica. |
| 7 | **Truncamiento HTTP 500 en descargas planas de Socrata** | La descarga directa de CSV completo desde navegador se interrumpe alrededor de `510,274` filas incrustando un bloque JSON `{"error": true, "message": "Internal error", "status": 500}` (5 filas corruptas que fuerzan conversión a `float64` y eliminan ceros iniciales en códigos `05xxx`/`08xxx`). | La ingesta se realiza agregando en servidor mediante SoQL (`GROUP BY municipio_origen_ruta, municipio_destino_ruta, date_trunc_ymd(fecha_despacho)`) preservando los códigos como cadenas de 5 dígitos. |

*Fuente: Elaboración propia a partir de `src/modulo1_demanda/inspect_remote.py` y `reports/m1_raw_inspection.txt`.*

### 3.2 Caso de Uso, Construcción de las Series Diarias y Control Anti-Fuga

**Caso de uso operativo (Tarea 1):** el usuario directo del sistema es la **Dirección de Operaciones y Programación de Tráfico** de la empresa transportadora. Al cierre del día de corte $t_0$ (por ejemplo, el último día hábil del mes o cada viernes de reprogramación semanal), el planificador debe emitir el pronóstico diario simultáneo para los próximos $H = 30$ días ($t_0 + 1, \dots, t_0 + 30$) con el fin de: (i) publicar la oferta de despachos y horarios en taquilla/web, (ii) programar mantenimientos preventivos y asignar buses físicos por corredor, y (iii) publicar el cuadro mensual de turnos, descansos compensatorios y relevos de conductores, así como contratar con anticipación buses en fletamento o convenios empresariales para puentes festivos y temporadas altas.

Para garantizar que **ninguna variable dependa de información posterior a $t_0$**, `src/modulo1_demanda/preprocess.py` segrega estrictamente los predictores en tres conjuntos verificados mediante pruebas unitarias en `tests/test_m1.py`:
1. **`future_known_calendar_exogenous` (18 variables):** funciones deterministas de la fecha futura $t_0 + h$ conocidas con años de antelación (día de la semana, mes, día del año, armónicos cíclicos seno/coseno, indicador de fin de semana, festivos de ley, puentes de salida/retorno, Semana Santa y temporadas vacacionales).
2. **`encoder_step_causal_features_up_to_t0` (11 variables):** rezagos (`lag_1, lag_7, lag_14, lag_28, lag_30`) y estadísticos móviles causales (`roll_mean/std_{7,14,28}_past` con `shift(1)`). En `MLP` y `GRU`, el tensor histórico lee exclusivamente la ventana $[t_0 - 27, \dots, t_0]$; ningún dato de $(t_0, t_0+30]$ ingresa como entrada.
3. **`direct_tabular_h30_safe_features` (7 variables):** `lag_30` y `roll_mean/std_{7,14,28}_h30` desplazados con `shift(30)`. Para todo $t = t_0 + h$ con $1 \le h \le 30$, se cumple $t - 30 \le t_0$, asegurando que el baseline lineal directo (`ridge_calendar`) solo utilice observaciones $\le t_0$.

**Construcción de las series y partición temporal (Tarea 2):** la variable objetivo es el conteo diario agregado $y_{r,t} \in \mathbb{Z}_{\ge 0}$ de pasajeros despachados en modalidad `'ORIGEN'` en la ruta dirigida $r$ durante el día calendario $t$. Se seleccionaron **4 corredores troncales bidireccionales (8 series dirigidas)** representativos de corta, media y larga distancia y de las dos clases vehiculares predominantes (`BUS` y `MICROBUS`), resumidos en la **Tabla 1.2**. Cada serie se reindexó sobre la malla completa de **`1,095` días** (`2021-01-01` a `2023-12-31`, `8 × 1,095 = 8,760` filas en `data/processed/m1/demanda_diaria.parquet`, `0.7698 MB`), imputando con `0` los días sin despachos registrados (correspondientes a bloqueos viales verificados durante el Paro Nacional de mayo de 2021 o cierres de la Vía al Llano, nunca a fallas aisladas de sensor).

**Tabla 1.2.** *Caracterización estadística y operativa de las 8 rutas dirigidas (`2021-01-01` a `2023-12-31`, `1,095` días por ruta).*

| `route_id` | Ruta Dirigida (`ORIGEN`) | Vehículo Predom. (% real 21–23) | Ciclo (h) | Días sin despacho (`y=0`) | Pasajeros Totales | Despachos (`% pas=0`) | Media ± Std diaria | Mediana / P90 / Máx | Media Train / Val / Test |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `11001_50001` | Bogotá, D.C. → Villavicencio | `BUS` (49.51%) | 8.0 | 0 | 1,125,807 | 120,515 (14.38%) | 1,028.13 ± 505.24 | 992.0 / 1,616.8 / 3,724 | 934.85 / 1,274.39 / 1,156.00 |
| `50001_11001` | Villavicencio → Bogotá, D.C. | `BUS` (67.60%) | 8.0 | 4 | 2,601,209 | 211,972 (16.22%) | 2,375.53 ± 1,161.47 | 2,176.0 / 3,880.0 / 6,992 | 2,127.34 / 3,258.17 / 2,491.98 |
| `63001_66001` | Armenia → Pereira | `MICROBUS` (94.87%) | 3.0 | 0 | 1,263,730 | 113,231 (3.36%) | 1,154.09 ± 266.96 | 1,133.0 / 1,500.6 / 2,663 | 1,135.98 / 1,173.45 / 1,206.90 |
| `66001_63001` | Pereira → Armenia | `MICROBUS` (79.23%) | 3.0 | 0 | 2,337,691 | 193,387 (2.12%) | 2,134.88 ± 523.04 | 2,114.0 / 2,752.8 / 4,352 | 2,011.22 / 2,319.48 / 2,443.91 |
| `52001_52356` | Pasto → Ipiales | `MICROBUS` (65.97%) | 4.5 | 9 | 1,550,530 | 137,879 (0.37%) | 1,416.01 ± 485.61 | 1,432.0 / 2,094.8 / 2,560 | 1,268.26 / 1,709.45 / 1,713.54 |
| `52356_52001` | Ipiales → Pasto | `MICROBUS` (63.16%) | 4.5 | 14 | 1,501,147 | 137,601 (0.83%) | 1,370.91 ± 527.06 | 1,431.0 / 2,046.6 / 2,848 | 1,147.44 / 1,791.02 / 1,844.26 |
| `11001_76001` | Bogotá, D.C. → Santiago de Cali | `BUS` (100.00%) | 24.0 | 27 | 1,333,474 | 63,019 (1.03%) | 1,217.78 ± 447.26 | 1,233.0 / 1,755.0 / 2,766 | 1,156.82 / 1,260.44 / 1,417.70 |
| `76001_11001` | Santiago de Cali → Bogotá, D.C. | `BUS` (100.00%) | 24.0 | 31 | 1,210,446 | 59,476 (1.12%) | 1,105.43 ± 464.51 | 1,104.0 / 1,683.4 / 2,989 | 1,046.13 / 1,235.43 / 1,212.83 |

*Fuente: Elaboración propia a partir de `reports/m1_preprocess_summary.json` y `reports/metrics/m1_eda_summary.json`.*

La partición temporal es estrictamente cronológica, ilustrada en la **Figura 1.1**:
- **Entrenamiento (`Train`: `2021-01-01` a `2022-12-31`):** `730` días por ruta (`5,840` registros; dos ciclos anuales completos).
- **Validación (`Val`: `2023-01-01` a `2023-06-30`):** `181` días por ruta (`1,448` registros; cubre Semana Santa y mitad de año).
- **Prueba (`Test`: `2023-07-01` a `2023-12-31`):** `184` días por ruta (`1,472` registros; incluye puentes del segundo semestre, contingencia en la Vía al Llano jul–ago 2023 y la temporada alta completa de fin de año).

![Figura 1.1. Series diarias de demanda intermunicipal y partición temporal](figures/m1/fig_m1_01_series_demanda.png)
**Figura 1.1.** *Evolución diaria de la demanda de pasajeros (`ORIGEN`) en las 8 rutas dirigidas (`2021–2023`), mostrando media móvil de 14 días, el choque del Paro Nacional (mayo 2021) y las fronteras cronológicas de `Train`, `Val` y `Test`.* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/eda.py` (`reports/figures/m1/fig_m1_01_series_demanda.png`).*

### 3.3 Análisis Exploratorio (EDA), Contraste de Hipótesis y Variables Exógenas

En `src/modulo1_demanda/eda.py` se formularon y contrastaron cuantitativamente cuatro hipótesis estructurales sobre `Train + Val` (`2021-01-01` a `2023-06-30`, sin observar `Test`), verificando posteriormente su persistencia fuera de muestra (`reports/metrics/m1_eda_summary.json`):

1. **H1 — Estacionalidad intra-semanal (Viernes/Domingo vs. Martes/Miércoles):** **Confirmada** ($p = 6.24 \times 10^{-12}$, prueba U de Mann-Whitney). En `Train + Val`, la demanda media conjunta de viernes (`1,544.14` pas/día) y domingos (`1,432.88` pas/día; media `1,488.73`) supera en **`+10.96%`** a la de martes y miércoles (`1,341.70` pas/día), alcanzando `+24.40%` en `Armenia → Pereira` y `+19.85%` en `Pereira → Armenia`. En `Test` se mantiene significativa (`1,727.74` vs. `1,591.02`, **`+8.59%`**, $p = 4.91 \times 10^{-3}$).
2. **H2 — Efecto de festivos y puentes festivos (Ley Emiliani):** **Confirmada** ($p = 2.20 \times 10^{-10}$). Bajo la **Ley 51 de 1983** (Congreso de la República de Colombia, 1983), el traslado de diez festivos al lunes configura puentes que en `Train + Val` elevan el flujo medio en **`+14.57%`** (`1,611.48` vs. `1,406.50` pas/día) y en **`+24.54%`** durante los viernes de éxodo (`1,751.66` pas/día), con fuerte asimetría direccional: `Bogotá → Villavicencio` sube `+33.19%` con pico el viernes de salida (`1,657.73`), mientras el retorno `Villavicencio → Bogotá` alcanza `3,506.46` pas/día los lunes festivos (`4,000.57` en `Test`, incremento global en puente de `+15.53%`, $p = 1.02 \times 10^{-6}$).
3. **H3 — Picos estacionales de Semana Santa, mitad de año y fin de año:** **Confirmada**. Respecto a los días valle en `Train + Val` (`1,366.33` pas/día), **Semana Santa** incrementa la demanda en **`+25.16%`** (`1,710.07`), las vacaciones escolares de mitad de año (`jun–jul`) en **`+2.80%`** (`1,404.56`), la ventana `dic–ene` en **`+20.99%`** (`1,653.10`) y **diciembre** de forma aislada en **`+35.47%`** (`1,850.98` pas/día; en `Test`, diciembre alcanza `1,917.82` pas/día, `+19.42%` sobre el valle del segundo semestre).
4. **H4 — Reactivación post-pandemia y choque del Paro Nacional (mayo de 2021):** **Confirmada**. El volumen diario global creció de `1,061.98` pas/día en `2021` a `1,645.02` en `2022` (**`+54.90%`**) y `1,719.03` en `2023` (**`+61.87%`** acumulado frente a 2021). Durante el Paro Nacional (`2021-04-28` a `2021-06-15`), el flujo nacional cayó **`-65.84%`** en mayo (`390.67` vs. `1,143.72` pas/día), paralizando casi por completo el suroccidente: **`-99.54%`** en `Bogotá → Cali` (`27` días en cero), **`-99.09%`** en `Cali → Bogotá` (`31` días en cero) y `-76.65%` / `-74.10%` en `Pasto ↔ Ipiales`.

La descomposición multi-estacional `MSTL` ($P_1 = 7, P_2 = 365$; Hyndman & Athanasopoulos, 2021) ajustada exclusivamente sobre `Train + Val` en la **Figura 1.2** confirma visualmente la rampa de recuperación 2021–2022, la modulación de amplitud del ciclo semanal y los pulsos anuales de diciembre y Semana Santa. Para capturar estos efectos de manera **100% offline** (Tarea 4), se precalculó y versionó `data/processed/m1/calendario_exogenas.csv` (`1,130` días desde `2021-01-01` hasta `2024-02-04`) a partir de la Ley 51 de 1983 (Congreso de la República de Colombia, 1983) y el algoritmo astronómico gregoriano de Pascua (`holidays` CO), codificando 6 armónicos trigonométricos (`dow_sin/cos`, `month_sin/cos`, `doy_sin/cos`) y 8 indicadores binarios de régimen (`is_weekend`, `is_holiday_co`, `is_puente_festivo`, `is_salida_puente`, `is_retorno_puente`, `is_semana_santa`, `is_temporada_mitad_anio`, `is_temporada_fin_anio`).

![Figura 1.2. Descomposición multi-estacional MSTL semanal y anual](figures/m1/fig_m1_02_descomposicion.png)
**Figura 1.2.** *Descomposición aditiva multi-estacional `MSTL` ($P_1 = 7$ días y $P_2 = 365$ días) sobre `Train + Val` para los corredores troncales `Bogotá → Villavicencio` y `Bogotá → Santiago de Cali`.* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/eda.py` (`reports/figures/m1/fig_m1_02_descomposicion.png`).*

### 3.4 Fundamentación Matemática Propia del Módulo 1

#### 3.4.1 Normalización Dinámica por Ventana y Ecuaciones de la Arquitectura Secuencial GRU
Para absorber el cambio de escala interanual (`+61.87%`) y evitar divisiones cercanas a cero tras bloqueos viales prolongados, cada ventana histórica de longitud $L = 28$ en el origen $t_0$ define una escala causal estrictamente positiva $s_{r, t_0}$:

$$s_{r, t_0} = \max\!\left(\frac{1}{L}\sum_{\ell=0}^{L-1} y_{r, t_0-\ell},\; 0.25\,\bar{y}_{r,\text{train}},\; 1.0\right), \qquad \tilde{y}_{r,\tau} = \frac{y_{r,\tau}}{s_{r,t_0}}, \qquad \ell_{r,t_0} = \ln\!\left(\frac{s_{r,t_0}}{\bar{y}_{r,\text{train}}}\right)$$

Sea $\mathbf{x}_\tau = [\tilde{y}_{r,\tau};\, \mathbf{c}_\tau] \in \mathbb{R}^{1 + d_c}$ ($d_c = 14$, dimensión `15`) la entrada histórica en cada paso $\tau \in \{t_0 - L + 1, \dots, t_0\}$. En `GlobalGRUForecaster` (`src/modulo1_demanda/models.py`), la celda **Gated Recurrent Unit (GRU)** (Cho et al., 2014) actualiza su estado oculto $\mathbf{h}_\tau \in \mathbb{R}^{d_h}$ mediante las compuertas de actualización $\mathbf{z}_\tau$ y de reinicio $\mathbf{r}_\tau$:

$$\mathbf{z}_\tau = \sigma\!\left(\mathbf{W}_{xz}\mathbf{x}_\tau + \mathbf{W}_{hz}\mathbf{h}_{\tau-1} + \mathbf{b}_z\right), \qquad \mathbf{r}_\tau = \sigma\!\left(\mathbf{W}_{xr}\mathbf{x}_\tau + \mathbf{W}_{hr}\mathbf{h}_{\tau-1} + \mathbf{b}_r\right)$$

$$\tilde{\mathbf{h}}_\tau = \tanh\!\Big(\mathbf{W}_{xh}\mathbf{x}_\tau + \mathbf{W}_{hh}\big(\mathbf{r}_\tau \odot \mathbf{h}_{\tau-1}\big) + \mathbf{b}_h\Big), \qquad \mathbf{h}_\tau = (1 - \mathbf{z}_\tau) \odot \mathbf{h}_{\tau-1} + \mathbf{z}_\tau \odot \tilde{\mathbf{h}}_\tau$$

Al llegar a $\tau = t_0$, el resumen temporal $\mathbf{h}_{t_0}$ se concatena para cada horizonte futuro $h \in \{1, \dots, H\}$ ($H = 30$) con el embedding aprendible de ruta $\mathbf{e}_r \in \mathbb{R}^{8}$, el régimen relativo $\ell_{r,t_0}$, el vector de calendario futuro conocido $\mathbf{c}_{t_0+h} \in \mathbb{R}^{14}$ y la coordenada normalizada de horizonte $h/H$:

$$\mathbf{u}_{r, t_0, h} = \big[\text{Dropout}(\mathbf{h}_{t_0});\, \mathbf{e}_r;\, \ell_{r, t_0};\, \mathbf{c}_{t_0+h};\, h/H\big] \in \mathbb{R}^{d_h + 24}, \qquad [z_{\mu, h},\, z_{\Delta, h}]^\top = f_{\theta_{\text{dec}}}(\mathbf{u}_{r, t_0, h})$$

Aplicando `Softplus` ($\ln(1+e^z)$) con piso $\varepsilon = 10^{-4}$, las salidas escaladas y reescaladas a pasajeros garantizan analíticamente positividad estricta y **cero cruce cuantílico** ($\hat{q}_{0.90, h} \ge \hat{\mu}_h > 0$):

$$\tilde{\mu}_h = \ln\!\left(1 + e^{z_{\mu, h}}\right) + \varepsilon, \qquad \tilde{q}_{0.90, h} = \tilde{\mu}_h + \ln\!\left(1 + e^{z_{\Delta, h}}\right), \qquad \big(\hat{\mu}_h,\, \hat{q}_{0.90, h}\big) = s_{r, t_0}\cdot\big(\tilde{\mu}_h,\, \tilde{q}_{0.90, h}\big)$$

#### 3.4.2 Derivación Probabilística de la Pérdida para Conteos (Poisson NLL) y Pérdida Cuantílica (Pinball)
1. **Cuasi-verosimilitud de Poisson para conteos e invarianza bajo escalado:** dado que la demanda diaria $Y \in \mathbb{Z}_{\ge 0}$ es una variable de conteo no negativa cuya varianza crece con el nivel medio, modelar $Y \mid \mathbf{x} \sim \text{Poisson}(\mu)$ asigna masa de probabilidad $P(Y = y \mid \mu) = \frac{\mu^y e^{-\mu}}{y!}$. Omitiendo el término constante $\ln(y!)$, la log-verosimilitud negativa es $\mathcal{L}_{\text{Poisson}}(y, \mu) = \mu - y\ln\mu$. Al evaluar esta pérdida en el espacio normalizado por la constante conocida $s = s_{r,t_0} > 0$ ($\tilde{y} = y/s$, $\tilde{\mu} = \mu/s$):
   $$\mathcal{L}_{\text{Poisson}}(\tilde{y}, \tilde{\mu}) = \tilde{\mu} - \tilde{y}\ln\tilde{\mu} = \frac{1}{s}\big(\mu - y\ln\mu\big) + \frac{y\ln s}{s}$$
   La condición de primer orden respecto a $\tilde{\mu}$ sobre la esperanza condicional da $\frac{\partial}{\partial \tilde{\mu}}\mathbb{E}[\tilde{\mu} - \tilde{Y}\ln\tilde{\mu} \mid \mathbf{x}] = 1 - \frac{\mathbb{E}[\tilde{Y}\mid\mathbf{x}]}{\tilde{\mu}} = 0 \iff \tilde{\mu}^* = \mathbb{E}[\tilde{Y}\mid\mathbf{x}] \iff \mu^* = s\tilde{\mu}^* = \mathbb{E}[Y\mid\mathbf{x}]$. Así, la cuasi-verosimilitud recupera exactamente la media condicional verdadera mientras equilibra la magnitud de los gradientes entre rutas de distinto tamaño.
2. **Derivación de la Pinball Loss desde la Distribución Asimétrica de Laplace (ALD):** supóngase que el residual $u = y - q_\tau$ sigue una densidad Asimétrica de Laplace $f_\tau(u \mid \sigma) = \frac{\tau(1-\tau)}{\sigma}\exp\!\left(-\frac{\rho_\tau(u)}{\sigma}\right)$ con parámetro de asimetría $\tau \in (0, 1)$, donde:
   $$\rho_\tau(u) = u\big(\tau - \mathbb{I}(u < 0)\big) = \max\!\big(\tau u,\; (\tau - 1)u\big)$$
   Maximizar la log-verosimilitud $\sum_i \ln f_\tau(y_i - q_{\tau,i} \mid \sigma)$ respecto a $q_{\tau,i}$ equivale exactamente a minimizar la **pérdida cuantílica (Pinball Loss)** $\rho_\tau(y_i - q_{\tau,i})$ (Koenker & Bassett, 1978), cuyo minimizador Bayesiano satisface $F_{Y\mid\mathbf{x}}(q_\tau^*) = \mathbb{P}(Y \le q_\tau^* \mid \mathbf{x}) = \tau$. La función objetivo conjunta entrenada sobre lotes de tamaño $B$ y horizonte $H=30$ ($\lambda_{\text{pinball}} = 1.0, \tau = 0.90$) es:
   $$\mathcal{L}_{\text{M1}} = \frac{1}{B \cdot H}\sum_{b=1}^{B}\sum_{h=1}^{H}\Big[\big(\tilde{\mu}_{b,h} - \tilde{y}_{b,h}\ln(\tilde{\mu}_{b,h} + 10^{-8})\big) + \lambda_{\text{pinball}}\,\rho_{0.90}\!\left(\tilde{y}_{b,h} - \tilde{q}_{0.90,b,h}\right)\Big]$$

#### 3.4.3 Definición de MASE, Cobertura Empírica y Pérdida Cuantílica
Sobre un conjunto de pronósticos multi-origen $\mathcal{E}$, sean $y_{r,1}, \dots, y_{r,T_{\text{train}}}$ los datos de entrenamiento de la ruta $r$ y $m = 7$ el periodo estacional semanal. Siguiendo a Hyndman y Koehler (2006), el denominador de escala estacional $S_r$, el **Mean Absolute Scaled Error (MASE)**, la **cobertura empírica al nivel $\tau = 0.90$** y la **Pinball Loss** en unidades de pasajeros se definen como:

$$S_r = \frac{1}{T_{\text{train}} - m}\sum_{t=m+1}^{T_{\text{train}}} \left|y_{r,t} - y_{r,t-m}\right|, \qquad \text{MASE} = \frac{1}{|\mathcal{E}|}\sum_{(r,i)\in\mathcal{E}} \frac{|y_{r,i} - \hat{\mu}_{r,i}|}{S_r}$$

$$\hat{C}_{0.90} = \frac{1}{|\mathcal{E}|}\sum_{(r,i)\in\mathcal{E}} \mathbb{I}\!\left(y_{r,i} \le \hat{q}_{0.90, r, i}\right), \qquad \text{Pinball}_{0.90} = \frac{1}{|\mathcal{E}|}\sum_{(r,i)\in\mathcal{E}} \rho_{0.90}\!\left(y_{r,i} - \hat{q}_{0.90, r, i}\right)$$

#### 3.4.4 Modelo Matemático de Dimensionamiento de Flota, Conductores y Umbral Crítico de Costos
Dada la demanda planificada $\hat{d}_{r,t} \in \{\hat{\mu}_{r,t}, \hat{q}_{0.90,r,t}\}$ en la ruta dirigida $r$ para el día $t$, con capacidad nominal vehicular $C_r$ (`42` sillas en `BUS`, `19` en `MICROBUS`), ocupación objetivo $\rho = 0.85$, ventana diaria de despacho en terminal $H_{\text{op}} = 18.0\text{ h}$, reserva técnica $r_{\text{res}} = 0.10$ y tiempo de ciclo redondo $T_{\text{ciclo}, c}$ del corredor acoplado $c = \{r^+, r^-\}$ (`src/modulo1_demanda/business_fleet.py`):

$$D_{r,t} = \left\lceil \frac{\hat{d}_{r,t}}{C_r \cdot \rho} \right\rceil, \qquad F^{\text{op}}_{c,t} = \begin{cases} \left\lceil \dfrac{\max(D_{r^+, t},\, D_{r^-, t})}{H_{\text{op}} / T_{\text{ciclo}, c}} \right\rceil, & T_{\text{ciclo}, c} \le H_{\text{op}} \\[10pt] \left\lceil \dfrac{D_{r^+, t} + D_{r^-, t}}{24 / T_{\text{ciclo}, c}} \right\rceil, & T_{\text{ciclo}, c} > H_{\text{op}} \end{cases}, \qquad F^{\text{tot}}_{c,t} = \left\lceil F^{\text{op}}_{c,t}(1 + r_{\text{res}}) \right\rceil$$

Cuando $T_{\text{ciclo}, c} \le 18\text{ h}$, cada vehículo completa $V_c = H_{\text{op}} / T_{\text{ciclo}, c}$ vueltas redondas al día y debe cubrir el sentido dominante $\max(D_{r^+,t}, D_{r^-,t})$; cuando $T_{\text{ciclo}, c} = 24\text{ h}$ (`Bogotá ↔ Cali`, `12 h` por sentido), un bus despachado en $A \to B$ no alcanza a regresar el mismo día para despachar en $B \to A$, por lo que cada vehículo realiza un único despacho simple diario ($24 / T_{\text{ciclo}, c} = 1$, sumando ambos sentidos $D_{r^+,t} + D_{r^-,t}$).

Para el **dimensionamiento legal de conductores**, con tiempo por sentido $T_{\text{ow}, r} = T_{\text{ciclo}, r}/2$, pausa activa $b = 0.5\text{ h}$ (PESV, Resolución 40595 de 2022; Ministerio de Transporte de Colombia, 2022), tope diario $H_{\max} = 10.0\text{ h}$ (Art. 56 Decreto 1393 de 1970 y Art. 13 Ley 2466 de 2025; Presidencia de la República de Colombia, 1970; Congreso de la República de Colombia, 2025), jornada ordinaria máxima $42.0\text{ h/semana}$ ($h_{\text{ord}} = 7.0\text{ h/día}$ en 6 días, Ley 2101 de 2021; Congreso de la República de Colombia, 2021), relevo obligatorio a bordo si $T_{\text{ow}, r} > 8.0\text{ h}$ (Art. 6 Resolución 315 de 2013; Ministerio de Transporte de Colombia, 2013), factor de descanso semanal $f_{\text{desc}} = 7/6 \approx 1.1667$ y tasa de ausentismo $\alpha_{\text{aus}} = 0.06$:

$$K^{\text{act}}_{r,t} = \begin{cases} 2\,D_{r,t}, & T_{\text{ow}, r} > 8\text{ h} \\[6pt] \max\!\left(\left\lceil \dfrac{D_{r,t}}{\lfloor (H_{\max} - b)/T_{\text{ow}, r}\rfloor} \right\rceil,\; \left\lceil \dfrac{D_{r,t}\big(T_{\text{ow}, r} + b\cdot T_{\text{ow}, r}/H_{\max}\big)}{h_{\text{ord}}} \right\rceil\right), & T_{\text{ow}, r} \le 8\text{ h} \end{cases}, \qquad K^{\text{nom}}_{r,t} = \left\lceil \frac{f_{\text{desc}}}{1 - \alpha_{\text{aus}}} K^{\text{act}}_{r,t} \right\rceil$$

Finalmente, sean $U(\pi) = \sum_{r,t}\max\big(0,\, y_{r,t} - D_{r,t}(\pi)C_r\big)$ los pasajeros sin atender en terminal y $S(\pi) = \sum_{c,t}\max\big(0,\, F^{\text{op}}_{c,t}(\pi) - F^{\text{op},*}_{c,t}\big)$ los vehículos-día sobrantes respecto a la flota ex-post exacta $F^{\text{op},*}_{c,t}$ bajo la política $\pi \in \{\text{P50}, \text{P90}\}$. Minimizar el costo total de desajuste $c_{\text{corto}}U(\pi) + c_{\text{sobrante}}S(\pi)$ favorece dimensionar con $\text{P90}$ sí y solo si:

$$\frac{c_{\text{corto}}}{c_{\text{sobrante}}} > r^* = \frac{S(\text{P90}) - S(\text{P50})}{U(\text{P50}) - U(\text{P90})}$$

### 3.5 Modelos, Regla de Comparación Justa y Evaluación Rolling Origin en 30 Semillas

Todos los modelos de M1 se evaluaron bajo idéntico protocolo de **origen rodante (*rolling origin*)** para $H = 30$ días con avance de $7$ días (`src/modulo1_demanda/baselines.py` y `train.py`): `22` orígenes en `Val` (`5,280` pronósticos) y `23` orígenes en `Test` (`2023-06-30` a `2023-12-01`, `5,520` pronósticos). Frente a los dos modelos de referencia —`seasonal_naive` ($m=7$, `8` parámetros, `1.95 s`) y `ridge_calendar` (`Ridge` $\alpha=1.0$ seleccionado entre 5 valores en `Val` + `QuantileRegressor` HiGHS, `88` parámetros, `16.56 s`)— se construyeron dos redes globales entrenadas conjuntamente sobre las 8 series: `GlobalMLPForecaster` (dimensión de entrada aplanada `457`, 2 capas ocultas) y `GlobalGRUForecaster` (encoder secuencial sobre 28 días + decodificador compartido por paso futuro). Un modelo **global** con `nn.Embedding(8, 8)` supera al ajuste aislado por ruta porque octuplica las ventanas de entrenamiento (`5,384` muestras) permitiendo compartir la forma de los pulsos de Semana Santa, Navidad y puentes Emiliani entre corredores. La **Figura 1.3** detalla la arquitectura exacta, activaciones y parámetros de ambos modelos ganadores.

![Figura 1.3. Diagrama de arquitectura de GlobalGRUForecaster y GlobalMLPForecaster](figures/m1/fig_m1_00_arquitectura.png)
**Figura 1.3.** *Diagrama comparativo de las arquitecturas neuronales finales del Módulo 1: `GlobalGRUForecaster` (`21,442` parámetros entrenables) y `GlobalMLPForecaster` (`17,756` parámetros entrenables), especificando dimensiones de entrada y salida, funciones de activación y conteo de parámetros por bloque.* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/evaluate.py` (`reports/figures/m1/fig_m1_00_arquitectura.png`).*

Bajo la **regla de comparación justa**, el modo `--mode hpo` exploró un presupuesto simétrico y cerrado de **6 configuraciones para `MLP` y 6 configuraciones para `GRU`** (`seed = 42`, máximo `40` épocas, paciencia `6`, tiempo total de cómputo **`233.69 s`** en CPU: `39.87 s` en `MLP` y `191.75 s` en `GRU`; el modo `--mode demo` se ejecuta en `< 5 s`), eligiendo exclusivamente por menor `Val MAE`. Los resultados completos se consignan en la **Tabla 1.3** y se visualizan en la **Figura 1.4**, mientras que la **Figura 1.5** muestra las curvas de aprendizaje en entrenamiento y validación con el punto exacto donde actuó la parada temprana (`época 10` en `MLP` y `época 11` en `GRU`).

**Tabla 1.3.** *Resultados completos de la búsqueda de hiperparámetros (`--mode hpo`) en validación (`5,280` pronósticos).*

| Arq. | Config ID | `hidden_size` | `dropout` | `lr` | `weight_decay` | Parámetros | Mejor Época / Corridas | Tiempo (s) | Val MAE | Val RMSE | Val MASE | Val Pinball P90 | Val Cob. P90 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MLP` | 1 | 32 | 0.10 | 0.0010 | `1e-4` | 17,756 | 11 / 17 | 5.52 | 301.37 | 465.32 | 1.2104 | 78.38 | 90.15% |
| `MLP` | 2 | 64 | 0.15 | 0.0010 | `1e-4` | 37,436 | 7 / 13 | 5.28 | 303.73 | 476.04 | 1.2042 | 77.94 | 93.31% |
| `MLP` | 3 | 64 | 0.30 | 0.0005 | `1e-3` | 37,436 | 19 / 25 | 12.87 | 302.44 | 470.02 | 1.2091 | 79.89 | 90.95% |
| `MLP` | 4 | 128 | 0.20 | 0.0010 | `1e-4` | 82,940 | 7 / 13 | 6.22 | 307.56 | 482.12 | 1.2041 | 75.60 | 91.59% |
| `MLP` | 5 | 128 | 0.30 | 0.0030 | `1e-3` | 82,940 | 7 / 13 | 5.06 | 315.55 | 484.79 | 1.2556 | 79.06 | 91.27% |
| **`MLP` ★** | **6** | **32** | **0.20** | **0.0030** | **`1e-5`** | **17,756** | **10 / 16** | **4.93** | **294.96** | **459.46** | **1.1718** | **80.96** | **91.69%** |
| `GRU` | 1 | 16 | 0.10 | 0.0010 | `1e-4` | 2,338 | 19 / 25 | 34.71 | 283.68 | 450.98 | 1.1080 | 67.64 | 91.61% |
| `GRU` | 2 | 32 | 0.15 | 0.0010 | `1e-4` | 6,658 | 5 / 11 | 19.94 | 301.23 | 463.17 | 1.2167 | 74.75 | 93.62% |
| `GRU` | 3 | 32 | 0.30 | 0.0030 | `1e-4` | 6,658 | 11 / 17 | 26.66 | 267.18 | 434.30 | 1.0396 | 68.79 | 92.01% |
| `GRU` | 4 | 64 | 0.15 | 0.0010 | `1e-3` | 21,442 | 13 / 19 | 45.14 | 280.20 | 457.45 | 1.0686 | 69.01 | 88.98% |
| **`GRU` ★** | **5** | **64** | **0.30** | **0.0030** | **`1e-5`** | **21,442** | **11 / 17** | **43.10** | **258.61** | **425.61** | **0.9926** | **63.51** | **89.19%** |
| `GRU` | 6 | 32 | 0.10 | 0.0050 | `1e-3` | 6,658 | 7 / 13 | 22.21 | 261.75 | 434.83 | 1.0146 | 68.90 | 87.92% |

*(Referencias en `Val`: `seasonal_naive` MAE `381.38`, MASE `1.4280` | `ridge_calendar` MAE `339.52`, MASE `1.3960`).*  
*Fuente: Elaboración propia a partir de `reports/metrics/m1_hpo_results.json`.*

![Figura 1.4. Resultados de la búsqueda de hiperparámetros en validación](figures/m1/fig_m1_hpo.png)
**Figura 1.4.** *Desempeño rolling-origin en validación (`Val MAE` y `Val Pinball P90`) para las 6 configuraciones evaluadas en `MLP` y las 6 configuradas en `GRU`, contrastadas frente a los baselines.* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/train.py` (`reports/figures/m1/fig_m1_hpo.png`).*

![Figura 1.5. Curvas de aprendizaje con parada temprana en el Módulo 1](figures/m1/fig_m1_learning_curves.png)
**Figura 1.5.** *Curvas de pérdida híbrida (`Poisson NLL + Pinball P90`) en entrenamiento y validación por época para `GlobalMLPForecaster` y `GlobalGRUForecaster` (`seed = 42`), indicando la época óptima seleccionada por parada temprana.* *Fuente: Elaboración propia a partir de `reports/metrics/m1_mlp_history.json` y `reports/metrics/m1_gru_history.json` (`reports/figures/m1/fig_m1_learning_curves.png`).*

Posteriormente, `--mode eval30` entrenó desde cero **30 semillas independientes (`42..71`)** para `MLP` y `GRU` sobre `Train` y evaluó las 60 redes en `Test` (`5,520` pronósticos por corrida). La **Tabla 1.4** presenta el resumen estadístico global y por bloques de horizonte (`1–7`, `8–14`, `15–30` días), mientras que la **Tabla 1.5** detalla el desempeño desagregado en cada una de las 8 rutas dirigidas.

**Tabla 1.4.** *Evaluación estadística en `Test` (`23` orígenes, `5,520` pronósticos) sobre 30 semillas independientes frente a baselines.*

| Modelo | Parámetros | Tiempo / corrida | MAE Global | RMSE Global | MASE ($m=7$) | MAE `1–7d` | MAE `8–14d` | MAE `15–30d` | Pinball P90 | Cobertura P90 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seasonal_naive` | 8 | `1.95 s` | 361.83 | 606.61 | 1.3300 | 306.82 | 364.45 | 384.74 | 84.68 | 89.33% |
| `ridge_calendar` ($\alpha=1.0$) | 88 | `16.56 s` | 325.80 | 492.28 | 1.2689 | 322.34 | 314.56 | 332.24 | 75.15 | 89.17% |
| **MLP global** (`30` semillas)<br>*`[mejor, peor]`* | 17,756 | `6.00 ± 1.96 s` | `332.48 ± 8.25`<br>`[317.30, 352.01]` | `528.52 ± 13.32`<br>`[505.18, 566.56]` | `1.2646 ± 0.0347`<br>`[1.2051, 1.3334]` | `297.35 ± 8.05`<br>`[279.41, 315.77]` | `312.92 ± 7.91`<br>`[297.80, 330.44]` | `356.40 ± 10.95`<br>`[338.53, 386.58]` | `80.90 ± 3.92`<br>`[73.41, 88.76]` | `91.38 ± 0.74%`<br>`[90.24%, 93.59%]` |
| **GRU global** (`30` semillas)<br>*`[mejor, peor]`* | 21,442 | `35.67 ± 6.85 s` | **`292.19 ± 8.69`**<br>**`[276.02, 312.24]`** | **`476.18 ± 11.26`**<br>**`[458.13, 503.79]`** | **`1.0780 ± 0.0382`**<br>**`[1.0053, 1.1590]`** | **`265.53 ± 6.67`**<br>**`[252.63, 279.54]`** | **`277.38 ± 7.99`**<br>**`[263.18, 293.32]`** | **`310.33 ± 10.60`**<br>**`[290.02, 337.19]`** | **`66.19 ± 1.97`**<br>**`[62.78, 70.30]`** | **`89.04 ± 1.94%`**<br>`[85.34%, 92.95%]` |

*Fuente: Elaboración propia a partir de `reports/metrics/m1_eval30.json`, `reports/metrics/m1_eval30.csv` y `reports/metrics/m1_baselines_metrics.json`.*

**Tabla 1.5.** *Desempeño desagregado por ruta en `Test` (`690` pronósticos por ruta; checkpoints `seed = 42` frente a modelos de referencia).*

| `route_id` | Ruta Dirigida | `Seasonal Naive` MAE / MASE / PinP90 | `Ridge` MAE / MASE / PinP90 | `MLP (s=42)` MAE / MASE / PinP90 | `GRU (s=42)` MAE / MASE / PinP90 | Cobertura P90 `GRU` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `11001_50001` | Bogotá → Villavicencio | 349.51 / 1.572 / 89.32 | 309.42 / 1.392 / 72.32 | 286.51 / 1.289 / 73.47 | **266.52 / 1.199 / 59.58** | 85.65% |
| `50001_11001` | Villavicencio → Bogotá | 1,076.98 / 1.787 / 232.52 | **889.09 / 1.475** / 207.56 | 925.55 / 1.536 / 221.14 | 901.97 / 1.496 / **190.35** | 81.16% |
| `63001_66001` | Armenia → Pereira | 165.56 / 1.185 / 39.07 | 165.68 / 1.186 / 33.63 | 144.54 / 1.035 / 35.82 | **126.52 / 0.906 / 26.40** | 93.19% |
| `66001_63001` | Pereira → Armenia | 275.14 / 1.232 / 63.79 | 243.64 / 1.091 / 55.14 | 223.73 / 1.002 / 64.33 | **200.18 / 0.896 / 44.08** | 96.81% |
| `52001_52356` | Pasto → Ipiales | 176.96 / 1.154 / 42.64 | 250.23 / 1.631 / 56.19 | 249.68 / 1.628 / 52.57 | **175.33 / 1.143 / 33.66** | 97.68% |
| `52356_52001` | Ipiales → Pasto | 193.18 / 1.143 / 44.63 | 221.06 / 1.308 / 48.35 | 209.92 / 1.242 / 55.73 | **186.16 / 1.102 / 42.56** | 96.67% |
| `11001_76001` | Bogotá → Cali | 258.95 / 0.883 / 66.06 | 196.97 / 0.672 / 54.11 | 217.10 / 0.740 / 55.32 | **196.47 / 0.670 / 49.58** | 97.10% |
| `76001_11001` | Cali → Bogotá | 398.34 / 1.685 / 99.39 | **330.32 / 1.397** / 73.88 | 342.54 / 1.449 / 79.15 | 351.45 / 1.486 / **70.30** | 89.42% |

*Fuente: Elaboración propia a partir de `reports/metrics/m1_nn_metrics.json` y `reports/metrics/m1_baselines_metrics.json`.*

Las **Figuras 1.6, 1.7 y 1.8** evidencian tres resultados técnicos contundentes: (1) como muestra la **Figura 1.6**, el pronóstico de la `GRU` y su banda cuantílica `P90` capturan con fidelidad tanto la estacionalidad semanal como la rampa navideña de diciembre de 2023, mientras que la caída de cobertura relativa en `Villavicencio ↔ Bogotá` (`81.16%`) obedece a los cierres viales exógenos por la avalancha de Quetame en julio–agosto de 2023; (2) en la **Figura 1.7**, mientras el `MLP` se degrada en el tramo lejano `15–30d` (`356.40 > 332.24` de `Ridge`) por aplanar `420` entradas de calendario sin compartir pesos entre días futuros, el decodificador paso a paso de la `GRU` mantiene la menor curva de `MAE` a lo largo de los 30 pasos del horizonte; y (3) en la **Figura 1.8**, **las 30 semillas independientes de la `GRU` superan sin excepción a `ridge_calendar` y `seasonal_naive`** tanto en `MAE` (peor semilla `312.24 < 325.80`) como en `MASE` (`1.1590 < 1.2689`) y `Pinball P90` (`70.30 < 75.15`).

![Figura 1.6. Pronóstico frente a demanda real con banda P90 en Test](figures/m1/fig_m1_03_pronostico_vs_real.png)
**Figura 1.6.** *Pronóstico encadenado sin solapamiento (`P50` y banda superior `P90`) de `GlobalGRUForecaster` frente a la demanda real observada durante todo el semestre `Test` (`2023-07-01` a `2023-12-31`), incluyendo los cierres de Vía al Llano y la temporada alta de Navidad.* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/evaluate.py` (`reports/figures/m1/fig_m1_03_pronostico_vs_real.png`).*

![Figura 1.7. Error absoluto medio según el horizonte h = 1..30](figures/m1/fig_m1_04_error_por_horizonte.png)
**Figura 1.7.** *Curva de error absoluto medio (`MAE`) para cada día individual del horizonte $h \in \{1, \dots, 30\}$ en `Test`, comparando `Seasonal Naive`, `Ridge + Calendario`, `MLP Global` y `GRU Global`.* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/evaluate.py` (`reports/figures/m1/fig_m1_04_error_por_horizonte.png`).*

![Figura 1.8. Comparación estadística sobre 30 semillas independientes en Test](figures/m1/fig_m1_05_comparacion_30_semillas.png)
**Figura 1.8.** *Diagramas de caja de `MAE`, `MASE` y `Pinball Loss P90` sobre 30 semillas independientes (`42..71`) para `MLP Global` y `GRU Global`, frente a las líneas horizontales de referencia de `Seasonal Naive` y `Ridge + Calendario`.* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/evaluate.py` (`reports/figures/m1/fig_m1_05_comparacion_30_semillas.png`).*

### 3.6 Respuestas Cuantitativas a las 4 Preguntas de Negocio del Módulo 1

Todos los indicadores operativos (`reports/metrics/m1_business_summary.json`) fueron calculados sobre los **184 días únicos del semestre `Test` (`2,481,627` pasajeros reales)** con todos los parámetros declarados en `config/m1_demanda.yaml`.

#### Preguntas 1 y 2: Dimensionamiento de Flota, Sensibilidad y Conductores bajo Normativa Colombiana
La **Tabla 1.6** presenta el requerimiento diario medio y pico por corredor acoplado bajo la política recomendada `GRU P90`, mientras que la **Figura 1.9** exhibe la programación día a día durante los 30 días de diciembre de 2023 (`t₀ = 2023-12-01`). En total, atender las 8 rutas con nivel de servicio `P90` requiere en promedio **`779.46` despachos/día** (pico `1,086`), **`212.72` vehículos operativos** (`235.93` con `+10%` de reserva técnica; pico de `325` unidades) y **`442.65` conductores activos en turno diario**, equivalentes a **`553.61` conductores en plantilla de nómina** (pico `773`) una vez aplicados el relevo doble obligatorio en `Bogotá ↔ Cali` (`12.0 h > 8.0 h`, Resolución 315 de 2013; Ministerio de Transporte de Colombia, 2013), el tope ordinario de `42.0 h/semana` (Ley 2101 de 2021; Congreso de la República de Colombia, 2021), el límite diario de `10.0 h` (Decreto 1393 de 1970 y Ley 2466 de 2025; Presidencia de la República de Colombia, 1970; Congreso de la República de Colombia, 2025), las pausas activas PESV de `30 min` (Resolución 40595 de 2022; Ministerio de Transporte de Colombia, 2022), el factor de descanso remunerado `7/6` y el `6%` de ausentismo.

**Tabla 1.6.** *Dimensionamiento acoplado de despachos, flota y plantilla de conductores por corredor en `Test` (`184` días).*

| Corredor Bidireccional (`A ↔ B`) | Clase (`C_r`) | Ciclo (h) | Vueltas / veh-día ($V_c$) | Despachos/día Media (Pico) | Flota Operativa Media (Pico) | Flota Total +10% Reserva Media (Pico) | Tripulación / despacho | Conductores Activos/día Media (Pico) | Conductores en Plantilla Media (Pico) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `Armenia ↔ Pereira` | `MICROBUS` (19) | 3.0 | 6.00 | 267.23 (387) | 29.95 (44) | **33.37 (49)** | 1 | 61.06 (88) | **76.80 (110)** |
| `Pasto ↔ Ipiales` | `MICROBUS` (19) | 4.5 | 4.00 | 266.37 (340) | 35.88 (46) | **39.97 (51)** | 1 | 90.83 (116) | **113.72 (145)** |
| `Bogotá ↔ Villavicencio` | `BUS` (42) | 8.0 | 2.25 | 144.14 (244) | 45.17 (80) | **50.17 (88)** | 1 | 87.32 (147) | **109.42 (183)** |
| `Bogotá ↔ Cali` *(24h: 1 desp/veh-día)* | `BUS` (42) | 24.0 | 0.50 | 101.72 (149) | 101.72 (149) | **112.42 (164)** | **2** *(Res. 315)* | 203.45 (298) | **253.67 (371)** |
| **Total Sistema (`GRU P90`)** | Mixta | — | — | **779.46 (1,086)** | **212.72 (294)** | **235.93 (325)** | — | **442.65 (620)** | **553.61 (773)** |
| *Referencia Sistema (`GRU Puntual`)* | Mixta | — | — | *663.65 (889)* | *174.32 (234)* | *193.43 (258)* | — | *365.99 (497)* | *458.25 (621)* |

*Fuente: Elaboración propia a partir de `reports/metrics/m1_business_summary.json`.*

Como demuestra la **Figura 1.10**, una desviación del $\pm 10\%$ en la demanda real traslada casi linealmente la flota total media de `235.93` a **`212.65` vehículos (`-9.87%`)** o **`258.78` vehículos (`+9.69%`)** (y la nómina de conductores de `499.30` a `607.88`). El diagrama Tornado de perturbación simétrica ($\pm 10\%$) identifica como **parámetro operativo más influyente la ocupación objetivo ($\rho$)**, con un rango total de **`46.61` vehículos (`19.76%`**: sube a `261.50` veh si $\rho$ cae `-10%` y baja a `214.89` veh si $\rho$ sube `+10%`), seguida por el **tiempo de ciclo** (`46.36` veh, `19.65%`) y la **capacidad vehicular** (`45.74` veh, `19.39%`), muy por encima de las horas de terminal (`24.20` veh, `10.26%`) y de la reserva técnica (`4.02` veh, `1.70%`). Esto se explica porque $\rho, C_r$ y $T_{\text{ciclo}}^{-1}$ actúan hiperbólicamente en el denominador de la flota ($\propto (\rho C_r)^{-1}$), amplificando no linealmente cualquier caída de ocupación.

![Figura 1.9. Flota y conductores requeridos por día durante los 30 días pronosticados](figures/m1/fig_m1_06_flota_conductores_30d.png)
**Figura 1.9.** *Programación diaria de vehículos (operativos y con reserva del 10%) y conductores (en turno activo y en plantilla total) durante el horizonte de 30 días de diciembre de 2023 (`2023-12-02` a `2023-12-31`).* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/business_fleet.py` (`reports/figures/m1/fig_m1_06_flota_conductores_30d.png`).*

![Figura 1.10. Sensibilidad de la flota requerida ante variaciones de demanda y parámetros operativos](figures/m1/fig_m1_07_sensibilidad_flota.png)
**Figura 1.10.** *Curva de respuesta de la flota total ante variaciones de demanda ($\pm 10\%$, izquierda) y diagrama Tornado ante perturbaciones del $\pm 10\%$ en cada parámetro operativo (derecha).* *Fuente: Elaboración propia a partir de `src/modulo1_demanda/business_fleet.py` (`reports/figures/m1/fig_m1_07_sensibilidad_flota.png`).*

#### Pregunta 3: Valor Económico del Pronóstico (`Puntual` vs. `P90` y `GRU` vs. `Ridge`)
La **Tabla 1.7** cuantifica sobre los 184 días de `Test` el balance físico y monetario entre pasajeros desatendidos (penalidad configurada `COP 55,000`/pasajero) y vehículos-día sobrantes (`COP 420,000` en `BUS` y `COP 240,000` en `MICROBUS`, media ponderada de referencia `COP 330,000`/veh-día). Dimensionar con `GRU P90` reduce los pasajeros dejados en terminal de `47,766` (`1.925%`) a solo **`7,171` (`0.289%`)** a cambio de `5,644` vehículos-día adicionales, fijando el umbral crítico de indiferencia en $r^*_{\text{GRU}} = 5{,}644 / 40{,}595 = 0.1390\text{ veh-día/pasajero}$: **siempre que perder un pasajero cueste más de `COP 45,881`, la política `P90` domina económicamente al pronóstico puntual**. Frente al mejor modelo de referencia bajo la misma política conservadora (`Ridge P90`), la `GRU` reduce en **`-52.24%`** los pasajeros sin atender (`7,171` vs. `15,015`) y ahorra **COP 262.46 millones en un semestre** (~**COP 525 millones/año**, y **COP 1,912.74 millones/semestre** si se comparan políticas puntuales), justificando ampliamente sus `21,442` parámetros y `< 0.15 s` de inferencia en CPU.

**Tabla 1.7.** *Valoración económica del desajuste operativo en `Test` (`184` días, `2,481,627` pasajeros observados).*

| Escenario Operativo (`Test`, 184 días) | Pasajeros sin atender (% de `2,481,627`) | Vehículos-día sobrantes | Vehículos-día faltantes | Costo sobrantes (MM COP) | Costo faltantes (MM COP) | Costo total de desajuste (MM COP) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ridge Puntual` | `87,535` (`3.527%`) | **3,197** | 2,673 | 1,243.74 | 4,814.43 | 6,058.17 |
| `Ridge P90` | `15,015` (`0.605%`) | 9,095 | 549 | 3,496.80 | 825.83 | 4,322.63 |
| `GRU Puntual` | `47,766` (`1.925%`) | 3,879 | 1,693 | 1,518.30 | 2,627.13 | 4,145.43 |
| **`GRU P90` (Óptimo)** | **`7,171` (`0.289%`)** | 9,523 | **271** | 3,665.76 | **394.41** | **4,060.17** |

*Fuente: Elaboración propia a partir de `reports/metrics/m1_business_summary.json`.*

#### Pregunta 4: Temporada Alta de Fin de Año vs. Semana Normal y Estrategia de Aprovisionamiento
Como resume la **Tabla 1.8**, al pasar de una semana normal (`2023-09-11` a `2023-09-17`, media `209.14` veh y `491.14` conductores) a la semana pico de Navidad (`2023-12-22` a `2023-12-28`, media `287.86` veh y pico consolidado `321` veh), la empresa necesita **`+127` vehículos adicionales en punta** (`+99 BUS` y `+28 MICROBUS`) y **`+265` conductores adicionales simultáneos** (`756` vs. `491`). Adquirir flota propia exclusiva para cubrir `~52` días pico al año costaría **COP 15,846.00 millones/año** en costos fijos anuales de capital, seguros y parqueo; en cambio, el **arrendamiento/fletamento estacional** (`1.35×` costo diario) cuesta **COP 3,390.66 millones/año** (`-78.60%`) y los **convenios de colaboración empresarial** regulados por el Decreto 1079 de 2015 (Ministerio de Transporte de Colombia, 2015; comisión del `12%` sobre ingreso cedido) cuestan **COP 2,172.20 millones/año** (`-86.29%`). Se recomienda un **esquema mixto escalonado**: flota propia para la carga basal permanente (`~205–210` unidades), arrendamiento temporal para semanas altas continuas (mitad y fin de año) y convenios interempresariales para absorber las crestas extremas de 3 a 5 días (`22–24 dic`, `29–30 dic` y éxodo de Semana Santa).

**Tabla 1.8.** *Requerimientos adicionales en temporada alta navideña (`2023-12-22..28`) frente a semana normal (`2023-09-11..17`).*

| Corredor | Clase | Flota Media Normal | Flota Media Pico Dic | Flota Máx Pico Dic | Vehículos Adicionales Pico | Plantilla Normal | Plantilla Máx Pico | Conductores Adicionales |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Armenia ↔ Pereira` | `MICROBUS` | 30.86 | 40.43 | 49 | **+18** | 70.00 | 110 | **+40** |
| `Pasto ↔ Ipiales` | `MICROBUS` | 39.29 | 45.57 | 50 | **+10** | 112.29 | 145 | **+32** |
| `Bogotá ↔ Villavicencio` | `BUS` | 36.43 | 67.14 | 88 | **+51** | 78.00 | 183 | **+105** |
| `Bogotá ↔ Cali` | `BUS` | 102.57 | 134.71 | 151 | **+48** | 230.86 | 341 | **+110** |
| **Sistema Consolidado** | Mixta | **209.14** | **287.86** | **321** | **+127 (`99 BUS + 28 MICRO`)** | **491.14** | **756** | **+265** *(neto simultáneo)* |

*Fuente: Elaboración propia a partir de `reports/metrics/m1_business_summary.json`.*

### 3.7 Limitaciones, Discusión Crítica y Aprendizajes del Módulo 1

**Limitaciones estructurales obligatorias:**
1. **Subregistro por ascenso de pasajeros en carretera:** los registros `ORIGEN` de SuperTransporte (2026) miden únicamente a quienes compran tiquete y abordan dentro de la Terminal de Transporte de despacho inicial, omitiendo la "recogida en vía" frecuente en corredores cortos y medios (`Armenia ↔ Pereira`, `Pasto ↔ Ipiales`). Por ende, $y_{r,t}$ es una cota inferior de la carga máxima en tramo, lo que refuerza técnicamente no dimensionar con $\rho = 1.0$ sino reservar un colchón $\rho = 0.85$ junto con el cuantil `P90`.
2. **Acoplamiento asimétrico Ida–Vuelta y retornos en vacío:** como muestran las diferencias de nivel en `Villavicencio → Bogotá` (`2,375.53` pas/día) frente a `Bogotá → Villavicencio` (`1,028.13` pas/día) y la inversión viernes/lunes en puentes, cubrir $\max(D_{AB,t}, D_{BA,t})$ exige reposicionar unidades con baja ocupación o en vacío en sentido contrario (explicando el `14.38%–16.22%` de despachos reales con `pasajeros = 0` de la **Tabla 1.2**). Una extensión horaria intradía requeriría optimización de flujo en redes espacio-temporales con inventario nocturno por terminal.
3. **Censura por la derecha debido a límite de oferta (*demand censoring*):** cuando en vísperas de Navidad o Semana Santa se agotan todas las sillas autorizadas, la serie registra ventas realizadas $y^{\text{obs}}_{r,t} = \min(y^{\text{latente}}_{r,t}, \text{Capacidad}_{r,t})$ y no demanda latente insatisfecha, por lo que aun el cuantil `P90` puede subestimar la demanda real si no se cruza con registros de búsquedas web sin cupo o tiempos de agotamiento de taquilla.

**Discusión crítica (¿qué aportó realmente la red neuronal frente al baseline?) y aprendizajes clave:**
- **Aporte real frente a complejidad y variabilidad:** una comparación rigurosa muestra que **no cualquier red neuronal supera al modelo lineal**: el `MLP` aplanado (`17,756` parámetros) empeoró el `MAE` global respecto a `ridge_calendar` (`332.48` vs. `325.80`) por sobreajustar las 420 variables futuras en los días `15–30`. En cambio, respetar la estructura secuencial mediante `GlobalGRUForecaster` (`21,442` parámetros) redujo el `MAE` en `-10.32%` y la `Pinball P90` en `-11.92%` con baja dispersión entre las 30 semillas (`CV = 2.97%`), superando a `Ridge` en las 30 corridas con un costo de entrenamiento modesto (`35.67 s` en CPU) y generando un ahorro operativo neto de **COP 262.46 millones por semestre**, a cambio de menor interpretabilidad directa de coeficientes individuales frente a `Ridge`.
- **Listado de aprendizajes del modelamiento en M1:**
  1. *La auditoría de datos crudos antecede a cualquier arquitectura:* detectar el doble conteo de `'TRANSITO'`, el vacío de cargue en 2024 y el truncamiento HTTP 500 de Socrata evitó entrenar sobre series distorsionadas.
  2. *Normalizar por instancia/ventana ($s_{r,t_0}$) con piso de seguridad es decisivo en series no estacionarias con bloqueos:* sin escalar por el nivel reciente de 28 días, las redes entrenadas con el nivel deprimido de 2021 subestimaban sistemáticamente 2023; sin el piso `0.25 * media_train`, los 27–31 días en cero del Paro Nacional producían explosión numérica al dividir.
  3. *La parametrización incremental con `Softplus` elimina por construcción el cruce cuantílico:* modelar $\tilde{q}_{0.90} = \tilde{\mu} + \text{Softplus}(z_\Delta)$ garantizó $\hat{q}_{0.90} \ge \hat{\mu} > 0$ en el `100%` de los `5,520` pronósticos sin post-procesamiento ad-hoc.
  4. *Compartir pesos en el decodificador a lo largo del horizonte ($h = 1..30$) previene la degradación a largo plazo:* inyectar $\mathbf{c}_{t_0+h}$ paso a paso en la `GRU` evitó el sobreajuste que sufrió el `MLP` en los días `15–30`.

---

## 4. Módulo 2: Clasificación de Conducción Distractiva

### 4.1 Conjunto de Datos, Auditoría Forense de Fuentes y Construcción Original

Para el monitoreo visual de seguridad en cabina se utiliza el conjunto público *Multi-Class Driver Behavior Image Dataset* publicado en Mendeley Data por Afridi et al. (2024) y documentado en su artículo descriptivo de *Data in Brief* (Afridi et al., 2025). El conjunto clasifica el estado al volante en **cinco categorías mutuamente excluyentes**: `safe_driving` (conducción atenta con manos en el volante/palanca), `texting_phone` (escribir o interactuar con la pantalla del celular), `talking_phone` (sostener una llamada con el teléfono en el oído), `turning` (giro activo del volante y rotación corporal/cefálica asociada) y `other_activities` (conductas riesgosas heterogéneas como beber, somnolencia o voltearse hacia los asientos traseros).

Según Afridi et al. (2025), las fotografías fueron capturadas con teléfonos móviles en condiciones reales de tráfico en Ashulia, Dhaka (Bangladesh), dentro de automóviles particulares y buses de servicio público, aplicando **aumento de datos previo a la publicación** (rotación, volteo, zoom, ajuste de brillo y recorte) guardado directamente dentro de las carpetas de cada clase para expandir el volumen muestral. Sin embargo, antes de entrenar cualquier red, `src/modulo2_vision/inspect_dataset.py` abrió y decodificó píxel por píxel la totalidad de los archivos crudos (`data/processed/m2/inventory.csv`), descubriendo tres hechos estructurales decisivos resumidos en la **Tabla 2.1**:

1. **Archivos corruptos excluidos:** de los **`7,286` archivos** descargados, exactamente **`10` archivos `.jpg`** (`39,889` a `51,288` bytes: `6` en `other_activities` —`img_13318.jpg`, `img_13396.jpg`, `img_13541.jpg`, `img_13625.jpg`, `img_20398.jpg`, `img_22266.jpg`— y `4` en `turning` —`img_101434.jpg`, `img_62337.jpg`, `img_67523.jpg`, `img_70552.jpg`—) están truncados o ilegibles (`PIL.UnidentifiedImageError`), quedando **`7,276` imágenes válidas** (`7,076` en modo `RGB` y `200` en `RGBA`).
2. **Coexistencia oculta de tres sub-fuentes con geometría opuesta de cabina (`name_pattern`):** al clasificar el patrón léxico de los nombres de archivo y verificar visualmente sus galerías (`src/modulo2_vision/source_gallery.py`), se demostró que el dataset publicado combina tres orígenes muy distintos:
   - **`img_numerado` (`6,629` imágenes válidas, `91.11%` del total):** archivos `.jpg` `RGB` con resolución uniforme exacta de **`640×480` píxeles**, correspondientes a cabinas de automóviles sedán con **volante a la izquierda** y cámara fija desde el asiento del copiloto.
   - **`otro` (`464` imágenes válidas, `6.38%`):** `447` `.jpg` y `17` `.png` de alta resolución tomadas con teléfonos inteligentes (`3072×4096` en `182` fotos, `2460×3280` en `135`, `4096×3072` en `80`, `4032×3024` en `32`, `720×1280` en `8` y `27` recortes en torno a `622–2371 px`), que corresponden efectivamente a conductores de **carros particulares y buses públicos en Dhaka con volante a la derecha**.
   - **`timestamp` (`183` imágenes válidas, `2.52%`):** archivos `.png` `RGBA` de **`683×384` píxeles** con nombres tipo `2019-04-2416-05-13.png`, extraídos como capturas de pantalla de una misma grabación de video con volante a la derecha (varios fotogramas conservan incluso el ícono blanco de pausa `||` del reproductor en la esquina superior derecha).
3. **Desbalance moderado de clases y asimetría de fuente (posible atajo espurio):** la clase más numerosa es `safe_driving` (`1,679`, `23.08%`) y la menor es `other_activities` (`1,184`, `16.27%`, razón `1.42 : 1`). Sin embargo, la proporción de fuentes varía por clase (`otro` + `timestamp` suman el `17.9%` de `other_activities` y el `11.4%` de `turning`, frente a solo el `3.6%` de `texting_phone`). Por ello, `preprocess_dedup.py` corrige orientación EXIF, elimina el canal alfa convirtiendo a `RGB` y redimensiona directamente a `224×224` con interpolación bilineal **sin relleno de barras negras (*letterboxing*)**, ya que las franjas negras delatarían instantáneamente las relaciones de aspecto verticales `3:4` (`otro`) o panorámicas `16:9` (`timestamp`) frente al `4:3` (`img_numerado`).

**Tabla 2.1.** *Inventario auditado del dataset de conducción distractiva por clase, partición sin fuga y fuente de captura.*

| Clase (`label`) | Archivos Crudos | Corruptos Excluidos | Válidas Totales (%) | `Train` (`69.0%`) | `Val` (`16.3%`) | `Test` (`14.7%`) | Fuente `img_numerado` (`640×480` JPG) | Fuente `otro` (`3072×4096`.. Celular) | Fuente `timestamp` (`683×384` PNG) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0: safe_driving` | 1,679 | 0 | **1,679** (`23.08%`) | 1,138 | 281 | 260 | 1,531 (`91.2%`) | 124 (`7.4%`) | 24 (`1.4%`) |
| `1: texting_phone` | 1,561 | 0 | **1,561** (`21.45%`) | 1,087 | 249 | 225 | 1,505 (`96.4%`) | 42 (`2.7%`) | 14 (`0.9%`) |
| `2: talking_phone` | 1,513 | 0 | **1,513** (`20.79%`) | 1,042 | 245 | 226 | 1,434 (`94.8%`) | 55 (`3.6%`) | 24 (`1.6%`) |
| `3: turning` | 1,343 | 4 | **1,339** (`18.40%`) | 937 | 216 | 186 | 1,187 (`88.6%`) | 91 (`6.8%`) | 61 (`4.6%`) |
| `4: other_activities` | 1,190 | 6 | **1,184** (`16.27%`) | 819 | 195 | 170 | 972 (`82.1%`) | 152 (`12.8%`) | 60 (`5.1%`) |
| **Total Conjunto** | **7,286** | **10** | **7,276 (`100%`)** | **5,023** | **1,186** | **1,067** | **6,629 (`91.1%`)** | **464 (`6.4%`)** | **183 (`2.5%`)** |

*Fuente: Elaboración propia a partir de `data/processed/m2/inventory.csv`, `data/processed/m2/manifest.csv` y `data/processed/m2/leakage_report.json`.*

### 4.2 Caso de Uso y Restricciones Operativas a Bordo del Vehículo

**Diseño operativo del sistema de alerta (Tarea 1):**
- **¿Quién recibe la alerta y en qué momento?** El receptor primario en tiempo real es **el propio conductor en cabina**, mediante una alerta acústica gradual y un indicador luminoso en el tablero cuando la probabilidad calibrada de distracción supera el umbral $\tau$ de forma sostenida durante $K$ fotogramas consecutivos (por ejemplo, $K = 3$ a `2–5 FPS`, equivalente a `0.6–1.5 s` de distracción continua, evitando pitidos por parpadeos o miradas fugaces a los espejos). El Centro de Control Operativo y el comité del Plan Estratégico de Seguridad Vial (**PESV**, Resolución 40595 de 2022; Ministerio de Transporte de Colombia, 2022) reciben **únicamente contadores agregados de eventos por viaje/corredor** para gestión preventiva de fatiga y capacitación, sin transmitir video continuo.
- **¿Qué acción desencadena?** (1) Corrección inmediata y autónoma de la postura visual/manual por parte del conductor en cabina; (2) si se acumulan alertas reiteradas en un mismo trayecto corto, comunicación preventiva del despachador en la siguiente parada segura o activación anticipada del conductor de relevo en rutas $> 8\text{ h}$.
- **Restricciones físicas y computacionales del vehículo:**
  1. *Óptica e iluminación en cabina:* un bus intermunicipal opera tanto a pleno sol ecuatorial (contraluz severo en parabrisas) como en **conducción nocturna con cabina a oscuras** (donde está prohibido encender luces blancas interiores que encandilen al conductor), exigiendo en producción cámaras con iluminación infrarroja cercana (**NIR `850/940 nm`**) y montura rígida inmune a vibración mecánica.
  2. *Cómputo embebido y operación sin red:* a lo largo de corredores montañosos colombianos (p. ej. La Línea, Vía al Llano o Pasto–Ipiales) existen tramos extensos sin cobertura celular 4G/5G; toda la inferencia debe correr **localmente en el borde (*edge computing*)** sobre módulos de bajo consumo (`5–15 W`, tipo ARM Cortex / NVIDIA Jetson Nano o NPU automotriz) con huella de memoria acotada (`ResNet-18` ocupa `44.8 MB` en FP32 y `< 23 MB` en FP16, mientras `CustomCNN` ocupa apenas `4.7 MB`).
  3. *Presupuesto de latencia:* a $90\text{ km/h}$ ($25\text{ m/s}$), cada `100 ms` de retraso equivale a `2.5 m` recorridos a ciegas; la inferencia por cuadro debe mantenerse por debajo de **`50–100 ms`** (`10–20 FPS` máx., o muestreo fijo de `3–5 FPS`).

### 4.3 Análisis Exploratorio (EDA) e Hipótesis sobre Separabilidad de Clases

Las **Figuras 2.1, 2.2, 2.3, 2.4 y 2.5** documentan visualmente el balance por partición, la apariencia representativa de las cinco clases y el marcado contraste de ángulo, vehículo, iluminación y lado del volante entre las tres sub-fuentes (`img_numerado`, `otro` y `timestamp`).

![Figura 2.1. Distribución de imágenes por clase, partición y fuente](figures/m2/eda_clases_y_fuentes.png)
**Figura 2.1.** *Conteo de imágenes válidas por clase en `train`, `val` y `test` (izquierda) y composición porcentual de las tres fuentes de archivo dentro de cada clase (derecha).* *Fuente: Elaboración propia a partir de `src/modulo2_vision/eda.py` (`reports/figures/m2/eda_clases_y_fuentes.png`).*

![Figura 2.2. Ejemplos representativos de cada clase en entrenamiento](figures/m2/eda_muestras_por_clase.png)
**Figura 2.2.** *Cuatro muestras aleatorias del conjunto de entrenamiento para cada una de las cinco clases del dataset (`safe_driving`, `texting_phone`, `talking_phone`, `turning` y `other_activities`).* *Fuente: Elaboración propia a partir de `src/modulo2_vision/eda.py` (`reports/figures/m2/eda_muestras_por_clase.png`).*

![Figura 2.3. Galería por clase de la fuente mayoritaria img_numerado](figures/m2/fuente_img_numerado.png)
**Figura 2.3.** *Muestras aleatorias por clase de la fuente `img_numerado` (`6,629` imágenes `640×480` JPG): vista lateral uniforme en automóviles con volante a la izquierda.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/source_gallery.py` (`reports/figures/m2/fuente_img_numerado.png`).*

![Figura 2.4. Galería por clase de la fuente otro en Dhaka](figures/m2/fuente_otro.png)
**Figura 2.4.** *Muestras aleatorias por clase de la fuente `otro` (`464` fotos celulares de alta resolución): alta variabilidad de ángulo, cabina abierta de buses públicos y automóviles en Dhaka con volante a la derecha.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/source_gallery.py` (`reports/figures/m2/fuente_otro.png`).*

![Figura 2.5. Mosaico íntegro de la fuente timestamp](figures/m2/timestamp_todas.png)
**Figura 2.5.** *Totalidad de las `183` imágenes de la fuente `timestamp` (`683×384` PNG), correspondientes a fotogramas consecutivos de una misma sesión de video con automóvil rojo exterior e ícono de pausa `||` en múltiples cuadros.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/gradcam.py` (`reports/figures/m2/timestamp_todas.png`).*

Además, como sintetiza la **Tabla 2.2**, al analizar en `src/modulo2_vision/eda.py` los grupos de imágenes altamente similares (mismo conductor y misma cabina), se observa que a umbral estricto $\ge 0.95$ casi no existe conflicto de etiquetas (`0.2%`, confirmando que las copias aumentadas de una misma foto conservan su etiqueta), mientras que a umbral de sesión/conductor (`0.70`) un mismo conductor aparece ejecutando varias acciones distintas. Los pares que más coexisten en una misma sesión son `other_activities ↔ safe_driving` (`30` grupos) y `talking_phone ↔ texting_phone` (`30` grupos).

**Tabla 2.2.** *Mezcla de clases según el umbral de similitud coseno y pares de clases más frecuentes dentro de un mismo grupo.*

| Panel A: Mezcla por umbral | Grupos Totales | Grupos Mixtos (`>1` clase) | Imágenes en Grupos Mixtos (%) | Panel B: Top-5 Pares de Clases en Grupos Mixtos (`t=0.70`) | Grupos Compartidos |
| :---: | ---: | ---: | ---: | :--- | ---: |
| `0.70` *(umbral de sesión)* | 368 | 41 | `5,076` (`69.8%`) | `other_activities` ↔ `safe_driving` | `30` |
| `0.80` | 1,599 | 51 | `940` (`12.9%`) | `talking_phone` ↔ `texting_phone` | `30` |
| `0.90` | 4,737 | 35 | `131` (`1.8%`) | `other_activities` ↔ `talking_phone` | `29` |
| `0.95` *(casi-copias)* | 6,581 | 4 | `12` (`0.2%`) | `safe_driving` ↔ `talking_phone` (`y texting_phone`) | `27` (`25`) |

*Fuente: Elaboración propia a partir de `reports/metrics/m2_eda_mezcla_por_umbral.csv` y `reports/metrics/m2_eda_pares_mixtos.csv`.*

Con base en este diagnóstico visual y estructural, se formularon tres hipótesis previas al modelado:
- **H1 (Confusión principal `safe_driving` ↔ `other_activities`):** al ser `other_activities` una categoría heterogénea ("cajón de sastre" que mezcla bostezar, dormitar, acomodarse el cabello, beber o mirar levemente al costado sin celular visible), compartirá postura de brazos en el volante con `safe_driving`, convirtiéndose en la mayor fuente de falsos positivos/negativos entre clases. **Confirmada contundentemente en `Test`** (`ResNet-18` clasifica como `other_activities` el `42.36%` [`110.13 / 260`] de las fotos reales de `safe_driving`, haciendo caer la precisión de `other_activities` a `47.48%`).
- **H2 (Separabilidad alta de `texting_phone` y `talking_phone`, pero posibles cruces con gestos faciales en `other_activities`):** la geometría local mano-pantalla frente al volante (`texting`) y codo elevado-mano en oreja (`talking`) dará la mayor sensibilidad si la red resuelve detalles finos, salvo cuando el conductor bebe o apoya la cabeza en la mano (`other_activities`). **Confirmada** (`Recall = 93.27%` y `91.83%` en `ResNet-18`).
- **H3 (Caída de desempeño fuera de `img_numerado` y riesgo de atajo por metadatos):** dado que el `91.1%` del dataset tiene volante a la izquierda y fondo fijo (`img_numerado`), los modelos tendrán menor desempeño en la minoría de fotos reales de buses/celulares en Dhaka (`otro`), y un clasificador ciego a los píxeles podría superar el azar usando solo resolución y tamaño de archivo. **Confirmada** (`B1_solo_metadatos` logra `34.21%` de exactitud vs. `24.37%` mayoritaria, y en `Test` el `Macro-F1` de `ResNet-18` pasa de `0.819` en `img_numerado` a `0.638` en `otro`, mientras `CustomCNN` se desploma de `0.734` a `0.213`).

### 4.4 Partición sin Fuga de Información y Verificación Cuantitativa de Casi-Duplicados

Dado que el dataset contiene tanto fotogramas consecutivos de video como versiones aumentadas publicadas dentro de las mismas carpetas (Afridi et al., 2025) sin metadatos de `driver_id`, una partición aleatoria convencional destruiría por completo la validez del experimento. Para verificarlo y corregirlo de forma rigurosa (`src/modulo2_vision/similarity_probe.py`, `pairs_gallery.py`, `group_analysis.py` y `preprocess_dedup.py`):

1. **Extracción y centrado de *embeddings*:** se extrajo para cada una de las `7,276` imágenes válidas el vector penúltimo $\mathbf{f}_i \in \mathbb{R}^{512}$ de `ResNet-18` preentrenada en ImageNet (Deng et al., 2009; He et al., 2016), restando el vector medio global $\bar{\mathbf{f}}$ y normalizando a norma unitaria $\tilde{\mathbf{f}}_i = (\mathbf{f}_i - \bar{\mathbf{f}}) / \|\mathbf{f}_i - \bar{\mathbf{f}}\|_2$ para que pares independientes tengan similitud coseno mediana $\approx 0$ (`-0.006` misma clase, `-0.031` distinta clase).
2. **Prueba empírica de casi-duplicados y no secuencialidad de `img_N`:** el **`97.4%` (`7,084` imágenes)** posee al menos un vecino con similitud $\ge 0.70$, el **`85.8%` (`6,246`)** supera `0.80` (mediana `0.894`, P90 `0.957`, P99 `0.989`, siendo el `100.0%` del mismo patrón de archivo y el `96.3%` de la misma clase) y el **`46.3%` (`3,369`)** supera `0.90`. Además, se comprobó que números consecutivos de `img_N` (`salto <= 5`) tienen similitud mediana `-0.010` (`1.2% >= 0.80`), demostrando que los autores renumeraron aleatoriamente los archivos y que agrupar por nombre fallaría.
3. **Calibración visual del umbral (`0.70`) y partición por componentes conexas:** inspeccionando las galerías de pares por tramos de similitud —ilustradas en la **Figura 2.6** para el rango crítico `[0.70, 0.80)`—, se verificó que hasta `0.70` los pares siguen mostrando exactamente al **mismo conductor, vestimenta y cabina**. Se construyó el grafo no dirigido $A_{ij} = \mathbb{I}(\tilde{\mathbf{f}}_i^\top \tilde{\mathbf{f}}_j \ge 0.70)$ y se extrajeron sus **componentes conexas (`368` grupos**, grupo mayor de `329` imágenes; **Figura 2.7**). Mediante asignación voraz determinista (`split_seed = 42`) balanceada simultáneamente por `(clase, fuente)`, cada grupo completo se envió íntegro a `train` (`5,023` img), `val` (`1,186` img) o `test` (`1,067` img en `52` grupos). Como demuestra la **Tabla 2.3**, la fuga a umbral $\ge 0.70$ cae del **`95.9%` en un split aleatorio al `0.0%` exacto** (similitud máxima absoluta entre cualquier imagen de `test` y toda la base `train` igual a **`0.6992`**, mediana `0.5848`).

![Figura 2.6. Galería de pares vecinos con similitud entre 0.70 y 0.80](figures/m2/pairs/pairs_0.70-0.80.png)
**Figura 2.6.** *Pares de vecinos más cercanos en el intervalo frontera de similitud coseno `[0.70, 0.80)` (`838` imágenes en este rango), confirmando que aún corresponden a sesiones del mismo conductor y vehículo.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/pairs_gallery.py` (`reports/figures/m2/pairs/pairs_0.70-0.80.png`).*

![Figura 2.7. Distribución del tamaño de los grupos conexos a umbral 0.70](figures/m2/eda_tamano_grupos.png)
**Figura 2.7.** *Histograma en escala logarítmica del número de imágenes por componente conexa (`368` grupos a umbral `0.70`), diferenciando grupos de una sola clase frente a grupos multi-clase.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/eda.py` (`reports/figures/m2/eda_tamano_grupos.png`).*

**Tabla 2.3.** *Auditoría cuantitativa de fuga de información (`test` hacia `train`): partición aleatoria estratificada vs. partición por componentes conexas (`t = 0.70`).*

| Esquema de Partición (`70 / 15 / 15`) | Imágenes `Train` / `Test` | % `Test` con gemelo en `Train` ($\ge 0.70$) | % `Test` con gemelo ($\ge 0.80$) | % `Test` con gemelo ($\ge 0.90$) | Mediana $\max_{j \in \text{Train}} \text{sim}(i, j)$ | Máximo $\max_{j \in \text{Train}} \text{sim}(i, j)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Partición aleatoria estratificada *(descartada)* | `5,093` / `1,091` | `95.9%` | `80.8%` | `41.2%` | `0.8840` | `> 0.9900` |
| **Partición por componentes conexas (`t = 0.70`)** | **`5,023` / `1,067`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`0.5848`** | **`0.6992`** |

*Fuente: Elaboración propia a partir de `src/modulo2_vision/similarity_probe.py` y `data/processed/m2/leakage_report.json`.*

### 4.5 Fundamentación Matemática Propia del Módulo 2

#### 4.5.1 Operaciones de Convolución 2D, Pooling y Normalización por Lotes
Sea un tensor de mapas de características de entrada $X \in \mathbb{R}^{C_{\text{in}} \times H \times W}$. Una capa convolucional 2D con $C_{\text{out}}$ filtros $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K_h \times K_w}$, paso (*stride*) $s \in \mathbb{N}$ y relleno simétrico (*padding*) $p$ produce para cada canal de salida $m \in \{1, \dots, C_{\text{out}}\}$ y coordenada espacial $(u, v)$:

$$Z_{m, u, v} = \sum_{c=1}^{C_{\text{in}}} \sum_{a=0}^{K_h - 1} \sum_{b=0}^{K_w - 1} W_{m, c, a, b}\,\tilde{X}_{c,\, s\cdot u + a,\, s\cdot v + b}, \qquad H_{\text{out}} = \left\lfloor \frac{H + 2p - K_h}{s} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W + 2p - K_w}{s} \right\rfloor + 1$$

donde $\tilde{X}$ extiende $X$ con ceros en los bordes. Cada activación convolucional pasa por **Batch Normalization 2D** (Ioffe & Szegedy, 2015; ecuación en Sección 2.5) y rectificación `ReLU`. Para ganar invarianza local a traslaciones y reducir resolución espacial, se emplean dos operadores de *pooling* sin parámetros entrenables:
- **Max-Pooling 2D** de ventana $2 \times 2$ y paso $2$ (`CustomCNN`): $P^{\max}_{c, u, v} = \max_{0 \le a, b < 2} A_{c,\, 2u+a,\, 2v+b}$.
- **Global Average Pooling (GAP)** (`AdaptiveAvgPool2d(1)` al final de `CustomCNN` y `ResNet-18`): colapsa cada mapa espacial $H_L \times W_L$ a su media escalar $g_c = \frac{1}{H_L W_L}\sum_{u=1}^{H_L}\sum_{v=1}^{W_L} A_{c, u, v}$, eliminando capas densas gigantes propensas a sobreajuste. En `ResNet-18` (He et al., 2016), además, cada bloque residual aprende una perturbación aditiva $\mathbf{y} = \text{ReLU}\!\big(\mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{W}_s\mathbf{x}\big)$, facilitando el flujo directo del gradiente.

#### 4.5.2 Función Softmax y Derivación de la Entropía Cruzada desde la Verosimilitud Multinomial
Dado el vector de *logits* $\mathbf{z}_i \in \mathbb{R}^K$ ($K = 5$) producido para la imagen $i$, el modelo parametriza una distribución categórica (multinomial de un ensayo) sobre la etiqueta verdadera $Y_i \in \{1, \dots, K\}$ mediante $P(Y_i = k \mid \mathbf{x}_i; \Theta) = p_{i,k} = \frac{e^{z_{i,k}}}{\sum_{j=1}^K e^{z_{i,j}}}$. Representando la observación mediante el vector indicador $\mathbf{y}_i = [y_{i,1}, \dots, y_{i,K}]^\top \in \{0, 1\}^K$ con $\sum_{k=1}^K y_{i,k} = 1$, la función de verosimilitud sobre $N$ muestras condicionalmente independientes es:

$$L(\Theta) = \prod_{i=1}^{N} \prod_{k=1}^{K} p_{i,k}^{\,y_{i,k}} \implies -\frac{1}{N}\ln L(\Theta) = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K} y_{i,k} \ln p_{i,k} = \frac{1}{N}\sum_{i=1}^{N}\left(-z_{i, y_i} + \ln\sum_{j=1}^{K} e^{z_{i,j}}\right)$$

que corresponde exactamente a la **pérdida de Entropía Cruzada Multiclase** (`nn.CrossEntropyLoss`). Al sustituir $\mathbf{y}_i$ por la distribución suavizada $q_{i,k}^{(\varepsilon)} = (1 - \varepsilon)y_{i,k} + \frac{\varepsilon}{K}$ (*Label Smoothing*, Szegedy et al., 2016), su gradiente respecto al *logit* $z_{i,k}$ toma la expresión exacta $\frac{\partial \mathcal{L}_{\text{LS}}}{\partial z_{i,k}} = p_{i,k} - q_{i,k}^{(\varepsilon)}$.

#### 4.5.3 Formulación del Ajuste Fino (*Fine-Tuning*) y Transformaciones de Aumento de Datos
En transferencia de aprendizaje (`src/modulo2_vision/models.py` y `train.py`), los parámetros se particionan en el extractor convolucional preentrenado $\Theta_{\text{back}}$ (inicializado en ImageNet $\Theta_{\text{back}}^{(0)}$) y la nueva cabeza lineal $\Theta_{\text{head}} \in \mathbb{R}^{5 \times 512} \times \mathbb{R}^5$:
- **Fase 1 (calentamiento de cabeza, épocas $1 \le e \le E_{\text{freeze}} = 3$):** $\Theta_{\text{back}}$ permanece congelado ($\nabla_{\Theta_{\text{back}}} \equiv \mathbf{0}$ y `BatchNorm` en modo `.eval()`) entrenando solo $\Theta_{\text{head}}$ con tasa $\eta_e$ para alinear el clasificador aleatorio sin destruir los filtros preentrenados con gradientes iniciales caóticos.
- **Fase 2 (ajuste fino discriminativo, épocas $e > E_{\text{freeze}}$):** se descongelan ambos bloques con tasas diferenciadas $\eta_{\text{back}, e} = \gamma\,\eta_{\text{head}, e}$ ($\gamma = 0.10$).

Durante el entrenamiento, `augment()` (`src/modulo2_vision/train.py`) muestrea por cada imagen del lote en GPU un ángulo $\theta \sim U(-\theta_{\max}, \theta_{\max})$ ($\theta_{\max} = 10^\circ$), un factor de escala $s \sim U(0.85, 1.00)$ y traslaciones $t_x, t_y \sim U(-0.05, 0.05)$, aplicando muestreo inverso bilineal con reflexión en bordes mediante la matriz afín en coordenadas normalizadas $[-1, 1]^2$:

$$\begin{bmatrix} u_{\text{src}} \\ v_{\text{src}} \end{bmatrix} = \begin{bmatrix} s\cos\theta & -s\sin\theta & t_x \\ s\sin\theta & s\cos\theta & t_y \end{bmatrix} \begin{bmatrix} u_{\text{dst}} \\ v_{\text{dst}} \\ 1 \end{bmatrix}, \qquad \tilde{I}_b = \text{clamp}_{[0,1]}\!\Big(\big(I_b(1 + \delta_{\text{br}}) - \bar{I}_b\big)(1 + \delta_{\text{ct}}) + \bar{I}_b\Big)$$

con $\delta_{\text{br}}, \delta_{\text{ct}} \sim U(-0.20, 0.20)$. **No se aplica volteo horizontal** (`horizontal_flip: false`), pues invertir izquierda-derecha mezclaría artificialmente la geometría de cabinas de volante izquierdo (`img_numerado`) con las de volante derecho (`otro`, `timestamp`).

#### 4.5.4 Métricas de Clasificación, Calibración por Temperatura, Umbral Óptimo e Interpretabilidad Grad-CAM
Dada la matriz de confusión $C \in \mathbb{R}^{K \times K}$ donde $C_{ij}$ cuenta las instancias de clase real $i$ predichas como $j$:

$$\text{Accuracy} = \frac{\sum_{k=1}^K C_{kk}}{\sum_{i,j} C_{ij}}, \quad \text{Precision}_k = \frac{C_{kk}}{\sum_{i=1}^K C_{ik}}, \quad \text{Recall}_k = \frac{C_{kk}}{\sum_{j=1}^K C_{kj}}, \quad \text{F1}_k = \frac{2\,\text{Precision}_k\,\text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}, \quad \text{Macro-F1} = \frac{1}{K}\sum_{k=1}^K \text{F1}_k$$

Dado que las imágenes de un mismo grupo provienen del mismo conductor, la incertidumbre sobre futuros conductores se estima mediante **bootstrap no paramétrico por grupos** ($B_{\text{boot}} = 2{,}000$ remuestreos con reemplazo de los $G_{\text{test}} = 52$ grupos de prueba, `src/modulo2_vision/evaluate.py`).

Para la política binaria de alerta sobre un subconjunto de clases riesgosas $\mathcal{A} \subset \{0, \dots, 4\}$, primero se corrige la sub-confianza inducida por el *label smoothing* ajustando un único escalar de **calibración por temperatura** $T > 0$ (Guo et al., 2017) que minimiza la NLL en `val`: $\hat{\mathbf{p}}^{(T)} = \text{Softmax}(\ln\hat{\mathbf{p}} / T)$, definiendo $P(\text{distracción} \mid \mathbf{x}) = \sum_{c \in \mathcal{A}} \hat{p}_c^{(T)}$. Si una falsa alarma cuesta $C_{\text{FP}} > 0$ y omitir una distracción real cuesta $C_{\text{FN}} = r \cdot C_{\text{FP}}$, el riesgo esperado condicional de alertar ($C_{\text{FP}}(1 - P)$) es menor o igual al de no alertar ($C_{\text{FN}} P$) sí y solo si:

$$P(\text{distracción} \mid \mathbf{x}) \ge \tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + r}$$

Finalmente, para auditar espacialmente en qué región de la imagen se apoya la predicción de la clase $c$, **Grad-CAM** (Selvaraju et al., 2017; implementado desde cero mediante *hooks* en `src/modulo2_vision/gradcam.py`) calcula el peso de importancia $\alpha_k^c$ de cada canal $k$ de la última capa convolucional $A^k \in \mathbb{R}^{H_L \times W_L}$ promediando el gradiente del *logit* $z_c$, y proyecta la combinación lineal rectificada e interpolada bilinealmente a $224 \times 224$:

$$\alpha_k^c = \frac{1}{H_L W_L}\sum_{u=1}^{H_L}\sum_{v=1}^{W_L} \frac{\partial z_c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k} \alpha_k^c A^k\right)$$

donde `ReLU` conserva únicamente los rasgos cuya activación incrementa positivamente el puntaje de la clase $c$.

### 4.6 Modelos Evaluados, Presupuesto Justo de HPO y Comparación Estadística en 30 Semillas

Siguiendo la progresión metodológica exigida, todos los modelos se ajustaron y evaluaron exactamente sobre la misma partición por grupos (`5,023 / 1,186 / 1,067`):
1. **Cuatro modelos de referencia (`src/modulo2_vision/baselines.py`):** `B0` clase mayoritaria (`0` parámetros); `B1` bosque aleatorio sobre **solo metadatos del archivo** (fuente *one-hot*, ancho, alto, relación de aspecto y $\ln(1 + \text{bytes})$, sin leer ningún píxel); `B2` histograma de color RGB (`24` atributos) + regresión logística; y **`B3` modelo de referencia oficial obligatorio**, consistente en una **Regresión Logística Multinomial** ($C \in \{0.001, 0.01, 0.1, 1.0\}$ elegido en `val` $\to C = 0.01$) sobre las `512` características extraídas por `ResNet-18` preentrenada congelada (`512 × 5 + 5 = 2,565` parámetros entrenables).
2. **CNN propia desde cero vs. Redes con Transfer Learning (`src/modulo2_vision/models.py`):** se diseñó desde cero `CustomCNN` con 4 etapas `[Conv3×3-BN-ReLU × 2 + MaxPool2×2]` de anchos `(32, 64, 128, 256)` + `AdaptiveAvgPool2d(1)` + `Dropout` + `Linear(256, 5)` (`1,174,501` parámetros). En una corrida exploratoria inicial (`seed = 42`), usar `stem_stride = 1` sobreajustó prematuramente en la época 3 (`Test Macro-F1 = 0.4819`), mientras que introducir `stem_stride = 2` en la primera convolución redujo $4\times$ el mapa inicial, estabilizó los gradientes y elevó el `Val Macro-F1` a `0.7310`. En paralelo se exploraron tres familias con pesos ImageNet: `MobileNetV3-Small` (`1,522,981` params), `EfficientNet-B0` (`4,013,953` params) y **`ResNet-18`** (`11,179,077` params), resultando `ResNet-18` claramente superior en validación (`0.8182` con defaults frente a `0.6334` y `0.6450`). La **Tabla 2.4** detalla la arquitectura exacta y los parámetros entrenables de cada modelo.

**Tabla 2.4.** *Arquitectura capa por capa, dimensiones espaciales, funciones de activación y parámetros entrenables en el Módulo 2.*

| Modelo | Bloques / Capas Principales | Dimensiones Tensoriales ($C \times H \times W$) | Activaciones y Regularización | Parámetros Entrenables |
| :--- | :--- | :---: | :--- | ---: |
| **`B3` Referencia Oficial** | Backbone `ResNet-18` congelado (`0` entrenables) $\to$ `StandardScaler` $\to$ `LogisticRegression(C=0.01)` | `3×224×224` $\to$ `512` $\to$ `5` | `Softmax` + penalización $L_2$ ($C=0.01$) | **`2,565`** *(+`11.18M` fijos)* |
| **`CustomCNN (stem_stride=2)`** *(desde cero)* | Etapa 1 (`s=2`): `Conv(3→32)-BN-ReLU-Conv(32→32)-BN-ReLU-MaxPool` $\to$ Etapas 2–4 (`64, 128, 256`) $\to$ `GAP` $\to$ `Linear(256→5)` | `3×224×224` $\to$ `32×56×56` $\to$ `64×28×28` $\to$ `128×14×14` $\to$ `256×7×7` $\to$ `256` $\to$ `5` | `ReLU`, `BatchNorm2d`, `Dropout(0.40)`, `LabelSmooth(0.05)`, `AdamW(wd=3e-3)` | **`1,174,501`** |
| **`ResNet-18` (Transfer Learning)** *(ganador)* | `Conv7×7(s=2)-BN-ReLU-MaxPool` $\to$ `layer1(64)` $\to$ `layer2(128)` $\to$ `layer3(256)` $\to$ `layer4(512)` $\to$ `GAP` $\to$ `Dropout` + `Linear(512→5)` | `3×224×224` $\to$ `64×56×56` $\to$ `128×28×28` $\to$ `256×14×14` $\to$ `512×7×7` $\to$ `512` $\to$ `5` | `ReLU`, `BatchNorm2d`, `Freeze=3 ép.`, $\eta_{\text{back}}=0.1\eta$, `Dropout(0.20)`, `LS(0.10)`, `AdamW(wd=5.19e-3)` | **`11,179,077`** *(cabeza: `2,565`)* |
| `MobileNetV3-Small` *(exploración `single`)* | Bloques *Inverted Residual + Squeeze-and-Excitation* $\to$ `GAP` $\to$ `Linear(576→1024)-Hardswish-Dropout(0.3)-Linear(1024→5)` | `3×224×224` $\to$ `576×7×7` $\to$ `1024` $\to$ `5` | `ReLU`, `Hardswish`, `Hardsigmoid`, `Dropout(0.30)` | `1,522,981` |
| `EfficientNet-B0` *(exploración `single`)* | Bloques `MBConv1/6` con `SE` $\to$ `Conv1×1(1280)` $\to$ `GAP` $\to$ `Dropout(0.30)` + `Linear(1280→5)` | `3×224×224` $\to$ `1280×7×7` $\to$ `1280` $\to$ `5` | `SiLU (Swish)`, `Sigmoid (SE)`, `Dropout(0.30)` | `4,013,953` |

*Fuente: Elaboración propia a partir de `src/modulo2_vision/models.py`, `reports/metrics/m2_eval30_*.json` y `reports/metrics/m2_*_single.json`.*

![Figura 2.7a. Arquitectura de los modelos del Módulo 2](figures/m2/arquitectura_modelos.png)
**Figura 2.7a.** *Diagrama comparativo de las arquitecturas finales del Módulo 2: `ResNet-18` con ajuste fino (`11,179,077` parámetros; cuerpo con pesos de ImageNet congelado las primeras 3 épocas y cabeza nueva `Dropout` + `Linear(512→5)`) y `CustomCNN stem_stride=2` (`1,174,501` parámetros; 4 etapas `[Conv3×3-BN-ReLU × 2 + MaxPool]` con `32/64/128/256` canales, entrenada desde cero), con las dimensiones tensoriales de cada etapa y la capa objetivo de Grad-CAM (`layer4` en `ResNet-18`; la última `ReLU` antes del `MaxPool` final, mapa de `14×14`, en `CustomCNN`).* *Fuente: Elaboración propia a partir de `src/modulo2_vision/arch_figure.py` (`reports/figures/m2/arquitectura_modelos.png`).*

**Búsqueda justa de hiperparámetros (`src/modulo2_vision/hpo.py`):** tanto `ResNet-18` como `CustomCNN (stem_stride=2)` recibieron exactamente el **mismo presupuesto de búsqueda en dos etapas** (`hpo_seed = 2026`, `20` épocas máx., paciencia `5`, evaluado **únicamente sobre `Val`**, `0` lecturas de `Test`): en la Fase 1 se entrenaron **`8` configuraciones** (`id = 0` por defecto + `7` muestreadas aleatoriamente sobre $\eta \in [10^{-4}, 2\times 10^{-3}]$, $\lambda \in [10^{-5}, 10^{-2}]$, `dropout` $\in \{0.1..0.5\}$, `label_smoothing` $\in \{0, 0.05, 0.10\}$, `batch_size` $\in \{32, 64\}$ y `freeze` / `lr_mult` en `ResNet-18`) con `seed = 42`; en la Fase 2, las **`2` mejores configuraciones** se repitieron con `seed = 43` y `44` para elegir la de mayor promedio de `Val Macro-F1` en 3 semillas (**`12` entrenamientos totales por arquitectura**; tiempo total acumulado `9,170.2 s` [`152.8 min`] en `ResNet-18` y `1,187.0 s` [`19.8 min`] en `CustomCNN`). La **Tabla 2.5** reporta íntegramente las 16 configuraciones probadas: en `ResNet-18` ganó el **Trial #2** (`Val Macro-F1` medio `0.8270` en 3 semillas vs. `0.8193` del Trial #4, demostrando el valor de refinar con múltiples semillas pues en 1 sola semilla ganaba por milésimas el Trial #4), y en `CustomCNN` ganó el **Trial #5** (`Val Macro-F1` medio `0.7412` frente a `0.6274` de los valores por defecto, mejora de **`+11.38 pp`**).

**Tabla 2.5.** *Resultados completos de la búsqueda simétrica de hiperparámetros en validación (`8` ensayos + refinamiento en `3` semillas para el Top-2).*

| Modelo | Trial | `lr` | `weight_decay` | `dropout` | `smooth` | `bs` | `freeze` / `mult` | `Val F1` (`s=42`) | `Val F1` Prom. (`3 sem.`) | Mejor Época (`s=42`) | Tiempo `s=42` (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| `ResNet-18` | 0 *(default)* | `0.000500` | `0.000100` | `0.30` | `0.05` | 32 | `3` / `0.10` | `0.8182` | — | 19 | 258.6 |
| `ResNet-18` | 1 | `0.000171` | `0.000831` | `0.20` | `0.05` | 32 | `1` / `0.10` | `0.7974` | — | 9 | 191.3 |
| **`ResNet-18` ★** | **2** | **`0.001070`** | **`0.005190`** | **`0.20`** | **`0.10`** | **32** | **`3` / `0.10`** | **`0.8297`** | **`0.8270`** | **19** | **258.1** |
| `ResNet-18` | 3 | `0.000244` | `0.007960` | `0.40` | `0.10` | 32 | `1` / `0.10` | `0.8181` | — | 16 | 4,602.8 |
| `ResNet-18` | 4 *(finalista)* | `0.000468` | `0.003000` | `0.40` | `0.05` | 32 | `1` / `0.10` | `0.8308` | `0.8193` | 15 | 275.1 |
| `ResNet-18` | 5 | `0.000230` | `0.000048` | `0.50` | `0.05` | 32 | `1` / `0.05` | `0.7941` | — | 16 | 1,766.9 |
| `ResNet-18` | 6 | `0.000104` | `0.000220` | `0.40` | `0.10` | 32 | `0` / `0.05` | `0.7815` | — | 19 | 908.8 |
| `ResNet-18` | 7 | `0.000594` | `0.000202` | `0.40` | `0.00` | 64 | `0` / `0.30` | `0.8197` | — | 7 | 156.6 |
| `CustomCNN` | 0 *(default)* | `0.000500` | `0.000100` | `0.30` | `0.05` | 32 | — | `0.6274` | — | 2 | 49.9 |
| `CustomCNN` | 1 | `0.000171` | `0.000831` | `0.20` | `0.05` | 32 | — | `0.6852` | — | 15 | 139.1 |
| `CustomCNN` | 2 | `0.000290` | `0.002350` | `0.20` | `0.10` | 64 | — | `0.6735` | — | 5 | 67.4 |
| `CustomCNN` | 3 | `0.000170` | `0.000909` | `0.10` | `0.00` | 32 | — | `0.6779` | — | 7 | 83.3 |
| `CustomCNN` | 4 *(finalista)* | `0.001570` | `0.000808` | `0.50` | `0.05` | 64 | — | `0.7298` | `0.7352` | 9 | 94.0 |
| **`CustomCNN` ★** | **5** | **`0.000468`** | **`0.003000`** | **`0.40`** | **`0.05`** | **32** | **—** | **`0.7310`** | **`0.7412`** | **6** | **76.9** |
| `CustomCNN` | 6 | `0.000230` | `0.000048` | `0.20` | `0.10` | 64 | — | `0.5837` | — | 5 | 67.4 |
| `CustomCNN` | 7 | `0.000364` | `0.000976` | `0.50` | `0.00` | 32 | — | `0.6912` | — | 7 | 83.3 |

*Fuente: Elaboración propia a partir de `reports/metrics/m2_hpo_resnet18.json` y `reports/metrics/m2_hpo_custom_cnn_stem2.json`.*

![Figura 2.7b. Resultados de la búsqueda de hiperparámetros en validación](figures/m2/hpo_resultados.png)
**Figura 2.7b.** *Macro-F1 de validación de las `8` configuraciones evaluadas por modelo (`id = 0` son los valores por defecto; `hpo_seed = 2026`, `20` épocas máx.). Los puntos negros son las `3` corridas (`seed = 42, 43, 44`) de las dos mejores configuraciones de cada modelo, y el borde grueso marca la elegida (`id = 2` en `ResNet-18`, `0.827`; `id = 5` en `CustomCNN`, `0.741`). La búsqueda mejoró poco a `ResNet-18` frente a los valores por defecto (`0.818`) y mucho a `CustomCNN` (`0.627`).* *Fuente: Elaboración propia a partir de `src/modulo2_vision/hpo_figure.py` y `reports/metrics/m2_hpo_*.json` (`reports/figures/m2/hpo_resultados.png`).*

La **Figura 2.8** presenta las curvas de aprendizaje por época (`seed = 42`) de ambos modelos ganadores: en `ResNet-18` se observa nítidamente el salto de `Val Macro-F1` de `~0.50` a `>0.76` exactamente en la época 4 cuando se descongela el *backbone*, convergiendo de forma suave hasta su óptimo en la época 19; en cambio, `CustomCNN (stem_stride=2)` presenta oscilaciones pronunciadas en la NLL de validación (pico de inestabilidad en época 5) alcanzando su mejor validación en la época 6 y activando la parada temprana en la época 11 (`patience = 5`).

![Figura 2.8. Curvas de aprendizaje y parada temprana en el Módulo 2](figures/m2/curvas_aprendizaje.png)
**Figura 2.8.** *Evolución de la pérdida de entrenamiento (con label smoothing y aumentos) y validación (NLL pura) junto con `Macro-F1` de validación por época (`seed = 42`) para `ResNet-18` y `CustomCNN (stem_stride=2)`, marcando las épocas de cuerpo congelado y la mejor época.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/curves.py` (`reports/figures/m2/curvas_aprendizaje.png`).*

Con los hiperparámetros fijados, se entrenaron **30 semillas independientes (`42..71`)** para `ResNet-18` (`238.7 ± 38.4 s`/corrida en GPU RTX 3050 con AMP) y **30 semillas independientes (`42..71`)** para `CustomCNN (stem_stride=2)` (`100.6 ± 33.9 s`/corrida), además de dos experimentos complementarios de **10 semillas (`42..51`)**: aumentar la paciencia de `CustomCNN` a `10` épocas (`custom_cnn_stem2_pac10`, para verificar cuánto de su varianza venía de paradas prematuras) y entrenar `ResNet-18` únicamente sobre la fuente `img_numerado` (`resnet18_solo_img_numerado`, ablación de dominio). La **Tabla 2.6**, la **Figura 2.9** y la **Figura 2.10** consolidan todos los resultados en `Test`.

**Tabla 2.6.** *Comparación integral en el conjunto de prueba (`N = 1,067` imágenes, `52` grupos) de baselines, corridas exploratorias y evaluación en 30 semillas.*

| Familia / Modelo | Semillas | Parámetros Entrenables | `Val Macro-F1` | `Test Accuracy` (media ± std `[peor, mejor]`) | `Test Macro-F1` (media ± std `[peor, mejor]`) | IC 95% `Macro-F1` (Bootstrap `52` grupos) | `Recall` Clases Riesgo (`texting`+`talking`) | `Macro-F1` por Fuente (`img_num` / `otro` / `ts`) |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` Clase mayoritaria (`safe_driving`) | 1 | `0` | `0.0766` | `24.37%` | `0.0784` | — | `0.00%` | — |
| `B1` Solo metadatos (`RF max_depth=6`, sin píxeles) | 1 | `0` *(árboles)* | `0.2023` | `34.21%` | `0.3057` | — | `49.26%` | — |
| `B2` Histograma RGB (`24` bins) + `LR (C=10)` | 1 | `125` | `0.2074` | `24.84%` | `0.2038` | — | `46.36%` | — |
| **`B3` Emb. `ResNet-18` congelada + `LR (C=0.01)`** | 1 | **`2,565`** | **`0.5744`** | **`53.70%`** | **`0.5309`** | — | **`48.80%`** | — |
| `CustomCNN` (`stem_stride=1`, default `s=42`) | 1 | `1,174,501` | `0.5532` | `50.33%` | `0.4819` | — | `73.23%` | `0.475` / — / — |
| `MobileNetV3-Small` (fine-tune default `s=42`) | 1 | `1,522,981` | `0.6334` | `70.57%` | `0.7187` | — | `75.61%` | `0.734` / — / — |
| `EfficientNet-B0` (fine-tune default `s=42`) | 1 | `4,013,953` | `0.6450` | `70.01%` | `0.7060` | — | `79.82%` | `0.725` / — / — |
| **`CustomCNN (stem_stride=2)` — Protocolo 30 sem.** | **30** | **`1,174,501`** | `0.7151 ± 0.0581` | `73.21% ± 7.78%`<br>`[52.67%, 82.85%]` | `0.7181 ± 0.0925`<br>`[0.4302, 0.8216]` | `[0.618, 0.783]` | `88.86% ± 5.77%` | `0.734` / `0.213` / `0.586` |
| **`ResNet-18` (Fine-Tuning) — Ganador 30 sem.** | **30** | **`11,179,077`** | **`0.8315 ± 0.0061`** | **`80.79% ± 2.78%`**<br>**`[74.13%, 85.38%]`** | **`0.8129 ± 0.0265`**<br>**`[0.7521, 0.8555]`** | **`[0.726, 0.901]`** | **`92.55% ± 2.53%`** | **`0.819` / `0.638` / `0.978`** |
| *Sensibilidad:* `CustomCNN (stem2, paciencia=10)` | 10 | `1,174,501` | `0.7472 ± 0.0151` | `77.69% ± 4.72%` | `0.7740 ± 0.0447` | — | `86.56% ± 5.44%` | `0.793` / — / — |
| *Ablación fuente:* `ResNet-18` solo `img_numerado` | 10 | `11,179,077` | `0.8098 ± 0.0109` | `78.74% ± 1.92%` | `0.7871 ± 0.0175` | — | `92.80% ± 2.20%` | `0.823` (en `img_num`) |

*Fuente: Elaboración propia a partir de `reports/metrics/m2_baselines.json`, `reports/metrics/m2_eval_final.json`, `reports/metrics/m2_eval30_*.json`, `reports/metrics/m2_eval_por_fuente.csv` y `reports/metrics/m2_*_single.json`.*

![Figura 2.9. Diagramas de caja sobre 30 semillas independientes en el conjunto de prueba](figures/m2/eval_cajas_semillas.png)
**Figura 2.9.** *Distribución de `Macro-F1` en el conjunto de prueba (`N = 1,067`) a través de las 30 semillas independientes (`42..71`) para `ResNet-18` y `CustomCNN (stem_stride=2)`.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/evaluate.py` (`reports/figures/m2/eval_cajas_semillas.png`).*

![Figura 2.10. Matrices de confusión medias normalizadas por fila sobre 30 semillas](figures/m2/eval_confusion_media.png)
**Figura 2.10.** *Matrices de confusión normalizadas por clase real (promedio de las 30 semillas en `Test`) para `ResNet-18` (izquierda) y `CustomCNN (stem_stride=2)` (derecha).* *Fuente: Elaboración propia a partir de `src/modulo2_vision/evaluate.py` (`reports/figures/m2/eval_confusion_media.png`).*

La comparación estadística formal (`reports/metrics/m2_eval_comparacion.csv`) confirma que **`ResNet-18` supera a `CustomCNN` por `+0.0948` puntos de `Macro-F1`** (`0.8129` vs. `0.7181`; diferencia por bootstrap pareado de grupos `+0.100`, IC 95% `[+0.048, +0.172]` que excluye el cero; prueba U de Mann-Whitney $p = 2.2 \times 10^{-7}$, probabilidad de superioridad del `89.0%`) y **supera en `+28.20 pp` de `Macro-F1` al baseline `B3` con *backbone* congelado** (`0.8129` vs. `0.5309`), reduciendo además $3.5\times$ la desviación estándar entre semillas (`0.0265` vs. `0.0925`). Incluso al doblar la paciencia de `CustomCNN` a 10 épocas (`0.7740`), la brecha en las imágenes complejas fuera de dominio (`otro`: buses y carros en Dhaka) sigue siendo abismal: las características preentrenadas en ImageNet permiten a `ResNet-18` sostener `Macro-F1 = 0.638` en `otro`, mientras la CNN desde cero colapsa a `0.213`.

### 4.7 Desempeño por Clase, Análisis de Aciertos/Errores ($\ge 10$ Casos) e Interpretabilidad Grad-CAM

La **Tabla 2.7** reporta la precisión, sensibilidad (*recall*) con su intervalo de confianza al 95% sobre grupos de conductores y la concentración espacial de Grad-CAM en el recuadro central de la imagen (`25%` central del área; un mapa uniforme daría `0.250`).

**Tabla 2.7.** *Precisión, sensibilidad por clase en `Test` (media de 30 semillas e IC 95% por grupos) y fracción de atención central Grad-CAM.*

| Clase (`Test N = 1,067`) | Soporte `Test` | `B3` (`LR` cong.) Prec. / Rec. | `CustomCNN` Prec. / Rec. (30 sem.) | `ResNet-18` Precisión (30 sem.) | `ResNet-18` Recall (30 sem.) | `ResNet-18` IC 95% Recall (`52` grupos) | Atención Central Grad-CAM `ResNet-18` / `CustomCNN` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0: safe_driving` | 260 | `73.2%` / `31.5%` | `77.7%` / `52.9%` | **`93.58%`** | `53.83%` | `[21.8%, 79.9%]` | `0.664` (`n=141`) / `0.581` |
| `1: texting_phone` | 225 | `58.0%` / `56.4%` | `81.7%` / **`95.9%`** | **`97.82%`** | `93.27%` | `[82.2%, 98.6%]` | `0.605` (`n=224`) / `0.625` |
| `2: talking_phone` | 226 | `66.0%` / `41.2%` | `84.2%` / `81.8%` | **`98.38%`** | **`91.83%`** | `[82.7%, 98.8%]` | **`0.707`** (`n=214`) / `0.711` |
| `3: turning` | 186 | `58.1%` / **`93.0%`** | `81.3%` / `75.3%` | **`91.91%`** | `81.68%` | `[45.7%, 99.6%]` | `0.451` (`n=150`) / `0.475` |
| `4: other_activities` | 170 | `33.0%` / `57.6%` | **`53.1%`** / `60.5%` | `47.48%` | **`89.82%`** | `[83.5%, 94.5%]` | `0.566` (`n=338`) / `0.528` |

*Fuente: Elaboración propia a partir de `reports/metrics/m2_eval_final.json`, `reports/metrics/m2_baselines.json` y `reports/metrics/m2_gradcam_*_centro_por_clase.csv`.*

Las **Figuras 2.11, 2.12 y 2.13** presentan el checkpoint desplegado de `ResNet-18` (`seed = 47`, mejor `Val Macro-F1 = 0.840`, exactitud puntual en prueba `84.3%`) sobre **20 imágenes bien clasificadas** (4 por clase, todas de grupos/conductores distintos) y **17 imágenes mal clasificadas** (todas las disponibles de grupos distintos en prueba), junto con el mapa promedio de calor por clase:

1. **¿En qué regiones se apoya el modelo? (Interpretabilidad Grad-CAM, Figuras 2.11 y 2.13):** el modelo **mira consistentemente al conductor, sus manos y el dispositivo móvil, no a la vegetación ni a los vehículos exteriores por la ventana** (`60.5%–70.7%` de toda la energía Grad-CAM concentrada dentro del `25%` central de la escena en `texting_phone`, `safe_driving` y `talking_phone`). Más aún, el centro geométrico de atención cambia con sentido biomecánico entre clases (**Figura 2.13**): en `talking_phone` el foco rojo se sitúa sobre la cabeza, oreja y antebrazo levantado (`0.707` central); en `texting_phone` desciende hacia el espacio entre el abdomen/regazo y el aro del volante donde se sostiene la pantalla (`0.605`); en `safe_driving` cubre el pecho y los brazos extendidos al volante (`0.664`); y en `turning` se desplaza hacia la parte inferior del aro del volante y la torsión de hombros (`0.451`).
2. **Explicación detallada de los errores observados (Figura 2.12 y Matriz de Confusión Figura 2.10):**
   - *Fuga asimétrica hacia `other_activities` (`110.13 / 260 = 42.4%` de `safe_driving` y `32.5 / 186 = 17.5%` de `turning`):* en la primera fila de la **Figura 2.12** se aprecia que cuando un conductor en `safe_driving` inclina levemente la barbilla, lleva gafas oscuras o conduce un bus de Dhaka con postura erguida distinta a los sedanes (`fila 1, col 4`), la red activa el torso/cuello y asigna probabilidad moderada (`0.37–0.55`) a `other_activities`. Esto ocurre porque en entrenamiento `other_activities` agrupa poses muy diversas (conversar, mirar al lado, dormitar) sin un objeto discriminante único; por el contrario, cuando `ResNet-18` predice `safe_driving`, acierta el **`93.58%`** de las veces.
   - *Errores por cambio de dominio en buses públicos de Dhaka (`fuente otro`):* en las filas 3, 4 y 5 de la **Figura 2.12** aparecen conductores de autobús en Bangladesh con volante horizontal grande a la derecha y luz intensa de cabina abierta (`talking_phone -> other_activities`, `turning -> texting_phone`, `other_activities -> safe_driving`), confirmando que la escasez de fotos de bus en `train` (`6.4%`) debilita la invarianza de punto de vista.
   - *Confusión por oclusión o gesto análogo mano-rostro (`other_activities -> talking_phone`):* en la fila 5 (`col 2` y `col 4` de la **Figura 2.12**), conductores que beben de un vaso o apoyan los dedos cerca de la mejilla/boca son clasificados como `talking_phone` (`0.52` y `0.80`), con Grad-CAM iluminando exactamente la mano junto al rostro: un error semánticamente comprensible en 2D cuando el vaso o la palma ocluyen la oreja.

![Figura 2.11. Diez o más imágenes bien clasificadas con mapas de calor Grad-CAM](figures/m2/gradcam_resnet18_aciertos.png)
**Figura 2.11.** *Veinte imágenes correctamente clasificadas en el conjunto de prueba por `ResNet-18` (4 ejemplos por cada una de las 5 clases, todos pertenecientes a grupos/conductores distintos) con superposición del mapa de atribución espacial Grad-CAM.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/gradcam.py` (`reports/figures/m2/gradcam_resnet18_aciertos.png`).*

![Figura 2.12. Diez o más imágenes mal clasificadas con mapas de calor Grad-CAM](figures/m2/gradcam_resnet18_errores.png)
**Figura 2.12.** *Diecisiete imágenes mal clasificadas en el conjunto de prueba por `ResNet-18` (extraídas de grupos distintos a través de las 5 clases; en `texting_phone` y `turning` existen menos de 4 grupos con error dada su alta sensibilidad) con superposición Grad-CAM para análisis de fallos.* *Fuente: Elaboración propia a partir de `src/modulo2_vision/gradcam.py` (`reports/figures/m2/gradcam_resnet18_errores.png`).*

![Figura 2.13. Atención espacial promedio Grad-CAM por clase predicha](figures/m2/gradcam_resnet18_promedio_por_clase.png)
**Figura 2.13.** *Promedio píxel a píxel de los mapas Grad-CAM en `Test` agrupados según la clase predicha por `ResNet-18`, verificando la localización diferenciada en oreja/cabeza (`talking`), volante/regazo (`texting`) y aro inferior (`turning`).* *Fuente: Elaboración propia a partir de `src/modulo2_vision/gradcam.py` (`reports/figures/m2/gradcam_resnet18_promedio_por_clase.png`).*

### 4.8 Respuestas Cuantitativas a las 3 Preguntas de Negocio del Módulo 2

#### Pregunta 1: Política de Alertas, Agrupación de Clases y Selección de Umbral por cada 1,000 Imágenes
En `src/modulo2_vision/alerts.py` se calibraron las probabilidades con temperatura ajustada exclusivamente en validación (`T` media $= 0.77$ en las 30 semillas; `T = 0.7707` en el checkpoint desplegado `models/m2/resnet18_calibration.json`, confirmando $T < 1$ porque el *label smoothing* $\varepsilon = 0.10$ entrega probabilidades sub-confiadas) y se contrastaron dos agrupaciones operativas:
- **Agrupación A (`A_turning_sin_alerta`, recomendada para alerta sonora inmediata en cabina):** **«con alerta»** $= \{\texttt{texting\_phone}, \texttt{talking\_phone}\}$ (`42.27%` de `Test`) y **«sin alerta»** $= \{\texttt{safe\_driving}, \texttt{turning}, \texttt{other\_activities}\}$ (`57.73%`). *Justificación:* girar el volante (`turning`) es una maniobra legítima y obligatoria de conducción que jamás debe castigarse con alarma; a su vez, `other_activities` tiene precisión de solo `47.5%` porque absorbe el `42.4%` de `safe_driving` (de modo que incluirla dispararía falsas alarmas constantes cuando el conductor maneja seguro; no obstante, en producción real conductas como microsueño deben separarse en un detector dedicado de cierre ocular PERCLOS y no mezclarse con beber agua o acomodarse).
- **Agrupación B (`B_turning_con_alerta`, análisis de sensibilidad):** incluye también `turning` en alerta (`59.70%` de `Test`), demostrando cuantitativamente en la **Tabla 2.8** y la **Figura 2.14** cómo empeora la tasa de falsas alarmas (`29.5%` vs. `6.3%` en $r = 5$).

Evaluando razones de costo relativo $r = C_{\text{FN}} / C_{\text{FP}} \in \{1, 3, 5, 10\}$ (**Tabla 2.8**), adoptamos como **política recomendada el umbral teórico calibrado $\tau^* = \frac{1}{1+5} = 0.167$ ($r = 5$: omitir una distracción real con celular se valora $5\times$ más grave que emitir un aviso preventivo en cabina)** bajo la Agrupación A con `ResNet-18`:
- Frente a decidir ingenuamente con `argmax` (que deja pasar **`29.6` distracciones no detectadas por cada 1,000 imágenes** —un peligroso `7.0%` de omisión— con costo `0.1539`), bajar el umbral calibrado a **$\tau^* = 0.167$** reduce las distracciones no detectadas en **$-88.9\%$** hasta apenas **`3.3` omisiones por cada 1,000 imágenes** (`0.8%` de las distracciones reales), manteniendo las falsas alarmas en **`36.6` por cada 1,000 imágenes** (`6.3%` de las imágenes sin distracción) y reduciendo el costo esperado por imagen en **$-65.3\%$** (`0.0534`, IC 95% `[0.0228, 0.0892]`).
- Además, en video continuo exigiendo persistencia en $K = 3$ cuadros consecutivos (`m2_alertas_persistencia.csv`), bajo independencia condicional (cota optimista ilustrativa) la detección sostenida se mantiene en **`97.6%`** mientras la tasa de falsas alarmas cae del `6.35%` al **`0.03%`**.

**Tabla 2.8.** *Falsas alarmas y distracciones no detectadas (omisiones) por cada 1,000 imágenes en `Test` para distintos umbrales y razones de costo (media de 30 semillas).*

| Modelo | Agrupación | Razón $r = C_{\text{FN}}/C_{\text{FP}}$ | Política / Umbral $\tau$ | % Omisión (FN / Pos) | % Falsa Alarma (FP / Neg) | Falsas Alarmas / `1,000` img | Distracciones No Detectadas / `1,000` img | Costo Medio / img (IC 95% grupos) |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **`ResNet-18`** | **A (`sin turning`)** | `1.0` | `teórico` ($\tau = 0.500$) | `8.2%` | `0.7%` | `4.2` | `34.5` | `0.0386` `[0.0140, 0.0661]` |
| **`ResNet-18`** | **A (`sin turning`)** | `3.0` | `teórico` ($\tau = 0.250$) | `1.7%` | `3.1%` | `18.2` | `7.2` | `0.0396` `[0.0143, 0.0699]` |
| **`ResNet-18`** | **A (`sin turning`)** | **`5.0`** | `argmax` (sin umbral) | `7.0%` | `1.0%` | `5.8` | `29.6` | `0.1539` `[0.0410, 0.2748]` |
| **`ResNet-18` ★** | **A (`sin turning`)** | **`5.0`** | **`teórico` ($\tau^* = 0.167$)** | **`0.8%`** | **`6.3%`** | **`36.6`** | **`3.3`** | **`0.0534` `[0.0228, 0.0892]`** |
| **`ResNet-18`** | **A (`sin turning`)** | `5.0` | `validación` ($\bar{\tau} = 0.130$) | `0.5%` | `11.3%` | `65.4` | `2.0` | `0.0753` `[0.0379, 0.1189]` |
| **`ResNet-18`** | **A (`sin turning`)** | `10.0` | `teórico` ($\tau = 0.091$) | `0.3%` | `17.2%` | `99.0` | `1.2` | `0.1115` `[0.0574, 0.1695]` |
| `ResNet-18` | A (`sin turning`) | `5.0` | `nunca` / `siempre` | `100%` / `0%` | `0%` / `100%` | `0.0` / `577.3` | `422.7` / `0.0` | `2.1134` / `0.5773` |
| `CustomCNN` | A (`sin turning`) | **`5.0`** | `teórico` ($\tau^* = 0.167$) | `0.7%` | `44.7%` | `258.1` | `3.1` | `0.2737` `[0.2177, 0.3450]` |
| `ResNet-18` | B (`con turning`) | **`5.0`** | `teórico` ($\tau^* = 0.167$) | `1.4%` | `29.5%` | `119.1` | `8.1` | `0.1594` `[0.0807, 0.2150]` |

*Fuente: Elaboración propia a partir de `reports/metrics/m2_alertas.csv`.*

![Figura 2.14. Curvas de falsas alarmas frente a distracciones no detectadas por debajo del umbral](figures/m2/alertas_curva.png)
**Figura 2.14.** *Frontera de decisión entre porcentaje de falsas alarmas y porcentaje de distracciones omitidas al variar continuamente el umbral $\tau \in [0, 1]$ para `ResNet-18` y `CustomCNN (stem_stride=2)` bajo las agrupaciones A (izquierda) y B (derecha).* *Fuente: Elaboración propia a partir de `src/modulo2_vision/alerts.py` (`reports/figures/m2/alertas_curva.png`).*

#### Pregunta 2: Hipótesis de Generalización a una Flota Colombiana y Protocolo de Validación Pre-Despliegue
Si estos pesos se instalaran sin adaptación en buses intermunicipales colombianos, formulamos cuatro hipótesis fundamentadas en nuestra evidencia empírica:
1. **Inversión del lado del volante y geometría de cabina pesada:** en Colombia el `100%` de la flota tiene **volante a la izquierda**, pero los buses intermunicipales (`BUS` de 42 sillas y `MICROBUS` de 19 sillas del Módulo 1) poseen volantes de gran diámetro e inclinación casi horizontal, asiento neumático elevado y palanca larga de cambios manuales en piso (frecuente en montaña), muy distintos tanto de los sedanes `img_numerado` como de los buses de volante derecho en Dhaka (`otro`). Ya dentro de nuestro propio `Test`, pasar de `img_numerado` a `otro` redujo el `Macro-F1` de `ResNet-18` de **`0.819` a `0.638` (`-18.1 pp`)**.
2. **Brecha crítica en operación nocturna (RGB diurno vs. NIR monocromático):** el `100%` del dataset de Afridi et al. (2024) fue capturado con luz diurna en color RGB; en rutas nocturnas como `Bogotá ↔ Cali` (`24 h`), una cámara infrarroja NIR entrega imágenes en escala de grises donde los cristales de gafas reflejan los LEDs IR, lo cual degradaría severamente un modelo entrenado solo en RGB diurno.
3. **Vibración, oclusiones y vestimenta local:** chaquetas térmicas gruesas en pasos de páramo (La Línea, Letras, Ipiales), tapabocas, soportes de GPS/planilla en el parabrisas y vibración en pavimento rizado introducirán desenfoque por movimiento y falsos positivos de `talking_phone` / `other_activities`.
- **Protocolo obligatorio de validación antes de producción:** (i) instalar la cámara definitiva (con LED NIR y ángulo fijo en el pilar A derecho o consola central) en **10–15 vehículos piloto** (`BUS` y `MICROBUS`) cubriendo al menos **30 conductores distintos** en turnos diurnos, crepusculares y nocturnos; (ii) etiquetar un conjunto local desglosando explícitamente *somnolencia/microsueño* fuera de `other_activities` e incorporando *uso de celular en soporte fijo*; (iii) particionar **estrictamente por cédula del conductor y placa del vehículo** (`0` conductores compartidos entre ajuste fino, validación y prueba); (iv) aplicar *fine-tuning* ligero, recalibrar $T$ y operar **30 días en modo sombra (*shadow mode*, sin emitir sonido)** midiendo falsas alarmas por hora de conducción real antes de activar alertas audibles.

#### Pregunta 3: Medidas Preventivas Recomendadas más allá de la Alerta Reactiva
Dado que las distracciones telefónicas (`texting_phone` + `talking_phone`) representan el `42.24%` del dataset y que `other_activities` evidencia confusión frecuente con fatiga, bebida y miradas fuera del eje vial, una alarma reactiva es insuficiente si no se ataca la causa raíz dentro del **PESV (Resolución 40595 de 2022; Ministerio de Transporte de Colombia, 2022)**:
1. **Bloqueo automático de pantalla / modo conducción corporativo y manos libres restringido a despacho:** integrar por Bluetooth/MDM bloqueo de mensajería cuando el GPS/tacógrafo registre velocidad $> 5\text{ km/h}$, canalizando cualquier novedad operativa exclusivamente en paradas autorizadas.
2. **Articulación directa con la programación legal del Módulo 1 (prevención de fatiga y somnolencia):** hacer cumplir sin excepciones el relevo a bordo en rutas $> 8\text{ h}$ (Resolución 315 de 2013; Ministerio de Transporte de Colombia, 2013), las pausas activas de `30 min` en puntos seguros y el tope semanal de `42 h` (Ley 2101 de 2021), evitando que la presión horaria incentive comer o beber al volante.
3. **Ergonomía de cabina y auditoría pedagógica no punitiva:** instalar portabebidas al alcance sin soltar la vista de la vía, eliminar planillas físicas en marcha y utilizar los reportes agregados de alertas para *coaching* preventivo de seguridad vial en vez de sanciones automáticas sujetas al error residual del clasificador.

### 4.9 Discusión Crítica y Aprendizajes del Módulo 2

- **¿Qué aportó cada nivel de complejidad neuronal frente al modelo de referencia?** Pasar del baseline lineal sobre características congeladas `B3` (`Macro-F1 = 0.5309`, `2,565` parámetros) a una CNN entrenada desde cero (`CustomCNN stem_stride=2`, `1.17M` parámetros) aportó `+18.72 pp` (`0.7181`), demostrando que adaptar los filtros espaciales al interior del vehículo es necesario para localizar manos y celulares; sin embargo, entrenar desde cero con `5,023` imágenes produjo alta inestabilidad entre semillas (`std = 0.0925`, mínimo `0.4302`) y colapso fuera de la fuente mayoritaria (`0.213` en `otro`). El **ajuste fino de `ResNet-18`** (`11.18M` parámetros) aportó **`+28.20 pp` sobre `B3` y `+9.48 pp` sobre `CustomCNN`** (`0.8129 ± 0.0265`), redujo $3.5\times$ la varianza estocástica y dividió por $5.1\times$ el costo esperado de decisión en cabina (`0.0534` vs. `0.2737` por imagen en $\tau^* = 0.167$), con interpretabilidad espacial verificable vía Grad-CAM.
- **Listado de aprendizajes clave del Módulo 2:**
  1. *Sin auditoría de casi-duplicados la evaluación visual habría sido un espejismo:* con un split aleatorio el `95.9%` de la prueba tendría un gemelo en entrenamiento, inflando artificialmente cualquier red cerca del `99%` sin capacidad real de generalizar a un conductor nuevo.
  2. *Un baseline ciego a píxeles (`B1` metadatos) es una herramienta forense invaluable:* que `B1` obtuviera `34.21%` reveló la mezcla oculta de tres fuentes (`img_numerado`, `otro`, `timestamp`) y justificó estirar a `224×224` sin bordes negros y omitir el volteo horizontal.
  3. *La variabilidad real proviene de los conductores de prueba más que de la semilla:* el intervalo de confianza por bootstrap de los `52` grupos (`[0.726, 0.901]` en `ResNet-18`) es mucho más ancho que la desviación entre las 30 semillas (`± 0.0265`), enseñando que evaluar una sola partición sin bootstrap subestima la incertidumbre de despliegue.
  4. *Entrenar con `label smoothing` exige calibrar la temperatura antes de fijar umbrales de negocio:* ajustar $T = 0.771$ en validación alineó las probabilidades predichas con el umbral teórico de costo $\tau^* = C_{\text{FP}}/(C_{\text{FP}}+C_{\text{FN}})$, reduciendo en `-88.9%` las omisiones peligrosas frente a `argmax`.

---

## 5. Módulo 3: Recomendación de Destinos de Viaje

### 5.1 Caso de Uso, Momento de Recomendación e Información Disponible

Como extensión comercial de valor agregado del Sistema Integrado de Transporte (**RN-T3**), la empresa lanzará una línea de paquetes turísticos internacionales en alianza con operadores mayoristas, iniciando con circuitos receptivos en cinco estados de India (*Uttar Pradesh*, *Goa*, *Rajasthan*, *Kerala* y *Jammu and Kashmir*). El motor de recomendación (`app/pages/3_Recomendador_Viajes.py` sobre `src/modulo3_recsys/predict.py`) opera en dos canales digitales completamente *offline*:
1. **Recomendación interactiva en sesión activa (portal web y aplicación móvil):** al iniciar sesión o completar el registro rápido de preferencias, el sistema despliega un carrusel con **$K = 5$ destinos recomendados** (`default_k: 5` en `config/m3_recsys.yaml`, acorde con el ancho visual estándar sin sobrecarga cognitiva), auditando además el comportamiento técnico en $K \in \{1, 3, 5, 10, 20\}$ para cubrir notificaciones *push* de destino único ($K = 1$) y boletines promocionales por correo ($K = 10, 20$).
2. **Segmentación saliente de campañas comerciales (*outbound marketing*):** dado un destino prioritario con cupos conveniados, el área de mercadeo puntúa la afinidad latente de los prospectos elegibles y dirige el presupuesto promocional hacia los cuantiles superiores de propensión (Top 10% y Top 20%).

En el momento de emitir la recomendación existen dos regímenes estrictamente diferenciados de información:
- **Usuarios existentes con historial (*warm users*, `798` usuarios en `train`):** se dispone de su `UserID` (que indexa su *embedding* colaborativo y su lista de destinos ya visitados en `train`, enmascarados con $-\infty$ para impedir recomendar viajes repetidos) más sus variables declarativas y demográficas (`Gender`, `NumberOfAdults`, `NumberOfChildren`, grupo inferido `TravelGroup` $\in \{\texttt{Solo}, \texttt{Pareja}, \texttt{Familia}\}$ y preferencias temáticas `Preferences`).
- **Usuarios nuevos sin historial (*cold-start users*, `60` usuarios aislados en `cold_start_test` y cualquier cliente recién registrado):** solo se conocen sus preferencias temáticas seleccionadas (`Beach`, `Historical`, `Nature`, `Adventure`, `City`), género y composición del grupo viajero. Gracias al apagado estocástico de identificador durante el entrenamiento (`user_id_dropout = 0.20`; Covington et al., 2016; Yi et al., 2019), la red *Two-Tower* proyecta nativamente a cualquier cliente nuevo fijando `Embedding(UserID) = 0` sin reentrenar.

### 5.2 Auditoría del Dataset Sintético, EDA y Contraste de Hipótesis H1–H3

El conjunto *Travel Recommendation Dataset* publicado por Mehra (2024) en Kaggle consta de cuatro tablas relacionales: `Users` (`999` usuarios con `Name`, `Email`, `Gender`, `Preferences`, `NumberOfAdults`, `NumberOfChildren`), `Destinations` (`1,000` destinos con `Name`, `State`, `Type`, `Popularity`, `BestTimeToVisit`), `UserHistory` (`999` viajes con `ExperienceRating` en escala entera `1..5` y `VisitDate`) y `Reviews` (`999` reseñas con `Rating` en escala entera `1..5` y `ReviewText`). En `src/modulo3_recsys/preprocess.py` se verificó mediante aserciones automáticas que `UserHistory` y `Reviews` poseen **`0` duplicados internos y `0` pares `(UserID, DestinationID)` solapados**, integrándose en una matriz de **`1,998` interacciones únicas** con calificación media `2.9635` en escala `1..5` y densidad consolidada del **`0.2000%`** (`99.8000%` de dispersión), detallada en la **Tabla 3.1**.

**Tabla 3.1.** *Resumen estructural del catálogo turístico, variables disponibles y dispersión de la matriz usuario-destino.*

| Dimensión / Indicador | Valor Exacto | Detalle Estructural Verificado |
| :--- | ---: | :--- |
| Usuarios en catálogo (`Users`) | `999` | `UserID` contiguos `1..999` (`0` valores nulos); escala de ratings entera `1` a `5` |
| Usuarios activos ($\ge 1$ interacción unificada) | `858` (`85.89%`) | `141` usuarios (`14.11%`) tienen `0` interacciones en ambas tablas |
| Destinos en catálogo (`Destinations`) | `1,000` | `DestinationID` contiguos `1..1000` (`0` valores nulos) |
| Destinos visitados ($\ge 1$ interacción unificada) | `866` (`86.60%`) | `134` destinos (`13.40%`) carecen de interacciones registradas |
| Celdas posibles ($|\mathcal{U}| \times |\mathcal{I}|$) | `999,000` | Espacio total usuario $\times$ destino |
| Interacciones aisladas (`UserHistory` / `Reviews`) | `999` / `999` (`0.1000%` c/u) | Dispersión aislada del `99.9000%` (`642` y `624` usuarios activos respectivamente) |
| **Interacciones unificadas / Densidad consolidada** | **`1,998` (`0.2000%`)** | **`0` pares solapados; dispersión del `99.8000%`** |
| Interacciones por usuario ($N = 999$) | `2.0000 ± 1.4078` | Mín `0`, P25 `1.0`, Mediana `2.0`, P75 `3.0`, P90 `4.0`, Máx `7` |
| Interacciones por destino ($M = 1,000$) | `1.9980 ± 1.3993` | Mín `0`, P25 `1.0`, Mediana `2.0`, P75 `3.0`, P90 `4.0`, Máx `7` |
| Grupos de viaje inferidos (`TravelGroup`) | `999` | `Familia`: `661` (`66.17%`), `Solo`: `174` (`17.42%`), `Pareja`: `164` (`16.42%`) |
| `InBestTime` en `UserHistory` ($N = 999$) | `729` `True` / `270` `False` | `999` `NA` en `Reviews` por ausencia de columna `VisitDate` |

*Fuente: Elaboración propia a partir de `reports/m3_preprocess_summary.json` y `reports/metrics/m3_eda_summary.json`.*

**Diagnóstico cuantitativo de naturaleza sintética e implicaciones:** la auditoría programática ejecutada en `src/modulo3_recsys/eda.py` demostró de forma concluyente que el dataset de Mehra (2024) es **sintético y determinista por aritmética modular**, como documenta la **Tabla 3.2**: los `1,000` `DestinationID` son exactamente **5 plantillas base clonadas `200` veces cada una** según `DestinationID % 5`, variando únicamente `Popularity` como ruido uniforme en $[7.5045, 9.4998]$; además, solo existen `3` combinaciones de `Preferences` (`UserID % 3`), `20` nombres/correos reciclados, `3` fechas discretas en `UserHistory` y `3` frases textuales en `Reviews`. Como ilustra la **Figura 3.1**, los grados por usuario y por destino siguen una ley homogénea $\text{Poisson}(\lambda \approx 2.00)$ sin cola larga real de Pareto (el Top 20% de destinos acumula solo el `40.6%` de las visitas). Esto impone una **cota entrópica física estricta** sobre métricas de ID exacto: acertar al azar entre $\sim 999$ destinos no vistos rinde $\text{Recall@5} \approx 5/999 = 0.0050$ (`0.50%`), e incluso un oráculo perfecto que conociera la categoría verdadera pero no cuál de sus `200` clones idénticos fue muestreado alcanzaría como máximo $\text{Recall@5} \approx 5/200 = 0.0250$ (`2.50%`).

**Tabla 3.2.** *Auditoría cuantitativa de patrones deterministas y clonación modular del catálogo sintético.*

| Artefacto Sintético Auditado | Regla / Subconjunto | Conteo Exacto | Evidencia Cuantitativa en `m3_eda_summary.json` |
| :--- | :--- | ---: | :--- |
| Plantilla `DestinationID % 5 == 0` | `Leh Ladakh` (*Jammu and Kashmir*) | `200` clones | `Type = Adventure`, `BestTime = Apr-Jun`, `Pop` $\in [7.5282, 9.4813]$ ($\mu = 8.5041$) |
| Plantilla `DestinationID % 5 == 1` | `Taj Mahal` (*Uttar Pradesh*) | `200` clones | `Type = Historical`, `BestTime = Nov-Feb`, `Pop` $\in [7.5099, 9.4839]$ ($\mu = 8.5495$) |
| Plantilla `DestinationID % 5 == 2` | `Goa Beaches` (*Goa*) | `200` clones | `Type = Beach`, `BestTime = Nov-Mar`, `Pop` $\in [7.5045, 9.4998]$ ($\mu = 8.4952$) |
| Plantilla `DestinationID % 5 == 3` | `Jaipur City` (*Rajasthan*) | `200` clones | `Type = City`, `BestTime = Oct-Mar`, `Pop` $\in [7.5114, 9.4969]$ ($\mu = 8.5303$) |
| Plantilla `DestinationID % 5 == 4` | `Kerala Backwaters` (*Kerala*) | `200` clones | `Type = Nature`, `BestTime = Sep-Mar`, `Pop` $\in [7.5267, 9.4901]$ ($\mu = 8.4905$) |
| Combinaciones de `Preferences` | Ciclo módulo 3 (`UserID % 3`) | `3` únicas | `"Beaches, Historical"` (`333`), `"City, Historical"` (`333`), `"Nature, Adventure"` (`333`) |
| Identidades, fechas y textos | `Name`/`Email`, `VisitDate`, `ReviewText` | `20` / `3` / `3` únicos | `2024-01-01`, `2024-02-15`, `2024-03-20` (`333` c/u); `3` reseñas repetidas `333` veces |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_eda_summary.json`.*

![Figura 3.1. Distribución de interacciones por usuario y por destino frente a referencia Poisson](figures/m3/fig_m3_01_cola_larga.png)
**Figura 3.1.** *Distribución empírica de interacciones por usuario (Panel A) y por destino (Panel B) frente a la curva teórica $\text{Poisson}(\lambda = 2.00)$, estratos de partición por actividad (Panel C) y curva de concentración acumulada del catálogo (Panel D).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/eda.py` (`reports/figures/m3/fig_m3_01_cola_larga.png`).*

Asimismo, los contrastes formales ($\alpha = 0.05$) reportados en la **Tabla 3.3** refutaron las tres hipótesis intuitivas de negocio turístico —independencia entre tipo de grupo y categoría visitada (**H1a:** $p = 0.0843$), ausencia de mejora en el rating al viajar en mejor temporada (**H2:** $p = 0.3162$) e invariancia de categorías al viajar con niños (**H3:** $p = 0.1895$)—, detectando únicamente una alineación débil pero real de **`+2.34 pp`** sobre el azar entre `Preferences` declaradas y `Type` visitado (`42.34%` vs. `40.00%`, $p = 0.0337$).

**Tabla 3.3.** *Contraste estadístico de hipótesis de dominio (H1–H3) y chequeos estructurales de señal en el Módulo 3.*

| Hipótesis / Chequeo | Prueba Estadística | Estadístico | Grados de Libertad | Valor-$p$ | Tamaño de Efecto / Métrica Clave | Veredicto Estadístico ($\alpha = 0.05$) |
| :--- | :--- | ---: | :---: | :---: | :--- | :--- |
| **H1a:** `TravelGroup` vs. `Type` | $\chi^2$ de Pearson | $\chi^2 = 13.9041$ | $\text{gl} = 8$ | `0.0843` | $V\text{ de Cramér} = 0.0590$ (`train+val`: $p = 0.8607$) | **Refutada** (grupo independiente de categoría). |
| **H1b:** `TravelGroup` vs. `Rating` | ANOVA / Kruskal-Wallis | $F = 4.8472$ | $\text{gl} = (2, 1995)$ | `0.0079` | $\eta^2 = 0.0048$ (`Pareja 3.09`, `Familia 2.98`, `Solo 2.76`) | Efecto práctico despreciable (`<0.5%` varianza). |
| **H2:** `InBestTime` vs. `ExperienceRating` | $t$ de Student / Mann-Whitney | $t = -1.0028$ | $\text{gl} = 997$ | `0.3162` | `True`: $2.8779 \pm 1.3809$ vs. `False`: $2.9778 \pm 1.4427$ | **Refutada** (mejor época no sube el rating). |
| **H3:** `HasChildren` vs. `Type` | $\chi^2$ de Pearson | $\chi^2 = 6.1314$ | $\text{gl} = 4$ | `0.1895` | $V = 0.0554$; proporciones uniformes `[17.57%, 22.40%]` | **Refutada** (viajar con niños no cambia categorías). |
| **Extra 1:** `Preferences` vs. `Type` visitado | Exacta binomial vs. `40%` | $846 / 1{,}998$ | Exacta | `0.0337` | Observado **`42.34%`** vs. `40.00%` azar (`+2.34 pp`) | Señal temática **positiva pero débil**. |
| **Extra 2:** `Popularity` vs. visitas / rating | Correlación de Pearson | $r = -0.0033$ / $0.0331$ | $\text{gl} = 998$ / $1996$ | `0.9171` / `0.1395` | $r^2 < 0.002$ en ambos cruces | **Sin correlación** con volumen ni con rating individual. |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_eda_summary.json`.*

### 5.3 Partición Estratificada sin Fuga y Estudio de Ablación de Unificación

Dado que `Reviews` (`50%` de los datos) carece de `VisitDate` y `UserHistory` solo contiene 3 fechas discretas sin orden real, un corte temporal es inviable. Por ello, `src/modulo3_recsys/preprocess.py` implementó una **partición estratificada por usuario libre de fuga (`user_stratified_leave_out`, `seed = 42`)**, resumida en la **Tabla 3.4**: de los `252` usuarios con `1` interacción, `60` se aíslan íntegramente en `cold_start_test` (`0` apariciones en `train/val/test`) y `192` van a `train`; de los `280` usuarios con `2` interacciones, `1` va a `train` y `1` a `test`; y de los `326` usuarios con $\ge 3$ interacciones, se retiene `1` para `test`, `1` para `val` y el resto (`534`) ingresa a `train`.

**Tabla 3.4.** *Distribución exacta de las cuatro particiones libres de fuga en `data/processed/m3/` (`seed = 42`).*

| Subconjunto (`Parquet`) | Interacciones | % del Total | Usuarios Únicos | Destinos Únicos | `UserHistory` / `Reviews` | Rating Medio | Garantía Anti-Fuga Verificada (`tests/test_m3.py`) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| `train.parquet` | **`1,006`** | `50.35%` | `798` | `624` | `504` / `502` | `2.9950` | Base exclusiva de ajuste de pesos, conteos y *embeddings* |
| `val.parquet` | **`326`** | `16.32%` | `326` | `284` | `155` / `171` | `2.9018` | `100%` de usuarios en `train`; usado solo para *early stopping* y HPO |
| `test.parquet` (*warm*) | **`606`** | `30.33%` | `606` (`475` `train=1`; `131` `train>=2`) | `450` | `313` / `293` | `2.9538` | `100%` de usuarios en `train`; `0` pares compartidos con `train`/`val` |
| `cold_start_test.parquet` | **`60`** | `3.00%` | `60` | `58` | `27` / `33` | `2.8833` | **`0` apariciones de sus `60` `UserID` en `train`, `val` y `test`** |
| **Total (`interactions_all`)** | **`1,998`** | **`100.00%`** | **`858`** (+`141` con `0` int.) | **`866`** (+`134` con `0` int.) | **`999` / `999`** | **`2.9635`** | Unión disjunta exacta de los 4 splits (`0.1737 MB` en disco) |

*Fuente: Elaboración propia a partir de `reports/m3_preprocess_summary.json`.*

Para justificar empíricamente la fusión de ambas tablas, `src/modulo3_recsys/ablation_unification.py` entrenó y evaluó sobre **30 semillas (`42..71`)** tres escenarios (`Solo UserHistory`, `Solo Reviews` y `Unificado`), cuyos resultados se detallan en la **Tabla 3.5** y la **Figura 3.2**: sin unificar (densidad `0.10%`), `val` colapsa un `-76.1%` (`326` $\to$ `78/79` usuarios), los usuarios de `test` con $\ge 2$ interacciones en `train` caen un `-86.3%` (`131` $\to$ `18/21`) y la parada temprana frena prematuramente a `Two-Tower` (`Coverage@5` de apenas `3.60%–4.62%`). Con la matriz unificada (`0.20%`), `Two-Tower` alcanza el mayor `NDCG@5` (`0.0034 ± 0.0019`, `+52.4%` vs. `Solo UserHistory`), reduce su coeficiente de variación del `100.3%` al `56.5%` y multiplica por $>3.4\times$ su cobertura de catálogo (`15.75%`).

**Tabla 3.5.** *Estudio de ablación sobre la unificación de `UserHistory` y `Reviews` en `test` ($K = 5$, 30 semillas `42..71`).*

| Escenario | Densidad | `train` (filas / u.) | `val` (u.) | `test` (u. / `train>=2`) | Modelo | `Precision@5` | `Recall@5` | `NDCG@5` | `Coverage@5` | `Gini@5` |
| :--- | :---: | :---: | ---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Solo UserHistory` | `0.10%` | `603 / 582` | `78` | `258 / 18` | Popularidad | `0.0008 ± 0.0000` | `0.0039 ± 0.0000` | `0.0039 ± 0.0000` | `0.0060 ± 0.0000` | `0.9960 ± 0.0000` |
| `Solo UserHistory` | `0.10%` | `603 / 582` | `78` | `258 / 18` | MF (PyTorch) | `0.0009 ± 0.0008` | `0.0047 ± 0.0042` | `0.0028 ± 0.0028` | `0.4352 ± 0.1488` | `0.7427 ± 0.1191` |
| `Solo UserHistory` | `0.10%` | `603 / 582` | `78` | `258 / 18` | Two-Tower | `0.0007 ± 0.0006` | `0.0035 ± 0.0031` | `0.0022 ± 0.0022` | `0.0360 ± 0.0155` | `0.9883 ± 0.0052` |
| `Solo Reviews` | `0.10%` | `591 / 564` | `79` | `269 / 21` | Popularidad | `0.0015 ± 0.0000` | `0.0074 ± 0.0000` | `0.0056 ± 0.0000` | `0.0060 ± 0.0000` | `0.9960 ± 0.0000` |
| `Solo Reviews` | `0.10%` | `591 / 564` | `79` | `269 / 21` | MF (PyTorch) | `0.0010 ± 0.0007` | `0.0050 ± 0.0036` | `0.0028 ± 0.0023` | `0.4391 ± 0.1528` | `0.7406 ± 0.1214` |
| `Solo Reviews` | `0.10%` | `591 / 564` | `79` | `269 / 21` | Two-Tower | `0.0010 ± 0.0008` | `0.0051 ± 0.0041` | `0.0030 ± 0.0027` | `0.0462 ± 0.0275` | `0.9831 ± 0.0128` |
| **`Unificado` (`1,998`)** | **`0.20%`** | **`1,006 / 798`** | **`326`** | **`606 / 131`** | Popularidad | `0.0003 ± 0.0000` | `0.0017 ± 0.0000` | `0.0010 ± 0.0000` | `0.0070 ± 0.0000` | `0.9960 ± 0.0000` |
| **`Unificado` (`1,998`)** | **`0.20%`** | **`1,006 / 798`** | **`326`** | **`606 / 131`** | MF (PyTorch) | `0.0009 ± 0.0005` | `0.0046 ± 0.0024` | `0.0027 ± 0.0016` | **`0.4834 ± 0.2301`** | **`0.7618 ± 0.1587`** |
| **`Unificado` (`1,998`)** | **`0.20%`** | **`1,006 / 798`** | **`326`** | **`606 / 131`** | **Two-Tower** | **`0.0011 ± 0.0006`** | **`0.0053 ± 0.0029`** | **`0.0034 ± 0.0019`** | `0.1575 ± 0.1212` | `0.9326 ± 0.0639` |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_ablation_unification.csv` y `reports/metrics/m3_ablation_unification.json`.*

![Figura 3.2. Estudio de ablación sobre la unificación de UserHistory y Reviews](figures/m3/fig_m3_08_ablacion_unificacion.png)
**Figura 3.2.** *Comparación en 30 semillas de `NDCG@5` (Panel A) e impacto sobre el tamaño muestral de validación/prueba y cobertura de catálogo `Coverage@5` (Panel B) entre las tablas aisladas y la matriz unificada.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/ablation_unification.py` (`reports/figures/m3/fig_m3_08_ablacion_unificacion.png`).*

### 5.4 Fundamentación Matemática Propia del Módulo 3

#### 5.4.1 Factorización de Matrices (MF) y Arquitectura Neuronal Híbrida Two-Tower
Sea $|\mathcal{U}| = 999$ y $|\mathcal{I}| = 1{,}000$. Siguiendo a Koren et al. (2009), el baseline colaborativo **`MatrixFactorization`** (`src/modulo3_recsys/baselines.py`) modela el *logit* $\hat{z}^{\text{MF}}_{u,i}$ mediante sesgos explícitos y factores latentes $\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^d$, aplicando una máscara binaria $m_u = \mathbb{I}[\text{count}_{\text{train}}(u) > 0]$ que anula determinísticamente parámetros no entrenados en usuarios *cold-start*:

$$\hat{z}^{\text{MF}}_{u,i} = \mu + m_u b_u + b_i + \big(\text{Dropout}(m_u \mathbf{p}_u)\big)^\top \text{Dropout}(\mathbf{q}_i)$$

Por su parte, nuestra red híbrida **`TwoTowerModel`** (`src/modulo3_recsys/models.py`; Covington et al., 2016; He et al., 2017; Yi et al., 2019) fusiona señales colaborativas y variables de contenido proyectando usuarios y destinos a un espacio métrico común $\mathbb{R}^d$ ($d = 64$ seleccionado en validación):
- **Torre de Usuario:** concatena el *embedding* $\tilde{\mathbf{u}}_u = \xi_u m_u \mathbf{u}_u \in \mathbb{R}^d$ (con $\xi_u \sim \text{Bernoulli}(1 - p_{\text{id}}), p_{\text{id}} = 0.20$ en entrenamiento y $\tilde{\mathbf{u}}_u = \mathbf{0}_d$ en *Cold-Start*) con las `12` variables de contenido $\mathbf{x}_u \in \mathbb{R}^{12}$ (`5` *multi-hot* de `Preferences`, `3` *one-hot* de `TravelGroup`, `2` *one-hot* de `Gender`, `adults_norm`, `children_norm`):
  $$\mathbf{h}_u = \text{Dropout}_{p}\!\Big(\text{ReLU}\big(\mathbf{W}_{u,1}[\tilde{\mathbf{u}}_u;\, \mathbf{x}_u] + \mathbf{b}_{u,1}\big)\Big), \qquad \mathbf{e}_u = \mathbf{W}_{u,2}\mathbf{h}_u + \mathbf{b}_{u,2} \in \mathbb{R}^d$$
- **Torre de Destino y afinidad por producto interno:** concatena el *embedding* $\mathbf{v}_i \in \mathbb{R}^d$ con las `16` variables del destino $\mathbf{z}_i \in \mathbb{R}^{16}$ (`5` `Type`, `5` `State`, `5` `BestTimeToVisit`, `1` `PopularityNorm` *z-score*):
  $$\mathbf{h}_i = \text{Dropout}_{p}\!\Big(\text{ReLU}\big(\mathbf{W}_{i,1}[\mathbf{v}_i;\, \mathbf{z}_i] + \mathbf{b}_{i,1}\big)\Big), \qquad \mathbf{e}_i = \mathbf{W}_{i,2}\mathbf{h}_i + \mathbf{b}_{i,2} \in \mathbb{R}^d, \qquad \hat{z}^{\text{TT}}_{u,i} = \mathbf{e}_u^\top \mathbf{e}_i$$

La **Tabla 3.6** y la **Figura 3.3** presentan la especificación exacta de capas, dimensiones, activaciones y parámetros entrenables (`146,368` en `Two-Tower` vs. `129,936` en `MF`).

**Tabla 3.6.** *Especificación arquitectónica capa por capa y conteo de parámetros entrenables (`d = 64, hidden_dim = 64`).*

| Modelo / Bloque | Capa / Operación | Dimensión Entrada $\to$ Salida | Función de Activación / Regularización | Parámetros Entrenables |
| :--- | :--- | :---: | :--- | ---: |
| **MF (PyTorch)** | `global_bias` ($\mu$) + `user_bias` ($b_u$) + `item_bias` ($b_i$) | $1 + 999 + 1{,}000 \to 1$ | Inicialización $\mu = -\ln 4$; máscara $m_u$ | `2,000` |
| **MF (PyTorch)** | `user_factors` ($\mathbf{P}$) + `item_factors` ($\mathbf{Q}$) | $999 \times 64$ y $1{,}000 \times 64$ | `Dropout(0.30)` + `AdamW(wd=1e-3)` | `127,936` |
| **Subtotal MF** | $\hat{z}_{u,i} = \mu + m_u b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$ | Pares $(u, i) \to \mathbb{R}$ | — | **`129,936`** |
| **Two-Tower (Usuario)** | `user_embedding` + `Linear_u1` + `Linear_u2` | $999 \to 64$; $(64+12)=76 \to 64 \to 64$ | `id_drop=0.20`, `ReLU`, `Dropout(0.20)`, lineal | `73,024` (`63,936+4,928+4,160`) |
| **Two-Tower (Destino)** | `item_embedding` + `Linear_i1` + `Linear_i2` | $1{,}000 \to 64$; $(64+16)=80 \to 64 \to 64$ | `ReLU`, `Dropout(0.20)`, lineal | `73,344` (`64,000+5,184+4,160`) |
| **Subtotal Two-Tower** | Producto punto $\mathbf{e}_u^\top \mathbf{e}_i$ | $(\mathbb{R}^{64}, \mathbb{R}^{64}) \to \mathbb{R}$ | `BCEWithLogitsLoss` + `AdamW(lr=1e-3, wd=5e-4)` | **`146,368`** |

*Fuente: Elaboración propia a partir de `src/modulo3_recsys/models.py`, `src/modulo3_recsys/baselines.py` y `models/m3/best_hparams.json`.*

![Figura 3.3. Diagrama de arquitectura neuronal Two-Tower frente a Factorización de Matrices](figures/m3/fig_m3_00_arquitectura.png)
**Figura 3.3.** *Diagrama de bloques de la red ganadora `TwoTowerModel` (`146,368` parámetros entrenables) frente al modelo colaborativo `MatrixFactorization` (`129,936` parámetros), especificando entradas, activaciones y parámetros por capa.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/evaluate.py` (`reports/figures/m3/fig_m3_00_arquitectura.png`).*

#### 5.4.2 Derivación de la Entropía Cruzada Binaria con Muestreo Negativo y Métricas Top-$K$
En cada época $e$, por cada interacción positiva observada $(u, i^+) \in \mathcal{D}^+_{\text{train}}$ ($|\mathcal{D}^+_{\text{train}}| = 1{,}006$) se muestrean uniformemente $K_{\text{neg}} = 4$ destinos no visitados $i^- \sim \text{Uniforme}(\mathcal{I} \setminus S_u^{\text{train}})$, formando $N_e = (1 + K_{\text{neg}})|\mathcal{D}^+_{\text{train}}| = 5{,}030$ tripletas $(u, i, y_{u,i})$ con $y_{u,i} \in \{0, 1\}$. Modelando observaciones condicionalmente independientes $Y_{u,i} \mid \Theta \sim \text{Bernoulli}\big(\sigma(\hat{z}_{u,i})\big)$ (He et al., 2017), la verosimilitud es $L(\Theta \mid \mathcal{D}_e) = \prod_{(u,i,y) \in \mathcal{D}_e} \sigma(\hat{z}_{u,i})^y \big(1 - \sigma(\hat{z}_{u,i})\big)^{1-y}$, cuyo logaritmo negativo medio conduce a la formulación numéricamente estable de **`BCEWithLogitsLoss`**:

$$\mathcal{L}_{\text{BCE}}(\Theta) = -\frac{1}{N_e}\sum_{(u,i,y)\in\mathcal{D}_e}\Big[y\ln\sigma(\hat{z}_{u,i}) + (1-y)\ln\big(1-\sigma(\hat{z}_{u,i})\big)\Big] = \frac{1}{N_e}\sum_{(u,i,y)\in\mathcal{D}_e}\Big[\max(\hat{z}_{u,i}, 0) - y\hat{z}_{u,i} + \ln\!\big(1 + e^{-|\hat{z}_{u,i}|}\big)\Big]$$

En evaluación, tras enmascarar los destinos vistos en entrenamiento ($\tilde{s}_{u,i} = -\infty$ si $i \in S_u^{\text{train}}$), sea $R_{u,K} = [i_{u,1}, \dots, i_{u,K}]$ el Top-$K$ ordenado y $G_u$ el conjunto retenido de verdad-terreno ($|G_u| = 1$). Las métricas de precisión, exhaustividad, ganancia acumulada descontada normalizada ($\text{NDCG@}K$; Järvelin & Kekäläinen, 2002), cobertura de catálogo ($M = 1{,}000$) e índice de concentración de Gini sobre frecuencias ordenadas $c_{(1)} \le \dots \le c_{(M)}$ se definen como:

$$\text{Precision@}K = \frac{1}{|\mathcal{U}_{\text{eval}}|}\sum_{u \in \mathcal{U}_{\text{eval}}} \frac{|R_{u,K} \cap G_u|}{K}, \qquad \text{Recall@}K = \frac{1}{|\mathcal{U}_{\text{eval}}|}\sum_{u \in \mathcal{U}_{\text{eval}}} \frac{|R_{u,K} \cap G_u|}{|G_u|}$$

$$\text{DCG@}K(u) = \sum_{r=1}^{K} \frac{\mathbb{I}[i_{u,r} \in G_u]}{\log_2(r + 1)}, \qquad \text{IDCG@}K(u) = \sum_{r=1}^{\min(K, |G_u|)} \frac{1}{\log_2(r + 1)}, \qquad \text{NDCG@}K = \frac{1}{|\mathcal{U}_{\text{eval}}|}\sum_{u \in \mathcal{U}_{\text{eval}}} \frac{\text{DCG@}K(u)}{\text{IDCG@}K(u)}$$

$$\text{Coverage@}K = \frac{\left|\bigcup_{u \in \mathcal{U}_{\text{eval}}} R_{u,K}\right|}{M}, \qquad \text{Gini@}K = \frac{\sum_{j=1}^{M} (2j - M - 1)\,c_{(j)}}{(M - 1)\sum_{j=1}^{M} c_{(j)}}$$

### 5.5 Regla de Comparación Justa, Evaluación en 30 Semillas, Macro-Destino y Embeddings 2D

Bajo condiciones estrictamente equivalentes (`--mode hpo` en `src/modulo3_recsys/train.py`, tiempo total **`109.56 s`** en CPU: `37.97 s` en `MF` y `69.47 s` en `Two-Tower`; en modo `--mode demo` el flujo completo tarda **`2.52 s`**), se entrenaron **12 configuraciones de `MF` y 12 configuraciones de `Two-Tower`** seleccionando únicamente por `Val NDCG@5` ($N = 326$). La **Tabla 3.7** y la **Figura 3.4** resumen la búsqueda, donde ganan `MF` Config #11 (`d=64, drop=0.30, lr=0.001, wd=1e-3, neg=4`, `Val NDCG@5 = 0.0093`) y `Two-Tower` Config #9 (`d=64, h=64, drop=0.20, id_drop=0.20, lr=0.001, wd=5e-4, neg=4`, `Val NDCG@5 = 0.0141`). La **Figura 3.5** muestra las curvas de aprendizaje y el instante exacto de parada temprana (`época 23` en `MF` y `época 22` en `Two-Tower`), evidenciando que en matrices dispersas al `99.8%` el ranking `Val NDCG@5` continúa mejorando aunque la escala logística de `Val BCE` crezca tras las primeras épocas.

**Tabla 3.7.** *Resumen de configuraciones representativas y ganadoras del HPO simétrico (`12` configs/modelo en `val`, `seed = 42`).*

| Modelo | Cfg # | `emb_dim` | `hidden` | `dropout` (`id_drop`) | `lr` | `wd` | `neg` | Parámetros | Mejor Época / Total | Tiempo (s) | `Val NDCG@5` | `Val NDCG@20` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `MF` | 1 / 6 / 9 | 8 / 32 / 64 | — | `0.00` / `0.10` / `0.10` | `5e-3`..`2e-3` | `1e-4`..`5e-4` | 4 | `17,992`..`129,936` | `9` / `1` / `1` | `4.03`..`3.16` | `0.0057` / `0.0077` / `0.0077` | `0.0089`..`0.0139` |
| **`MF` ★** | **11** *(de 12)* | **64** | **—** | **`0.30` (—)** | **`0.0010`** | **`1e-3`** | **4** | **`129,936`** | **`1 / 10`** | **`3.35`** | **`0.0093`** | **`0.0140`** |
| `Two-Tower` | 4 / 5 / 8 | 32 / 32 / 32 | 64 / 64 / 128 | `0.15` / `0.20` / `0.30` | `2e-3` | `1e-4`..`1e-3` | 4 / 4 / 8 | `74,144`..`84,256` | `24` / `10` / `16` | `7.77`..`11.75` | `0.0107` / `0.0081` / `0.0125` | `0.0141`..`0.0142` |
| **`Two-Tower` ★** | **9** *(de 12)* | **64** | **64** | **`0.20` (`0.20`)** | **`0.0010`** | **`5e-4`** | **4** | **`146,368`** | **`22 / 31`** | **`9.13`** | **`0.0141`** | **`0.0179`** |

*(El detalle individual de las 24 corridas se conserva en `reports/metrics/m3_hpo_results.json`; `Popularidad` en `Val`: `NDCG@5 = 0.0019`).*  
*Fuente: Elaboración propia a partir de `reports/metrics/m3_hpo_results.json`.*

![Figura 3.4. Búsqueda justa de hiperparámetros en validación (12 configuraciones por modelo)](figures/m3/fig_m3_02_hpo.png)
**Figura 3.4.** *Desempeño `Val NDCG@5` de las 12 configuraciones evaluadas para `MF` (izquierda) y las 12 configuradas para `Two-Tower` (derecha) frente al baseline de `Popularidad`.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/train.py` (`reports/figures/m3/fig_m3_02_hpo.png`).*

![Figura 3.5. Curvas de aprendizaje y parada temprana en el Módulo 3](figures/m3/fig_m3_03_learning_curves.png)
**Figura 3.5.** *Evolución por época de la pérdida `BCEWithLogits` (izquierda) y de `NDCG@5` en validación con marcador vertical de parada temprana (derecha) para `MF` y `Two-Tower`.* *Fuente: Elaboración propia a partir de `reports/metrics/m3_mf_history.json` y `reports/metrics/m3_two_tower_history.json` (`reports/figures/m3/fig_m3_03_learning_curves.png`).*

Al entrenar **30 semillas independientes (`42..71`)** en `--mode eval30` (`310.38 s` totales en CPU), la **Tabla 3.8** y la **Figura 3.6** confirman que `Two-Tower` supera en media a `Popularidad` en **`+222.8%` en `NDCG@5`** (`0.0034` vs. `0.0010`) y a `MF` en **`+26.2%`** (`0.0034` vs. `0.0027`), dominando además toda la curva de métricas para $K \in \{3, 5, 10, 20\}$ (**Figura 3.7**) y duplicando su efectividad cuando el usuario pasa de `train == 1` (`0.0027`) a `train >= 2` (`0.0056`, `+106.4%`; **Tabla 3.9**).

**Tabla 3.8.** *Evaluación estadística sobre 30 semillas independientes (`42..71`) en `Test` ($N = 606, K = 5$).*

| Modelo | Parámetros | Tiempo / semilla (s) | `Precision@5` (`[peor, mejor]`) | `Recall@5` (`[peor, mejor]`) | `NDCG@5` (`[peor, mejor]`) | `Coverage@5` (`[peor, mejor]`) | `Gini@5` (`[mejor, peor]`) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Popularidad** *(determinista)* | `0` | `< 0.01` | `0.0003` | `0.0017` | `0.0010` | `0.0070` (`7/1000`) | `0.9960` |
| **MF (PyTorch, 30 semillas)** | `129,936` | `3.40 ± 1.47` | `0.0009 ± 0.0005`<br>`[0.0000, 0.0020]` | `0.0046 ± 0.0023`<br>`[0.0000, 0.0099]` | `0.0027 ± 0.0016`<br>`[0.0000, 0.0073]` | **`0.4834 ± 0.2301`**<br>`[0.2210, 0.7870]` | **`0.7618 ± 0.1587`**<br>`[0.5385, 0.9303]` |
| **Two-Tower (30 semillas)** | `146,368` | `6.29 ± 3.14` | **`0.0011 ± 0.0006`**<br>**`[0.0000, 0.0026]`** | **`0.0053 ± 0.0029`**<br>**`[0.0000, 0.0132]`** | **`0.0034 ± 0.0019`**<br>**`[0.0000, 0.0081]`** | `0.1575 ± 0.1212`<br>`[0.0350, 0.4340]` | `0.9326 ± 0.0639`<br>`[0.7724, 0.9907]` |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_eval30.json` y `reports/metrics/m3_eval30.csv`.*

![Figura 3.6. Variabilidad estadística sobre 30 semillas independientes en el Módulo 3](figures/m3/fig_m3_04_comparacion_30_semillas.png)
**Figura 3.6.** *Diagramas de caja y puntos individuales de las 30 semillas independientes en `Test` ($K = 5$) para `MF` y `Two-Tower` frente a la línea base de `Popularidad`.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/evaluate.py` (`reports/figures/m3/fig_m3_04_comparacion_30_semillas.png`).*

![Figura 3.7. Precision@K, Recall@K y NDCG@K en función de K](figures/m3/fig_m3_05_metricas_vs_k.png)
**Figura 3.7.** *Curvas comparativas de `Precision@K`, `Recall@K` y `NDCG@K` para $K \in \{1, 3, 5, 10, 20\}$ en `Test` ($N = 606$) usando los checkpoints seleccionados en validación.* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/business_campaign.py` (`reports/figures/m3/fig_m3_05_metricas_vs_k.png`).*

**Tabla 3.9.** *Métricas por corte $K$ y evaluación estratificada obligatoria por historial en `train` (`train == 1` vs. `train >= 2`).*

| Ámbito / Estrato | Modelo | $K$ | `Precision@K` | `Recall@K` | `NDCG@K` (ckpt `val`) | `NDCG@5` (`30` semillas) | `Coverage@K` | `Gini@K` |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `Test` Global ($N=606$) | Popularidad | 1 / 3 / **5** / 10 / 20 | `0.0000` / `0.0006` / **`0.0003`** / `0.0007` / `0.0007` | `0.0000` / `0.0017` / **`0.0017`** / `0.0066` / `0.0149` | `0.0000` / `0.0010` / **`0.0010`** / `0.0026` / `0.0046` | `0.0010 ± 0.0000` | `0.0070` ($K=5$) | `0.9960` |
| `Test` Global ($N=606$) | MF (PyTorch) | 1 / 3 / **5** / 10 / 20 | `0.0000` / `0.0000` / **`0.0003`** / `0.0012` / `0.0010` | `0.0000` / `0.0000` / **`0.0017`** / `0.0116` / `0.0198` | `0.0000` / `0.0000` / **`0.0007`** / `0.0039` / `0.0059` | `0.0027 ± 0.0016` | `0.2540` ($K=5$) | `0.9103` |
| `Test` Global ($N=606$) | **Two-Tower** | 1 / 3 / **5** / 10 / 20 | `0.0000` / **`0.0022`** / **`0.0020`** / **`0.0015`** / **`0.0012`** | `0.0000` / **`0.0066`** / **`0.0099`** / **`0.0149`** / **`0.0231`** | `0.0000` / **`0.0037`** / **`0.0051`** / **`0.0067`** / **`0.0088`** | **`0.0034 ± 0.0019`** | **`0.2840`** (`0.500` $K=20$) | **`0.8759`** |
| **Pocas int. (`train == 1`, $N=475$)** | Pop. / MF / **Two-Tower** | **5** | `0.0000` / `0.0004` / **`0.0021`** | `0.0000` / `0.0021` / **`0.0105`** | `0.0000` / `0.0009` / **`0.0052`** | `0.0000` / `0.0026` / **`0.0027 ± 0.0019`** | `0.006` / `0.232` / **`0.273`** | **`0.8758`** (TT) |
| **Muchas int. (`train >= 2`, $N=131$)** | Pop. / MF / **Two-Tower** | **5** (20) | `0.0015` / `0.0000` / **`0.0015`** (**`0.0019`**) | `0.0076` / `0.0000` / **`0.0076`** (**`0.0382`**) | `0.0048` / `0.0000` / **`0.0048`** (**`0.0124`**) | `0.0048` / `0.0030` / **`0.0056 ± 0.0048`** | `0.007` / `0.174` / **`0.190`** | **`0.8977`** (TT) |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_metrics.json` y `reports/metrics/m3_eval30.json`.*

En la evaluación complementaria a nivel de **Macro-Destino** (`5` plantillas equiprobables, azar $= 20.00\%$, `src/modulo3_recsys/eval_macro_destination.py`) presentada en la **Tabla 3.10** y la **Figura 3.8**, `Two-Tower` es el **único modelo que supera consistentemente la referencia aleatoria en todos los estratos** (`Macro_HitRate@1 = 21.12%` global, **`24.43%`** en `train >= 2` y **`25.00%`** híbrido en `Cold-Start`). Asimismo, la proyección bidimensional **t-SNE** (van der Maaten & Hinton, 2008) de `models/m3/item_embeddings.npy` en la **Figura 3.9** confirma una separación limpia en las 5 categorías temáticas (`Silhouette = 0.2498` en 2D y `0.1338` en $\mathbb{R}^{64}$) y distingue internamente los `624` destinos vistos en `train` de los `376` no vistos. La **Tabla 3.11** verifica cualitativamente la coherencia de las recomendaciones sobre **5 usuarios con perfiles contrastantes** en `Test`.

**Tabla 3.10.** *Evaluación a nivel de Macro-Destino (5 categorías equiprobables) frente a la esperanza analítica al azar.*

| Subconjunto Evaluado | Modelo / Estrategia | `Macro_HitRate@1` (`== P@1`) | `Macro_HitRate@5` | `Macro_Precision@5` | $\Delta$ `P@5` vs. Azar (`20%`) | `Macro_MRR@5` |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| **Referencia Analítica** | **Azar Uniforme ($p = 0.20$)** | `20.00%` | `67.23%` | `20.00%` | `0.00 pp` | `0.3647` |
| `Test` Global ($N=606$) | Popularidad / MF / **Two-Tower** | `18.32%` / `18.32%` / **`21.12%`** | `59.41%` / `64.69%` / `38.61%` | `19.34%` / `19.04%` / **`20.50%`** | **`+0.50 pp`** (TT) | `0.3526` / `0.3410` / `0.2727` |
| `Test` (`train >= 2`, $N=131$) | Popularidad / MF / **Two-Tower** | `22.14%` / `18.32%` / **`24.43%`** | `60.31%` / `70.23%` / `38.17%` | `20.00%` / `19.69%` / **`20.46%`** | **`+0.46 pp`** (TT) | `0.3817` / `0.3644` / `0.2938` |
| `Cold-Start` ($N=60$) | Pop. / Contenido / **TT Cold** / **Híbrido** | `18.33%` / `18.33%` / **`23.33%`** / **`25.00%`** | `63.3%` / `41.7%` / `53.3%` / `35.0%` | `20.00%` / `19.00%` / **`22.33%`** / `21.33%` | **`+2.33 pp`** (TT Cold) | `0.3639` / `0.2606` / `0.3422` / `0.2875` |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_macro_eval.json` y `reports/metrics/m3_macro_eval.csv`.*

![Figura 3.8. Evaluación por Macro-Destino frente a la referencia teórica aleatoria](figures/m3/fig_m3_09_macro_destino.png)
**Figura 3.8.** *Curvas `Macro_HitRate@K` en `Test Global` frente a $1 - 0.8^K$ (Panel A), y comparación por estrato de `Macro_Precision@5` frente al `20.0%` aleatorio (Panel B1) y `Macro_HitRate@5` (Panel B2).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/eval_macro_destination.py` (`reports/figures/m3/fig_m3_09_macro_destino.png`).*

![Figura 3.9. Proyección t-SNE 2D de los embeddings aprendidos de los 1,000 destinos](figures/m3/fig_m3_07_embeddings_2d.png)
**Figura 3.9.** *Proyección t-SNE bidimensional de `models/m3/item_embeddings.npy` (`1,000` destinos, $d = 64$), coloreada por las 5 categorías turísticas y diferenciando destinos observados en `train` (`624`) frente a no observados (`376`).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/business_campaign.py` (`reports/figures/m3/fig_m3_07_embeddings_2d.png`).*

**Tabla 3.11.** *Auditoría cualitativa de recomendaciones Top-5 de `Two-Tower` para 5 usuarios con perfiles distintos en `test`.*

| Caso / `UserID` | Perfil Demográfico y `Preferences` | Historial en `train` (Enmascarado) | Destino Real en `test` | Top-5 Recomendado por `Two-Tower` (`ID: Nombre [Type]`) | Explicación y Sentido de Negocio |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **#1 — `UserID 1`** (*Kavya*) | `Solo` (1 ad., 0 niñ.), *Female*<br>`[Beaches, Historical]` | `1` visita: `ID 467` *Goa Beaches* (`Beach`, ★3) | `ID 941` *Taj Mahal* (`Historical`, ★5) | `#1 ID 42 Goa [Beach]` ($p=0.891$), `#2 ID 660 Leh [Adv]`, `#3 ID 302 Goa [Beach]`, `#4 ID 917 Goa`, `#5 ID 847 Goa` | **`4/5` Prefs y `4/5` Hist.** Excluye `ID 467` y prioriza playas no visitadas + 1 opción de aventura. |
| **#2 — `UserID 165`** (*Arjun*) | `Pareja` (2 ad., 0 niñ.), *Male*<br>`[City, Historical]` | `4` visitas: 3 en *Kerala* (`Nature`) + 1 en *Jaipur* (`City`) | `ID 273` *Jaipur City* (`City`, ★2) | `IDs 424, 169, 674, 94, 814` — 5 circuitos no vistos de *Kerala Backwaters* (`Nature`, $p \in [0.855, 0.949]$) | **`5/5` Hist.** La señal colaborativa repetida (3 viajes a *Nature*) domina razonablemente sobre el formulario inicial. |
| **#3 — `UserID 359`** (*Ishaan*) | `Familia` (2 ad., 1 niñ.), *Male*<br>`[Nature, Adventure]` | `3` visitas: `ID 507` (`Beach`), `ID 678` (`City`), `ID 810` (`Adventure`) | `ID 353` *Jaipur City* (`City`, ★4) | `IDs 113, 878, 258, 668, 118` — 5 variantes de *Jaipur City* (`City`, $p \in [0.931, 0.952]$) | **`5/5` Hist.** **Acierta exactamente la macro-categoría futura (`City`)**, fallando solo en el índice del clon (`353`). |
| **#4 — `UserID 188`** (*Kavya*) | `Solo` (1 ad., 0 niñ.), *Female*<br>`[Nature, Adventure]` | `2` visitas: `IDs 210, 640` *Leh Ladakh* (`Adventure`) | `ID 387` *Goa Beaches* (`Beach`, ★5) | `IDs 805, 880, 765, 565, 520` — 5 variantes de *Leh Ladakh* (`Adventure`, $p \in [0.901, 0.963]$) | **`5/5` Prefs y `5/5` Hist.** Coherencia total con perfil aventurero; en `test` ocurrió un salto sintético aleatorio. |
| **#5 — `UserID 7`** (*Rohan*) | `Familia` (2 ad., 1 niñ.), *Male*<br>`[Beaches, Historical]` | `1` visita: `ID 670` *Leh Ladakh* (`Adventure`, ★1) | `ID 953` *Jaipur City* (`City`, ★5) | `#1 ID 974 Kerala [Nature]`, `#2 ID 808 Jaipur [City]`, `#3 ID 878 Jaipur [City]`, `#4 ID 441 Taj [Hist]`, `#5 ID 936 Taj [Hist]` | **`2/5` Prefs, acierta la categoría real (`City`)** y evita recomendar `Adventure` calificada previamente con ★1. |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_business_summary.json`.*

### 5.6 Respuestas Cuantitativas a las 3 Preguntas de Negocio del Módulo 3

La **Tabla 3.12** y la **Figura 3.10** sintetizan los resultados cuantitativos de `src/modulo3_recsys/business_campaign.py` (`config/m3_recsys.yaml`):

**Tabla 3.12.** *Síntesis cuantitativa de las tres Preguntas de Negocio del Módulo 3.*

| Pregunta de Negocio | Estrategia / Escenario | Métrica Principal de Eficacia | Cobertura / Equidad (`Gini@5`) | Impacto Operativo o Financiero Clave |
| :--- | :--- | :--- | :---: | :--- |
| **P1: Cold-Start ($N=60$, `train=0`)** | 1. Popularidad Global | `NDCG@5 = 0.0167` (`1/60` hit); `Macro_P@5 = 20.00%` | `Cov@5 = 0.50%` (`5` IDs) / `0.9960` | `46.3%` match con `Preferences`; lista estática idéntica para todos. |
| **P1: Cold-Start ($N=60$, `train=0`)** | 2. Contenido Puro (`Prefs=Type` + Pop.) | `Recall@20 = 0.0333`; `Macro_P@5 = 19.00%` | `Cov@5 = 1.40%` (`14` IDs) / `0.9886` | `100.0%` de coincidencia temática con preferencias declaradas. |
| **P1: Cold-Start ($N=60$, `train=0`)** | 3. `Two-Tower` Cold-Start (`UserID Emb=0`) | `eval30 NDCG@5 = 0.0040 ± 0.0064`; **`Macro_P@5 = 22.33%`** | `Cov@5 = 5.60%` (`56` IDs) / `0.9675` | Multiplica por **`11.2×`** la diversidad frente a Popularidad; `Macro_HR@1 = 23.33%`. |
| **P1: Cold-Start ($N=60$, `train=0`)** | **4. Híbrido (Filtro Contenido + `Two-Tower`) ★** | **`Recall@20 = 0.0333` (`NDCG@20 = 0.0086`); `Macro_HR@1 = 25.00%`** | **`Cov@5 = 6.00%` (`60` IDs) / `0.9625`** | **Óptimo para clientes nuevos:** `100%` fiel a `Preferences` + ranking demográfico. |
| **P2: Concentración (`1,000` clientes/mes)** | Popularidad (cap. ref. `50` pax/destino) | `199.3` pax/mes en Destino #1 (`ID 417 Goa`) | `Cov@5 = 0.70%` / `Gini = 0.9960` | **`994.1` pax en Top-5; `5` destinos saturados (`744.1` sobrecupo) y `993` en cero**. |
| **P2: Concentración (`1,000` clientes/mes)** | MF (PyTorch) | `33.7` pax/mes en Destino #1 (`ID 878 Jaipur`) | `Cov@5 = 25.40%` / `Gini = 0.9103` | `164.4` pax en Top-5; `0` sobrecupos y `254` destinos activos. |
| **P2: Concentración (`1,000` clientes/mes)** | **`Two-Tower` ★** | **`23.1` pax/mes en Destino #1 (`ID 805 Leh Ladakh`)** | **`Cov@5 = 28.40%` / `Gini = 0.8759`** | **`101.3` pax en Top-5 (`-89.8%` vs. Pop.); `0` sobrecupos y `284` destinos activos (`500` en $K=20$)**. |
| **P3: Campaña Destino Único (`ID 676`)** | Segmento **Top 10%** (`n = 99` de `993` elegibles) | $\bar{\hat{p}} = 0.8574$ vs. `0.4137` pob. (**`Lift = 2.07x`**) | Costo contacto: `USD 49.50` | **`4.62` conv.** (vs. `2.23` azar); Ingreso neto `USD 470.91`; **Utilidad `USD 421.41` (`ROI = 851.3%`)**. |
| **P3: Campaña Destino Único (`ID 676`)** | Segmento **Top 20%** (`n = 199` de `993` elegibles) | $\bar{\hat{p}} = 0.7905$ vs. `0.4137` pob. (**`Lift = 1.91x`**) | Costo contacto: `USD 99.50` | **`8.56` conv.** (vs. `4.48` azar); Ingreso neto `USD 872.70`; **Utilidad `USD 773.20` (`ROI = 777.1%`)**. |

*Fuente: Elaboración propia a partir de `reports/metrics/m3_business_summary.json` y `reports/metrics/m3_macro_eval.json`.*

![Figura 3.10. Cobertura del catálogo y curva de concentración de recomendaciones](figures/m3/fig_m3_06_cobertura_concentracion.png)
**Figura 3.10.** *Cobertura de catálogo `Coverage@K` (%) según $K$ (Panel A) y curva tipo Lorenz del porcentaje acumulado de impresiones Top-5 frente al porcentaje acumulado de destinos del catálogo (Panel B).* *Fuente: Elaboración propia a partir de `src/modulo3_recsys/business_campaign.py` (`reports/figures/m3/fig_m3_06_cobertura_concentracion.png`).*

1. **Usuarios nuevos (Pregunta 1):** en `cold_start_test` ($N = 60$), recomendamos desplegar la **Estrategia Híbrida (filtro duro sobre las categorías `Preferences` elegidas por el usuario + ordenamiento latente con `Two-Tower` fijando `Embedding(UserID) = 0`)**, que alcanza `100%` de correspondencia con los intereses explícitos, `Macro_HitRate@1 = 25.00%` (`+5.00 pp` sobre el azar), `Recall@20 = 3.33%` y expande $12\times$ la cobertura frente a Popularidad (`60` vs. `5` destinos).
2. **Concentración de la demanda e impacto en capacidad (Pregunta 2):** como muestra la **Figura 3.10**, seguir Popularidad concentra el `99.4%` de `1,000` clientes mensuales en apenas `5` proveedores (`199.3` pax al destino #1 frente a una capacidad de referencia de `50` pax/mes, provocando **`744.1` pasajeros en sobrecupo** y dejando `993` convenios ociosos). `Two-Tower` reduce el flujo del destino más demandado en **`-88.4%`** (`23.1` pax/mes), **elimina por completo la saturación (`0` rutas en sobrecupo)** y distribuye reservas en `284` destinos (`Gini@5 = 0.8759`).
3. **Campaña de un solo destino y nota crítica de calibración (Pregunta 3):** para promocionar `Taj Mahal (DestinationID = 676)` entre los `993` clientes elegibles, bajo los supuestos configurados (`open = 45%`, `CTR|open = 20%`, `conv|click = 25%` $\implies c_0 = 2.25\%$, ticket `USD 120`, descuento `15%` $\implies$ ingreso neto `USD 102`, costo contacto `USD 0.50`) y propensión relativa $P(\text{conv} \mid u, i) = \min\!\big(1, c_0 \cdot \hat{p}_{u,i}/\bar{\hat{p}}_{\cdot,i}\big)$, conviene dirigir la campaña al **Top 10% (`99` usuarios, máximo `ROI = 851.3%`, `Lift = 2.07x`, `4.62` conversiones)** si el presupuesto es restringido, o al **Top 20% (`199` usuarios, mayor utilidad neta `USD 773.20`, `8.56` conversiones, `ROI = 777.1%`)** para maximizar margen absoluto.

> [!IMPORTANT]
> **Advertencia técnica obligatoria sobre calibración probabilística en M3:** los puntajes $\hat{p}_{u,i} = \sigma(\mathbf{e}_u^\top \mathbf{e}_i)$ ($\bar{\hat{p}} = 0.4137$) **no son probabilidades calibradas de compra real**, porque el muestreo negativo $1:4$ fija una prevalencia artificial de entrenamiento del `20.0%` frente a la densidad real del `0.20%`, desplazando los *log-odds* en $\Delta \approx +\ln\!\big(\frac{1 - 0.002}{0.002 \cdot 4}\big) \approx +4.82$ (Yi et al., 2019), además de provenir de datos sintéticos. Por ello solo se emplean como razón relativa $\hat{p}_{u,i}/\bar{\hat{p}}_{\cdot,i}$ anclada a $c_0$, y en operación real requerirían recalibración isotónica/Platt y pruebas A/B controladas.

### 5.7 Discusión Crítica y Aprendizajes del Módulo 3

- **¿Qué aportó realmente `Two-Tower` frente a Popularidad y MF?** Aunque `Two-Tower` lidera en media las 30 semillas (`NDCG@5 = 0.0034 ± 0.0019` vs. `0.0027 ± 0.0016` en `MF`), la **Figura 3.6** muestra honestamente un solapamiento considerable entre ambas distribuciones debido al ruido irreductible de los `200` clones sintéticos por categoría. Sin embargo, con solo `+12.6%` más parámetros (`146,368` vs. `129,936`) y `6.29 s` de entrenamiento en CPU (`< 0.5 ms` en inferencia gracias a `item_embeddings.npy`), `Two-Tower` aporta tres capacidades operativas imposibles para `MF` y `Popularidad`: (i) **atiende nativamente a usuarios nuevos (*Cold-Start*)** sin historial, (ii) **estructura semánticamente el catálogo** en clústeres interpretables (**Figura 3.9**) superando el azar en Macro-Destino, y (iii) **descongestiona la operación** evitando tanto el monopolio de `Popularidad` como el ranking semánticamente aleatorio de `MF` en baja actividad.
- **Listado de aprendizajes clave del Módulo 3:**
  1. *Diagnosticar el proceso generador de los datos evita falsas conclusiones:* descubrir la regla `DestinationID % 5` explicó analíticamente por qué `Recall@5` ronda `0.5%–1.0%` y motivó evaluar por Macro-Destino.
  2. *Unificar fuentes sin solapamiento rescata la potencia estadística:* duplicar la densidad de `0.10%` a `0.20%` evitó que 1–2 aciertos fortuitos distorsionaran `val` y multiplicó por $>3.4\times$ la cobertura neuronal.
  3. *La métrica de parada temprana debe coincidir con el objetivo de negocio:* detener por `Val NDCG@5` en vez de `Val BCE` evitó sub-entrenar la red en régimen de alta dispersión.
  4. *`user_id_dropout` sin reescalado elimina la brecha entrenamiento-producción en Cold-Start:* acostumbrar al MLP de usuario a recibir el vector nulo exacto $\mathbf{0}_d$ en el `20%` de los lotes garantizó inferencia coherente para clientes sin `UserID`.

---

## 6. Integración en Aplicación Web, Entregables Audiovisuales y Reproducibilidad MLOps

### 6.1 Arquitectura Desacoplada de la Aplicación Web en Streamlit

La plataforma interactiva se despliega desde `app/main.py` (`python run.py app`) e integra los tres módulos en una interfaz multipágina intuitiva (`app/pages/1_Demanda_y_Flota.py`, `app/pages/2_Seguridad_Vial.py` y `app/pages/3_Recomendador_Viajes.py`). Para impedir acoplamiento frágil entre la interfaz gráfica y los *pipelines* de entrenamiento, la arquitectura impone un **contrato estricto de inferencia pura**:
- Cada página de `app/pages/` importa **únicamente** las funciones `load_artifacts(...)` y `predict_*` / `recommend_*` expuestas en `src/modulo1_demanda/predict.py`, `src/modulo2_vision/predict.py` y `src/modulo3_recsys/predict.py`, decoradas con `@st.cache_resource` y `@st.cache_data` para mantener los checkpoints en memoria RAM (`< 0.15 s` de respuesta por interacción en CPU).
- **Cero reentrenamiento y ejecución 100% *offline*:** al abrir la aplicación o mover cualquier control deslizante, no se ejecuta ningún lazo de optimización ni se realiza conexión alguna a Internet o APIs externas; todos los tensores provienen de `data/processed/<modulo>/` y `models/<modulo>/`. La **Tabla 6.1** resume las capacidades interactivas verificadas frente a los requisitos del enunciado.

**Tabla 6.1.** *Contrato funcional, controles interactivos y artefactos consumidos por cada página de la aplicación web.*

| Página en `app/` | Artefactos Cargados sin Reentrenar | Controles Interactivos en Tiempo Real | Salidas Visuales y Decisiones de Negocio |
| :--- | :--- | :--- | :--- |
| **`main.py`** *(Portada + Sidebar)* | `config/base.yaml` (`streamlit` y `project_links`) | Botones dinámicos en `st.sidebar` y portada hacia Blog, Git, Video Pitch y los 4 videos individuales | Resumen integrado de M1–M3, estado *offline* de pesos y tabla interactiva de entregables audiovisuales. |
| **`1_Demanda_y_Flota.py`** *(Módulo 1)* | `models/m1/gru_best.pt`, `mlp_best.pt`, `scalers.json`, `demanda_diaria.parquet`, `calendario_exogenas.csv` | Ruta dirigida (o red completa), arquitectura (`GRU`/`MLP`), cuantil (`P90`/`P50`), fecha origen $t_0$, **ocupación objetivo $\rho$**, **variación de demanda (%)** y **ausentismo (%)** | Serie histórica (28d) + pronóstico a 30d con banda `P50–P90`, vehículos y conductores diarios (activando relevo doble Res. 315/2013 en `Bogotá ↔ Cali`) y descarga CSV. |
| **`2_Seguridad_Vial.py`** *(Módulo 2)* | `models/m2/resnet18_best.pt`, `resnet18_calibration.json` ($T = 0.771$) | Carga de imagen (`JPG/PNG` procesada solo en memoria RAM), agrupación de alerta (`A` o `B`), **umbral de decisión $\tau$** y activación de Grad-CAM | Clase predicha, gráfico de barras con las 5 probabilidades calibradas, decisión visual `ALERTA / Sin alerta` y superposición del mapa de calor **Grad-CAM**. |
| **`3_Recomendador_Viajes.py`** *(Módulo 3)* | `models/m3/two_tower_best.pt`, `mf_best.pt`, `popularity_baseline.json`, `item_embeddings.npy`, catálogos Parquet | **Modo 1:** selección de usuario existente (`N=999`) y modelo (`Two-Tower`, `MF`, `Popularidad`). **Modo 2:** creador de perfil nuevo (`Preferences`, género, adultos, niños). Slider $K \in [1, 20]$ y parámetros de campaña | Tarjetas Top-$K$ con historial previo (ítems de `train` enmascarados con $-\infty$), inferencia *Cold-Start* instantánea y simulador interactivo de `Lift` y `ROI` por destino. |

*Fuente: Elaboración propia a partir de `app/main.py`, `app/pages/*.py` y `src/modulo*/predict.py`.*

### 6.2 Enlaces de Navegación del Proyecto y Entregables Audiovisuales

Todos los hipervínculos externos de la aplicación web están centralizados sin *hardcoding* en la sección `project_links:` de `config/base.yaml`, de modo que `app/main.py` habilita automáticamente botones interactivos (`st.link_button` y `st.sidebar.link_button`) en cuanto cada URL pasa de estado pendiente a una dirección `https://...` activa:

> **Directorio Consolidado de Enlaces Oficiales (`config/base.yaml -> project_links`)**
> - **Aplicación Web publicada (Streamlit Community Cloud):** [https://pronosticodedemandayseguridadvial.streamlit.app](https://pronosticodedemandayseguridadvial.streamlit.app)
> - **Repositorio Git reproducible:** [https://github.com/nsja2806/rn-t3](https://github.com/nsja2806/rn-t3)
> - **Reporte Técnico publicado como Blog (GitHub Pages):** [https://nsja2806.github.io/rn-t3/](https://nsja2806.github.io/rn-t3/)
> - **Video Promocional — Pitch del Sistema (2–3 min):** `[https://youtu.be/4MeD7MaRfMg]`(https://youtu.be/4MeD7MaRfMg) *(presentación ejecutiva de la plataforma integrada como solución de negocio para la empresa de transporte)*

De acuerdo con el numeral 6 de los entregables del Trabajo 03, la **Tabla 6.2** estructura el registro oficial de los **cuatro videos de contribución individual** (2 a 3 minutos en primera persona por cada integrante, respaldados por evidencia concreta de commits, código, figuras o secciones redactadas).

**Tabla 6.2.** *Registro de Videos de Contribución Individual de los 4 integrantes del equipo (`2–3` minutos por integrante).*

| # | Nombre del Integrante | Módulo(s) / Aportes Principales Declarados (Código, Figuras, Secciones) | Enlace al Video Individual (`2–3 min`) |
| :---: | :--- | :--- | :--- |
| **Integrante 1** | Salomé Murillo Gaviria | Módulo 3 (recomendación): entrenamiento y comparación de Popularity, Matrix Factorization y Two-Tower, evaluación de modelos, recomendaciones para usuarios existentes y nuevos (Cold-Start) e integración en la aplicación interactiva. | [Ver video](https://youtu.be/3asRyXz3KGI) |
| **Integrante 2** | Nicolás David Zambrano Murcia | Módulo 1 (demanda): análisis de datos, preprocesamiento y desarrollo de modelos | [Ver video](https://www.youtube.com/watch?v=KczfI5ptz5U) |
| **Integrante 3** | Oky Ruiz de la Rosa | Módulo 2 (visión): entrenamiento y comparación de ResNet18 y CNN propia con 30 semillas, búsqueda de hiperparámetros, evaluación final, Grad-CAM, política de alertas y página Seguridad Vial de la app | [Ver video](https://youtu.be/-SBm6jv3L_k?si=n3I2Z60royxUcROo) |
| **Integrante 4** | Andres Perez Cano | Módulo 2: configuración del módulo; inventario del dataset y exclusión de archivos corruptos; medición de casi-duplicados con embeddings de ResNet-18; grupos por similitud y partición 70/15/15 sin fuga; análisis exploratorio y baselines B0–B3; evaluación con bootstrap por grupos y curvas de aprendizaje. | [Ver video](https://www.youtube.com/watch?v=D9ID21GaEfk) |

*Fuente: Elaboración propia en correspondencia con `config/base.yaml` (`project_links.individual_videos`) y `app/main.py`.*

### 6.3 Ejecución en Vivo con un Solo Comando, Overrides por CLI y Estado de Reproducibilidad

Todo el repositorio está gobernado por semillas deterministas fijadas simultáneamente en `PYTHONHASHSEED`, `random`, `numpy` y `torch` (`deterministic=True, benchmark=False` en `src/utils/seed.py`, semilla base `42` y secuencia `42..71` en `config/base.yaml`), dependencias declaradas en `requirements.txt` y configuración jerárquica sin valores quemados en código (`src/utils/config.py`). Cualquier experimento, cambio de parámetro en vivo durante la sustentación o levantamiento de la aplicación se lanza con un único comando desde la raíz:

```bash
# 1. Levantar la aplicación web integrada (100% offline, sin reentrenar)
python run.py app

# 2. Corridas rápidas de demostración en vivo (< 2 minutos por módulo)
python run.py train --module m1 --mode demo
python run.py train --module m2 --mode demo
python run.py train --module m3 --mode demo

# 3. Modificación en vivo de hiperparámetros o parámetros operativos sin editar código fuente
python run.py train --module m1 --mode demo --arch gru --override training.learning_rate=0.005 --override model.gru.dropout=0.25
python run.py business --module m1 --override fleet_business.target_occupancy_ratio=0.80
python run.py train --module m3 --mode demo --arch two_tower --override model.embedding_dim=16 --override training.negative_sampling_ratio=6

# 4. Evaluación offline reproducible sobre los checkpoints guardados
python run.py evaluate --module m1
python run.py evaluate --module m2
python run.py evaluate --module m3
```

En verificación empírica, `--mode demo` completa el flujo de extremo a extremo en **`2.52 s` en M3** (`models/m3/demo/demo_summary.json`) y **`< 10 s` en M1** sobre CPU.

En M2, `python run.py app` (página de Seguridad Vial) y `python run.py evaluate --module m2` funcionan **100% *offline*** en un clon limpio gracias a `models/m2/resnet18_best.pt`, `models/m2/resnet18_calibration.json`, `data/processed/m2/manifest.csv` y `reports/metrics/m2_preds/*.npz`. Los arreglos completos `data/processed/m2/images_{train,val,test}.npy` (`~1.09 GB` sin comprimir) no se versionan por superar el límite de tamaño de GitHub; en su lugar, el repositorio incluye un **caché mínimo para el modo demo** en `data/processed/m2/demo/` (`128` imágenes de entrenamiento y `48` de validación y de prueba, estratificadas por clase con semilla `42`, `~34 MB`, generadas con `src/modulo2_vision/make_demo_cache.py`) y los pesos de ImageNet de `MobileNetV3-Small` en `models/m2/pretrained/` (`~10 MB`). Cuando faltan los arreglos completos, `load_data` (`src/modulo2_vision/train.py`) usa ese caché de forma automática y lo avisa por consola, de modo que `python run.py train --module m2 --mode demo` corre sin `data/raw/m2/`, sin los `.npy` completos y sin Internet: en la verificación, ocultando temporalmente `images_train.npy`, completó las `2` épocas en `4.6 s` con `128 / 48 / 48` imágenes. Ese demo solo prueba que el pipeline funciona de extremo a extremo y **no produce resultados científicos**: las cifras oficiales provienen de las `30` semillas sobre los datos completos. Regenerar esos datos (`python run.py preprocess --module m2`) o repetir el entrenamiento completo sí requiere `data/raw/m2/`.

---

## 7. Ética, Privacidad, Sesgos y Riesgos de Implementación

Desplegar modelos de aprendizaje automático sobre transporte público de pasajeros, vigilancia laboral en cabina y mercadeo digital conlleva responsabilidades legales y éticas directas bajo el marco colombiano (**Ley Estatutaria 1581 de 2012** de Protección de Datos Personales —Congreso de la República de Colombia, 2012— y **Resolución 40595 de 2022** del PESV —Ministerio de Transporte de Colombia, 2022—). La **Tabla 7.1** sintetiza el análisis integrado de privacidad, sesgos de datos y riesgos operativos de los tres módulos.

**Tabla 7.1.** *Matriz de auditoría ética: privacidad, sesgos de los conjuntos de datos y riesgos reales por módulo.*

| Módulo | Privacidad y Manejo de Datos | Sesgos Estructurales del Dataset | Riesgos Reales en Producción y Salvaguardas |
| :--- | :--- | :--- | :--- |
| **M1: Demanda y Operación** | Datos agregados anónimos por ruta-día (`eh75-8ah6`), sin trazabilidad individual de viajeros ni de conductores. | **1) Censura por oferta:** mide tiquetes vendidos en terminal, ocultando demanda insatisfecha cuando se agotan cupos.<br>**2) Sesgo de cobertura geográfica:** invisibiliza pasajeros que abordan en carretera y municipios sin terminal habilitada. | **Riesgo:** desabastecer rutas periféricas menos rentables o sobrecargar turnos humanos ante imprevistos viales.<br>**Salvaguarda:** dimensionar con cuantil `P90`, imponer pisos legales de descanso (`42 h/sem`, relevo `>8 h`) y supervisión humana del despachador. |
| **M2: Conducción Distractiva** | **Datos biométricos sensibles:** rostro e interior de cabina del trabajador. Exige consentimiento informado previo, finalidad exclusiva de seguridad vial y prohibición de difusión (Ley 1581 de 2012). | **1) Sesgo geográfico y de cabina:** mezcla sedanes de volante izquierdo (`91.1%`) con fotos diurnas de celulares en Dhaka (`6.4%`, volante derecho).<br>**2) Cero imágenes nocturnas / IR** y subrepresentación de mujeres, gafas medicadas o rasgos étnicos andinos/afrocolombianos. | **Riesgo 1 (Seguridad):** fatiga de alertas (*alarm fatigue*) si hay falsas alarmas frecuentes (`6.3%` por cuadro sin filtro temporal), o falsa sensación de seguridad de noche.<br>**Riesgo 2 (Laboral):** uso punitivo injusto de falsos positivos.<br>**Salvaguarda:** procesamiento efímero en memoria en el borde (*no guardar fotos*, tal como hace `2_Seguridad_Vial.py`), persistencia temporal $K \ge 3$ y prohibición de sanciones automáticas sin revisión humana. |
| **M3: Recomendación Turística** | `Users.csv` contiene campos PII (`Name`, `Email`). Nuestro preprocesamiento los excluye al `100%` de los tensores de entrenamiento (`user_content_columns`). | **Generación sintética uniforme (`DestinationID % 5`):** carece de estacionalidad climática real (`H2` nula) y de restricciones familiares reales (`H3` nula), además del sesgo log-odds por *negative sampling* $1:4$. | **Riesgo 1:** recomendar destinos de alta montaña en cierre invernal himalayo o rutas extremas a familias con niños pequeños.<br>**Riesgo 2:** saturación turística (*overtourism*) y spam comercial.<br>**Salvaguarda:** filtros duros de seguridad climática/familiar previos al ranking, control de `Gini@K` y *opt-out* inmediato. |

*Fuente: Elaboración propia a partir del análisis de los tres módulos y de la normativa colombiana aplicable.*

Tres principios éticos transversales rigen cualquier paso hacia producción real:
1. **Privacidad por diseño y procesamiento efímero en cabina:** una cámara apuntando permanentemente al conductor puede convertirse en un mecanismo invasivo de vigilancia laboral continua. En concordancia con nuestra implementación en `app/pages/2_Seguridad_Vial.py` (donde la imagen cargada se procesa en memoria RAM volátil y jamás se escribe en disco), un dispositivo embarcado solo debe procesar el fotograma en milisegundos, emitir el aviso preventivo local y descartar la imagen cruda.
2. **No automatización punitiva (*Human-in-the-Loop*):** con una precisión del `47.48%` en `other_activities` y `36.6` falsas alarmas por cada `1,000` imágenes bajo $\tau^* = 0.167$, utilizar las salidas crudas de una red neuronal para multar, calificar disciplinariamente o despedir conductores constituiría una práctica técnica y éticamente inaceptable.
3. **Transparencia sobre límites de validez externa:** ni un recomendador entrenado sobre datos sintéticos de Kaggle ni un detector entrenado con fotos diurnas fuera de Colombia deben presentarse ante tomadores de decisiones como sistemas listos para operación crítica sin completar antes los pilotos locales y pruebas A/B descritos en las Secciones 4.8 y 5.7.

---

## 8. Uso de Herramientas de Inteligencia Artificial

### 8.1 Declaración Metodológica y Criterio de Auditoría Humana

> *"En este trabajo se hizo un uso constante de la IA en distintos modelos para la escritura de código; sin embargo, en todo momento se realizó auditoría y verificación de los códigos y de la metodología de trabajo, con el propósito de aplicar lo aprendido, explorar nuevas formas de creación y entender dónde se integran ambos enfoques."*

Durante el desarrollo del proyecto **RN-T3**, el equipo utilizó entornos agénticos (**Google Antigravity** operando con modelos de las familias **Sonnet** y **Carbon**, además de asistentes conversacionales de apoyo) a lo largo de cinco frentes complementarios: planificación modular para trabajo en paralelo, inspección forense previa sobre datos crudos, imposición de contratos estrictos de ingeniería MLOps, auditoría de cumplimiento frente a la rúbrica y preparación interactiva línea por línea para la sustentación oral. La **Tabla 8.1** resume estos cinco ejes estratégicos antes de presentar sus *prompts* literales íntegros y su impacto real en el resultado final.

**Tabla 8.1.** *Síntesis de los cinco ejes reales de uso de herramientas de Inteligencia Artificial en el proyecto `RN-T3`.*

| Eje | Fase / Alcance en el Repositorio | Entorno / Modelos Empleados | Propósito Técnico Principal | Impacto Verificado en el Entregable Final |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Planificación y división del trabajo en equipo (`src/`, `config/`, `app/`) | Chat IA / Antigravity | Diseñar hoja de ruta para 4 integrantes (2 parejas) sin colisiones de Git | Aislamiento limpio por carpetas de módulo (`modulo1`, `modulo2`, `modulo3`) e interfaz unificada `run.py`. |
| **2** | Inspección exploratoria previa de datos crudos (`data/raw/m1/`) | Antigravity (modelos *Sonnet* y *Carbon*) | Auditar columnas reales, top de rutas bidireccionales y anomalías antes de codificar | Detección temprana de `'ORIGEN'` vs. `'TRANSITO'`, despachos con `pasajeros = 0` y códigos fuera de DIVIPOLA. |
| **3** | Reglas persistentes MLOps y Fase 1 sin fuga (`AGENTS.md`, `m3_recsys`) | Antigravity (*Reglas de ingeniería*) | Fijar determinismo, cero *hardcoding*, 30 semillas, *offline-first* y contrato Streamlit | Homogeneidad arquitectónica en los 3 módulos, `assert` automáticos anti-fuga y app 100% *offline*. |
| **4** | Auditoría cruzada contra el enunciado oficial (solo lectura) | Antigravity / Chat IA | Contrastar punto por punto el PDF del trabajo contra los artefactos reales en disco | Identificación oportuna de parámetros muertos (`diversity_lambda`), desgloses estratificados y figuras pendientes. |
| **5** | Repaso técnico profundo para sustentación y modificación en vivo | Asistente IA en rol de mentor senior | Recorrido interactivo archivo por archivo, impacto de overrides CLI y preguntas trampa | Apropiación individual completa del código, fórmulas y parámetros para defender y modificar cualquier módulo en vivo. |

*Fuente: Elaboración propia a partir del historial real de trabajo del equipo en el proyecto `RN-T3`.*

### 8.2 Principales Prompts Literales Utilizados y Discusión de su Impacto

#### 1. Distribución del trabajo y planificación modular del proyecto
- **Prompt literal utilizado:**

> `Listo, mira el trabajo.... Es similar al que hicimos de rutas en españa con bioalgoritmos y el de clasificación de indice de riesgo... En primer lugar analizalo y establece una ruta de trabajo, somos 4 personas y solemos trabajar en grupos de 2. Además explicame como crear y utilizar las cosas en antigravity para sacarlo todo bien.`

- **Impacto en el resultado final:** permitió estructurar desde el primer commit una arquitectura desacoplada por dominios (`src/modulo1_demanda/`, `src/modulo2_vision/`, `src/modulo3_recsys/`, `config/mX_*.yaml` y `app/pages/X_*.py`), habilitando el avance simultáneo de las dos parejas de trabajo sin conflictos de fusión en Git y definiendo el flujo de reglas y comandos unificados en Antigravity.

#### 2. Inspección exploratoria de datasets y desarrollo asistido en Antigravity (modelos Sonnet y Carbon)
- **Prompt literal utilizado:**

> `Inspecciona los archivos que descargué en data/raw/m1/ (el dataset de SuperTransporte y la tabla DIVIPOLA del DANE). Antes de escribir el script completo, muéstrame: 1. Los nombres exactos de las columnas, tipos de datos y rango de fechas del archivo de SuperTransporte. 2. Las 15 rutas (origen - destino) con mayor volumen de registros y pasajeros totales para que escojamos las rutas a analizar (asegurando pares de ida y vuelta). 3. Qué inconsistencias o valores anómalos ves (ej. pasajeros <= 0, códigos DIVIPOLA faltantes o mal formateados).`

- **Impacto en el resultado final:** exigir una inspección diagnóstica *antes* de generar el pipeline evitó construir el Módulo 1 sobre supuestos erróneos. Este paso reveló el truncamiento HTTP 500 en descargas planas de Socrata, la asimetría de rutas suburbanas sin terminal de retorno (motivando elegir 4 corredores bidireccionales verificados), el `13.37%` de despachos con `pasajeros = 0` y los códigos internacionales `77xxx` ajenos a DIVIPOLA.

#### 3. Reglas persistentes de arquitectura MLOps y preprocesamiento sin fuga (Fase 1 de M3)
- **Prompt literal utilizado (bloque de reglas de ingeniería persistentes y especificación de Fase 1):**

```text
Reglas Obligatorias de Ingeniería y MLOps (persistentes en todo el repositorio):
1. Reproducibilidad estricta: todo script con aleatoriedad debe invocar set_seed(seed) desde src/utils/seed.py leyendo reproducibility.seed: 42 desde config/base.yaml (fijando PYTHONHASHSEED, random, numpy, torch CPU/CUDA y CuDNN deterministic=True, benchmark=False; prohibido depender de orden no determinista de set u os.listdir sin sorted()).
2. Cero Hardcoding (Config-Driven + CLI Overrides): prohibido quemar hiperparámetros, rutas, umbrales o constantes de negocio en Python; todo debe residir en config/base.yaml o config/mX_*.yaml y cargarse con load_module_config(...) soportando --override clave.subclave=valor.
3. Presupuesto justo y evaluación de 30 semillas: cada train.py debe soportar --mode demo (<60 s), --mode single (1 semilla), --mode eval30 (30 semillas guardando media, std, min y max en JSON y CSV con metrics_logger.py) y presupuesto explícito de HPO evaluado solo en val sin tocar test.
4. Offline First: prohibido descargar datasets, pesos preentrenados o recursos de Internet en entrenamiento, evaluación o Streamlit; leer solo desde data/processed/<modulo>/ y models/<modulo>/.
5. Contrato de interfaz Modelos <-> Streamlit: app/pages/ consume exclusivamente funciones puras de src/moduloX_*/predict.py sin disparar reentrenamiento.

Requerimientos Fase 1 del Módulo 3:
- Configurar config/m3_recsys.yaml con todas las rutas, columnas de contenido, parámetros de partición y negocio.
- Implementar src/modulo3_recsys/preprocess.py auditando duplicados/solapamientos entre UserHistory y Reviews, construyendo la partición estratificada sin fuga (train, val, test y cold_start_test aislado) verificada con assert.
- Implementar src/modulo3_recsys/eda.py auditando la estructura del catálogo, ajuste de grados, naturaleza sintética o real y contraste estadístico formal de hipótesis H1-H3.
```

- **Impacto en el resultado final:** consolidó una disciplina uniforme de ingeniería de software científico en los tres módulos: cualquier parámetro operativo o de red puede alterarse en vivo desde la terminal con `--override`, todas las particiones están blindadas con aserciones contra fuga de información (`tests/test_m1.py`, `test_m2.py`, `test_m3.py`) y la aplicación web carga instantáneamente sin reentrenar.

#### 4. Auditoría del repositorio contra los requisitos del enunciado
- **Prompt literal utilizado:**

> `Solo lectura. Audita el repositorio actual contra cada punto de este documento y dame una tabla con estado: Cumplido / Parcial / Faltante, citando el archivo exacto que lo respalda.`

- **Impacto en el resultado final:** operar a la IA en modo estricto de solo lectura como auditor externo permitió detectar oportunamente brechas sutiles entre la rúbrica del PDF y los archivos reales en disco —tales como parámetros declarados en YAML que no intervenían en inferencia, figuras mínimas comunes faltantes o desgloses estratificados requeridos— corrigiéndolos o señalándolos con transparencia antes del cierre.

#### 5. Sesión interactiva de repaso técnico para sustentación oral
- **Prompt literal utilizado:**

> `Actúa como un ingeniero senior y mentor técnico preparándome para una sustentación oral en vivo de este repositorio. Quiero hacer un recorrido profundo e interactivo por todo el código del repositorio, entendiéndolo a fondo: arquitectura, flujo de datos, funciones, clases, parámetros configurables y cómo se conecta todo.`  
> *(Acompañado de las reglas operativas de la sesión: avanzar bloque por bloque esperando confirmación, citar rutas y líneas exactas de código, desglosar la anatomía de cada clase/función, predecir qué ocurre al modificar parámetros por CLI con `--override` y cerrar cada archivo con una pregunta trampa de sustentación).*

- **Impacto en el resultado final:** transformó a la IA de generadora de código en herramienta pedagógica de apropiación crítica, asegurando que todos los integrantes comprendan en detalle cada ecuación, flujo tensorial y efecto esperado ante modificaciones de parámetros en vivo durante la sustentación.

### 8.3 Síntesis Crítica: Dónde Aceleró la IA y Dónde Fue Insustituible el Criterio Humano

- **Aceleración ingenieril legítima:** el uso asistido redujo drásticamente el tiempo invertido en infraestructura repetitiva (*boilerplate* de `argparse`, serialización JSON/CSV de 30 semillas, maquetación multipágina en Streamlit, generación de gráficas a `300 dpi` y compilación estática HTML con MathJax 3), liberando tiempo del equipo para el diseño experimental y la validación estadística.
- **Insustituibilidad de la verificación humana y del criterio de dominio:** sin auditoría humana constante, las suposiciones por defecto de los modelos de lenguaje habrían introducido fallos graves documentados en la Sección 9 y a lo largo de los tres módulos: filtrar `tipo_despacho = '1'` devolviendo cero filas o entrenar sobre el hueco institucional de 2024 en SuperTransporte (M1); aplicar un split aleatorio con `95.9%` de fuga por casi-duplicados o voltear horizontalmente cabinas de volante asimétrico en Dhaka/StateFarm (M2); y pasar por alto que los `1,000` destinos de Kaggle eran `5` plantillas clonadas módulo 5 o tratar puntajes con *negative sampling* $1:4$ como probabilidades calibradas de conversión (M3).

---

## 9. Cacería de la Alucinación

En cumplimiento estricto de las directrices del enunciado (páginas 9–10) y en sincronía directa con el archivo `reports/hallucinations.md`, esta sección documenta los hallazgos reales en los que una herramienta de IA generó código, consultas, configuraciones o interpretaciones incorrectas, imprecisas o engañosas durante el proyecto. La **Tabla 9.1** resume el registro maestro de los cinco espacios de auditoría, seguido por el desarrollo completo de cada hallazgo con sus **6 sub-entradas obligatorias** (dejando explícitamente marcados sin invención aquellos *prompts* o fragmentos históricos pendientes de transcripción literal, así como el espacio estructurado del Hallazgo 5 reservado para el cierre del Módulo 2).

**Tabla 9.1.** *Resumen maestro de los hallazgos registrados en la Cacería de la Alucinación (`reports/hallucinations.md`).*

| ID | Módulo | Categoría | Síntesis del Error o Alucinación Detectada | Estado |
| :---: | :---: | :--- | :--- | :---: |
| **Hallazgo 1** | Módulo 3 (`modulo3_recsys`) | `Código y Configuración` | Parámetro `diversity_lambda: 0.25` (MMR) declarado en `config/m3_recsys.yaml` pero ignorado por completo en `predict.py`. | Documentado y corregido |
| **Hallazgo 2** | Módulo 1 (`modulo1_demanda`) | `Datos del mundo real` | Asumir códigos `'1'` / `'2'` del diccionario oficial para `tipo_despacho`, cuando el dataset real contiene cadenas `'ORIGEN'` / `'TRANSITO'`. | Documentado (`[Prompt pendiente]`) |
| **Hallazgo 3** | Módulo 1 (`modulo1_demanda`) | `Código y Datos del mundo real` | Consulta SQL/OData sugerida con `WHERE tipo_despacho = '1'` que habría retornado `0` registros sobre la API real. | Documentado y corregido |
| **Hallazgo 4** | Módulo 1 (`modulo1_demanda`) | `Datos del mundo real y Partición Temporal` | Omisión inicial del hueco severo de cargue institucional en `2024` (`0` filas en `2024-01`, `< 2%` el resto del año) y `2025-12`. | Documentado (`[Transcripción pendiente]`) |
| **Hallazgo 5** | Módulo 2 (`modulo2_vision`) | `Datos y Conceptos` | Grupos con etiquetas mezcladas (`69.8 %` de las imágenes a umbral `0.70`) descritos como "ruido de etiquetas", cuando eran un artefacto del encadenamiento por enlace simple (`0.2 %` a `0.95`). | Verificado y corregido |

*Fuente: Elaboración propia en correspondencia exacta con `reports/hallucinations.md`.*

### Hallazgo 1 — Parámetro de diversidad (`diversity_lambda`) declarado en configuración pero no aplicado en inferencia (Módulo 3 | Categoría: Código y Configuración)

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
Al cruzar los parámetros declarados en `config/m3_recsys.yaml` contra el código real de ordenamiento en `src/modulo3_recsys/predict.py` durante una auditoría de coherencia del Módulo 3.

**4. Evidencia que lo demuestra:**  
`diversity_lambda: 0.25` existía en `config/m3_recsys.yaml`, pero ninguna función de ranking (`predict.py` ni `evaluate.py`) lo leía ni implementaba re-ranking MMR; el ranking se resolvía exclusivamente por `np.argsort(-masked_scores, kind="mergesort")[:k_int]`.

**5. Corrección aplicada:**  
Se auditó todo el pipeline de M3 confirmando que el parámetro no era utilizado en ninguna etapa y que, bajo la arquitectura *Two-Tower* implementada, no se requería re-ranking MMR para cumplir las especificaciones del módulo; se eliminó/depuró el parámetro muerto para evitar configuración engañosa.

**6. Lección aprendida:**  
Verificar siempre que cada hiperparámetro declarado en los archivos `.yaml` tenga un consumidor real en el código fuente, evitando parámetros "fantasma" generados durante iteraciones con IA.

### Hallazgo 2 — Inconsistencia entre el diccionario oficial y el tipo de dato real en `tipo_despacho` (Módulo 1 | Categoría: Datos del mundo real)

**1. Prompt utilizado (literal):**

En este caso no se hizo uso de ningún prompt, fue una verificación en el diccionario del dataset y los datos del mismo.

**2. Parte relevante de la respuesta de la IA:**

> `tipo_despacho` (1 vs. 2): Según el diccionario oficial, cuando `tipo_despacho = 2` (tránsito), la terminal intermedia reporta únicamente los pasajeros que subieron allí, no el total del bus. Si sumas `tipo_despacho = 1` y `2` sin filtrar o distinguir, mezclas viajes completos desde origen con abordajes parciales en ruta. Para modelar rutas directas entre terminales (`origen -> destino`), filtra `tipo_despacho = '1'` (y documenta esta decisión en el reporte).

**3. Cómo sospechamos del error:**  
Al inspeccionar directamente los valores únicos y tipos de dato reales de la tabla descargada de `datos.gov.co` antes de aplicar el filtro sugerido por la IA.

**4. Evidencia que lo demuestra:**  
Mientras el diccionario oficial de datos describe `tipo_despacho` con códigos numéricos (`1` vs. `2`), la inspección directa del CSV/dataset real reveló que la columna almacena etiquetas de texto descriptivo (`'ORIGEN'` y `'TRANSITO'`) y no los códigos `'1'` o `'2'`.

**5. Corrección aplicada:**  
Se adaptó el preprocesamiento de `src/modulo1_demanda/preprocess.py` para filtrar sobre los valores reales presentes en la columna `tipo_despacho` del dataset (`'ORIGEN'`) en lugar de asumir códigos numéricos del diccionario.

**6. Lección aprendida:**  
Nunca confiar ciegamente en el diccionario de datos ni en las suposiciones de una IA sobre esquemas externos; inspeccionar siempre `.dtypes` y `.value_counts()` sobre los datos crudos reales antes de filtrar.

### Hallazgo 3 — Suposición de filtro SQL `tipo_despacho = '1'` que habría devuelto cero registros (Módulo 1 | Categoría: Código y Datos del mundo real)

**1. Prompt utilizado (literal):**

> `Gem, si se tarda en exportar o presenta error, de que forma podriamos analizar todos los datos? (aparecen opciones como odata)`

**2. Parte relevante de la respuesta de la IA:**

> En mi mensaje anterior yo asumí el diccionario oficial y te puse `tipo_despacho = '1'` en el SQL. Si hubieras ejecutado eso sin mirar la tabla real, te habría devuelto cero filas. Guarda ya mismo mi respuesta anterior + esa captura como el Hallazgo #1 (categoría: Datos del mundo real) en `reports/hallucinations.md`.

**3. Cómo sospechamos del error:**  
Al contrastar la consulta SQL/OData sugerida previamente por la IA contra los valores reales inspeccionados en la tabla de SuperTransporte.

**4. Evidencia que lo demuestra:**  
Ejecutar `WHERE tipo_despacho = '1'` sobre una columna codificada como texto descriptivo produce una consulta vacía (`0` filas retornadas), invalidando la extracción de series temporales.

**5. Corrección aplicada:**  
Se descartó el filtro literal `tipo_despacho = '1'` en la consulta y se reemplazó por una inspección previa de valores distintos (`SELECT DISTINCT tipo_despacho`) antes de construir las series diarias.

**6. Lección aprendida:**  
Validar siempre las cláusulas `WHERE` generadas por IA mediante consultas exploratorias de valores únicos (`value_counts` / `DISTINCT`) antes de ejecutar agregaciones masivas.

### Hallazgo 4 — Hueco estructural de cargue institucional en 2024 y diciembre de 2025 no advertido inicialmente (Módulo 1 | Categoría: Datos del mundo real y Partición Temporal)

**1. Prompt utilizado (literal):**

Inspecciona los archivos que descargué en data/raw/m1/ (el dataset de SuperTransporte y la tabla DIVIPOLA del DANE). Antes de escribir el script completo, muéstrame: 1. Los nombres exactos de las columnas, tipos de datos y rango de fechas del archivo de SuperTransporte. 2. Las 15 rutas (origen - destino) con mayor volumen de registros y pasajeros totales para que escojamos las rutas a analizar (asegurando pares de ida y vuelta). 3. Qué inconsistencias o valores anómalos ves (ej. pasajeros <= 0, códigos DIVIPOLA faltantes o mal formateados).

**2. Parte relevante de la respuesta de la IA:**

Aquí tienes el diagnóstico completo de los dos archivos descargados en data/raw/m1/:

SuperTransporte: Operación_de_pasajeros_y_despacho_de_vehículos_en_la_modalidad_de_transporte_de_pasajeros_por_carretera_20261124.csv (49.38 MB, 510,279 filas totales: 510,274 válidas + 5 filas corruptas al final).
DANE DIVIPOLA: DIVIPOLA-_Códigos_municipios_20261124.csv (0.08 MB, 1,122 municipios, sin nulos).

**3. Cómo sospechamos del error:**  
Al realizar el EDA exhaustivo por año y mes sobre todo el histórico descargado antes de definir los cortes de entrenamiento, validación y prueba.

**4. Evidencia que lo demuestra:**  
La agregación mensual reveló un hueco estructural severo de cargue institucional en todo `2024` y diciembre de `2025`:
- **2019-08 a 2020-12:** registros residuales (`1` a `5,948` filas/mes).
- **2021-01 a 2023-12** (`36` meses consecutivos completos, `0` huecos): `3.58M` a `8.87M` pasajeros/mes (`588k` a `889k` registros/mes; mayo de `2021` refleja la caída real por el Paro Nacional con `1.93M` pasajeros).
- **2024-01 a 2024-12 (hueco de datos):** `2024-01` no existe (`0` filas) y `2024-02` a `2024-12` tienen entre `1,233` y `20,371` registros/mes (`< 2%` del volumen real; análogamente `2025-12` cae a `10,710` filas).

**5. Corrección aplicada:**  
Se acotó la ventana válida de modelado y partición temporal al bloque continuo e íntegro (`2021-01` a `2023-12`), evitando contaminar el entrenamiento o la evaluación con meses truncados al `< 2%` de cobertura.

**6. Lección aprendida:**  
Antes de aplicar particiones temporales estándar sobre series públicas, auditar la completitud mensual del volumen de registros para distinguir caídas reales de demanda (como el Paro Nacional de mayo de 2021) de fallas de reporte institucional.

## Hallazgo 5 — Grupos con etiquetas mezcladas descritos como "ruido de etiquetas" cuando eran un artefacto del encadenamiento por enlace simple
**Módulo:** Módulo 2 (modulo2_vision) | **Categoría:** Datos y Conceptos

**1. Prompt utilizado (literal):**

Analiza la salida de group_analysis.py, prestando atención a los grupos que contienen imágenes de diferentes clases. Explica qué significa esta mezcla de etiquetas, por qué podría ocurrir y qué conclusiones se pueden extraer sobre la similitud entre las imágenes.

**2. Parte relevante de la respuesta de la IA:**

Analicé la salida de group_analysis.py y observé que algunos grupos contenían imágenes visualmente muy similares, pero con etiquetas de clases diferentes. Esto podría indicar la presencia de ruido de etiquetas en el conjunto de datos, es decir, posibles inconsistencias en la clasificación de algunas imágenes. Estos casos representan datos potencialmente contradictorios que podrían dificultar el aprendizaje del modelo.

**3. Cómo sospechamos del error:**  
Al cuantificar cuántas imágenes caían en grupos con más de una clase y repetir el conteo a distintos umbrales de similitud: la fracción de imágenes en grupos mixtos cambiaba de 69.8 % (umbral 0.70) a 12.9 % (0.80), 1.8 % (0.90) y 0.2 % (0.95). Un ruido de etiquetas real no depende del umbral de similitud con que se agrupa; una fracción que se desploma al exigir mayor parecido apunta a un artefacto del método de agrupación.

**4. Evidencia que lo demuestra:**  
reports/metrics/m2_eda_mezcla_por_umbral.csv: a 0.70 hay 41 grupos con más de una clase que contienen 5,076 imágenes (69.8 % de las 7,276 válidas), mientras que a 0.95 solo hay 4 grupos con 12 imágenes. Además, reports/metrics/m2_eda_pares_mixtos.csv y las galerías reports/figures/m2/eda_grupo_mixto_*.png muestran que los grupos mixtos corresponden al mismo conductor o cabina realizando varias acciones, encadenadas por similitud transitiva ("amigo de amigo", enlace simple), no a la misma escena con dos etiquetas contradictorias.

**5. Corrección aplicada:**  
Se reinterpretó el fenómeno como **encadenamiento por enlace simple** y no como ruido de etiquetas. No se eliminó ni se reetiquetó ninguna imagen. Se mantuvo el umbral 0.70 (el más estricto, para minimizar la fuga de información) y la partición por grupos completos (src/modulo2_vision/group_analysis.py), y se documentó el análisis de mezcla por umbral y los pares de clases en grupos mixtos en reports/reporte_tecnico.md (figura y tabla de mezcla por umbral), interpretándose como un efecto de encadenamiento y no como ruido de etiquetas.

**6. Lección aprendida:**  
Antes de calificar una anomalía de agrupación como "ruido de etiquetas", comprobar si persiste al variar el umbral con que se construyó el grupo. Una explicación plausible de la IA se contrasta con un experimento barato (aquí, un conteo por umbral) antes de actuar sobre ella.

---

## 10. Referencias Bibliográficas

- Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-class driver behavior image dataset* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1
- Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief*, *60*, 111529. https://doi.org/10.1016/j.dib.2025.111529
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179
- Congreso de la República de Colombia. (1983, 6 de diciembre). *Ley 51 de 1983: Por la cual se traslada el descanso remunerado de algunos días festivos*. Diario Oficial No. 36.402.
- Congreso de la República de Colombia. (2012, 17 de octubre). *Ley Estatutaria 1581 de 2012: Por la cual se dictan disposiciones generales para la protección de datos personales*. Diario Oficial No. 48.587.
- Congreso de la República de Colombia. (2021, 15 de julio). *Ley 2101 de 2021: Por medio de la cual se reduce la jornada laboral semanal de manera gradual, sin disminuir el salario de los trabajadores y se dictan otras disposiciones*. Diario Oficial No. 51.736.
- Congreso de la República de Colombia. (2025, 25 de junio). *Ley 2466 de 2025: Por medio de la cual se modifica parcialmente normas laborales y se adopta una reforma laboral para el trabajo decente y digno en Colombia*. Diario Oficial No. 53.163.
- Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. In *Proceedings of the 10th ACM Conference on Recommender Systems (RecSys '16)* (pp. 191–198). Association for Computing Machinery. https://doi.org/10.1145/2959100.2959190
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In *2009 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848
- Departamento Administrativo Nacional de Estadística [DANE]. (2026). *División Político-Administrativa de Colombia — DIVIPOLA (`gdxc-w37w`)* [Conjunto de datos]. Portal de Datos Abiertos de Colombia. https://www.datos.gov.co/resource/gdxc-w37w
- Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C., & Garcia, R. (2001). Incorporating second-order functional knowledge for better option pricing. In *Advances in Neural Information Processing Systems* (Vol. 13, pp. 472–478). MIT Press.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning (ICML)* (Vol. 70, pp. 1321–1330). PMLR.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90
- He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. In *Proceedings of the 26th International Conference on World Wide Web (WWW '17)* (pp. 173–182). International World Wide Web Conferences Steering Committee. https://doi.org/10.1145/3038912.3052569
- Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 1314–1324). IEEE. https://doi.org/10.1109/ICCV.2019.00140
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, *22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (Vol. 37, pp. 448–456). PMLR.
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, *20*(4), 422–446. https://doi.org/10.1145/582415.582418
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *3rd International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6980
- Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica*, *46*(1), 33–50. https://doi.org/10.2307/1913643
- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer*, *42*(8), 30–37. https://doi.org/10.1109/MC.2009.263
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. In *5th International Conference on Learning Representations (ICLR 2017)*. https://openreview.net/forum?id=Skq89Scxx
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *7th International Conference on Learning Representations (ICLR 2019)*. https://openreview.net/forum?id=Bkg6RiCqY7
- McCulloch, W. S., & Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. *The Bulletin of Mathematical Biophysics*, *5*(4), 115–133. https://doi.org/10.1007/BF02478259
- Mehra, A. (2024). *Travel recommendation dataset (India travel recommender system dataset)* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset
- Ministerio de Transporte de Colombia. (2013, 6 de febrero). *Resolución 315 de 2013: Por la cual se adoptan unas medidas para garantizar la seguridad en el transporte público terrestre automotor y se dictan otras disposiciones*. Diario Oficial No. 48.696.
- Ministerio de Transporte de Colombia. (2015, 26 de mayo). *Decreto 1079 de 2015: Por medio del cual se expide el Decreto Único Reglamentario del Sector Transporte*. Diario Oficial No. 49.523.
- Ministerio de Transporte de Colombia. (2022, 12 de julio). *Resolución 40595 de 2022: Por la cual se adopta la metodología para el diseño, implementación y verificación de los Planes Estratégicos de Seguridad Vial*. Diario Oficial No. 52.093.
- Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. In *Proceedings of the 27th International Conference on Machine Learning (ICML-10)* (pp. 807–814). Omnipress.
- Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. In *Proceedings of the 30th International Conference on Machine Learning (ICML)* (Vol. 28, pp. 1310–1318). PMLR.
- Prechelt, L. (1998). Early stopping—but when? In G. B. Orr & K.-R. Müller (Eds.), *Neural networks: Tricks of the trade* (pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3
- Presidencia de la República de Colombia. (1970, 4 de agosto). *Decreto 1393 de 1970: Por el cual se expide el Estatuto Nacional del Transporte Terrestre Automotor*. Diario Oficial No. 33.139.
- Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, *65*(6), 386–408. https://doi.org/10.1037/h0042519
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, *323*(6088), 533–536. https://doi.org/10.1038/323533a0
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, *15*(56), 1929–1958. http://jmlr.org/papers/v15/srivastava14a.html
- Superintendencia de Transporte [SuperTransporte]. (2026). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera (`eh75-8ah6`)* [Conjunto de datos]. Portal de Datos Abiertos de Colombia. https://www.datos.gov.co/resource/eh75-8ah6
- Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the inception architecture for computer vision. In *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 2818–2826). IEEE. https://doi.org/10.1109/CVPR.2016.308
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)* (Vol. 97, pp. 6105–6114). PMLR.
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, *9*(86), 2579–2605. http://jmlr.org/papers/v9/vandermaaten08a.html
- Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumaran, A., Lichan, E., Chi, E. H., & Sathiamoorthy, M. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. In *Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19)* (pp. 269–277). Association for Computing Machinery. https://doi.org/10.1145/3298689.3346996
