# Sistema Integrado de Transporte Inteligente (RN-T3)

Trabajo 3 de **Redes neuronales y algoritmos bioinspirados** — Universidad Nacional de Colombia, Sede Medellín.

Proyecto de aplicación de redes neuronales a tres problemas relacionados con el transporte inteligente: pronóstico de demanda y planificación de flota, detección de conducción distractiva mediante visión artificial y recomendación personalizada de destinos turísticos.

| Recurso | Enlace |
|---|---|
| Repositorio | https://github.com/Nsja2806/RN-T3 |
| Reporte técnico | [`reporte tecnico`](https://nsja2806.github.io/RN-T3/) |
| Aplicación web | [`App web`](https://pronosticodedemandayseguridadvial.streamlit.app) |
| Video promocional | [`video promocional`](https://youtu.be/4MeD7MaRfMg) |

**Integrantes:** Salome Murillo Gaviria, Nicolas David Zambrano Murcia, Oky Ruiz De La Rosa y Andrés Pérez Cano.

---
## Videos de contribución individual:
| Integrante | Enlace |
|---|---|
| Salome Murillo Gaviria | [`Video de contribución 1`](https://youtu.be/3asRyXz3KGI) |
| Nicolas David Zambrano Murcia | [`Video de contribución 2`](link) |
| Oky Ruiz De La Rosa | [`Video de contribución 3`](https://youtu.be/-SBm6jv3L_k?si=n3I2Z60royxUcROo) |
| Andrés Pérez Cano | [`Video de contribución 4`](link) |


---

## Descripción del proyecto

RN-T3 es un sistema que reúne tres módulos basados en redes neuronales y técnicas de aprendizaje automático. Cada módulo aborda un problema diferente y cuenta con sus propios procesos de preparación de datos, entrenamiento y evaluación.

### Módulo 1. Pronóstico de demanda y planificación de flota

Desarrolla modelos para pronosticar la demanda diaria de pasajeros en rutas intermunicipales y apoyar la toma de decisiones sobre la asignación de buses y conductores.

Se comparan modelos de referencia y arquitecturas neuronales, incluyendo:

- Naive estacional.
- Regresión Ridge.
- Perceptrón multicapa (MLP).
- Red neuronal recurrente GRU.

La evaluación considera métricas de error como MAE, RMSE y MASE, además de la pérdida Pinball para el pronóstico cuantílico.

### Módulo 2. Clasificación de conducción distractiva

Implementa un sistema de clasificación de imágenes para identificar comportamientos asociados con la conducción distractiva.

Se consideran cinco categorías:

- `safe_driving`
- `texting_phone`
- `talking_phone`
- `turning`
- `other_activities`

Se comparan una CNN desarrollada para el proyecto y una arquitectura ResNet18 mediante *Transfer Learning*. También se utiliza Grad-CAM para visualizar las regiones de las imágenes que influyen en las predicciones del modelo.

### Módulo 3. Recomendación personalizada de destinos turísticos

Desarrolla un sistema de recomendación de destinos turísticos a partir de información de usuarios, preferencias e interacciones.

Se comparan tres enfoques:

- Popularidad.
- Factorización de matrices (MF).
- Arquitectura neuronal Two-Tower.

Se evalúa el rendimiento mediante métricas de ranking como Precision@K, Recall@K, NDCG@K y Coverage@K. También se estudian escenarios de *cold-start*, diversidad de recomendaciones y segmentación de campañas.

---

## Resultados principales

Los siguientes resultados corresponden a las evaluaciones experimentales documentadas para cada módulo.

| Módulo | Modelo | Resultados principales |
|---|---|---|
| M1 — Demanda | GRU | MAE: 292.19 ± 8.69; RMSE: 476.18 ± 11.26; MASE: 1.0780 ± 0.0382 |
| M2 — Visión | ResNet18 | Accuracy: 0.8079 ± 0.0278; Macro-F1: 0.8129 ± 0.0265 |
| M3 — Recomendación | Two-Tower | Precision@5: 0.00107 ± 0.00059; Recall@5: 0.00534 ± 0.00293; NDCG@5: 0.00336 ± 0.00190 |

En las evaluaciones de los modelos principales se utilizaron 30 semillas independientes para analizar la variabilidad de los resultados.

Los resultados completos, las comparaciones entre modelos y el análisis de los experimentos se encuentran en los reportes técnicos.

---

## Instalación

Se requiere Python y las dependencias declaradas en `requirements.txt`.

**Linux y macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Para comprobar que el proyecto funciona correctamente:

```bash
pytest -q
```

Las dependencias principales incluyen:

- PyTorch y Torchvision.
- NumPy, Pandas y SciPy.
- Scikit-learn y Statsmodels.
- Matplotlib y Seaborn.
- Streamlit.
- OpenCV y Pillow.
- PyYAML y PyArrow.



---

## Datos

Los datos originales de los módulos no se encuentran versionados directamente en el repositorio. Cada módulo requiere sus respectivos archivos de entrada para ejecutar el preprocesamiento y los experimentos.

Las fuentes y sitios para descargar los datos de cada módulo:

- **M1:** [datos abiertos relacionados con el transporte y la identificación de rutas.](https://www.datos.gov.co/Transporte/Operaci-n-de-pasajeros-y-despacho-de-veh-culos-en-/eh75-8ah6/about_data)
- **M2:** [Multi-Class Driver Behavior Image Dataset.](https://data.mendeley.com/datasets/mzb4b6dff3/1)
- **M3:** [Personalized Travel Recommendations Dataset.](https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset)

Los datos procesados se organizan dentro de `data/processed/`, mientras que los datos originales deben ubicarse en las rutas correspondientes dentro de `data/raw/`.

---

## Ejecución

El proyecto cuenta con un punto de entrada unificado mediante `run.py`, que permite ejecutar los procesos de preprocesamiento, análisis exploratorio, entrenamiento, evaluación y despliegue de la aplicación.

### Preprocesamiento

```bash
python run.py preprocess --module m1
python run.py preprocess --module m2
python run.py preprocess --module m3
```

### Análisis exploratorio

```bash
python run.py eda --module m1
python run.py eda --module m2
python run.py eda --module m3
```

### Entrenamiento

El entrenamiento permite utilizar diferentes modos de ejecución:

- `demo`: ejecución rápida de demostración.
- `single`: entrenamiento con una semilla.
- `eval30`: evaluación con 30 semillas.
- `hpo`: búsqueda de hiperparámetros, disponible en M1 y M3.

Ejemplos:

```bash
# Módulo 1
python run.py train --module m1 --mode demo

# Módulo 2
python run.py train --module m2 --mode single --seed 42

# Módulo 3
python run.py train --module m3 --mode eval30
```

### Evaluación

```bash
python run.py evaluate --module m1
python run.py evaluate --module m2
python run.py evaluate --module m3
```

### Aplicación integrada

Para iniciar la aplicación interactiva desarrollada con Streamlit:

```bash
python run.py app
```

La aplicación integra las funcionalidades de los tres módulos en una interfaz común.

---

## Reproducibilidad

El proyecto incorpora mecanismos para facilitar la repetición de los experimentos y mantener consistencia entre ejecuciones:

- Configuración de parámetros mediante archivos YAML en `config/`.
- Control de semillas aleatorias.
- Posibilidad de modificar parámetros desde la línea de comandos mediante `--override`.
- Evaluación estadística con 30 semillas independientes.
- Organización de modelos entrenados, métricas y figuras en directorios específicos.

La semilla base y los parámetros generales se encuentran en `config/base.yaml`. Cada módulo cuenta con su propio archivo de configuración.

---

## Estructura del repositorio

| Ruta | Descripción |
|---|---|
| `app/` | Aplicación web integrada desarrollada con Streamlit. |
| `app/pages/` | Interfaces de los tres módulos. |
| `config/` | Configuraciones YAML globales y específicas. |
| `data/raw/` | Ubicación de los datos originales. |
| `data/processed/` | Datos procesados utilizados por los modelos. |
| `models/` | Pesos entrenados, hiperparámetros y artefactos de inferencia. |
| `reports/` | Reportes técnicos, figuras, métricas y auditorías. |
| `reports/figures/` | Visualizaciones experimentales de cada módulo. |
| `reports/metrics/` | Resultados de entrenamiento y evaluación. |
| `src/modulo1_demanda/` | Implementación del pronóstico de demanda y planificación de flota. |
| `src/modulo2_vision/` | Implementación de visión artificial y seguridad vial. |
| `src/modulo3_recsys/` | Implementación del recomendador de destinos. |
| `src/utils/` | Utilidades compartidas de configuración, semillas y registro de métricas. |
| `tests/` | Pruebas automatizadas de los tres módulos. |
| `run.py` | Punto de entrada unificado para ejecutar experimentos y aplicación. |
| `requirements.txt` | Dependencias del proyecto. |


---

**Universidad Nacional de Colombia — Facultad de Minas**  
**Redes Neuronales y Algoritmos Bioinspirados — 2026-02**
