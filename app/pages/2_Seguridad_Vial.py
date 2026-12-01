"""Página Streamlit del Módulo 2: Seguridad Vial y Detección de Distracción.

Contrato de interfaz:
    - Importa únicamente funciones puras desde ``src/modulo2_vision/predict.py``.
    - Lee parámetros por defecto (umbral de alerta, clases) desde ``config/m2_vision.yaml``.
    - Opera 100% offline leyendo pesos de ``models/m2/``; no reentrena y no guarda las imágenes que se suben.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo2_vision.predict import load_artifacts, predict_driver_state
from src.utils.config import load_module_config


@st.cache_resource(show_spinner="Cargando el modelo del Módulo 2 (offline)...")
def get_cached_artifacts() -> Dict[str, Any]:
    return load_artifacts()


def render_page() -> None:
    st.set_page_config(page_title="M2: Seguridad Vial", page_icon="🛡️", layout="wide")
    cfg = load_module_config("m2")
    alert_cfg = cfg["alerting"]

    st.title("🛡️ Módulo 2: Clasificación de Conducción Distractiva (Grad-CAM)")
    st.caption(cfg["module"]["description"])

    try:
        art = get_cached_artifacts()
    except FileNotFoundError as exc:
        st.error(f"No se encontraron los pesos del modelo: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Configuración de alerta")
        grouping = st.radio(
            "¿Qué cuenta como distracción?",
            list(alert_cfg["alert_groupings"].keys()),
            format_func=lambda k: {"A_turning_sin_alerta": "A: solo teléfono (texting y talking)",
                                   "B_turning_con_alerta": "B: teléfono y giro (turning)"}.get(k, k),
        )
        threshold = st.slider("Umbral de probabilidad de distracción", 0.02, 0.98,
                              float(alert_cfg["distraction_prob_threshold"]), 0.01)
        st.caption("Umbral óptimo = C_FP / (C_FP + C_FN). Con una omisión 5 veces más costosa que una falsa alarma "
                   "(supuesto), da 1/6 ≈ 0.17. Más bajo: más alertas y menos omisiones.")
        show_cam = st.checkbox("Mostrar mapa de calor Grad-CAM", value=True)

    file = st.file_uploader("Cargar imagen de cabina (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if art["calibration_warning"]:
        st.warning(art["calibration_warning"])
    if file is None:
        st.info("Sube una imagen de la cabina para ver la clase, las probabilidades y la decisión de alerta. "
                "La imagen se procesa en memoria y no se guarda.")
        return

    out = predict_driver_state(file, include_gradcam=show_cam, threshold=threshold, config=cfg,
                               artifacts=art, grouping=grouping)

    if out["alert"]:
        st.error(f"🚨 ALERTA: P(distracción) = {out['p_distraction']:.2f} ≥ umbral {out['threshold']:.2f}")
    else:
        st.success(f"✅ Sin alerta: P(distracción) = {out['p_distraction']:.2f} < umbral {out['threshold']:.2f}")
    st.markdown(f"**Clase más probable:** `{out['class_name']}`  ·  "
                f"clases que cuentan como distracción: {', '.join(f'`{c}`' for c in out['alert_classes'])}")

    left, right = st.columns(2)
    left.image(out["input_image"], caption="Imagen preprocesada (224×224)", use_container_width=True)
    if show_cam and out["gradcam_overlay"] is not None:
        right.image(out["gradcam_overlay"], caption="Grad-CAM de la clase predicha (rojo = más influyó)",
                    use_container_width=True)

    st.subheader("Probabilidades por clase (calibradas)")
    st.bar_chart(pd.Series(out["probabilities"], name="probabilidad"))

    with st.expander("Cómo leer este resultado y sus límites"):
        st.markdown(
            f"- El modelo es **{art['arch']}** ajustado sobre un dataset de conductores de Dhaka; "
            f"semilla del checkpoint {art['checkpoint_seed']}, Macro-F1 de validación {art['val_macro_f1']:.2f}.\n"
            f"- Las probabilidades se calibraron con una temperatura T = {out['temperature']:.2f}, ajustada con validación.\n"
            "- **No está validado para una flota colombiana**: otros vehículos, cámaras y luz pueden cambiar el resultado.\n"
            "- Grad-CAM muestra dónde se apoyó el modelo; es una pista, no una prueba de que decida por buenas razones.\n"
            "- Una sola foto no es una secuencia de video: una alerta real debería exigir varios cuadros seguidos."
        )


if __name__ == "__main__":
    render_page()
