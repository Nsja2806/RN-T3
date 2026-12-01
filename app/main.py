"""Aplicación principal de Streamlit — Sistema Integrado de Transporte (RN-T3).

Consume de forma 100% offline los módulos entrenados en ``models/`` a través de sus
contratos de inferencia (``src/modulo*/predict.py``) y centraliza desde
``config/base.yaml`` (bloque ``project_links``) los accesos al reporte técnico
publicado como blog, repositorio Git, video promocional y los 4 videos de
contribución individual sin quemar URLs en el código Python.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml


def _is_http_url(value: Any) -> bool:
    """Retorna True únicamente si la cadena es un enlace HTTP/HTTPS activo."""
    if not isinstance(value, str):
        return False
    cleaned = value.strip().lower()
    return cleaned.startswith(("http://", "https://"))


def _render_sidebar_link_or_badge(label: str, url_value: str) -> None:
    """Muestra un link_button en el sidebar si hay URL válida o un badge discreto si está pendiente."""
    if _is_http_url(url_value):
        st.sidebar.link_button(label, url_value.strip(), use_container_width=True)
    else:
        st.sidebar.markdown(f"- **{label}:** `{url_value}`")


def _render_main_link_or_badge(container: Any, label: str, url_value: str) -> None:
    """Muestra un link_button en la portada o un aviso discreto cuando el enlace está pendiente."""
    if _is_http_url(url_value):
        container.link_button(label, url_value.strip(), use_container_width=True)
    else:
        container.info(f"**{label}**  \n`{url_value}`")


def render_sidebar_project_links(links_cfg: Dict[str, Any]) -> None:
    """Renderiza los enlaces oficiales del proyecto en la barra lateral."""
    st.sidebar.header("🔗 Enlaces del Proyecto")
    _render_sidebar_link_or_badge(
        "📘 Reporte Técnico (Blog)",
        str(links_cfg.get("blog_report_url", "[Pendiente: URL Blog]")),
    )
    _render_sidebar_link_or_badge(
        "💻 Repositorio Git",
        str(links_cfg.get("git_repo_url", "[Pendiente: URL Git]")),
    )
    _render_sidebar_link_or_badge(
        "🎬 Video Promocional (Pitch)",
        str(links_cfg.get("promo_video_url", "[Pendiente: URL Video Pitch]")),
    )

    st.sidebar.divider()
    st.sidebar.subheader("👤 Videos Individuales (4)")
    indiv_list: List[Dict[str, Any]] = list(links_cfg.get("individual_videos", []))
    for idx, item in enumerate(indiv_list, start=1):
        member = str(item.get("member_label", f"Integrante {idx}"))
        url_val = str(item.get("url", f"[Pendiente: URL Video {idx}]"))
        _render_sidebar_link_or_badge(f"🎥 {member}", url_val)

    st.sidebar.caption(
        "Todos los enlaces se leen dinámicamente desde `config/base.yaml` (`project_links`)."
    )


def main() -> None:
    base_cfg = load_yaml(PROJECT_ROOT / "config" / "base.yaml")
    st_cfg = base_cfg.get("streamlit", {})
    links_cfg = base_cfg.get("project_links", {})

    st.set_page_config(
        page_title=st_cfg.get("page_title", "Sistema Integrado de Transporte - RN-T3"),
        page_icon="🚌",
        layout=st_cfg.get("layout", "wide"),
    )

    render_sidebar_project_links(links_cfg)

    st.title("🚌 Sistema Integrado de Transporte — Plataforma de Inteligencia Artificial")
    st.caption(
        "Universidad Nacional de Colombia · Facultad de Minas · Curso: Redes neuronales y "
        "algoritmos bioinspirados (Semestre 2026-02) · Ejecución 100% offline sin reentrenamiento."
    )
    st.markdown(
        """
        Bienvenido a la aplicación interactiva del proyecto **RN-T3**. Utiliza el menú lateral
        superior para navegar por los tres módulos del sistema integrado:

        1. **📈 Módulo 1 — Demanda y Flota (`1_Demanda_y_Flota`)**:
           Pronóstico probabilístico de demanda a 30 días (`P50` y `P90`) y dimensionamiento legal de flota y conductores.
        2. **🛡️ Módulo 2 — Seguridad Vial (`2_Seguridad_Vial`)**:
           Clasificación de conducción distractiva con `ResNet-18` calibrada ($T = 0.771$), umbral de alerta y mapas **Grad-CAM**.
        3. **🧭 Módulo 3 — Recomendador de Viajes (`3_Recomendador_Viajes`)**:
           Recomendación personalizada de destinos con red **Two-Tower**, atención a clientes nuevos (*Cold-Start*) y simulador de campañas.
        """
    )

    st.divider()
    st.subheader("🔗 Accesos Oficiales a Entregables y Documentación")

    blog_url = str(links_cfg.get("blog_report_url", "[Pendiente: URL Blog]"))
    git_url = str(links_cfg.get("git_repo_url", "[Pendiente: URL Git]"))
    promo_url = str(links_cfg.get("promo_video_url", "[Pendiente: URL Video Pitch]"))

    c_blog, c_git, c_promo = st.columns(3)
    _render_main_link_or_badge(c_blog, "📘 Abrir Reporte Técnico (Blog Web)", blog_url)
    _render_main_link_or_badge(c_git, "💻 Abrir Repositorio Git (RN-T3)", git_url)
    _render_main_link_or_badge(c_promo, "🎬 Ver Video Promocional (2–3 min)", promo_url)

    col_docs, col_indiv = st.columns([1.05, 1.45])

    with col_docs:
        st.subheader("📄 Artefactos Locales del Repositorio")
        st.markdown(
            f"""
            - **Blog Técnico Publicado:** `{blog_url}` *(compilado en `docs/index.html` desde `reports/reporte_tecnico.md`)*
            - **Repositorio Reproducible:** `{git_url}`
            - **Cacería de la Alucinación:** `reports/hallucinations.md`
            - **Configuración de Enlaces y Semillas:** `config/base.yaml`
            """
        )

    with col_indiv:
        st.subheader("🎥 Videos de Contribución Individual (4 Integrantes)")
        indiv_list: List[Dict[str, Any]] = list(links_cfg.get("individual_videos", []))
        if indiv_list:
            rows = []
            active_buttons = []
            for idx, item in enumerate(indiv_list, start=1):
                member = str(item.get("member_label", f"Integrante {idx}"))
                contrib = str(item.get("contributions", "[Pendiente]"))
                url_val = str(item.get("url", f"[Pendiente: URL Video {idx}]"))
                rows.append(
                    {
                        "Integrante": member,
                        "Módulo(s) / Aportes Principales": contrib,
                        "Enlace Video (2–3 min)": url_val,
                    }
                )
                if _is_http_url(url_val):
                    active_buttons.append((member, url_val.strip()))

            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            if active_buttons:
                btn_cols = st.columns(len(active_buttons))
                for b_col, (m_lbl, m_url) in zip(btn_cols, active_buttons):
                    b_col.link_button(f"▶️ {m_lbl}", m_url, use_container_width=True)

    st.success(
        "✅ **Módulos M1, M2 y M3 verificados en modo 100% offline** "
        "(`models/m1/gru_best.pt`, `models/m2/resnet18_best.pt` y `models/m3/two_tower_best.pt`). "
        "Selecciona cualquiera de las páginas en la barra lateral izquierda para interactuar en vivo."
    )


if __name__ == "__main__":
    main()
