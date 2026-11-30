"""Página interactiva en Streamlit del Módulo 3: Recomendador de Viajes y Campañas.

Contrato estricto de interfaz (AGENTS.md — Reglas 4 y 5):
    - Importa únicamente funciones puras desde ``src/modulo3_recsys/predict.py`` y
      ``src/modulo3_recsys/business_campaign.py``.
    - Usa ``@st.cache_resource`` y ``@st.cache_data`` para mantener modelos, embeddings y
      reportes en memoria sin reentrenar ni descargar nada desde Internet.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.business_campaign import simulate_single_destination_campaign
from src.modulo3_recsys.predict import (
    infer_travel_group,
    load_artifacts,
    load_precomputed_reports,
    recommend_for_existing_user,
    recommend_for_new_user,
)
from src.utils.config import resolve_path


@st.cache_resource(show_spinner="Cargando modelos M3 (Two-Tower, MF, Popularidad) y catálogo offline...")
def get_cached_m3_artifacts() -> Dict[str, Any]:
    return load_artifacts()


@st.cache_data(show_spinner=False)
def get_cached_m3_reports() -> Dict[str, Any]:
    return load_precomputed_reports()


def _render_destination_cards(rec_df: pd.DataFrame, max_cards: int = 5) -> None:
    """Muestra tarjetas compactas para los primeros destinos del Top-K."""
    top_slice = rec_df.head(min(max_cards, len(rec_df)))
    cols = st.columns(len(top_slice))
    for col, (_, row) in zip(cols, top_slice.iterrows()):
        match_badge = "✅ Afinidad declarada" if bool(row["MatchesPreference"]) else "🧭 Exploración"
        with col:
            st.markdown(
                f"**#{int(row['Rank'])} — {row['Name']}**  \n"
                f"`ID {int(row['DestinationID'])}` · *{row['State']}*  \n"
                f"🏷️ **{row['Type']}** | 🗓️ `{row['BestTimeToVisit']}`  \n"
                f"⭐ Catálogo: `{float(row['Popularity']):.2f}`  \n"
                f"📈 Score: `{float(row['Score']):.3f}` (`p={float(row['PredictedProb']):.3f}`)  \n"
                f"{match_badge}"
            )


def render_page() -> None:
    st.set_page_config(
        page_title="M3: Recomendador de Viajes y Campañas",
        page_icon="🧭",
        layout="wide",
    )

    artifacts = get_cached_m3_artifacts()
    reports = get_cached_m3_reports()
    cfg = artifacts["config"]
    ctx = artifacts["ctx"]
    rec_cfg = cfg["recommendation"]
    camp_cfg = cfg["campaign_business"]

    st.title("🧭 Módulo 3: Recomendador Personalizado de Destinos y Optimización de Campañas")
    st.caption(
        "Arquitectura Neuronal Two-Tower + Factorización de Matrices + Popularidad — "
        "Inferencia 100% offline con soporte nativo para usuarios nuevos (Cold-Start) y simulación de ROI."
    )

    # -------------------------------------------------------------------------
    # Barra lateral: controles globales de Top-K y supuestos de campaña
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Controles Globales M3")
        k_selected = st.slider(
            "Top-K destinos a recomendar",
            min_value=1,
            max_value=20,
            value=int(rec_cfg["default_k"]),
            step=1,
            help="Cantidad de destinos recomendados (enmascarando siempre los destinos ya vistos en train).",
        )

        st.divider()
        st.subheader("💰 Parámetros Económicos de Campaña")
        avg_ticket_usd = st.number_input(
            "Ticket promedio por reserva (USD)",
            min_value=20.0,
            max_value=2000.0,
            value=float(camp_cfg["avg_ticket_value_usd"]),
            step=10.0,
        )
        discount_rate = st.slider(
            "Descuento promocional (%)",
            min_value=0,
            max_value=50,
            value=int(round(100.0 * float(camp_cfg["discount_rate"]))),
            step=1,
            format="%d%%",
        )
        cost_per_contact = st.number_input(
            "Costo unitario por contacto (USD)",
            min_value=0.05,
            max_value=20.0,
            value=float(camp_cfg["cost_per_contact_usd"]),
            step=0.05,
            format="%.2f",
        )

    tab_existing, tab_cold, tab_business = st.tabs(
        [
            "👤 Modo 1: Usuario Existente",
            "🆕 Modo 2: Perfil Nuevo (Cold-Start)",
            "📊 Analítica, Negocio y Figuras",
        ]
    )

    # =========================================================================
    # TAB 1: MODO USUARIO EXISTENTE
    # =========================================================================
    with tab_existing:
        users_df = ctx.users_df
        user_labels: Dict[str, int] = {}
        for _, u_row in users_df.iterrows():
            uid = int(u_row["UserID"])
            u_idx = int(u_row["user_idx"])
            t_cnt = int(ctx.train_user_counts[u_idx])
            lbl = (
                f"UserID {uid:03d} — {u_row['Name']} | {u_row['TravelGroup']} | "
                f"Prefs: [{u_row['Preferences']}] | Train={t_cnt}"
            )
            user_labels[lbl] = uid

        col_sel_u, col_sel_m = st.columns([2.2, 1.2])
        with col_sel_u:
            # Por defecto elegir un usuario con >= 2 interacciones en train para mostrar historial rico
            default_idx = 0
            for idx_pos, uid_val in enumerate(user_labels.values()):
                if int(ctx.train_user_counts[artifacts["user_id_to_idx"][uid_val]]) >= 2:
                    default_idx = idx_pos
                    break
            picked_user_label = st.selectbox(
                "Selecciona un usuario registrado del catálogo (N = 999)",
                options=list(user_labels.keys()),
                index=default_idx,
            )
            selected_uid = user_labels[picked_user_label]

        with col_sel_m:
            model_display_map = {
                "Two-Tower (Neuronal Híbrido — Ganador)": "two_tower",
                "MF — Factorización de Matrices (PyTorch)": "mf",
                "Popularidad Global (Baseline estático)": "popularity",
            }
            picked_model_label = st.selectbox(
                "Modelo de recomendación",
                options=list(model_display_map.keys()),
                index=0,
            )
            selected_model_key = model_display_map[picked_model_label]

        res_existing = recommend_for_existing_user(
            user_id=selected_uid,
            k=k_selected,
            model_name=selected_model_key,
            config=cfg,
            artifacts=artifacts,
        )
        prof = res_existing["profile"]
        hist_df: pd.DataFrame = res_existing["history_df"]
        rec_df: pd.DataFrame = res_existing["recommendations_df"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Usuario Seleccionado",
            f"ID {prof['UserID']} ({prof['Name']})",
            delta=f"Género: {prof['Gender']}",
            delta_color="off",
        )
        m2.metric(
            "Grupo de Viaje (TravelGroup)",
            str(prof["TravelGroup"]),
            delta=f"{prof['NumberOfAdults']} adulto(s), {prof['NumberOfChildren']} niño(s)",
            delta_color="off",
        )
        m3.metric(
            "Preferencias Declaradas",
            str(prof["Preferences"]),
            delta=f"Rol: {prof['user_split_role']}",
            delta_color="off",
        )
        pref_hits = int(rec_df["MatchesPreference"].sum())
        m4.metric(
            "Historial en Train (Enmascarado)",
            f"{prof['train_interactions_count']} destino(s)",
            delta=f"Coincidencia Prefs en Top-{k_selected}: {pref_hits}/{k_selected}",
            delta_color="off",
        )

        st.subheader(f"🎯 Top-{k_selected} Destinos Recomendados ({picked_model_label})")
        _render_destination_cards(rec_df, max_cards=5)

        st.dataframe(rec_df, width="stretch", hide_index=True)

        col_hist, col_dl = st.columns([3, 1])
        with col_dl:
            st.download_button(
                label=f"⬇️ Descargar Top-{k_selected} (CSV)",
                data=rec_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"m3_recs_user_{selected_uid}_{selected_model_key}_top{k_selected}.csv",
                mime="text/csv",
            )
        with col_hist:
            st.caption(
                "Nota anti-fuga: todos los destinos con `split == 'train'` fueron enmascarados con `-inf` "
                "y tienen probabilidad cero de aparecer en la lista recomendada."
            )

        st.subheader("🧳 Historial Observado del Usuario (`train` + particiones retenidas)")
        if hist_df.empty:
            st.info(
                "Este usuario pertenece al grupo de catálogo con 0 interacciones registradas (Cold-Start puro)."
            )
        else:
            st.dataframe(hist_df, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: MODO PERFIL NUEVO (COLD-START)
    # =========================================================================
    with tab_cold:
        st.markdown(
            "Simula en tiempo real la llegada de un **cliente nuevo sin `UserID` previo**: la Torre de Usuario "
            "fija `Embedding(UserID) = 0` (entrenada con `user_id_dropout = 0.20`) y proyecta el perfil "
            "demográfico y de preferencias en el mismo espacio latente $\\mathbb{R}^{64}$ de los 1,000 destinos."
        )

        all_categories: List[str] = [str(c) for c in cfg["data"]["destination_categories"]]
        c_f1, c_f2, c_f3, c_f4 = st.columns([2.2, 1.0, 1.0, 1.0])
        with c_f1:
            new_prefs = st.multiselect(
                "Categorías de interés del viajero",
                options=all_categories,
                default=["Beach", "Historical"],
            )
        with c_f2:
            new_gender = st.selectbox("Género", options=["Female", "Male"], index=0)
        with c_f3:
            new_adults = st.number_input("Adultos", min_value=1, max_value=4, value=2, step=1)
        with c_f4:
            new_children = st.number_input("Niños", min_value=0, max_value=4, value=1, step=1)

        inferred_tg = infer_travel_group(int(new_adults), int(new_children))
        st.info(
            f"🧬 **Grupo de viaje inferido automáticamente:** `{inferred_tg}` "
            f"(`HasChildren = {int(new_children) > 0}`, `{int(new_adults)}` adulto(s) y `{int(new_children)}` niño(s)) "
            f"| **Modo de inferencia:** `Two-Tower Cold-Start (UserID Embedding = 0)`."
        )

        if not new_prefs:
            st.warning("Selecciona al menos una categoría de preferencia para generar recomendaciones.")
        else:
            cold_rec_df = recommend_for_new_user(
                preferences=list(new_prefs),
                gender=new_gender,
                num_adults=int(new_adults),
                num_children=int(new_children),
                k=k_selected,
                config=cfg,
                artifacts=artifacts,
            )
            st.subheader(f"🌟 Top-{k_selected} Recomendaciones Cold-Start en Tiempo Real")
            _render_destination_cards(cold_rec_df, max_cards=5)
            st.dataframe(cold_rec_df, width="stretch", hide_index=True)

            st.download_button(
                label=f"⬇️ Descargar Recomendaciones Cold-Start Top-{k_selected} (CSV)",
                data=cold_rec_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"m3_cold_start_{inferred_tg.lower()}_top{k_selected}.csv",
                mime="text/csv",
            )

    # =========================================================================
    # TAB 3: ANALÍTICA, PREGUNTAS DE NEGOCIO Y FIGURAS
    # =========================================================================
    with tab_business:
        biz = reports.get("business")
        ev30 = reports.get("eval30")

        st.subheader("1. Evaluación Estadística en Test sobre 30 Semillas (`K = 5`)")
        if ev30:
            pop_ref = ev30["metadata"]["popularity_test_reference"]
            s_mf = ev30["summary"]["mf"]
            s_tt = ev30["summary"]["two_tower"]
            eval_table = pd.DataFrame(
                [
                    {
                        "Modelo": "Popularidad Global (Baseline 1)",
                        "Parámetros": 0,
                        "Precision@5": f"{pop_ref['precision@5']:.4f}",
                        "Recall@5": f"{pop_ref['recall@5']:.4f}",
                        "NDCG@5": f"{pop_ref['ndcg@5']:.4f}",
                        "Coverage@5": f"{100 * pop_ref['coverage@5']:.2f}%",
                        "Gini@5": f"{pop_ref['gini@5']:.4f}",
                    },
                    {
                        "Modelo": "MF — PyTorch (Baseline 2, 30 semillas)",
                        "Parámetros": int(s_mf["n_parameters"]["mean"]),
                        "Precision@5": f"{s_mf['precision@5']['mean']:.4f} ± {s_mf['precision@5']['std']:.4f}",
                        "Recall@5": f"{s_mf['recall@5']['mean']:.4f} ± {s_mf['recall@5']['std']:.4f}",
                        "NDCG@5": f"{s_mf['ndcg@5']['mean']:.4f} ± {s_mf['ndcg@5']['std']:.4f}",
                        "Coverage@5": f"{100 * s_mf['coverage@5']['mean']:.2f}% ± {100 * s_mf['coverage@5']['std']:.2f}%",
                        "Gini@5": f"{s_mf['gini@5']['mean']:.4f} ± {s_mf['gini@5']['std']:.4f}",
                    },
                    {
                        "Modelo": "Two-Tower Neuronal (30 semillas)",
                        "Parámetros": int(s_tt["n_parameters"]["mean"]),
                        "Precision@5": f"{s_tt['precision@5']['mean']:.4f} ± {s_tt['precision@5']['std']:.4f}",
                        "Recall@5": f"{s_tt['recall@5']['mean']:.4f} ± {s_tt['recall@5']['std']:.4f}",
                        "NDCG@5": f"{s_tt['ndcg@5']['mean']:.4f} ± {s_tt['ndcg@5']['std']:.4f}",
                        "Coverage@5": f"{100 * s_tt['coverage@5']['mean']:.2f}% ± {100 * s_tt['coverage@5']['std']:.2f}%",
                        "Gini@5": f"{s_tt['gini@5']['mean']:.4f} ± {s_tt['gini@5']['std']:.4f}",
                    },
                ]
            )
            st.dataframe(eval_table, width="stretch", hide_index=True)

        if biz:
            st.subheader("2. Respuestas Cuantitativas a las 3 Preguntas de Negocio")
            col_q1, col_q2 = st.columns(2)

            with col_q1:
                st.markdown("**Pregunta 1 — Usuarios Nuevos (`cold_start_test`, N = 60)**")
                q1_rows = []
                for s_info in biz["q1_cold_start_new_users"]["strategies"].values():
                    q1_rows.append(
                        {
                            "Estrategia": s_info["label"],
                            "NDCG@5": f"{s_info['ndcg@5']:.4f}",
                            "Recall@5": f"{s_info['recall@5']:.4f}",
                            "Coverage@5": f"{100 * s_info['coverage@5']:.2f}%",
                            "Gini@5": f"{s_info['gini@5']:.4f}",
                            "Match Prefs": f"{100 * s_info['preference_category_match_rate@5']:.1f}%",
                        }
                    )
                st.dataframe(pd.DataFrame(q1_rows), width="stretch", hide_index=True)

            with col_q2:
                st.markdown("**Pregunta 2 — Concentración Operativa (1,000 clientes/mes)**")
                q2_rows = []
                for m_info in biz["q2_demand_concentration_and_operations"]["models"].values():
                    op = m_info["operational_impact_1000_monthly_customers"]
                    top_d = op["most_recommended_destination"]
                    q2_rows.append(
                        {
                            "Modelo": m_info["label"],
                            "Coverage@5": f"{100 * m_info['coverage_by_k']['5']:.1f}%",
                            "Gini@5": f"{m_info['gini_by_k']['5']:.4f}",
                            "Clientes en Destino #1": f"{top_d['expected_monthly_customers']:.1f} ({top_d['Name']} #{top_d['DestinationID']})",
                            "Clientes en Top-5 Dests": f"{op['expected_customers_in_top5_destinations']:.1f}",
                            "Dests con 0 Demanda": f"{op['destinations_with_zero_demand']}/1000",
                        }
                    )
                st.dataframe(pd.DataFrame(q2_rows), width="stretch", hide_index=True)

            st.markdown("**Pregunta 3 — Simulador Interactivo de Campaña de un Solo Destino (`Two-Tower`)**")
            default_dest_id = int(
                biz["q3_single_destination_campaign"]["target_destination"]["DestinationID"]
            )
            dest_options = {
                f"ID {int(r['DestinationID']):04d} — {r['Name']} ({r['State']} | {r['Type']} | Pop {r['Popularity']:.2f})": int(
                    r["DestinationID"]
                )
                for _, r in ctx.destinations_df.iterrows()
            }
            default_dest_idx = list(dest_options.values()).index(default_dest_id)
            chosen_dest_lbl = st.selectbox(
                "Destino objetivo de la campaña promocional",
                options=list(dest_options.keys()),
                index=default_dest_idx,
            )
            live_camp = simulate_single_destination_campaign(
                artifacts=artifacts,
                config=cfg,
                target_destination_id=dest_options[chosen_dest_lbl],
                avg_ticket_usd=float(avg_ticket_usd),
                discount_rate=float(discount_rate) / 100.0,
                cost_per_contact_usd=float(cost_per_contact),
            )
            camp_rows = []
            for seg_info in live_camp["segments"].values():
                camp_rows.append(
                    {
                        "Segmento": f"Top {seg_info['segment_pct']:.0f}% Two-Tower (n={seg_info['audience_size_users']})",
                        "Prob. Afinidad Media": f"{seg_info['mean_predicted_affinity_prob']:.4f} (pob: {seg_info['population_mean_affinity_prob']:.4f})",
                        "Lift vs. Aleatoria": f"{seg_info['lift_vs_random']:.2f}x",
                        "Conv. Esperadas (Modelo vs Azar)": f"{seg_info['expected_conversions_targeted']:.2f} vs {seg_info['expected_conversions_random']:.2f}",
                        "Costo Contacto (USD)": f"${seg_info['campaign_contact_cost_usd']:,.2f}",
                        "Utilidad Neta (USD)": f"${seg_info['expected_net_profit_targeted_usd']:,.2f} (azar: ${seg_info['expected_net_profit_random_usd']:,.2f})",
                        "ROI Esperado": f"{seg_info['roi_targeted_pct']:.1f}% (azar: {seg_info['roi_random_pct']:.1f}%)",
                    }
                )
            st.dataframe(pd.DataFrame(camp_rows), width="stretch", hide_index=True)

        st.subheader("3. Arquitectura Neuronal y Figuras Diagnósticas del Módulo 3 (300 dpi)")
        paths_cfg = cfg["paths"]
        fig_specs = [
            (
                "fig_architecture",
                "Figura 00 — Diagrama de Arquitectura Neuronal Two-Tower (146,368 params) vs. MF (129,936 params)",
            ),
            (
                "fig_metrics_vs_k",
                "Figura 05 — Precision@K, Recall@K y NDCG@K en función de K",
            ),
            (
                "fig_coverage_concentration",
                "Figura 06 — Cobertura de Catálogo y Curva de Concentración de Recomendaciones",
            ),
            (
                "fig_embeddings_2d",
                "Figura 07 — Proyección t-SNE 2D de los Embeddings de 1,000 Destinos (Two-Tower)",
            ),
            (
                "fig_ablation_unification",
                "Figura 08 — Estudio de Ablación: Impacto de Unificar UserHistory y Reviews (30 semillas)",
            ),
            (
                "fig_macro_destination",
                "Figura 09 — Evaluación a Nivel de Macro-Destino (5 Categorías Base) frente a Azar Teórico",
            ),
        ]
        for f_key, f_caption in fig_specs:
            if f_key in paths_cfg:
                f_path = resolve_path(paths_cfg[f_key])
                if f_path.exists():
                    st.image(str(f_path), caption=f_caption, width="stretch")

        with st.expander("🔬 Ver figuras adicionales de EDA, HPO, Curvas y 30 Semillas"):
            extra_specs = [
                ("fig_long_tail", "Figura 01 — Dispersión de la Matriz y Cola Corta Sintética"),
                ("fig_hpo", "Figura 02 — Búsqueda de Hiperparámetros en Validación (12 configs/modelo)"),
                ("fig_learning_curves", "Figura 03 — Curvas de Aprendizaje (BCE y NDCG@5)"),
                ("fig_eval30", "Figura 04 — Distribución en 30 Semillas Independientes"),
            ]
            for f_key, f_caption in extra_specs:
                if f_key in paths_cfg:
                    f_path = resolve_path(paths_cfg[f_key])
                    if f_path.exists():
                        st.image(str(f_path), caption=f_caption, width="stretch")


if __name__ == "__main__":
    render_page()
