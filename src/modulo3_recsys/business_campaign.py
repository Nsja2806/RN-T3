"""Análisis cuantitativo de preguntas de negocio, casos cualitativos y figuras finales de M3.

Responsabilidad (100% offline sobre ``data/processed/m3/`` y ``models/m3/``):
    1. **Pregunta 1 — Usuarios nuevos (Cold-Start sobre ``cold_start_test.parquet``, N=60)**:
         - Compara (a) Popularidad global, (b) Filtrado por contenido puro (matching
           ``Preferences`` vs ``Type`` + desempate por ``Popularity``), (c) Red neuronal
           ``Two-Tower`` en modo Cold-Start (``Embedding(UserID)=0``) y (d) Híbrido
           Contenido + ``Two-Tower``.
    2. **Pregunta 2 — Concentración operativa de la demanda**:
         - Compara cobertura de catálogo, índice de Gini, curvas de concentración acumulada y
           simulación operativa de 1,000 clientes mensuales siguiendo el Top-5 para Popularidad,
           MF y Two-Tower.
    3. **Pregunta 3 — Campaña comercial de un solo destino**:
         - Puntúa los prospectos elegibles con ``Two-Tower`` ($\hat{p}_{u,i} = \sigma(\mathbf{e}_u^\top \mathbf{e}_i)$),
           selecciona los segmentos Top 10% y Top 20%, y estima conversiones esperadas, ingresos,
           utilidad neta, ROI y *lift* frente a una campaña aleatoria del mismo tamaño usando
           exclusivamente parámetros de ``config/m3_recsys.yaml``.
    4. **5 casos cualitativos distintos en ``test``**:
         - Perfiles variados en ``TravelGroup``, ``Preferences`` y número de interacciones en
           ``train``, contrastando su historial real con el Top-5 de ``Two-Tower``.
    5. **Generación de figuras faltantes a 300 dpi en ``reports/figures/m3/``**:
         - ``fig_m3_05_metricas_vs_k.png``
         - ``fig_m3_06_cobertura_concentracion.png``
         - ``fig_m3_07_embeddings_2d.png`` (proyección t-SNE 2D determinista de ``item_embeddings.npy``)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.evaluate import (
    MODEL_COLORS,
    MODEL_LABELS,
    compute_ranking_metrics_from_scores,
    gini_coefficient,
)
from src.modulo3_recsys.predict import (
    _sigmoid_np,
    load_artifacts,
    normalize_preferences_list,
    recommend_for_existing_user,
)
from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.seed import set_seed


def _pure_content_score_matrix(
    users_df: pd.DataFrame,
    destinations_df: pd.DataFrame,
    tiebreak_scale: float = 0.01,
) -> np.ndarray:
    """Puntúa pares ``(u, i)`` por coincidencia directa ``Preferences`` vs ``Type`` + desempate ``Popularity``."""
    pref_cols = [
        "pref_adventure",
        "pref_beach",
        "pref_city",
        "pref_historical",
        "pref_nature",
    ]
    type_cols = [
        "type_adventure",
        "type_beach",
        "type_city",
        "type_historical",
        "type_nature",
    ]
    u_pref = users_df[pref_cols].to_numpy(dtype=np.float64)  # [U, 5]
    i_type = destinations_df[type_cols].to_numpy(dtype=np.float64)  # [I, 5]
    match_matrix = np.matmul(u_pref, i_type.T)  # 1.0 si Type pertenece a Preferences, 0.0 si no
    pop_minmax = destinations_df["PopularityMinMax"].to_numpy(dtype=np.float64).reshape(1, -1)
    return match_matrix + float(tiebreak_scale) * pop_minmax


@torch.no_grad()
def _two_tower_pure_cold_score_matrix(artifacts: Mapping[str, Any]) -> np.ndarray:
    """Calcula puntajes ``Two-Tower`` forzando ``Embedding(UserID) = 0`` para todos los usuarios."""
    ctx = artifacts["ctx"]
    tt_model = artifacts["models"]["two_tower"]
    e_u_cold = tt_model.encode_users(user_features=ctx.user_features, user_idx=None)
    scores = torch.matmul(e_u_cold, artifacts["item_embeddings_tensor"].t())
    return scores.detach().cpu().numpy().astype(np.float64)


def evaluate_q1_cold_start(
    artifacts: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Pregunta 1: compara estrategias de recomendación sobre los 60 usuarios de ``cold_start_test``."""
    ctx = artifacts["ctx"]
    k_values = [int(k) for k in config["evaluation"]["k_values"]]
    tiebreak_scale = float(config["campaign_business"].get("content_matching_tiebreak_scale", 0.01))

    pop_scores = artifacts["models"]["popularity"].score_all_items(ctx.num_users)
    content_scores = _pure_content_score_matrix(
        ctx.users_df, ctx.destinations_df, tiebreak_scale=tiebreak_scale
    )
    tt_cold_scores = _two_tower_pure_cold_score_matrix(artifacts)
    hybrid_scores = (content_scores >= 1.0).astype(np.float64) + _sigmoid_np(tt_cold_scores)

    strategies_raw = {
        "popularity_global": ("Popularidad Global", pop_scores),
        "pure_content_matching": ("Contenido Puro (Preferences=Type + Pop.)", content_scores),
        "two_tower_cold_start": ("Two-Tower Cold-Start (UserID Emb = 0)", tt_cold_scores),
        "hybrid_content_two_tower": ("Híbrido (Filtro Contenido + Two-Tower)", hybrid_scores),
    }

    strategies_out: Dict[str, Any] = {}
    for key, (label, s_mat) in strategies_raw.items():
        res = compute_ranking_metrics_from_scores(
            score_matrix=s_mat,
            eval_users=ctx.cold_eval_users,
            ground_truth=ctx.cold_ground_truth,
            train_seen_matrix=ctx.train_seen_matrix,
            k_values=k_values,
            mask_seen_train=True,
        )
        # Tasa de alineación semántica Top-5 con las preferencias declaradas del usuario nuevo
        top5 = np.argsort(-s_mat[ctx.cold_eval_users], axis=1, kind="mergesort")[:, :5]
        pref_matches = 0
        total_slots = int(len(ctx.cold_eval_users) * 5)
        for row_i, u_idx in enumerate(ctx.cold_eval_users):
            u_prefs = normalize_preferences_list(
                [str(ctx.users_df.iloc[int(u_idx)]["Preferences"])], config=config
            )
            for item_idx in top5[row_i]:
                if str(ctx.destinations_df.iloc[int(item_idx)]["Type"]) in u_prefs:
                    pref_matches += 1

        k5 = res["by_k"]["5"]
        strategies_out[key] = {
            "label": label,
            "precision@5": k5["precision"],
            "recall@5": k5["recall"],
            "ndcg@5": k5["ndcg"],
            "coverage@5": k5["coverage"],
            "unique_items_recommended@5": k5["unique_items_recommended"],
            "gini@5": k5["gini"],
            "preference_category_match_rate@5": round(pref_matches / max(1, total_slots), 4),
            "by_k": res["by_k"],
        }

    # Añadir contexto de las 30 semillas en cold_start_test si m3_eval30.json existe
    eval30_path = resolve_path(config["paths"]["eval30_json"])
    eval30_cold_context = None
    if eval30_path.exists():
        ev30 = json.loads(eval30_path.read_text(encoding="utf-8"))
        tt_cs = ev30["summary"]["two_tower"]["ndcg@5_cold_start"]
        eval30_cold_context = {
            "two_tower_30seeds_ndcg@5_mean": round(float(tt_cs["mean"]), 6),
            "two_tower_30seeds_ndcg@5_std": round(float(tt_cs["std"]), 6),
            "two_tower_30seeds_ndcg@5_max": round(float(tt_cs["max"]), 6),
        }

    return {
        "n_cold_start_users": int(len(ctx.cold_eval_users)),
        "train_interactions_per_user": 0,
        "strategies": strategies_out,
        "eval30_cold_start_reference": eval30_cold_context,
    }


def evaluate_q2_demand_concentration(
    artifacts: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Pregunta 2: concentración de catálogo e impacto operativo sobre 1,000 clientes mensuales."""
    ctx = artifacts["ctx"]
    op_cfg = config["campaign_business"]["operational_simulation"]
    monthly_customers = int(op_cfg["monthly_active_customers"])
    k_op = int(op_cfg["top_k_considered"])
    cap_per_dest = int(op_cfg["reference_destination_monthly_capacity_pax"])
    k_values = [int(k) for k in config["evaluation"]["k_values"]]

    score_matrices = {
        "popularity": artifacts["models"]["popularity"].score_all_items(ctx.num_users),
        "mf": artifacts["models"]["mf"].score_all_items(),
        "two_tower": artifacts["models"]["two_tower"].score_all_items(
            ctx.user_features, ctx.item_features
        ),
    }

    models_concentration: Dict[str, Any] = {}
    rec_counts_k5: Dict[str, np.ndarray] = {}

    for m_key, s_mat in score_matrices.items():
        eval_res = compute_ranking_metrics_from_scores(
            score_matrix=s_mat,
            eval_users=ctx.test_eval_users,
            ground_truth=ctx.test_ground_truth,
            train_seen_matrix=ctx.train_seen_matrix,
            k_values=k_values,
            mask_seen_train=True,
        )

        sub = s_mat[ctx.test_eval_users].copy()
        sub[ctx.train_seen_matrix[ctx.test_eval_users]] = -np.inf
        topk_idx = np.argsort(-sub, axis=1, kind="mergesort")[:, :k_op]
        counts = np.bincount(topk_idx.ravel(), minlength=ctx.num_items)
        rec_counts_k5[m_key] = counts

        sorted_desc = np.sort(counts)[::-1]
        total_recs = max(1, int(counts.sum()))
        cum_share = np.cumsum(sorted_desc) / float(total_recs)

        # Simulación operativa: 1,000 clientes mensuales eligen 1 viaje dentro de su Top-5 recomendado
        expected_pax_per_dest = float(monthly_customers) * (counts.astype(np.float64) / float(total_recs))
        top1_item_idx = int(np.argmax(counts))
        top1_row = ctx.destinations_df.iloc[top1_item_idx]
        top1_pax = float(expected_pax_per_dest[top1_item_idx])
        top5_pax = float(np.sort(expected_pax_per_dest)[::-1][:5].sum())

        overloaded_mask = expected_pax_per_dest > float(cap_per_dest)
        n_overloaded = int(overloaded_mask.sum())
        overflow_pax = float(
            np.maximum(0.0, expected_pax_per_dest - float(cap_per_dest)).sum()
        )
        zero_demand_dests = int((counts == 0).sum())

        models_concentration[m_key] = {
            "label": MODEL_LABELS[m_key],
            "coverage_by_k": {
                str(k): eval_res["by_k"][str(k)]["coverage"] for k in k_values
            },
            "gini_by_k": {
                str(k): eval_res["by_k"][str(k)]["gini"] for k in k_values
            },
            "concentration_shares_at_k5": {
                "top_1pct_10_items_share_pct": round(100.0 * float(cum_share[9]), 2),
                "top_5pct_50_items_share_pct": round(100.0 * float(cum_share[49]), 2),
                "top_10pct_100_items_share_pct": round(100.0 * float(cum_share[99]), 2),
                "top_20pct_200_items_share_pct": round(100.0 * float(cum_share[199]), 2),
            },
            "operational_impact_1000_monthly_customers": {
                "monthly_customers": monthly_customers,
                "reference_capacity_per_destination_pax": cap_per_dest,
                "most_recommended_destination": {
                    "DestinationID": int(top1_row["DestinationID"]),
                    "Name": str(top1_row["Name"]),
                    "Type": str(top1_row["Type"]),
                    "State": str(top1_row["State"]),
                    "share_of_recommendations_pct": round(
                        100.0 * float(counts[top1_item_idx]) / float(total_recs), 2
                    ),
                    "expected_monthly_customers": round(top1_pax, 1),
                },
                "expected_customers_in_top5_destinations": round(top5_pax, 1),
                "destinations_exceeding_capacity": n_overloaded,
                "overflow_customers_above_capacity": round(overflow_pax, 1),
                "destinations_with_zero_demand": zero_demand_dests,
            },
        }

    summary_q2 = {
        "assumptions": {
            "evaluated_users_in_test": int(len(ctx.test_eval_users)),
            "catalog_destinations": ctx.num_items,
            "monthly_active_customers": monthly_customers,
            "top_k_considered": k_op,
            "reference_destination_monthly_capacity_pax": cap_per_dest,
        },
        "models": models_concentration,
    }
    return summary_q2, rec_counts_k5


@torch.no_grad()
def simulate_single_destination_campaign(
    artifacts: Mapping[str, Any],
    config: Mapping[str, Any],
    target_destination_id: Optional[int] = None,
    avg_ticket_usd: Optional[float] = None,
    discount_rate: Optional[float] = None,
    cost_per_contact_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Pregunta 3: simula una campaña promocional focalizada en un único destino usando ``Two-Tower``."""
    ctx = artifacts["ctx"]
    cb_cfg = config["campaign_business"]
    sc_cfg = cb_cfg["single_destination_campaign"]

    ticket = float(avg_ticket_usd if avg_ticket_usd is not None else cb_cfg["avg_ticket_value_usd"])
    disc = float(discount_rate if discount_rate is not None else cb_cfg["discount_rate"])
    c_contact = float(
        cost_per_contact_usd if cost_per_contact_usd is not None else cb_cfg["cost_per_contact_usd"]
    )
    r_open = float(sc_cfg["reach_open_rate"])
    r_ctr = float(sc_cfg["ctr_given_open"])
    r_conv_base = float(sc_cfg["conversion_given_click_at_mean_affinity"])
    base_funnel_conv = r_open * r_ctr * r_conv_base
    net_revenue_per_booking = ticket * (1.0 - disc)

    tt_logits = artifacts["models"]["two_tower"].score_all_items(
        ctx.user_features, ctx.item_features
    )
    tt_probs = _sigmoid_np(tt_logits)  # [999, 1000]

    # Selección del destino objetivo (si no se especifica, el de mayor probabilidad media en Two-Tower)
    cfg_dest = (
        target_destination_id
        if target_destination_id is not None
        else sc_cfg.get("target_destination_id")
    )
    if cfg_dest is not None:
        dest_matches = ctx.destinations_df[ctx.destinations_df["DestinationID"] == int(cfg_dest)]
        if dest_matches.empty:
            raise ValueError(f"DestinationID={cfg_dest} no existe en el catálogo.")
        target_item_idx = int(dest_matches.iloc[0]["item_idx"])
    else:
        mean_probs_by_item = tt_probs.mean(axis=0)
        target_item_idx = int(np.argmax(mean_probs_by_item))

    d_row = ctx.destinations_df.iloc[target_item_idx]
    already_visited_train = ctx.train_seen_matrix[:, target_item_idx]
    eligible_users = np.where(~already_visited_train)[0]

    eligible_probs = tt_probs[eligible_users, target_item_idx]
    pop_mean_prob = float(np.mean(eligible_probs))

    # Conversión individual parametrizada: r_open * r_ctr * r_conv_base * (p_{u,i} / mean_p_i)
    relative_affinity = eligible_probs / max(1e-8, pop_mean_prob)
    user_expected_conv_prob = np.clip(base_funnel_conv * relative_affinity, 0.0, 1.0)

    order_desc = np.argsort(-eligible_probs, kind="mergesort")
    ranked_users = eligible_users[order_desc]
    ranked_affinities = eligible_probs[order_desc]
    ranked_conv_probs = user_expected_conv_prob[order_desc]

    segments_out: Dict[str, Any] = {}
    for seg_pct in sc_cfg["audience_segments_pct"]:
        pct_float = float(seg_pct)
        n_aud = max(1, int(round(pct_float * len(eligible_users))))
        top_u = ranked_users[:n_aud]
        top_aff = ranked_affinities[:n_aud]
        top_conv = ranked_conv_probs[:n_aud]

        exp_conv_targeted = float(np.sum(top_conv))
        exp_conv_random = float(n_aud * base_funnel_conv)
        lift = exp_conv_targeted / max(1e-8, exp_conv_random)

        contact_cost = float(n_aud * c_contact)
        net_rev_targeted = exp_conv_targeted * net_revenue_per_booking
        net_profit_targeted = net_rev_targeted - contact_cost
        roi_targeted_pct = 100.0 * net_profit_targeted / max(1e-8, contact_cost)

        net_rev_random = exp_conv_random * net_revenue_per_booking
        net_profit_random = net_rev_random - contact_cost
        roi_random_pct = 100.0 * net_profit_random / max(1e-8, contact_cost)

        seg_users_df = ctx.users_df.iloc[top_u]
        tg_dist = {
            str(k): int(v) for k, v in seg_users_df["TravelGroup"].value_counts().items()
        }
        pref_dist = {
            str(k): int(v) for k, v in seg_users_df["Preferences"].value_counts().items()
        }

        seg_key = f"top_{int(round(pct_float * 100))}pct"
        segments_out[seg_key] = {
            "segment_pct": round(100.0 * pct_float, 1),
            "audience_size_users": n_aud,
            "mean_predicted_affinity_prob": round(float(np.mean(top_aff)), 4),
            "population_mean_affinity_prob": round(pop_mean_prob, 4),
            "lift_vs_random": round(float(lift), 4),
            "expected_conversions_targeted": round(exp_conv_targeted, 3),
            "expected_conversions_random": round(exp_conv_random, 3),
            "incremental_conversions_vs_random": round(exp_conv_targeted - exp_conv_random, 3),
            "campaign_contact_cost_usd": round(contact_cost, 2),
            "expected_net_revenue_targeted_usd": round(net_rev_targeted, 2),
            "expected_net_revenue_random_usd": round(net_rev_random, 2),
            "expected_net_profit_targeted_usd": round(net_profit_targeted, 2),
            "expected_net_profit_random_usd": round(net_profit_random, 2),
            "roi_targeted_pct": round(roi_targeted_pct, 2),
            "roi_random_pct": round(roi_random_pct, 2),
            "audience_travel_group_breakdown": tg_dist,
            "audience_preferences_breakdown": pref_dist,
        }

    top10_preview_df = ctx.users_df.iloc[ranked_users[:10]][
        ["UserID", "Name", "TravelGroup", "Preferences", "user_split_role"]
    ].copy()
    top10_preview_df["PredictedAffinityProb"] = np.round(ranked_affinities[:10], 4)
    top10_preview_df["ExpectedConversionProb"] = np.round(ranked_conv_probs[:10], 4)

    return {
        "target_destination": {
            "DestinationID": int(d_row["DestinationID"]),
            "item_idx": target_item_idx,
            "Name": str(d_row["Name"]),
            "State": str(d_row["State"]),
            "Type": str(d_row["Type"]),
            "BestTimeToVisit": str(d_row["BestTimeToVisit"]),
            "Popularity": round(float(d_row["Popularity"]), 4),
            "eligible_prospect_users": int(len(eligible_users)),
            "excluded_already_visited_in_train": int(already_visited_train.sum()),
        },
        "explicit_assumptions": {
            "reach_open_rate": r_open,
            "ctr_given_open": r_ctr,
            "conversion_given_click_at_mean_affinity": r_conv_base,
            "baseline_random_conversion_rate": round(base_funnel_conv, 6),
            "avg_ticket_value_usd": ticket,
            "discount_rate": disc,
            "net_revenue_per_conversion_usd": round(net_revenue_per_booking, 2),
            "cost_per_contact_usd": c_contact,
            "conversion_formula": "min(1, reach_open_rate * ctr_given_open * conv_base * (p_hat_{u,i} / mean_u(p_hat_{u,i})))",
        },
        "segments": segments_out,
        "top10_prospects_preview": top10_preview_df.to_dict(orient="records"),
    }


def optimize_campaign(
    recommendations: Optional[Any] = None,
    config: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
    target_destination_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Alias compatible del contrato original para optimización de campaña de un destino."""
    del recommendations
    cfg = config if config is not None else load_module_config("m3")
    art = artifacts if artifacts is not None else load_artifacts(config=cfg)
    return simulate_single_destination_campaign(
        artifacts=art,
        config=cfg,
        target_destination_id=target_destination_id,
    )


def build_qualitative_cases(
    artifacts: Mapping[str, Any],
    config: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Selecciona 5 usuarios de ``test`` con perfiles diversos y audita su Top-5 en ``Two-Tower``."""
    ctx = artifacts["ctx"]
    n_cases = int(config["campaign_business"]["qualitative_cases"].get("n_cases", 5))

    # Construir candidatos en test con metadatos para cubrir (TravelGroup, Preferences, actividad)
    test_u_set = set(int(u) for u in ctx.test_eval_users)
    cand_rows: List[Dict[str, Any]] = []
    for u_idx in sorted(test_u_set):
        u_row = ctx.users_df.iloc[u_idx]
        cand_rows.append(
            {
                "user_idx": u_idx,
                "UserID": int(u_row["UserID"]),
                "TravelGroup": str(u_row["TravelGroup"]),
                "Preferences": str(u_row["Preferences"]),
                "train_count": int(ctx.train_user_counts[u_idx]),
            }
        )
    cand_df = pd.DataFrame(cand_rows)

    desired_profiles = [
        ("Solo", "Beaches, Historical", 1),
        ("Pareja", "City, Historical", 2),
        ("Familia", "Nature, Adventure", 3),
        ("Solo", "Nature, Adventure", 2),
        ("Familia", "Beaches, Historical", 1),
    ]

    chosen_uids: List[int] = []
    for tg, pref, min_tc in desired_profiles:
        sub = cand_df[
            (cand_df["TravelGroup"] == tg)
            & (cand_df["Preferences"] == pref)
            & (cand_df["train_count"] >= min_tc)
            & (~cand_df["UserID"].isin(chosen_uids))
        ]
        if sub.empty:
            sub = cand_df[
                (cand_df["TravelGroup"] == tg) & (~cand_df["UserID"].isin(chosen_uids))
            ]
        chosen_uids.append(int(sub.iloc[0]["UserID"]))
        if len(chosen_uids) >= n_cases:
            break

    cases_out: List[Dict[str, Any]] = []
    for case_num, uid in enumerate(chosen_uids, start=1):
        rec_bundle = recommend_for_existing_user(
            user_id=uid,
            k=5,
            model_name="two_tower",
            config=dict(config),
            artifacts=dict(artifacts),
        )
        prof = rec_bundle["profile"]
        hist_df: pd.DataFrame = rec_bundle["history_df"]
        rec_df: pd.DataFrame = rec_bundle["recommendations_df"]

        train_hist = hist_df[hist_df["split"] == "train"]
        test_hist = hist_df[hist_df["split"] == "test"]
        train_types = sorted(train_hist["Type"].astype(str).unique().tolist())
        test_dest_ids = set(test_hist["DestinationID"].astype(int).tolist())
        test_types = set(test_hist["Type"].astype(str).tolist())

        pref_match_count = int(rec_df["MatchesPreference"].sum())
        hist_type_match_count = int(rec_df["Type"].isin(train_types).sum())
        exact_id_hit = bool(rec_df["DestinationID"].isin(test_dest_ids).any())
        test_category_hit = bool(rec_df["Type"].isin(test_types).any())

        assessment = (
            f"Perfil {prof['TravelGroup']} ({prof['NumberOfAdults']} adulto(s), "
            f"{prof['NumberOfChildren']} niño(s)) con preferencias declaradas [{prof['Preferences']}] "
            f"y {prof['train_interactions_count']} visita(s) previa(s) en train ({', '.join(train_types)}). "
            f"El Top-5 de Two-Tower excluye al 100% los destinos vistos en train, logra "
            f"{pref_match_count}/5 recomendaciones alineadas con Preferences y "
            f"{hist_type_match_count}/5 alineadas con categorías históricas visitadas "
            f"({'acierta la categoría real de test' if test_category_hit else 'explora categorías complementarias'}"
            f"{'; incluye acierto exacto de DestinationID en test' if exact_id_hit else ', sin repetir clones ID idénticos debido a los 200 clones sintéticos por categoría'})."
        )

        cases_out.append(
            {
                "case_id": case_num,
                "profile": prof,
                "observed_history": hist_df.to_dict(orient="records"),
                "top5_two_tower": rec_df.to_dict(orient="records"),
                "alignment_metrics": {
                    "matches_declared_preferences_out_of_5": pref_match_count,
                    "matches_train_visited_types_out_of_5": hist_type_match_count,
                    "matches_heldout_test_category": test_category_hit,
                    "exact_heldout_test_destination_id_hit": exact_id_hit,
                },
                "qualitative_assessment": assessment,
            }
        )
    return cases_out


def plot_fig05_metrics_vs_k(
    metrics_payload: Mapping[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Genera ``fig_m3_05_metricas_vs_k.png``: Precision@K, Recall@K y NDCG@K vs K."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    k_values = [int(k) for k in metrics_payload["protocol"]["k_values"]]

    specs = [
        ("precision", "Precision@K"),
        ("recall", "Recall@K"),
        ("ndcg", "NDCG@K"),
    ]
    markers = {"popularity": "^", "mf": "s", "two_tower": "o"}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, (m_field, m_title) in zip(axes, specs):
        for model_key in ("popularity", "mf", "two_tower"):
            by_k = metrics_payload["models"][model_key]["evaluation"]["test"]["overall"]["by_k"]
            ys = [float(by_k[str(k)][m_field]) for k in k_values]
            ax.plot(
                k_values,
                ys,
                marker=markers[model_key],
                markersize=6.5,
                linewidth=2.1,
                color=MODEL_COLORS[model_key],
                label=MODEL_LABELS[model_key],
            )
        ax.set_xticks(k_values)
        ax.set_xlabel("Corte de recomendación K")
        ax.set_ylabel(m_title)
        ax.set_title(f"{m_title} en Test (N = 606)", fontweight="bold")
        ax.legend(loc="best", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Módulo 3 — Evolución de Precision@K, Recall@K y NDCG@K en función de K (Catálogo = 1,000 destinos)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig06_coverage_and_concentration(
    q2_summary: Mapping[str, Any],
    rec_counts_k5: Mapping[str, np.ndarray],
    train_item_counts: np.ndarray,
    catalog_popularity: np.ndarray,
    k_values: Sequence[int],
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Genera ``fig_m3_06_cobertura_concentracion.png``: Coverage@K y curva de concentración."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.2, 5.4))

    ks = [int(k) for k in k_values]
    markers = {"popularity": "^", "mf": "s", "two_tower": "o"}

    # Panel A: Coverage@K (%) vs K
    for m_key in ("popularity", "mf", "two_tower"):
        cov_map = q2_summary["models"][m_key]["coverage_by_k"]
        gini_k5 = q2_summary["models"][m_key]["gini_by_k"]["5"]
        ys_pct = [100.0 * float(cov_map[str(k)]) for k in ks]
        ax_a.plot(
            ks,
            ys_pct,
            marker=markers[m_key],
            markersize=6.5,
            linewidth=2.2,
            color=MODEL_COLORS[m_key],
            label=f"{MODEL_LABELS[m_key]} (Gini@5={gini_k5:.3f})",
        )
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Corte de recomendación K")
    ax_a.set_ylabel("Cobertura del catálogo Coverage@K (%)")
    ax_a.set_title("A. Cobertura de Catálogo (1,000 Destinos) vs. K", fontweight="bold")
    ax_a.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel B: Curva de concentración acumulada en función del ranking de popularidad de destinos
    pop_composite = train_item_counts.astype(np.float64) + 0.01 * (
        (catalog_popularity - catalog_popularity.min())
        / max(1e-8, float(catalog_popularity.max() - catalog_popularity.min()))
    )
    pop_rank_order = np.argsort(-pop_composite, kind="mergesort")
    x_pct = 100.0 * np.arange(1, len(pop_rank_order) + 1) / float(len(pop_rank_order))

    for m_key in ("popularity", "mf", "two_tower"):
        cnts = rec_counts_k5[m_key]
        # Ordenar cada modelo por sus propios destinos más recomendados para curva de concentración pura
        sorted_own = np.sort(cnts)[::-1]
        cum_own_pct = 100.0 * np.cumsum(sorted_own) / max(1.0, float(sorted_own.sum()))
        top5pct_val = float(cum_own_pct[49])
        ax_b.plot(
            x_pct,
            cum_own_pct,
            linewidth=2.2,
            color=MODEL_COLORS[m_key],
            label=f"{MODEL_LABELS[m_key]} (Top 5% concentra {top5pct_val:.1f}%)",
        )

    ax_b.plot(
        [0.0, 100.0],
        [0.0, 100.0],
        color="#444444",
        linestyle=":",
        linewidth=1.3,
        label="Distribución perfectamente uniforme (Gini = 0)",
    )
    ax_b.set_xlim(0.0, 100.0)
    ax_b.set_ylim(0.0, 103.0)
    ax_b.set_xlabel("% acumulado de destinos del catálogo (ordenados por frecuencia de recomendación)")
    ax_b.set_ylabel("% acumulado de recomendaciones Top-5 emitidas")
    ax_b.set_title("B. Curva de Concentración de Recomendaciones (Top-5 en Test)", fontweight="bold")
    ax_b.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Módulo 3 — Diversidad de Catálogo y Sesgo de Concentración (Popularidad vs. MF vs. Two-Tower)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig07_item_embeddings_2d(
    item_embeddings: np.ndarray,
    destinations_df: pd.DataFrame,
    train_item_counts: np.ndarray,
    config: Mapping[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> Dict[str, Any]:
    """Genera ``fig_m3_07_embeddings_2d.png`` usando t-SNE determinista coloreado por ``Type`` / ``BaseDestination``."""
    seed = int(config["reproducibility"]["seed"])
    proj_cfg = config["campaign_business"]["embeddings_projection"]
    perplexity = float(proj_cfg.get("perplexity", 30.0))
    max_iter = int(proj_cfg.get("max_iter", 1000))

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=max_iter,
        random_state=seed,
    )
    coords_2d = tsne.fit_transform(item_embeddings.astype(np.float64))

    labels_type = destinations_df["Type"].astype(str).to_numpy()
    sil_high_dim = float(silhouette_score(item_embeddings, labels_type, metric="euclidean"))
    sil_2d = float(silhouette_score(coords_2d, labels_type, metric="euclidean"))

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(10.8, 7.4))

    palette = {
        "Adventure": "#d95f02",
        "Beach": "#2b8cbe",
        "City": "#7570b3",
        "Historical": "#e7298a",
        "Nature": "#1b9e77",
    }
    seen_in_train = train_item_counts > 0

    for cat in sorted(palette.keys()):
        mask_cat = labels_type == cat
        base_name = str(destinations_df.loc[mask_cat, "Name"].iloc[0])
        base_mod = int(destinations_df.loc[mask_cat, "BaseDestination"].iloc[0])

        m_seen = mask_cat & seen_in_train
        m_unseen = mask_cat & (~seen_in_train)

        ax.scatter(
            coords_2d[m_seen, 0],
            coords_2d[m_seen, 1],
            s=36,
            alpha=0.82,
            color=palette[cat],
            edgecolors="#1a1a1a",
            linewidths=0.35,
            marker="o",
            label=f"{cat} — {base_name} (ID%5={base_mod}, vistos train={int(m_seen.sum())})",
        )
        if bool(m_unseen.any()):
            ax.scatter(
                coords_2d[m_unseen, 0],
                coords_2d[m_unseen, 1],
                s=28,
                alpha=0.50,
                color=palette[cat],
                marker="x",
                linewidths=0.9,
            )

    # Entrada simbólica en leyenda para diferenciar vistos vs no vistos en train
    ax.scatter(
        [],
        [],
        s=28,
        color="#555555",
        marker="x",
        label=f"Sin interacciones en train (n = {int((~seen_in_train).sum())} destinos)",
    )

    ax.set_xlabel("Dimensión t-SNE 1")
    ax.set_ylabel("Dimensión t-SNE 2")
    ax.set_title(
        f"Proyección t-SNE 2D de item_embeddings.npy (1,000 Destinos, d={item_embeddings.shape[1]})\n"
        f"Agrupamiento claro en las 5 plantillas base (Silhouette 64D = {sil_high_dim:.3f} | 2D = {sil_2d:.3f})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {
        "method": "sklearn.manifold.TSNE",
        "seed": seed,
        "perplexity": perplexity,
        "embedding_shape": list(item_embeddings.shape),
        "silhouette_score_64d_by_type": round(sil_high_dim, 4),
        "silhouette_score_2d_by_type": round(sil_2d, 4),
    }


def run_business_campaign(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ejecuta las 3 preguntas de negocio, los 5 casos cualitativos y genera las figuras 05, 06 y 07."""
    seed = int(config["reproducibility"]["seed"])
    set_seed(seed, bool(config["reproducibility"].get("deterministic_torch", True)))

    paths_cfg = config["paths"]
    dpi = int(config["eda"].get("dpi", 300))

    artifacts = load_artifacts(config=config)
    ctx = artifacts["ctx"]

    metrics_path = resolve_path(paths_cfg["metrics_file"])
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"No existe {metrics_path}. Ejecuta primero: python run.py evaluate --module m3"
        )
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    # 1. Preguntas de negocio 1, 2, 3 + 5 casos cualitativos
    q1_cold = evaluate_q1_cold_start(artifacts=artifacts, config=config)
    q2_conc, rec_counts_k5 = evaluate_q2_demand_concentration(artifacts=artifacts, config=config)
    q3_camp = simulate_single_destination_campaign(artifacts=artifacts, config=config)
    qual_cases = build_qualitative_cases(artifacts=artifacts, config=config)

    # 2. Figuras 05, 06 y 07 a 300 dpi
    fig05_path = resolve_path(paths_cfg["fig_metrics_vs_k"])
    fig06_path = resolve_path(paths_cfg["fig_coverage_concentration"])
    fig07_path = resolve_path(paths_cfg["fig_embeddings_2d"])

    plot_fig05_metrics_vs_k(metrics_payload=metrics_payload, out_path=fig05_path, dpi=dpi)
    plot_fig06_coverage_and_concentration(
        q2_summary=q2_conc,
        rec_counts_k5=rec_counts_k5,
        train_item_counts=ctx.train_item_counts,
        catalog_popularity=ctx.destinations_df["Popularity"].to_numpy(dtype=np.float64),
        k_values=config["evaluation"]["k_values"],
        out_path=fig06_path,
        dpi=dpi,
    )
    emb_proj_info = plot_fig07_item_embeddings_2d(
        item_embeddings=artifacts["item_embeddings"],
        destinations_df=ctx.destinations_df,
        train_item_counts=ctx.train_item_counts,
        config=config,
        out_path=fig07_path,
        dpi=dpi,
    )

    business_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module": "m3",
        "figures_generated": [
            str(paths_cfg["fig_metrics_vs_k"]),
            str(paths_cfg["fig_coverage_concentration"]),
            str(paths_cfg["fig_embeddings_2d"]),
        ],
        "q1_cold_start_new_users": q1_cold,
        "q2_demand_concentration_and_operations": q2_conc,
        "q3_single_destination_campaign": q3_camp,
        "embeddings_2d_clustering_audit": emb_proj_info,
        "qualitative_test_cases": qual_cases,
    }

    out_json = resolve_path(paths_cfg["business_summary_file"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(business_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RESUMEN DE NEGOCIO Y FIGURAS MÓDULO 3 ===")
    print("  [P1 Cold-Start N=60]")
    for s_key, s_val in q1_cold["strategies"].items():
        print(
            f"    - {s_val['label']:40s}: P@5={s_val['precision@5']:.4f} R@5={s_val['recall@5']:.4f} "
            f"NDCG@5={s_val['ndcg@5']:.4f} Cov@5={s_val['coverage@5']:.4f} Gini@5={s_val['gini@5']:.4f} "
            f"PrefMatch@5={100*s_val['preference_category_match_rate@5']:.1f}%"
        )
    print("  [P2 Concentración Operativa (1,000 clientes/mes)]")
    for m_key, m_val in q2_conc["models"].items():
        op = m_val["operational_impact_1000_monthly_customers"]
        top_d = op["most_recommended_destination"]
        print(
            f"    - {m_val['label']:13s}: Cov@5={m_val['coverage_by_k']['5']:.4f} Gini@5={m_val['gini_by_k']['5']:.4f} | "
            f"Dest #1 ({top_d['Name']} ID={top_d['DestinationID']}): {top_d['expected_monthly_customers']:.1f} pax/mes | "
            f"Top-5 dests={op['expected_customers_in_top5_destinations']:.1f} pax | "
            f"Destinos sin demanda={op['destinations_with_zero_demand']}/1000"
        )
    td = q3_camp["target_destination"]
    print(
        f"  [P3 Campaña Destino Único: {td['Name']} (ID={td['DestinationID']}, {td['Type']})]"
    )
    for seg_k, seg_v in q3_camp["segments"].items():
        print(
            f"    - {seg_k:9s} (n={seg_v['audience_size_users']:3d}): "
            f"Lift={seg_v['lift_vs_random']:.2f}x | "
            f"Conv={seg_v['expected_conversions_targeted']:.2f} vs Azar={seg_v['expected_conversions_random']:.2f} | "
            f"Utilidad=${seg_v['expected_net_profit_targeted_usd']:.2f} (ROI={seg_v['roi_targeted_pct']:.1f}% vs {seg_v['roi_random_pct']:.1f}% azar)"
        )
    print(
        f"  [Embeddings 2D t-SNE]: Silhouette 64D={emb_proj_info['silhouette_score_64d_by_type']:.4f} | "
        f"2D={emb_proj_info['silhouette_score_2d_by_type']:.4f}"
    )
    print(f"[OK] Resumen guardado en: {out_json}")
    print(f"[OK] Figuras 300 dpi:\n  - {fig05_path}\n  - {fig06_path}\n  - {fig07_path}")
    return business_payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preguntas de negocio, casos cualitativos y figuras 05-07 del Módulo 3."
    )
    add_config_override_args(parser)
    args = parser.parse_args(argv)

    config = load_module_config("m3", overrides=args.override, seed_override=args.seed)
    set_seed(
        config["reproducibility"]["seed"],
        config["reproducibility"].get("deterministic_torch", True),
    )
    run_business_campaign(config=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
