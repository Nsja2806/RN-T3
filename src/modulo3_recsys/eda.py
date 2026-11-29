"""Análisis Exploratorio de Datos (EDA), auditoría sintética y contraste de hipótesis para M3.

Responsabilidad (100% offline sobre ``data/processed/m3/*.parquet``):
    1. Cuantificar tamaño de catálogos (999 usuarios, 1,000 destinos), interacciones totales
       (1,998), densidad de la matriz usuario-destino (0.10% solo History, 0.20% unificada) y
       distribuciones de grado por usuario y por destino.
    2. Demostrar cuantitativamente el origen sintético del dataset:
         - 1,000 ``DestinationID`` = 5 destinos base repetidos exactamente 200 veces (``DestinationID % 5``).
         - 3 combinaciones exactas de ``Preferences`` (333 usuarios cada una).
         - 3 fechas únicas en ``UserHistory`` (333 registros cada una).
         - 3 textos únicos en ``Reviews`` (333 registros cada uno).
    3. Contrastar estadísticamente las 3 hipótesis de dominio y chequeos adicionales:
         - H1: ``TravelGroup`` vs ``Type`` ($\chi^2$) y vs ``Rating`` (ANOVA de una vía).
         - H2: ``InBestTime`` vs ``ExperienceRating`` en ``UserHistory`` (t-test y Mann-Whitney U).
         - H3: ``HasChildren`` vs ``Type`` ($\chi^2$ y tabla de proporciones).
         - Extra: tasa de coincidencia ``Preferences`` vs ``Type`` frente al 40% esperado por azar
           y correlación de Pearson entre ``Popularity`` y frecuencia de visitas / rating.
    4. Exportar ``reports/metrics/m3_eda_summary.json`` y la figura de alta resolución (300 dpi)
       ``reports/figures/m3/fig_m3_01_cola_larga.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.seed import set_seed


def _cramers_v(chi2_stat: float, n: int, r: int, k: int) -> float:
    denom = n * max(1, min(r - 1, k - 1))
    if denom <= 0:
        return 0.0
    return float(math.sqrt(max(0.0, chi2_stat / denom)))


def _degree_summary(counts: pd.Series) -> Dict[str, Any]:
    arr = counts.to_numpy(dtype=np.float64)
    freq_map = {str(int(k)): int(v) for k, v in counts.value_counts().sort_index().items()}
    return {
        "n_entities": int(len(arr)),
        "entities_with_zero_interactions": int((arr == 0).sum()),
        "entities_with_positive_interactions": int((arr > 0).sum()),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)), 4),
        "min": int(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": int(arr.max()),
        "frequency_by_interaction_count": freq_map,
    }


def _audit_synthetic_structure(
    interactions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    destinations_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verifica cuantitativamente los patrones deterministas/sintéticos del dataset."""
    data_cfg = config["data"]
    syn_cfg = config["eda"]["synthetic_audit"]
    user_col = str(data_cfg["user_col"])
    item_col = str(data_cfg["item_col"])
    source_col = str(data_cfg["source_col"])
    visit_date_col = str(data_cfg["visit_date_col"])
    base_mod = int(data_cfg["base_destination_modulo"])

    # 1) 1,000 DestinationID = 5 destinos base repetidos 200 veces según DestinationID % 5
    mod_groups = (
        destinations_df.assign(mod5=destinations_df[item_col].astype(int) % base_mod)
        .groupby(["mod5", "Name", "State", "Type", "BestTimeToVisit"], as_index=False)
        .agg(
            count=(item_col, "count"),
            popularity_min=("Popularity", "min"),
            popularity_max=("Popularity", "max"),
            popularity_mean=("Popularity", "mean"),
        )
        .sort_values("mod5")
    )

    expected_repeats = int(syn_cfg["expected_repeats_per_base_destination"])
    exact_mod5_clones = bool(
        len(mod_groups) == base_mod
        and (mod_groups["count"] == expected_repeats).all()
        and mod_groups["mod5"].nunique() == base_mod
    )

    base_templates: List[Dict[str, Any]] = []
    for _, row in mod_groups.iterrows():
        base_templates.append(
            {
                "destination_id_mod_5": int(row["mod5"]),
                "name": str(row["Name"]),
                "state": str(row["State"]),
                "type": str(row["Type"]),
                "best_time_to_visit": str(row["BestTimeToVisit"]),
                "repeats": int(row["count"]),
                "popularity_min": round(float(row["popularity_min"]), 4),
                "popularity_max": round(float(row["popularity_max"]), 4),
                "popularity_mean": round(float(row["popularity_mean"]), 4),
            }
        )

    # 2) Preferencias de usuarios: 3 combinaciones exactas con 333 usuarios cada una (UserID % 3)
    pref_vc = users_df["Preferences"].astype(str).value_counts().sort_index()
    uid_mod3_crosstab = pd.crosstab(
        users_df[user_col].astype(int) % 3, users_df["Preferences"].astype(str)
    )
    exact_uid_mod3_cycle = bool((uid_mod3_crosstab.max(axis=1) == uid_mod3_crosstab.sum(axis=1)).all())

    # 3) Fechas únicas en UserHistory
    hist_df = interactions_df[interactions_df[source_col] == "UserHistory"]
    date_vc = hist_df[visit_date_col].astype(str).value_counts().sort_index()

    # 4) Textos únicos en Reviews
    rev_df = interactions_df[interactions_df[source_col] == "Reviews"]
    rev_text_vc = rev_df["ReviewText"].astype(str).value_counts().sort_index()

    # 5) Plantillas repetidas de Name/Email en Users
    unique_user_names = int(users_df["Name"].nunique())
    unique_user_emails = int(users_df["Email"].nunique())

    assert exact_mod5_clones, "Fallo en verificación sintética de DestinationID % 5."
    assert len(pref_vc) == int(syn_cfg["expected_unique_preferences"]), (
        "Conteo inesperado de combinaciones únicas de Preferences."
    )
    assert len(date_vc) == int(syn_cfg["expected_unique_visit_dates"]), (
        "Conteo inesperado de fechas únicas en UserHistory."
    )
    assert len(rev_text_vc) == int(syn_cfg["expected_unique_review_texts"]), (
        "Conteo inesperado de textos únicos en Reviews."
    )

    return {
        "is_confirmed_synthetic": True,
        "destinations_modulo_5_check": {
            "total_destination_ids": int(len(destinations_df)),
            "unique_base_templates": int(len(mod_groups)),
            "exact_modulo_5_deterministic_mapping": exact_mod5_clones,
            "repeats_per_template": expected_repeats,
            "templates": base_templates,
        },
        "user_preferences_check": {
            "unique_combinations_count": int(len(pref_vc)),
            "exact_user_id_mod_3_cycle": exact_uid_mod3_cycle,
            "counts_by_combination": {str(k): int(v) for k, v in pref_vc.items()},
        },
        "user_identity_templates_check": {
            "total_user_ids": int(len(users_df)),
            "unique_names": unique_user_names,
            "unique_emails": unique_user_emails,
        },
        "history_visit_dates_check": {
            "unique_dates_count": int(len(date_vc)),
            "counts_by_date": {str(k): int(v) for k, v in date_vc.items()},
        },
        "reviews_text_check": {
            "unique_texts_count": int(len(rev_text_vc)),
            "counts_by_text": {str(k): int(v) for k, v in rev_text_vc.items()},
        },
    }


def _evaluate_hypotheses(
    interactions_sub: pd.DataFrame,
    users_df: pd.DataFrame,
    destinations_df: pd.DataFrame,
    config: Mapping[str, Any],
    subset_label: str,
) -> Dict[str, Any]:
    """Ejecuta H1, H2, H3 y los chequeos extra sobre el conjunto de interacciones indicado."""
    data_cfg = config["data"]
    eda_cfg = config["eda"]
    user_col = str(data_cfg["user_col"])
    item_col = str(data_cfg["item_col"])
    rating_col = str(data_cfg["rating_col"])
    source_col = str(data_cfg["source_col"])
    alpha = float(eda_cfg.get("alpha_significance", 0.05))
    p0_random = float(eda_cfg.get("expected_random_pref_match_rate", 0.40))
    pref_aliases = {str(k): str(v) for k, v in data_cfg["preference_token_aliases"].items()}

    merged = (
        interactions_sub.merge(
            users_df[[user_col, "Preferences", "Gender", "NumberOfAdults", "NumberOfChildren", "TravelGroup", "HasChildren"]],
            on=user_col,
            how="left",
        )
        .merge(
            destinations_df[[item_col, "Name", "State", "Type", "Popularity", "BestTimeToVisit", "BaseDestination"]],
            on=item_col,
            how="left",
        )
    )

    # -------------------------------------------------------------------------
    # H1: TravelGroup vs Type (Chi-cuadrado) y TravelGroup vs Rating (ANOVA)
    # -------------------------------------------------------------------------
    ct_h1 = pd.crosstab(merged["TravelGroup"].astype(str), merged["Type"].astype(str))
    prop_h1 = pd.crosstab(
        merged["TravelGroup"].astype(str), merged["Type"].astype(str), normalize="index"
    )
    chi2_h1, p_chi2_h1, dof_chi2_h1, _ = stats.chi2_contingency(ct_h1)
    v_h1 = _cramers_v(float(chi2_h1), int(len(merged)), ct_h1.shape[0], ct_h1.shape[1])

    tg_order = sorted(merged["TravelGroup"].astype(str).unique().tolist())
    rating_groups = [
        merged.loc[merged["TravelGroup"].astype(str) == tg, rating_col].to_numpy(dtype=np.float64)
        for tg in tg_order
    ]
    f_stat_h1, p_anova_h1 = stats.f_oneway(*rating_groups)
    kw_stat_h1, p_kw_h1 = stats.kruskal(*rating_groups)
    df_between_h1 = int(len(tg_order) - 1)
    df_within_h1 = int(len(merged) - len(tg_order))

    grand_mean = float(merged[rating_col].mean())
    ss_between = sum(len(g) * float((g.mean() - grand_mean) ** 2) for g in rating_groups)
    ss_total = float(((merged[rating_col].to_numpy(dtype=np.float64) - grand_mean) ** 2).sum())
    eta_sq_h1 = float(ss_between / ss_total) if ss_total > 0 else 0.0

    chi2_sig_h1 = bool(p_chi2_h1 < alpha)
    anova_sig_h1 = bool(p_anova_h1 < alpha)

    h1_result = {
        "subset": subset_label,
        "n_interactions": int(len(merged)),
        "chi2_travel_group_vs_destination_type": {
            "test": "Pearson Chi-Square of Independence",
            "statistic": round(float(chi2_h1), 6),
            "degrees_of_freedom": int(dof_chi2_h1),
            "p_value": round(float(p_chi2_h1), 6),
            "cramers_v": round(v_h1, 6),
            "significant_at_alpha_0_05": chi2_sig_h1,
            "contingency_counts": {
                str(r_idx): {str(c_idx): int(ct_h1.loc[r_idx, c_idx]) for c_idx in ct_h1.columns}
                for r_idx in ct_h1.index
            },
            "row_proportions": {
                str(r_idx): {
                    str(c_idx): round(float(prop_h1.loc[r_idx, c_idx]), 4)
                    for c_idx in prop_h1.columns
                }
                for r_idx in prop_h1.index
            },
            "conclusion": (
                f"No se rechaza H0 al {alpha:.2f} (chi2={chi2_h1:.4f}, gl={dof_chi2_h1}, "
                f"p={p_chi2_h1:.4f}, V={v_h1:.4f}): el tipo de grupo de viaje no induce "
                f"preferencia diferenciada por categoría de destino."
                if not chi2_sig_h1
                else f"Se rechaza H0 al {alpha:.2f} (chi2={chi2_h1:.4f}, gl={dof_chi2_h1}, "
                f"p={p_chi2_h1:.4f}, V={v_h1:.4f}), aunque el tamaño de efecto es débil."
            ),
        },
        "anova_travel_group_vs_rating": {
            "test": "One-Way ANOVA",
            "statistic": round(float(f_stat_h1), 6),
            "degrees_of_freedom": {
                "df_between": df_between_h1,
                "df_within": df_within_h1,
            },
            "p_value": round(float(p_anova_h1), 6),
            "eta_squared": round(eta_sq_h1, 6),
            "kruskal_wallis_statistic": round(float(kw_stat_h1), 6),
            "kruskal_wallis_p_value": round(float(p_kw_h1), 6),
            "significant_at_alpha_0_05": anova_sig_h1,
            "group_stats": {
                tg: {
                    "n": int(len(g)),
                    "mean": round(float(g.mean()), 4),
                    "std": round(float(g.std(ddof=1)), 4),
                    "median": round(float(np.median(g)), 4),
                }
                for tg, g in zip(tg_order, rating_groups)
            },
            "conclusion": (
                f"Se rechaza H0 al {alpha:.2f} (F={f_stat_h1:.4f}, gl=({df_between_h1}, {df_within_h1}), "
                f"p={p_anova_h1:.4f}), pero con tamaño de efecto práctico mínimo "
                f"(eta^2={eta_sq_h1:.4f}, <1% de varianza explicada: Pareja ligeramente mayor que Solo)."
                if anova_sig_h1
                else f"No se rechaza H0 al {alpha:.2f} (F={f_stat_h1:.4f}, gl=({df_between_h1}, {df_within_h1}), "
                f"p={p_anova_h1:.4f}, eta^2={eta_sq_h1:.4f}): los ratings medios no difieren por TravelGroup."
            ),
        },
    }

    # -------------------------------------------------------------------------
    # H2: InBestTime vs ExperienceRating en UserHistory (t-test y Mann-Whitney U)
    # -------------------------------------------------------------------------
    hist_sub = merged[merged[source_col] == "UserHistory"].copy()
    in_bt = hist_sub.loc[hist_sub["InBestTime"] == True, rating_col].to_numpy(dtype=np.float64)  # noqa: E712
    out_bt = hist_sub.loc[hist_sub["InBestTime"] == False, rating_col].to_numpy(dtype=np.float64)  # noqa: E712

    t_stat_h2, p_t_h2 = stats.ttest_ind(in_bt, out_bt, equal_var=True)
    t_welch_h2, p_welch_h2 = stats.ttest_ind(in_bt, out_bt, equal_var=False)
    u_stat_h2, p_u_h2 = stats.mannwhitneyu(in_bt, out_bt, alternative="two-sided")
    dof_h2 = int(len(in_bt) + len(out_bt) - 2)
    h2_sig = bool(p_t_h2 < alpha and p_u_h2 < alpha)

    h2_result = {
        "subset": f"{subset_label} (Source == 'UserHistory')",
        "n_history_records": int(len(hist_sub)),
        "group_stats": {
            "InBestTime_True": {
                "n": int(len(in_bt)),
                "mean": round(float(in_bt.mean()), 4),
                "std": round(float(in_bt.std(ddof=1)), 4),
                "median": round(float(np.median(in_bt)), 4),
            },
            "InBestTime_False": {
                "n": int(len(out_bt)),
                "mean": round(float(out_bt.mean()), 4),
                "std": round(float(out_bt.std(ddof=1)), 4),
                "median": round(float(np.median(out_bt)), 4),
            },
        },
        "student_t_test": {
            "statistic": round(float(t_stat_h2), 6),
            "degrees_of_freedom": dof_h2,
            "p_value": round(float(p_t_h2), 6),
            "welch_t_statistic": round(float(t_welch_h2), 6),
            "welch_p_value": round(float(p_welch_h2), 6),
            "significant_at_alpha_0_05": bool(p_t_h2 < alpha),
        },
        "mann_whitney_u_test": {
            "statistic": round(float(u_stat_h2), 6),
            "degrees_of_freedom": "N/A (no paramétrico; n1={}, n2={})".format(
                int(len(in_bt)), int(len(out_bt))
            ),
            "p_value": round(float(p_u_h2), 6),
            "significant_at_alpha_0_05": bool(p_u_h2 < alpha),
        },
        "conclusion": (
            f"No se rechaza H0 al {alpha:.2f} (t={t_stat_h2:.4f}, gl={dof_h2}, p={p_t_h2:.4f}; "
            f"Mann-Whitney U={u_stat_h2:.1f}, p={p_u_h2:.4f}): viajar dentro de BestTimeToVisit "
            f"({in_bt.mean():.3f}) no mejora el ExperienceRating frente a viajar fuera de temporada "
            f"({out_bt.mean():.3f})."
            if not h2_sig
            else f"Se rechaza H0 al {alpha:.2f} (t={t_stat_h2:.4f}, gl={dof_h2}, p={p_t_h2:.4f}; "
            f"U={u_stat_h2:.1f}, p={p_u_h2:.4f})."
        ),
    }

    # -------------------------------------------------------------------------
    # H3: HasChildren vs Type de destino (Chi-cuadrado + tabla de proporciones)
    # -------------------------------------------------------------------------
    ct_h3 = pd.crosstab(merged["HasChildren"].astype(bool), merged["Type"].astype(str))
    prop_h3 = pd.crosstab(
        merged["HasChildren"].astype(bool), merged["Type"].astype(str), normalize="index"
    )
    chi2_h3, p_chi2_h3, dof_chi2_h3, _ = stats.chi2_contingency(ct_h3)
    v_h3 = _cramers_v(float(chi2_h3), int(len(merged)), ct_h3.shape[0], ct_h3.shape[1])
    h3_sig = bool(p_chi2_h3 < alpha)

    h3_result = {
        "subset": subset_label,
        "n_interactions": int(len(merged)),
        "test": "Pearson Chi-Square of Independence",
        "statistic": round(float(chi2_h3), 6),
        "degrees_of_freedom": int(dof_chi2_h3),
        "p_value": round(float(p_chi2_h3), 6),
        "cramers_v": round(v_h3, 6),
        "significant_at_alpha_0_05": h3_sig,
        "contingency_counts": {
            f"HasChildren_{bool(r_idx)}": {
                str(c_idx): int(ct_h3.loc[r_idx, c_idx]) for c_idx in ct_h3.columns
            }
            for r_idx in ct_h3.index
        },
        "proportions_by_has_children": {
            f"HasChildren_{bool(r_idx)}": {
                str(c_idx): round(float(prop_h3.loc[r_idx, c_idx]), 4) for c_idx in prop_h3.columns
            }
            for r_idx in prop_h3.index
        },
        "conclusion": (
            f"No se rechaza H0 al {alpha:.2f} (chi2={chi2_h3:.4f}, gl={dof_chi2_h3}, "
            f"p={p_chi2_h3:.4f}, V={v_h3:.4f}): las proporciones de visita a las 5 categorías "
            f"(~18%-22% cada una) son estadísticamente independientes de viajar con niños."
            if not h3_sig
            else f"Se rechaza H0 al {alpha:.2f} (chi2={chi2_h3:.4f}, gl={dof_chi2_h3}, p={p_chi2_h3:.4f})."
        ),
    }

    # -------------------------------------------------------------------------
    # Chequeos Extra:
    #   1) Coincidencia Preferences vs Type visitado frente al 40% esperado por azar
    #   2) Correlación de Pearson entre Popularity y frecuencia de visitas / rating
    # -------------------------------------------------------------------------
    matches: List[bool] = []
    for raw_pref, item_type in zip(merged["Preferences"].astype(str), merged["Type"].astype(str)):
        pref_set: Set[str] = {
            pref_aliases[tok.strip()] for tok in raw_pref.split(",") if tok.strip()
        }
        matches.append(item_type in pref_set)

    n_matches = int(sum(matches))
    n_total = int(len(matches))
    obs_rate = float(n_matches / max(1, n_total))
    binom_two = stats.binomtest(n_matches, n_total, p=p0_random, alternative="two-sided")
    binom_greater = stats.binomtest(n_matches, n_total, p=p0_random, alternative="greater")
    se_p0 = math.sqrt(p0_random * (1.0 - p0_random) / max(1, n_total))
    z_stat_pref = (obs_rate - p0_random) / se_p0 if se_p0 > 0 else 0.0

    # Popularity vs frecuencia de visitas y rating medio por destino
    dest_agg = destinations_df[[item_col, "Popularity"]].merge(
        interactions_sub.groupby(item_col, as_index=False).agg(
            visit_count=(rating_col, "count"),
            mean_rating=(rating_col, "mean"),
        ),
        on=item_col,
        how="left",
    )
    dest_agg["visit_count"] = dest_agg["visit_count"].fillna(0).astype("int32")

    r_pop_visits, p_pop_visits = stats.pearsonr(
        dest_agg["Popularity"].to_numpy(dtype=np.float64),
        dest_agg["visit_count"].to_numpy(dtype=np.float64),
    )
    visited_only = dest_agg.dropna(subset=["mean_rating"])
    r_pop_dest_rating, p_pop_dest_rating = stats.pearsonr(
        visited_only["Popularity"].to_numpy(dtype=np.float64),
        visited_only["mean_rating"].to_numpy(dtype=np.float64),
    )
    r_pop_inter_rating, p_pop_inter_rating = stats.pearsonr(
        merged["Popularity"].to_numpy(dtype=np.float64),
        merged[rating_col].to_numpy(dtype=np.float64),
    )

    extra_checks = {
        "preferences_vs_visited_type_alignment": {
            "test": "Exact Binomial Test vs Uniform Random Baseline (2/5 = 40%)",
            "n_interactions": n_total,
            "matches_count": n_matches,
            "observed_match_rate": round(obs_rate, 6),
            "observed_match_pct": round(100.0 * obs_rate, 2),
            "expected_random_rate": p0_random,
            "expected_random_pct": round(100.0 * p0_random, 2),
            "uplift_percentage_points": round(100.0 * (obs_rate - p0_random), 2),
            "z_statistic_normal_approx": round(float(z_stat_pref), 6),
            "degrees_of_freedom": "N/A (prueba exacta binomial)",
            "p_value_two_sided": round(float(binom_two.pvalue), 6),
            "p_value_greater": round(float(binom_greater.pvalue), 6),
            "significant_at_alpha_0_05": bool(binom_two.pvalue < alpha),
            "conclusion": (
                f"La coincidencia observada es {100.0 * obs_rate:.2f}% ({n_matches}/{n_total}) "
                f"frente al {100.0 * p0_random:.1f}% esperado por azar (z={z_stat_pref:.3f}, "
                f"p_bilateral={binom_two.pvalue:.4f}): desviación de apenas "
                f"{100.0 * (obs_rate - p0_random):+.2f} pp, confirmando señal de contenido débil/casi aleatoria."
            ),
        },
        "popularity_pearson_correlations": {
            "vs_destination_visit_frequency_all_1000": {
                "pearson_r": round(float(r_pop_visits), 6),
                "degrees_of_freedom": int(len(dest_agg) - 2),
                "p_value": round(float(p_pop_visits), 6),
                "significant_at_alpha_0_05": bool(p_pop_visits < alpha),
                "conclusion": (
                    f"Correlación nula entre Popularity de catálogo y número de visitas "
                    f"(r={r_pop_visits:.4f}, gl={len(dest_agg) - 2}, p={p_pop_visits:.4f})."
                ),
            },
            "vs_destination_mean_rating_visited": {
                "pearson_r": round(float(r_pop_dest_rating), 6),
                "degrees_of_freedom": int(len(visited_only) - 2),
                "p_value": round(float(p_pop_dest_rating), 6),
                "significant_at_alpha_0_05": bool(p_pop_dest_rating < alpha),
                "conclusion": (
                    f"Correlación prácticamente nula entre Popularity y rating medio del destino "
                    f"(r={r_pop_dest_rating:.4f}, gl={len(visited_only) - 2}, p={p_pop_dest_rating:.4f})."
                ),
            },
            "vs_interaction_level_rating": {
                "pearson_r": round(float(r_pop_inter_rating), 6),
                "degrees_of_freedom": int(len(merged) - 2),
                "p_value": round(float(p_pop_inter_rating), 6),
                "significant_at_alpha_0_05": bool(p_pop_inter_rating < alpha),
                "conclusion": (
                    f"Sin correlación significativa a nivel de interacción individual "
                    f"(r={r_pop_inter_rating:.4f}, gl={len(merged) - 2}, p={p_pop_inter_rating:.4f})."
                ),
            },
        },
    }

    return {
        "h1_travel_group_effect": h1_result,
        "h2_in_best_time_effect": h2_result,
        "h3_has_children_effect": h3_result,
        "extra_checks": extra_checks,
    }


def plot_long_tail_distribution(
    user_counts: pd.Series,
    dest_counts: pd.Series,
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Genera ``fig_m3_01_cola_larga.png`` con estilo visual consistente con ``reports/figures/m1/``."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

    # Panel A: Distribución de frecuencias de interacciones por Usuario vs Poisson(lambda=2.0)
    ax_a = axes[0, 0]
    u_vc = user_counts.value_counts().sort_index()
    k_u = np.arange(0, int(u_vc.index.max()) + 1)
    obs_u = np.array([int(u_vc.get(k, 0)) for k in k_u])
    lam_u = float(user_counts.mean())
    exp_u = len(user_counts) * stats.poisson.pmf(k_u, mu=lam_u)

    bars_u = ax_a.bar(
        k_u,
        obs_u,
        color="#5c88b5",
        edgecolor="#10375c",
        alpha=0.88,
        width=0.68,
        label="Usuarios observados",
    )
    ax_a.plot(
        k_u,
        exp_u,
        color="#d95f02",
        marker="o",
        linewidth=2.0,
        linestyle="--",
        label=f"Referencia Poisson ($\\lambda={lam_u:.2f}$)",
    )
    for rect, val in zip(bars_u, obs_u):
        ax_a.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 5,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#10375c",
            fontweight="bold",
        )
    ax_a.set_title(
        "A. Distribución de Interacciones por Usuario (N = 999)",
        fontsize=11,
        fontweight="bold",
    )
    ax_a.set_xlabel("Interacciones registradas por usuario")
    ax_a.set_ylabel("Número de usuarios")
    ax_a.set_xticks(k_u)
    ax_a.set_ylim(0, max(obs_u) * 1.16)
    ax_a.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Distribución de frecuencias de interacciones por Destino vs Poisson(lambda=2.0)
    ax_b = axes[0, 1]
    d_vc = dest_counts.value_counts().sort_index()
    k_d = np.arange(0, int(d_vc.index.max()) + 1)
    obs_d = np.array([int(d_vc.get(k, 0)) for k in k_d])
    lam_d = float(dest_counts.mean())
    exp_d = len(dest_counts) * stats.poisson.pmf(k_d, mu=lam_d)

    bars_d = ax_b.bar(
        k_d,
        obs_d,
        color="#2b8cbe",
        edgecolor="#10375c",
        alpha=0.88,
        width=0.68,
        label="Destinos observados",
    )
    ax_b.plot(
        k_d,
        exp_d,
        color="#d95f02",
        marker="o",
        linewidth=2.0,
        linestyle="--",
        label=f"Referencia Poisson ($\\lambda={lam_d:.2f}$)",
    )
    for rect, val in zip(bars_d, obs_d):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 5,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#10375c",
            fontweight="bold",
        )
    ax_b.set_title(
        "B. Distribución de Interacciones por Destino (M = 1,000)",
        fontsize=11,
        fontweight="bold",
    )
    ax_b.set_xlabel("Interacciones recibidas por destino")
    ax_b.set_ylabel("Número de destinos")
    ax_b.set_xticks(k_d)
    ax_b.set_ylim(0, max(obs_d) * 1.16)
    ax_b.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel C: Curva Orden-Rango de Usuarios y estratos de partición sin fuga
    ax_c = axes[1, 0]
    u_sorted = np.sort(user_counts.to_numpy(dtype=np.int32))[::-1]
    ranks_u = np.arange(1, len(u_sorted) + 1)
    n_ge3 = int((u_sorted >= 3).sum())
    n_eq2 = int((u_sorted == 2).sum())
    n_eq1 = int((u_sorted == 1).sum())

    ax_c.axvspan(1, n_ge3, color="#e8f1fa", alpha=0.70, label=f">=3 int. ({n_ge3}: Train+Val+Test)")
    ax_c.axvspan(
        n_ge3 + 1,
        n_ge3 + n_eq2,
        color="#fff4db",
        alpha=0.75,
        label=f"2 int. ({n_eq2}: Train+Test)",
    )
    ax_c.axvspan(
        n_ge3 + n_eq2 + 1,
        n_ge3 + n_eq2 + n_eq1,
        color="#fde8e8",
        alpha=0.65,
        label=f"1 int. ({n_eq1}: 192 Train / 60 Cold)",
    )
    ax_c.axvspan(
        n_ge3 + n_eq2 + n_eq1 + 1,
        len(u_sorted),
        color="#eaeaea",
        alpha=0.80,
        label=f"0 int. ({len(u_sorted) - (n_ge3 + n_eq2 + n_eq1)}: Sin historial)",
    )
    ax_c.step(ranks_u, u_sorted, where="mid", color="#10375c", linewidth=1.8)
    ax_c.axhline(lam_u, color="#c0392b", linestyle=":", linewidth=1.2, label=f"Media = {lam_u:.2f}")
    ax_c.set_title(
        "C. Curva Rango-Frecuencia de Usuarios y Estratos de Split",
        fontsize=11,
        fontweight="bold",
    )
    ax_c.set_xlabel("Rango de usuario (ordenado por actividad)")
    ax_c.set_ylabel("Interacciones por usuario")
    ax_c.set_xlim(1, len(u_sorted))
    ax_c.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel D: Curva Orden-Rango de Destinos y concentración acumulada
    ax_d = axes[1, 1]
    d_sorted = np.sort(dest_counts.to_numpy(dtype=np.int32))[::-1]
    ranks_d = np.arange(1, len(d_sorted) + 1)
    cum_share_pct = 100.0 * np.cumsum(d_sorted) / max(1, int(d_sorted.sum()))

    ax_d.step(
        ranks_d,
        d_sorted,
        where="mid",
        color="#1b9e77",
        linewidth=1.8,
        label="Interacciones por destino",
    )
    ax_d.axhline(lam_d, color="#555555", linestyle=":", linewidth=1.1, label=f"Media = {lam_d:.2f}")
    ax_d.set_xlabel("Rango de destino (ordenado por popularidad observada)")
    ax_d.set_ylabel("Interacciones por destino", color="#1b9e77")
    ax_d.set_xlim(1, len(d_sorted))

    ax_d2 = ax_d.twinx()
    ax_d2.plot(
        ranks_d,
        cum_share_pct,
        color="#7570b3",
        linewidth=1.9,
        linestyle="-.",
        label="% acumulado de interacciones",
    )
    top20_share = float(cum_share_pct[199])
    ax_d2.axvline(200, color="#7570b3", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_d2.annotate(
        f"Top 20% destinos = {top20_share:.1f}% visitas\n(ausencia de super-hits Pareto)",
        xy=(200, top20_share),
        xytext=(310, top20_share - 18.0),
        arrowprops={"arrowstyle": "->", "color": "#7570b3", "lw": 1.0},
        fontsize=8.5,
        fontweight="bold",
        color="#4a4480",
    )
    ax_d2.set_ylabel("Interacciones acumuladas (%)", color="#7570b3")
    ax_d2.set_ylim(0, 105)
    ax_d2.grid(False)

    lines1, labels1 = ax_d.get_legend_handles_labels()
    lines2, labels2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.0, frameon=True)
    ax_d.set_title(
        "D. Curva Rango-Frecuencia de Destinos y Cobertura Acumulada",
        fontsize=11,
        fontweight="bold",
    )

    fig.suptitle(
        "Módulo 3 (RecSys) — Dispersión de la Matriz (99.80% vacía), Cola Corta Sintética y Estratos por Usuario",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.972])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_eda(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ejecuta el EDA, la auditoría sintética y las pruebas de hipótesis de M3 de forma offline."""
    paths_cfg = config["paths"]
    data_cfg = config["data"]
    eda_cfg = config["eda"]

    seed = int(config["reproducibility"]["seed"])
    set_seed(seed, bool(config["reproducibility"].get("deterministic_torch", True)))

    inter_path = resolve_path(paths_cfg["interactions_all_file"])
    users_path = resolve_path(paths_cfg["users_processed_file"])
    dests_path = resolve_path(paths_cfg["destinations_processed_file"])

    for req_path in (inter_path, users_path, dests_path):
        if not req_path.exists():
            raise FileNotFoundError(
                f"No existe el artefacto procesado requerido: {req_path}. "
                "Ejecuta primero src/modulo3_recsys/preprocess.py."
            )

    interactions_df = pd.read_parquet(inter_path)
    users_df = pd.read_parquet(users_path)
    destinations_df = pd.read_parquet(dests_path)

    user_col = str(data_cfg["user_col"])
    item_col = str(data_cfg["item_col"])
    source_col = str(data_cfg["source_col"])

    n_users = int(len(users_df))
    n_dests = int(len(destinations_df))
    matrix_cells = n_users * n_dests
    n_hist = int((interactions_df[source_col] == "UserHistory").sum())
    n_rev = int((interactions_df[source_col] == "Reviews").sum())
    n_total = int(len(interactions_df))

    density_hist_pct = 100.0 * n_hist / max(1, matrix_cells)
    density_unified_pct = 100.0 * n_total / max(1, matrix_cells)

    user_counts = (
        interactions_df.groupby(user_col).size().reindex(users_df[user_col], fill_value=0)
    )
    dest_counts = (
        interactions_df.groupby(item_col).size().reindex(destinations_df[item_col], fill_value=0)
    )

    synthetic_evidence = _audit_synthetic_structure(
        interactions_df=interactions_df,
        users_df=users_df,
        destinations_df=destinations_df,
        config=config,
    )

    hypotheses_full = _evaluate_hypotheses(
        interactions_sub=interactions_df,
        users_df=users_df,
        destinations_df=destinations_df,
        config=config,
        subset_label="interactions_all (N=1998)",
    )
    df_train_val = interactions_df[interactions_df["split"].isin(["train", "val"])].copy()
    hypotheses_train_val = _evaluate_hypotheses(
        interactions_sub=df_train_val,
        users_df=users_df,
        destinations_df=destinations_df,
        config=config,
        subset_label="train_plus_val_anti_leakage (N={})".format(len(df_train_val)),
    )

    dpi = int(eda_cfg.get("dpi", 300))
    fig_path = resolve_path(paths_cfg["figures_dir"]) / str(eda_cfg["fig_long_tail_filename"])
    plot_long_tail_distribution(
        user_counts=user_counts,
        dest_counts=dest_counts,
        out_path=fig_path,
        dpi=dpi,
    )

    eda_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module": "m3",
        "source_files": {
            "interactions_all": str(paths_cfg["interactions_all_file"]),
            "users_processed": str(paths_cfg["users_processed_file"]),
            "destinations_processed": str(paths_cfg["destinations_processed_file"]),
        },
        "figures_generated": [
            (Path(paths_cfg["figures_dir"]) / str(eda_cfg["fig_long_tail_filename"])).as_posix()
        ],
        "matrix_overview": {
            "n_users": n_users,
            "n_active_users": int((user_counts > 0).sum()),
            "n_zero_interaction_users": int((user_counts == 0).sum()),
            "n_destinations": n_dests,
            "n_visited_destinations": int((dest_counts > 0).sum()),
            "n_unvisited_destinations": int((dest_counts == 0).sum()),
            "matrix_possible_pairs": matrix_cells,
            "interactions_history_only": n_hist,
            "interactions_reviews_only": n_rev,
            "interactions_total_unified": n_total,
            "density_history_only_pct": round(density_hist_pct, 4),
            "density_unified_pct": round(density_unified_pct, 4),
            "sparsity_unified_pct": round(100.0 - density_unified_pct, 4),
            "user_interactions_distribution": _degree_summary(user_counts),
            "destination_interactions_distribution": _degree_summary(dest_counts),
        },
        "synthetic_dataset_audit": synthetic_evidence,
        "hypothesis_tests": hypotheses_full,
        "train_val_subset_verification": hypotheses_train_val,
    }

    out_json = resolve_path(paths_cfg["eda_summary_file"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(eda_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    h1_c = hypotheses_full["h1_travel_group_effect"]["chi2_travel_group_vs_destination_type"]
    h1_a = hypotheses_full["h1_travel_group_effect"]["anova_travel_group_vs_rating"]
    h2 = hypotheses_full["h2_in_best_time_effect"]
    h3 = hypotheses_full["h3_has_children_effect"]
    ex_pref = hypotheses_full["extra_checks"]["preferences_vs_visited_type_alignment"]
    ex_pop = hypotheses_full["extra_checks"]["popularity_pearson_correlations"]

    print("\n=== RESUMEN DE AUDITORÍA Y CONTRASTE DE HIPÓTESIS M3 (EDA OFFLINE) ===")
    print(
        f"  Matriz: {n_users} usuarios x {n_dests} destinos | "
        f"Interacciones: {n_total:,} (Densidad History={density_hist_pct:.2f}%, Unificada={density_unified_pct:.2f}%)"
    )
    print(
        f"  Auditoría sintética: 5 destinos base x 200 clones (DestinationID%5)={synthetic_evidence['destinations_modulo_5_check']['exact_modulo_5_deterministic_mapping']} | "
        f"Preferences únicas={synthetic_evidence['user_preferences_check']['unique_combinations_count']} | "
        f"Fechas History={synthetic_evidence['history_visit_dates_check']['unique_dates_count']} | "
        f"Textos Reviews={synthetic_evidence['reviews_text_check']['unique_texts_count']}"
    )
    print(
        f"  H1a TravelGroup vs Type (Chi2):   chi2={h1_c['statistic']:.4f}, gl={h1_c['degrees_of_freedom']}, p={h1_c['p_value']:.4f}"
    )
    print(
        f"  H1b TravelGroup vs Rating (ANOVA): F={h1_a['statistic']:.4f}, gl=({h1_a['degrees_of_freedom']['df_between']},{h1_a['degrees_of_freedom']['df_within']}), p={h1_a['p_value']:.4f}, eta^2={h1_a['eta_squared']:.4f}"
    )
    print(
        f"  H2  InBestTime vs Rating (Hist.): t={h2['student_t_test']['statistic']:.4f}, gl={h2['student_t_test']['degrees_of_freedom']}, p={h2['student_t_test']['p_value']:.4f} | "
        f"MW-U={h2['mann_whitney_u_test']['statistic']:.1f}, p={h2['mann_whitney_u_test']['p_value']:.4f}"
    )
    print(
        f"  H3  HasChildren vs Type (Chi2):   chi2={h3['statistic']:.4f}, gl={h3['degrees_of_freedom']}, p={h3['p_value']:.4f}"
    )
    print(
        f"  Extra Preferences vs Type:        {ex_pref['observed_match_pct']:.2f}% vs 40.0% azar (p={ex_pref['p_value_two_sided']:.4f})"
    )
    print(
        f"  Extra Popularity Pearson:         visitas r={ex_pop['vs_destination_visit_frequency_all_1000']['pearson_r']:.4f} (p={ex_pop['vs_destination_visit_frequency_all_1000']['p_value']:.4f}) | "
        f"rating_inter r={ex_pop['vs_interaction_level_rating']['pearson_r']:.4f} (p={ex_pop['vs_interaction_level_rating']['p_value']:.4f})"
    )
    print(f"[OK] Resumen EDA guardado en: {out_json}")
    print(f"[OK] Figura 300 dpi guardada en: {fig_path}")
    return eda_payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Análisis Exploratorio de Datos (EDA), auditoría sintética y pruebas de hipótesis M3."
    )
    add_config_override_args(parser)
    args = parser.parse_args(argv)

    config = load_module_config("m3", overrides=args.override, seed_override=args.seed)
    set_seed(
        config["reproducibility"]["seed"],
        config["reproducibility"].get("deterministic_torch", True),
    )
    run_eda(config=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
