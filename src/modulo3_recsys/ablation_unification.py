"""Estudio de ablación reproducible sobre la unificación de ``UserHistory`` y ``Reviews`` en M3.

Compara exactamente 3 escenarios bajo el mismo protocolo experimental (misma partición por usuario
libre de fuga, mismos hiperparámetros óptimos de ``models/m3/best_hparams.json``, mismo muestreo
de negativos, enmascaramiento ``-inf`` de ítems vistos en ``train`` y las mismas 30 semillas
independientes ``42..71``), **sin modificar ningún modelo guardado en ``models/m3/``**:
    1. ``Solo UserHistory`` (999 interacciones, densidad 0.10%).
    2. ``Solo Reviews`` (999 interacciones, densidad 0.10%).
    3. ``Unificado (UserHistory + Reviews)`` (1,998 interacciones, densidad 0.20%, leído desde
       ``reports/metrics/m3_eval30.json`` para comparación exacta con la Fase 2).

Uso desde CLI:
    python -m src.modulo3_recsys.ablation_unification --config config/m3_recsys.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.baselines import PopularityBaseline
from src.modulo3_recsys.evaluate import (
    MODEL_COLORS,
    MODEL_LABELS,
    evaluate_score_matrix_full,
)
from src.modulo3_recsys.models import (
    RecSysDataContext,
    TwoTowerModel,
    _build_ground_truth_map,
    prepare_recsys_context,
)
from src.modulo3_recsys.preprocess import partition_interactions_by_user
from src.modulo3_recsys.train import (
    _build_fixed_val_triples,
    _configure_torch_threads,
    _score_model,
    fit_recsys_model,
    resolve_hparams,
)
from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.metrics_logger import aggregate_seed_metrics
from src.utils.seed import get_seed_list, set_seed

SCENARIO_ORDER = ("history_only", "reviews_only", "unified")
SCENARIO_LABELS = {
    "history_only": "Solo UserHistory\n(999 int., 0.10%)",
    "reviews_only": "Solo Reviews\n(999 int., 0.10%)",
    "unified": "Unificado\n(1,998 int., 0.20%)",
}
SCENARIO_SHORT_LABELS = {
    "history_only": "Solo UserHistory",
    "reviews_only": "Solo Reviews",
    "unified": "Unificado (UserHistory + Reviews)",
}


def build_inmemory_context_from_splits(
    users_df: pd.DataFrame,
    destinations_df: pd.DataFrame,
    splits: Mapping[str, pd.DataFrame],
    config: Mapping[str, Any],
) -> RecSysDataContext:
    """Construye un ``RecSysDataContext`` en memoria para un subconjunto particionado sin escribir a disco."""
    data_cfg = config["data"]
    eval_cfg = config["evaluation"]

    u_sorted = users_df.sort_values("user_idx", kind="mergesort").reset_index(drop=True)
    d_sorted = destinations_df.sort_values("item_idx", kind="mergesort").reset_index(drop=True)

    num_users = int(len(u_sorted))
    num_items = int(len(d_sorted))

    user_content_cols = [str(c) for c in data_cfg["user_content_columns"]]
    item_content_cols = [str(c) for c in data_cfg["item_content_columns"]]

    user_feat_np = u_sorted[user_content_cols].to_numpy(dtype=np.float32, copy=True)
    item_feat_np = d_sorted[item_content_cols].to_numpy(dtype=np.float32, copy=True)

    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]
    cold_df = splits["cold_start_test"]

    train_pos_u = train_df["user_idx"].to_numpy(dtype=np.int64, copy=True)
    train_pos_i = train_df["item_idx"].to_numpy(dtype=np.int64, copy=True)
    val_pos_u = val_df["user_idx"].to_numpy(dtype=np.int64, copy=True)
    val_pos_i = val_df["item_idx"].to_numpy(dtype=np.int64, copy=True)

    train_seen_matrix = np.zeros((num_users, num_items), dtype=bool)
    train_seen_matrix[train_pos_u, train_pos_i] = True

    train_user_counts = train_seen_matrix.sum(axis=1).astype(np.int32)
    train_item_counts = train_seen_matrix.sum(axis=0).astype(np.int32)

    seen_train_items: Dict[int, Set[int]] = {}
    for u_idx, i_idx in zip(train_pos_u, train_pos_i):
        seen_train_items.setdefault(int(u_idx), set()).add(int(i_idx))

    val_gt, val_eval_users = _build_ground_truth_map(val_df)
    test_gt, test_eval_users = _build_ground_truth_map(test_df)
    cold_gt, cold_eval_users = _build_ground_truth_map(cold_df)

    low_max = int(eval_cfg.get("low_train_interactions_max", 1))
    test_low_users = np.array(
        [u for u in test_eval_users if int(train_user_counts[u]) == low_max], dtype=np.int64
    )
    test_high_users = np.array(
        [u for u in test_eval_users if int(train_user_counts[u]) > low_max], dtype=np.int64
    )

    return RecSysDataContext(
        users_df=u_sorted,
        destinations_df=d_sorted,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        cold_start_df=cold_df,
        num_users=num_users,
        num_items=num_items,
        user_content_cols=user_content_cols,
        item_content_cols=item_content_cols,
        user_features=torch.from_numpy(user_feat_np),
        item_features=torch.from_numpy(item_feat_np),
        known_user_mask=torch.from_numpy(train_user_counts > 0),
        train_user_counts=train_user_counts,
        train_item_counts=train_item_counts,
        train_seen_matrix=train_seen_matrix,
        seen_train_items=seen_train_items,
        train_pos_u=train_pos_u,
        train_pos_i=train_pos_i,
        val_pos_u=val_pos_u,
        val_pos_i=val_pos_i,
        val_ground_truth=val_gt,
        val_eval_users=val_eval_users,
        test_ground_truth=test_gt,
        test_eval_users=test_eval_users,
        test_low_users=test_low_users,
        test_high_users=test_high_users,
        cold_ground_truth=cold_gt,
        cold_eval_users=cold_eval_users,
    )


def _extract_partition_stats(
    ctx: RecSysDataContext,
    total_interactions: int,
) -> Dict[str, Any]:
    matrix_cells = int(ctx.num_users * ctx.num_items)
    density_pct = 100.0 * float(total_interactions) / max(1, matrix_cells)
    active_users = int(
        len(
            set(ctx.train_df["user_idx"].astype(int))
            | set(ctx.cold_start_df["user_idx"].astype(int))
        )
    )
    return {
        "total_interactions": int(total_interactions),
        "catalog_users": int(ctx.num_users),
        "catalog_destinations": int(ctx.num_items),
        "active_users": active_users,
        "zero_interaction_users": int(ctx.num_users - active_users),
        "matrix_density_pct": round(density_pct, 4),
        "matrix_sparsity_pct": round(100.0 - density_pct, 4),
        "train_rows": int(len(ctx.train_df)),
        "train_users": int(ctx.train_df["user_idx"].nunique()),
        "train_destinations": int(ctx.train_df["item_idx"].nunique()),
        "val_rows": int(len(ctx.val_df)),
        "val_users": int(len(ctx.val_eval_users)),
        "test_rows": int(len(ctx.test_df)),
        "test_users": int(len(ctx.test_eval_users)),
        "test_users_train_eq_1": int(len(ctx.test_low_users)),
        "test_users_train_ge_2": int(len(ctx.test_high_users)),
        "cold_start_rows": int(len(ctx.cold_start_df)),
        "cold_start_users": int(len(ctx.cold_eval_users)),
    }


def _deterministic_metric_summary(flat_metrics: Mapping[str, float], n_seeds: int) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for metric in ("precision@5", "recall@5", "ndcg@5", "coverage@5", "gini@5"):
        val = float(flat_metrics[metric])
        out[metric] = {
            "mean": val,
            "std": 0.0,
            "min": val,
            "max": val,
            "best": val,
            "worst": val,
            "n": float(n_seeds),
        }
    return out


def _annotate_best_worst(summary_map: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    lower_better = {"gini@5", "val_loss", "train_seconds"}
    for m_key, s_dict in summary_map.items():
        if m_key in lower_better:
            s_dict["best"] = s_dict["min"]
            s_dict["worst"] = s_dict["max"]
        else:
            s_dict["best"] = s_dict["max"]
            s_dict["worst"] = s_dict["min"]
    return summary_map


def _run_single_source_scenario(
    scenario_id: str,
    source_filter: str,
    interactions_all_df: pd.DataFrame,
    users_df: pd.DataFrame,
    destinations_df: pd.DataFrame,
    config: Mapping[str, Any],
    hps: Mapping[str, Dict[str, Any]],
    seeds: List[int],
) -> Dict[str, Any]:
    """Ejecuta partición sin fuga + evaluación en 30 semillas para una fuente aislada."""
    t_scen = time.perf_counter()
    data_cfg = config["data"]
    partition_cfg = config["partition"]
    eval_cfg = config["evaluation"]
    mode_cfg = config["training"]["modes"]["eval30"]

    base_seed = int(config["reproducibility"]["seed"])
    epochs = int(mode_cfg["epochs"])
    patience = int(config["training"]["early_stopping_patience"])
    k_values = [int(k) for k in eval_cfg["k_values"]]
    mask_seen = bool(eval_cfg.get("exclude_seen_train_items", True))

    clean_cols = [
        c for c in interactions_all_df.columns if c not in ("split", "ReviewText")
    ]
    sub_interactions = (
        interactions_all_df.loc[interactions_all_df[str(data_cfg["source_col"])] == source_filter, clean_cols]
        .reset_index(drop=True)
        .copy()
    )

    _, splits, partition_audit = partition_interactions_by_user(
        interactions=sub_interactions,
        partition_cfg=partition_cfg,
        data_cfg=data_cfg,
        seed=base_seed,
    )
    ctx_sub = build_inmemory_context_from_splits(
        users_df=users_df,
        destinations_df=destinations_df,
        splits=splits,
        config=config,
    )
    part_stats = _extract_partition_stats(ctx_sub, total_interactions=len(sub_interactions))

    print(
        f"\n[ablación:{scenario_id}] filas={part_stats['total_interactions']} "
        f"(densidad={part_stats['matrix_density_pct']:.2f}%) | "
        f"train={part_stats['train_rows']} ({part_stats['train_users']} u) | "
        f"val={part_stats['val_users']} u | "
        f"test={part_stats['test_users']} u (train=1: {part_stats['test_users_train_eq_1']}, "
        f"train>=2: {part_stats['test_users_train_ge_2']}) | "
        f"cold={part_stats['cold_start_users']} u"
    )

    # 1. Baseline Popularidad (determinista)
    pop_model = PopularityBaseline.fit(
        ctx_sub, tiebreak_scale=float(config["baselines"]["popularity"]["tiebreak_scale"])
    )
    pop_eval = evaluate_score_matrix_full(
        pop_model.score_all_items(ctx_sub.num_users),
        ctx_sub,
        k_values=k_values,
        mask_seen_train=mask_seen,
    )
    pop_summary = _deterministic_metric_summary(pop_eval["test"]["overall"]["flat"], len(seeds))

    # 2. MF y Two-Tower sobre las 30 semillas independientes (42..71)
    val_triples = _build_fixed_val_triples(
        ctx=ctx_sub,
        val_neg_ratio=int(config["training"].get("val_negative_sampling_ratio", 4)),
        base_seed=seeds[0],
    )

    records_by_arch: Dict[str, List[Dict[str, Any]]] = {"mf": [], "two_tower": []}
    for run_idx, seed in enumerate(seeds, start=1):
        for arch in ("mf", "two_tower"):
            model, hist = fit_recsys_model(
                arch=arch,
                hparams=hps[arch],
                ctx=ctx_sub,
                config=config,
                seed=seed,
                epochs=epochs,
                patience=patience,
                val_triples=val_triples,
            )
            full_eval = evaluate_score_matrix_full(
                _score_model(model, ctx_sub),
                ctx_sub,
                k_values=k_values,
                mask_seen_train=mask_seen,
            )
            t_flat = full_eval["test"]["overall"]["flat"]
            lo_flat = full_eval["test"]["by_train_activity"]["low_train_interactions_eq_1"]["flat"]
            hi_flat = full_eval["test"]["by_train_activity"]["high_train_interactions_ge_2"]["flat"]
            cs_flat = full_eval["cold_start_test"]["flat"]

            records_by_arch[arch].append(
                {
                    "seed": int(seed),
                    "run_index": int(run_idx),
                    "n_parameters": int(hist["n_parameters"]),
                    "precision@5": float(t_flat["precision@5"]),
                    "recall@5": float(t_flat["recall@5"]),
                    "ndcg@5": float(t_flat["ndcg@5"]),
                    "coverage@5": float(t_flat["coverage@5"]),
                    "gini@5": float(t_flat["gini@5"]),
                    "ndcg@5_train_eq_1": float(lo_flat["ndcg@5"]),
                    "ndcg@5_train_ge_2": float(hi_flat["ndcg@5"]),
                    "ndcg@5_cold_start": float(cs_flat["ndcg@5"]),
                    "best_epoch": int(hist["best_epoch"]),
                    "val_ndcg@5": float(full_eval["val"]["flat"]["ndcg@5"]),
                    "val_loss": round(float(hist["best_val_loss"]), 6),
                    "train_seconds": float(hist["train_seconds"]),
                }
            )

        if run_idx in (1, 10, 20, 30) or run_idx == len(seeds):
            mf_last = records_by_arch["mf"][-1]
            tt_last = records_by_arch["two_tower"][-1]
            print(
                f"  [{scenario_id}] semilla {seed} ({run_idx:2d}/{len(seeds)}) | "
                f"mf NDCG@5={mf_last['ndcg@5']:.4f} | "
                f"two_tower NDCG@5={tt_last['ndcg@5']:.4f} | "
                f"{time.perf_counter() - t_scen:.1f}s"
            )

    mf_summary = _annotate_best_worst(
        aggregate_seed_metrics(records_by_arch["mf"], exclude_keys=("seed", "run_index", "n_parameters"))
    )
    tt_summary = _annotate_best_worst(
        aggregate_seed_metrics(records_by_arch["two_tower"], exclude_keys=("seed", "run_index", "n_parameters"))
    )

    return {
        "scenario_id": scenario_id,
        "scenario_label": SCENARIO_SHORT_LABELS[scenario_id],
        "source_used": source_filter,
        "wall_seconds": round(time.perf_counter() - t_scen, 4),
        "partition_stats": part_stats,
        "partition_leakage_checks": partition_audit["leakage_checks"],
        "models": {
            "popularity": {
                "label": MODEL_LABELS["popularity"],
                "n_parameters": 0,
                "summary": pop_summary,
            },
            "mf": {
                "label": MODEL_LABELS["mf"],
                "n_parameters": int(records_by_arch["mf"][0]["n_parameters"]),
                "summary": mf_summary,
                "per_seed": records_by_arch["mf"],
            },
            "two_tower": {
                "label": MODEL_LABELS["two_tower"],
                "n_parameters": int(records_by_arch["two_tower"][0]["n_parameters"]),
                "summary": tt_summary,
                "per_seed": records_by_arch["two_tower"],
            },
        },
    }


def _load_unified_scenario_from_eval30(
    config: Mapping[str, Any],
    n_seeds_expected: int,
) -> Dict[str, Any]:
    """Carga el escenario unificado directamente desde ``m3_eval30.json`` y ``data/processed/m3/``."""
    eval30_path = resolve_path(config["paths"]["eval30_json"])
    if not eval30_path.exists():
        raise FileNotFoundError(
            f"No existe {eval30_path}. Ejecuta primero: python run.py train --module m3 --mode eval30"
        )
    eval30_data = json.loads(eval30_path.read_text(encoding="utf-8"))
    ctx_uni = prepare_recsys_context(config)
    total_uni = int(
        len(ctx_uni.train_df)
        + len(ctx_uni.val_df)
        + len(ctx_uni.test_df)
        + len(ctx_uni.cold_start_df)
    )
    part_stats = _extract_partition_stats(ctx_uni, total_interactions=total_uni)

    pop_ref = eval30_data["metadata"]["popularity_test_reference"]
    pop_summary = _deterministic_metric_summary(pop_ref, n_seeds=n_seeds_expected)

    mf_sum = eval30_data["summary"]["mf"]
    tt_sum = eval30_data["summary"]["two_tower"]
    mf_params = int(mf_sum["n_parameters"]["mean"])
    tt_params = int(tt_sum["n_parameters"]["mean"])

    return {
        "scenario_id": "unified",
        "scenario_label": SCENARIO_SHORT_LABELS["unified"],
        "source_used": "UserHistory + Reviews (from reports/metrics/m3_eval30.json)",
        "wall_seconds": 0.0,
        "partition_stats": part_stats,
        "models": {
            "popularity": {
                "label": MODEL_LABELS["popularity"],
                "n_parameters": 0,
                "summary": pop_summary,
            },
            "mf": {
                "label": MODEL_LABELS["mf"],
                "n_parameters": mf_params,
                "summary": mf_sum,
            },
            "two_tower": {
                "label": MODEL_LABELS["two_tower"],
                "n_parameters": tt_params,
                "summary": tt_sum,
            },
        },
    }


def _export_ablation_csv(
    scenarios_map: Mapping[str, Any],
    out_csv_path: Path,
    n_seeds: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for scen_id in SCENARIO_ORDER:
        scen = scenarios_map[scen_id]
        p = scen["partition_stats"]
        for m_id in ("popularity", "mf", "two_tower"):
            m_obj = scen["models"][m_id]
            s = m_obj["summary"]
            rows.append(
                {
                    "scenario_id": scen_id,
                    "scenario_label": scen["scenario_label"],
                    "model_id": m_id,
                    "model_label": m_obj["label"],
                    "n_parameters": int(m_obj["n_parameters"]),
                    "total_interactions": int(p["total_interactions"]),
                    "matrix_density_pct": float(p["matrix_density_pct"]),
                    "train_rows": int(p["train_rows"]),
                    "train_users": int(p["train_users"]),
                    "val_users": int(p["val_users"]),
                    "test_users": int(p["test_users"]),
                    "test_users_train_eq_1": int(p["test_users_train_eq_1"]),
                    "test_users_train_ge_2": int(p["test_users_train_ge_2"]),
                    "cold_start_users": int(p["cold_start_users"]),
                    "n_seeds": int(n_seeds),
                    "precision@5_mean": round(float(s["precision@5"]["mean"]), 6),
                    "precision@5_std": round(float(s["precision@5"]["std"]), 6),
                    "recall@5_mean": round(float(s["recall@5"]["mean"]), 6),
                    "recall@5_std": round(float(s["recall@5"]["std"]), 6),
                    "ndcg@5_mean": round(float(s["ndcg@5"]["mean"]), 6),
                    "ndcg@5_std": round(float(s["ndcg@5"]["std"]), 6),
                    "coverage@5_mean": round(float(s["coverage@5"]["mean"]), 6),
                    "coverage@5_std": round(float(s["coverage@5"]["std"]), 6),
                    "gini@5_mean": round(float(s["gini@5"]["mean"]), 6),
                    "gini@5_std": round(float(s["gini@5"]["std"]), 6),
                }
            )

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return rows


def plot_ablation_unification(
    scenarios_map: Mapping[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Genera ``fig_m3_08_ablacion_unificacion.png`` (Panel A: NDCG@5; Panel B: usuarios y Coverage@5)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    x = np.arange(len(SCENARIO_ORDER), dtype=np.float64)
    x_labels = [SCENARIO_LABELS[s] for s in SCENARIO_ORDER]
    width = 0.25
    model_ids = ("popularity", "mf", "two_tower")
    offsets = (-width, 0.0, width)

    # ----------------------------------------------------------------- Panel A
    max_bar_top = 0.0
    for m_id, offset in zip(model_ids, offsets):
        means = np.array(
            [float(scenarios_map[s]["models"][m_id]["summary"]["ndcg@5"]["mean"]) for s in SCENARIO_ORDER]
        )
        stds = np.array(
            [float(scenarios_map[s]["models"][m_id]["summary"]["ndcg@5"]["std"]) for s in SCENARIO_ORDER]
        )
        max_bar_top = max(max_bar_top, float(np.max(means + stds)))

        bars = ax_a.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=4,
            color=MODEL_COLORS[m_id],
            edgecolor="#10375c",
            alpha=0.88,
            error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
            label=MODEL_LABELS[m_id],
        )
        for rect, m_val, s_val in zip(bars, means, stds):
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0,
                m_val + s_val + max(max_bar_top * 0.025, 0.00012),
                f"{m_val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#10375c",
            )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(x_labels)
    ax_a.set_ylim(0.0, max(max_bar_top * 1.26, 0.006))
    ax_a.set_ylabel("NDCG@5 en Test (media ± std, 30 semillas)")
    ax_a.set_title(
        "A. Desempeño de Ranking Top-5 (NDCG@5) por Escenario",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_a.legend(loc="upper left", fontsize=8.8, frameon=True)

    # ----------------------------------------------------------------- Panel B
    val_u = np.array([int(scenarios_map[s]["partition_stats"]["val_users"]) for s in SCENARIO_ORDER])
    test_u = np.array([int(scenarios_map[s]["partition_stats"]["test_users"]) for s in SCENARIO_ORDER])
    test_ge2 = np.array(
        [int(scenarios_map[s]["partition_stats"]["test_users_train_ge_2"]) for s in SCENARIO_ORDER]
    )

    b_w = 0.24
    b1 = ax_b.bar(
        x - b_w,
        val_u,
        width=b_w,
        color="#5c88b5",
        edgecolor="#10375c",
        alpha=0.88,
        label="Usuarios en Val (>=3 int.)",
    )
    b2 = ax_b.bar(
        x,
        test_u,
        width=b_w,
        color="#10375c",
        edgecolor="#10375c",
        alpha=0.90,
        label="Usuarios en Test (>=2 int.)",
    )
    b3 = ax_b.bar(
        x + b_w,
        test_ge2,
        width=b_w,
        color="#1b9e77",
        edgecolor="#10375c",
        alpha=0.88,
        label="Usuarios Test con >=2 en Train",
    )

    for bars_grp in (b1, b2, b3):
        for rect in bars_grp:
            h_val = int(round(rect.get_height()))
            ax_b.text(
                rect.get_x() + rect.get_width() / 2.0,
                h_val + 10,
                f"{h_val}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#10375c",
            )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(x_labels)
    ax_b.set_ylim(0, max(test_u) * 1.24)
    ax_b.set_ylabel("Número de usuarios evaluables")

    ax_b2 = ax_b.twinx()
    cov_mf_pct = np.array(
        [100.0 * float(scenarios_map[s]["models"]["mf"]["summary"]["coverage@5"]["mean"]) for s in SCENARIO_ORDER]
    )
    cov_tt_pct = np.array(
        [
            100.0 * float(scenarios_map[s]["models"]["two_tower"]["summary"]["coverage@5"]["mean"])
            for s in SCENARIO_ORDER
        ]
    )
    cov_pop_pct = np.array(
        [
            100.0 * float(scenarios_map[s]["models"]["popularity"]["summary"]["coverage@5"]["mean"])
            for s in SCENARIO_ORDER
        ]
    )

    ax_b2.plot(
        x,
        cov_mf_pct,
        color=MODEL_COLORS["mf"],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        label="Coverage@5 MF (%)",
    )
    ax_b2.plot(
        x,
        cov_tt_pct,
        color=MODEL_COLORS["two_tower"],
        marker="o",
        linewidth=2.2,
        linestyle="-",
        label="Coverage@5 Two-Tower (%)",
    )
    ax_b2.plot(
        x,
        cov_pop_pct,
        color=MODEL_COLORS["popularity"],
        marker="^",
        linewidth=1.5,
        linestyle=":",
        label="Coverage@5 Popularidad (%)",
    )
    ax_b2.set_ylabel("Coverage@5 medio en catálogo de 1,000 destinos (%)", color="#b34700")
    ax_b2.set_ylim(0.0, max(float(np.max(cov_mf_pct)), float(np.max(cov_tt_pct)), 10.0) * 1.32)
    ax_b2.grid(False)

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, ncol=2, frameon=True)
    ax_b.set_title(
        "B. Impacto Estructural: Masa Crítica Evaluable y Coverage@5",
        fontsize=11.5,
        fontweight="bold",
    )

    fig.suptitle(
        "Módulo 3 — Estudio de Ablación: Fuentes Aisladas (0.10%) vs. Matriz Unificada (0.20%) en 30 Semillas",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_ablation_unification(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ejecuta el estudio de ablación completo sin alterar ``models/m3/`` ni resultados previos."""
    t0 = time.perf_counter()
    _configure_torch_threads(config)

    paths_cfg = config["paths"]
    mode_cfg = config["training"]["modes"]["eval30"]
    n_seeds = int(mode_cfg["n_seeds"])
    seeds = get_seed_list(int(config["reproducibility"]["seed_list_start"]), n_seeds)

    inter_path = resolve_path(paths_cfg["interactions_all_file"])
    users_path = resolve_path(paths_cfg["users_processed_file"])
    dests_path = resolve_path(paths_cfg["destinations_processed_file"])
    best_hp_path = resolve_path(paths_cfg["best_hparams_file"])

    for req_p in (inter_path, users_path, dests_path, best_hp_path):
        if not req_p.exists():
            raise FileNotFoundError(
                f"Falta artefacto requerido para ablación: {req_p}. "
                "Asegúrate de haber ejecutado preprocess, hpo y eval30."
            )

    interactions_all_df = pd.read_parquet(inter_path)
    users_df = pd.read_parquet(users_path)
    destinations_df = pd.read_parquet(dests_path)

    hps = {
        "mf": resolve_hparams("mf", config),
        "two_tower": resolve_hparams("two_tower", config),
    }

    scen_hist = _run_single_source_scenario(
        scenario_id="history_only",
        source_filter="UserHistory",
        interactions_all_df=interactions_all_df,
        users_df=users_df,
        destinations_df=destinations_df,
        config=config,
        hps=hps,
        seeds=seeds,
    )
    scen_rev = _run_single_source_scenario(
        scenario_id="reviews_only",
        source_filter="Reviews",
        interactions_all_df=interactions_all_df,
        users_df=users_df,
        destinations_df=destinations_df,
        config=config,
        hps=hps,
        seeds=seeds,
    )
    scen_uni = _load_unified_scenario_from_eval30(config=config, n_seeds_expected=n_seeds)

    scenarios_map = {
        "history_only": scen_hist,
        "reviews_only": scen_rev,
        "unified": scen_uni,
    }

    out_csv = resolve_path(paths_cfg["ablation_unification_csv"])
    out_json = resolve_path(paths_cfg["ablation_unification_json"])
    out_fig = resolve_path(paths_cfg["fig_ablation_unification"])

    csv_rows = _export_ablation_csv(scenarios_map, out_csv, n_seeds=n_seeds)
    plot_ablation_unification(
        scenarios_map=scenarios_map,
        out_path=out_fig,
        dpi=int(config["eda"].get("dpi", 300)),
    )

    total_wall_s = round(time.perf_counter() - t0, 4)
    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module": "m3",
        "experiment": "ablation_unification_history_vs_reviews_vs_unified",
        "protocol": {
            "partition_strategy": str(config["partition"]["strategy"]),
            "partition_seed": int(config["reproducibility"]["seed"]),
            "cold_start_users": int(config["partition"]["cold_start_users"]),
            "eval_seeds_range": [seeds[0], seeds[-1]],
            "n_seeds": len(seeds),
            "mask_seen_train_items": bool(config["evaluation"].get("exclude_seen_train_items", True)),
            "best_hparams_used": hps,
            "total_wall_seconds": total_wall_s,
        },
        "scenarios": scenarios_map,
        "table_rows": csv_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== TABLA FINAL ESTUDIO DE ABLACIÓN DE UNIFICACIÓN M3 (30 semillas, {total_wall_s:.2f}s) ===")
    for r in csv_rows:
        print(
            f"  [{r['scenario_label']:33s} | {r['model_label']:12s}] "
            f"val_u={r['val_users']:3d} test_u={r['test_users']:3d} (ge2={r['test_users_train_ge_2']:3d}) | "
            f"P@5={r['precision@5_mean']:.4f}±{r['precision@5_std']:.4f} | "
            f"R@5={r['recall@5_mean']:.4f}±{r['recall@5_std']:.4f} | "
            f"NDCG@5={r['ndcg@5_mean']:.4f}±{r['ndcg@5_std']:.4f} | "
            f"Cov@5={r['coverage@5_mean']:.4f} | Gini@5={r['gini@5_mean']:.4f}"
        )
    print(f"[OK] JSON guardado en:   {out_json}")
    print(f"[OK] CSV guardado en:    {out_csv}")
    print(f"[OK] Figura guardada en: {out_fig}")
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Estudio de ablación de unificación UserHistory vs Reviews vs Unificado (M3)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Ruta opcional al archivo YAML del módulo (ej. config/m3_recsys.yaml).",
    )
    add_config_override_args(parser)
    args = parser.parse_args(argv)

    config = load_module_config(
        "m3",
        overrides=args.override,
        module_config_path=args.config,
        seed_override=args.seed,
    )
    set_seed(
        config["reproducibility"]["seed"],
        config["reproducibility"].get("deterministic_torch", True),
    )
    run_ablation_unification(config=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
