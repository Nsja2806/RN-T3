"""Evaluación offline Top-K, cobertura, concentración de Gini y estratificación para el Módulo 3.

Responsabilidad (100% offline sobre ``data/processed/m3/`` y ``models/m3/``):
    1. Evaluar cualquier matriz de puntajes ``[num_users, 1000]`` sobre el catálogo completo de
       1,000 destinos, **enmascarando con ``-inf`` todos los destinos que cada usuario ya vio en
       ``train``** antes de extraer el Top-$K$.
    2. Calcular para $K \in [1, 3, 5, 10, 20]$:
         - ``Precision@K``
         - ``Recall@K``
         - ``NDCG@K``
         - ``Coverage@K`` (fracción de los 1,000 destinos recomendada al menos una vez)
         - ``Gini@K`` (índice de concentración sobre la frecuencia de recomendación por destino)
    3. Reportar obligatoriamente el desglose estratificado en ``test`` separando usuarios con
       **exactamente 1 interacción en ``train``** frente a usuarios con **$\ge 2$ interacciones
       en ``train``**, además de ``cold_start_test`` (0 interacciones en ``train``).
    4. Cargar sin reentrenar ``popularity_baseline.json``, ``mf_best.pt`` y ``two_tower_best.pt``,
       exportando ``reports/metrics/m3_metrics.json`` y la figura de 30 semillas.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.models import (
    RecSysDataContext,
    load_two_tower_checkpoint,
    prepare_recsys_context,
)
from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.seed import set_seed

MODEL_LABELS = {
    "popularity": "Popularidad",
    "mf": "MF (PyTorch)",
    "two_tower": "Two-Tower",
}
MODEL_COLORS = {
    "popularity": "#7570b3",
    "mf": "#2b8cbe",
    "two_tower": "#d95f02",
}


def gini_coefficient(counts: np.ndarray) -> float:
    """Calcula el índice de concentración de Gini normalizado en $[0, 1]$ sobre $M$ destinos.

    - ``0.0``: distribución perfectamente uniforme entre los $M$ destinos del catálogo.
    - ``1.0``: concentración máxima en un único destino de los $M$ disponibles.
    """
    arr = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(arr)
    total = float(arr.sum())
    if n <= 1 or total <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * idx - n - 1.0) * arr) / ((n - 1.0) * total))
    return max(0.0, min(1.0, gini))


def compute_ranking_metrics_from_scores(
    score_matrix: np.ndarray,
    eval_users: np.ndarray,
    ground_truth: Mapping[int, Set[int]],
    train_seen_matrix: np.ndarray,
    k_values: Sequence[int],
    mask_seen_train: bool = True,
) -> Dict[str, Any]:
    """Evalúa Top-$K$ sobre el catálogo completo enmascarando con ``-inf`` lo visto en ``train``."""
    eval_users_arr = np.asarray(eval_users, dtype=np.int64)
    n_eval = int(len(eval_users_arr))
    num_items = int(score_matrix.shape[1])
    sorted_ks = sorted(int(k) for k in k_values)
    max_k = max(sorted_ks)

    if n_eval == 0:
        raise ValueError("eval_users no puede estar vacío al calcular métricas de ranking.")
    if max_k > num_items:
        raise ValueError(f"max(k_values)={max_k} excede el tamaño del catálogo ({num_items}).")

    sub_scores = np.asarray(score_matrix[eval_users_arr], dtype=np.float64).copy()
    if mask_seen_train:
        seen_mask = train_seen_matrix[eval_users_arr]
        sub_scores[seen_mask] = -np.inf

    # Ordenamiento determinista estable (desempate por item_idx ascendente si hubiese puntajes idénticos)
    ranked_indices = np.argsort(-sub_scores, axis=1, kind="mergesort")[:, :max_k]

    if mask_seen_train:
        # Verificación estricta de que ningún ítem visto en train entró al Top-max_k
        chosen_seen = train_seen_matrix[eval_users_arr[:, None], ranked_indices]
        if bool(chosen_seen.any()):
            raise AssertionError("Fuga en evaluación: se recomendó un destino ya visto en train.")

    discounts = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))

    # Matriz binaria de aciertos [n_eval, max_k] y conteo de relevantes por usuario
    hits_matrix = np.zeros((n_eval, max_k), dtype=np.float64)
    n_rel_per_user = np.zeros(n_eval, dtype=np.int32)
    for row_idx, u_idx in enumerate(eval_users_arr):
        gt_items = ground_truth[int(u_idx)]
        n_rel = len(gt_items)
        if n_rel == 0:
            raise ValueError(f"El usuario evaluado user_idx={u_idx} no tiene verdad-terreno.")
        n_rel_per_user[row_idx] = n_rel
        for col_idx, item_id in enumerate(ranked_indices[row_idx]):
            if int(item_id) in gt_items:
                hits_matrix[row_idx, col_idx] = 1.0

    cum_discounts = np.cumsum(discounts)
    by_k: Dict[str, Dict[str, float]] = {}
    flat_metrics: Dict[str, float] = {}

    for k in sorted_ks:
        top_k_recs = ranked_indices[:, :k]
        hits_k = hits_matrix[:, :k].sum(axis=1)

        precision_k = float(np.mean(hits_k / float(k)))
        recall_k = float(np.mean(hits_k / n_rel_per_user.astype(np.float64)))

        dcg_k = (hits_matrix[:, :k] * discounts[:k]).sum(axis=1)
        ideal_len = np.minimum(k, n_rel_per_user)
        idcg_k = cum_discounts[ideal_len - 1]
        ndcg_k = float(np.mean(dcg_k / idcg_k))

        item_rec_counts = np.bincount(top_k_recs.ravel(), minlength=num_items)
        unique_recommended = int((item_rec_counts > 0).sum())
        coverage_k = float(unique_recommended / float(num_items))
        gini_k = gini_coefficient(item_rec_counts)

        by_k[str(k)] = {
            "precision": round(precision_k, 6),
            "recall": round(recall_k, 6),
            "ndcg": round(ndcg_k, 6),
            "coverage": round(coverage_k, 6),
            "unique_items_recommended": unique_recommended,
            "gini": round(gini_k, 6),
        }
        flat_metrics[f"precision@{k}"] = round(precision_k, 6)
        flat_metrics[f"recall@{k}"] = round(recall_k, 6)
        flat_metrics[f"ndcg@{k}"] = round(ndcg_k, 6)
        flat_metrics[f"coverage@{k}"] = round(coverage_k, 6)
        flat_metrics[f"gini@{k}"] = round(gini_k, 6)

    return {
        "n_users": n_eval,
        "catalog_size": num_items,
        "by_k": by_k,
        "flat": flat_metrics,
    }


def evaluate_score_matrix_full(
    score_matrix: np.ndarray,
    ctx: RecSysDataContext,
    k_values: Sequence[int],
    mask_seen_train: bool = True,
) -> Dict[str, Any]:
    """Evalúa una matriz de puntajes en ``val``, ``test`` (global + estratos 1 vs >=2) y ``cold_start_test``."""
    val_res = compute_ranking_metrics_from_scores(
        score_matrix=score_matrix,
        eval_users=ctx.val_eval_users,
        ground_truth=ctx.val_ground_truth,
        train_seen_matrix=ctx.train_seen_matrix,
        k_values=k_values,
        mask_seen_train=mask_seen_train,
    )
    test_overall = compute_ranking_metrics_from_scores(
        score_matrix=score_matrix,
        eval_users=ctx.test_eval_users,
        ground_truth=ctx.test_ground_truth,
        train_seen_matrix=ctx.train_seen_matrix,
        k_values=k_values,
        mask_seen_train=mask_seen_train,
    )
    test_low = compute_ranking_metrics_from_scores(
        score_matrix=score_matrix,
        eval_users=ctx.test_low_users,
        ground_truth=ctx.test_ground_truth,
        train_seen_matrix=ctx.train_seen_matrix,
        k_values=k_values,
        mask_seen_train=mask_seen_train,
    )
    test_high = compute_ranking_metrics_from_scores(
        score_matrix=score_matrix,
        eval_users=ctx.test_high_users,
        ground_truth=ctx.test_ground_truth,
        train_seen_matrix=ctx.train_seen_matrix,
        k_values=k_values,
        mask_seen_train=mask_seen_train,
    )
    cold_res = compute_ranking_metrics_from_scores(
        score_matrix=score_matrix,
        eval_users=ctx.cold_eval_users,
        ground_truth=ctx.cold_ground_truth,
        train_seen_matrix=ctx.train_seen_matrix,
        k_values=k_values,
        mask_seen_train=mask_seen_train,
    )

    return {
        "val": val_res,
        "test": {
            "overall": test_overall,
            "by_train_activity": {
                "low_train_interactions_eq_1": test_low,
                "high_train_interactions_ge_2": test_high,
            },
        },
        "cold_start_test": cold_res,
    }


def _plot_eval30_comparison(
    config: Mapping[str, Any],
    popularity_test_flat: Mapping[str, float],
    out_path: Path,
) -> bool:
    """Genera ``fig_m3_04_comparacion_30_semillas.png`` a partir de ``m3_eval30.csv``."""
    csv_path = resolve_path(config["paths"]["eval30_csv"])
    if not csv_path.exists():
        print(f"[evaluate] {csv_path} no existe aún: se omite figura de 30 semillas.")
        return False

    df = pd.read_csv(csv_path)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

    metric_specs = [
        ("precision@5", "Precision@5"),
        ("recall@5", "Recall@5"),
        ("ndcg@5", "NDCG@5"),
        ("coverage@5", "Coverage@5"),
    ]
    archs = [a for a in ("mf", "two_tower") if (df["arch"] == a).any()]
    if not archs:
        return False

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.8))
    rng = np.random.default_rng(int(config["reproducibility"]["seed"]))

    for ax, (col, title) in zip(axes, metric_specs):
        data = [df.loc[df["arch"] == a, col].to_numpy(dtype=np.float64) for a in archs]
        labels = [MODEL_LABELS[a] for a in archs]
        ax.boxplot(data, tick_labels=labels, widths=0.48, showmeans=True)
        for pos_idx, (a, vals) in enumerate(zip(archs, data), start=1):
            jitter = rng.uniform(-0.11, 0.11, size=len(vals))
            ax.scatter(
                pos_idx + jitter,
                vals,
                s=18,
                alpha=0.68,
                color=MODEL_COLORS[a],
                edgecolors="none",
            )
        if col in popularity_test_flat:
            pop_val = float(popularity_test_flat[col])
            ax.axhline(
                pop_val,
                color=MODEL_COLORS["popularity"],
                linestyle="--",
                linewidth=1.6,
                label=f"Popularidad ({pop_val:.4f})",
            )
            ax.legend(fontsize=8, loc="best", frameon=True)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=10)

    n_seeds = int(df.groupby("arch").size().min())
    fig.suptitle(
        f"Módulo 3 — Evaluación Estadística en Test sobre {n_seeds} Semillas Independientes (K = 5)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(config["eda"].get("dpi", 300)), bbox_inches="tight")
    plt.close(fig)
    return True


def _module_trainable_params(module: Any) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _draw_arch_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    param_badge: str,
    facecolor: str,
    edgecolor: str,
    title_fontsize: float = 9.1,
    sub_fontsize: float = 7.8,
) -> None:
    box = mpatches.FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.011,rounding_size=0.017",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy + h * 0.24,
        title,
        ha="center",
        va="center",
        fontsize=title_fontsize,
        fontweight="bold",
        color="#1a252f",
    )
    ax.text(
        cx,
        cy - h * 0.07,
        subtitle,
        ha="center",
        va="center",
        fontsize=sub_fontsize,
        color="#2c3e50",
    )
    ax.text(
        cx,
        cy - h * 0.35,
        param_badge,
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=edgecolor,
    )


def _draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#4a5568") -> None:
    arrow = mpatches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        mutation_scale=1.0,
        linewidth=1.35,
        color=color,
    )
    ax.add_patch(arrow)


def _plot_architecture_diagram(
    config: Mapping[str, Any],
    tt_model: Any,
    tt_ckpt: Mapping[str, Any],
    mf_model: Any,
    mf_ckpt: Mapping[str, Any],
    out_path: Path,
) -> bool:
    """Genera ``fig_m3_00_arquitectura.png`` leyendo dimensiones y parámetros desde los checkpoints reales."""
    fig, (ax_tt, ax_mf) = plt.subplots(
        1, 2, figsize=(16.5, 9.2), gridspec_kw={"width_ratios": [1.85, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # ======================================================= Panel A: Two-Tower
    ax_tt.set_xlim(0.0, 1.0)
    ax_tt.set_ylim(0.0, 1.0)
    ax_tt.axis("off")

    hp_tt = tt_ckpt["hparams"]
    U = int(tt_model.num_users)
    I = int(tt_model.num_items)
    Fu = int(tt_model.n_user_features)
    Fi = int(tt_model.n_item_features)
    D = int(tt_model.embedding_dim)
    H = int(tt_model.hidden_dim)
    drop_tt = float(tt_model.dropout)
    id_drop = float(tt_model.user_id_dropout)
    total_tt = int(tt_ckpt["n_parameters"])

    p_u_emb = _module_trainable_params(tt_model.user_embedding)
    p_u_l1 = _module_trainable_params(tt_model.user_mlp[0])
    p_u_l2 = _module_trainable_params(tt_model.user_mlp[3])
    p_u_tot = p_u_emb + p_u_l1 + p_u_l2

    p_i_emb = _module_trainable_params(tt_model.item_embedding)
    p_i_l1 = _module_trainable_params(tt_model.item_mlp[0])
    p_i_l2 = _module_trainable_params(tt_model.item_mlp[3])
    p_i_tot = p_i_emb + p_i_l1 + p_i_l2

    ax_tt.text(
        0.50,
        0.965,
        f"A. Red Neuronal Híbrida Ganadora — TwoTowerModel ({total_tt:,} parámetros entrenables)",
        ha="center",
        va="center",
        fontsize=11.3,
        fontweight="bold",
        color="#9c4221",
    )
    ax_tt.text(
        0.50,
        0.932,
        f"Config #9 óptima HPO: d={D}, hidden={H}, dropout={drop_tt:.2f}, user_id_dropout={id_drop:.2f}, neg_ratio={hp_tt['negative_sampling_ratio']}, AdamW (lr={hp_tt['learning_rate']}, wd={hp_tt['weight_decay']})",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#4a5568",
    )

    # Encabezados de cada torre
    ax_tt.text(0.255, 0.892, f"Torre de Usuario ({p_u_tot:,} params)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#b45309")
    ax_tt.text(0.745, 0.892, f"Torre de Destino ({p_i_tot:,} params)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f5132")

    # Fila 1: Entradas y Embeddings de ID
    _draw_arch_box(
        ax_tt, 0.145, 0.810, 0.215, 0.105,
        "Embedding Usuario",
        f"UserID [B] → Emb({U}, {D})\nMask train + ID-Drop(p={id_drop:.2f})\nSalida: ũ_u [B, {D}] (0 en Cold)",
        f"{p_u_emb:,} params",
        "#fde8d7", "#c05621", title_fontsize=8.2, sub_fontsize=6.95,
    )
    _draw_arch_box(
        ax_tt, 0.380, 0.810, 0.180, 0.105,
        "Contenido Usuario",
        f"x_u [B, {Fu}]\nPrefs(5), Grupo(3)\nGénero(2), Ad/Niñ(2)",
        "Entrada (0 params)",
        "#fff5f0", "#c05621", title_fontsize=8.2, sub_fontsize=6.95,
    )

    _draw_arch_box(
        ax_tt, 0.625, 0.810, 0.205, 0.105,
        "Embedding Destino",
        f"DestinationID [B]\nnn.Embedding({I}, {D})\nSalida: v_i [B, {D}]",
        f"{p_i_emb:,} params",
        "#d8f3dc", "#157347", title_fontsize=8.2, sub_fontsize=6.95,
    )
    _draw_arch_box(
        ax_tt, 0.855, 0.810, 0.190, 0.105,
        "Contenido Destino",
        f"z_i [B, {Fi}]\nType(5), State(5)\nBestTime(5), PopNorm(1)",
        "Entrada (0 params)",
        "#eef7f2", "#157347", title_fontsize=8.2, sub_fontsize=6.95,
    )

    # Fila 2: Concatenaciones
    _draw_arch_box(
        ax_tt, 0.255, 0.655, 0.44, 0.088,
        f"Concatenación Usuario ({D} + {Fu} = {D + Fu})",
        f"[ũ_u({D}) ⊕ x_u({Fu})] → Tensor: [B, {D + Fu}]",
        "Operación tensorial (0 params)",
        "#f8f9fa", "#5c677d", title_fontsize=8.6, sub_fontsize=7.6,
    )
    _draw_arrow(ax_tt, 0.145, 0.757, 0.21, 0.700, "#c05621")
    _draw_arrow(ax_tt, 0.375, 0.757, 0.31, 0.700, "#c05621")

    _draw_arch_box(
        ax_tt, 0.745, 0.655, 0.44, 0.088,
        f"Concatenación Destino ({D} + {Fi} = {D + Fi})",
        f"[v_i({D}) ⊕ z_i({Fi})] → Tensor: [B, {D + Fi}]",
        "Operación tensorial (0 params)",
        "#f8f9fa", "#5c677d", title_fontsize=8.6, sub_fontsize=7.6,
    )
    _draw_arrow(ax_tt, 0.625, 0.757, 0.69, 0.700, "#157347")
    _draw_arrow(ax_tt, 0.855, 0.757, 0.80, 0.700, "#157347")

    # Fila 3: Capas ocultas MLP + ReLU + Dropout
    _draw_arch_box(
        ax_tt, 0.255, 0.505, 0.44, 0.100,
        f"MLP Usuario — Capa 1 ({D + Fu} → {H})",
        f"nn.Linear({D + Fu}, {H}) + ReLU + Dropout(p={drop_tt:.2f})\nSalida: h_u [B, {H}]",
        f"{p_u_l1:,} params ({D + Fu}×{H} + {H})",
        "#fde8d7", "#c05621",
    )
    _draw_arrow(ax_tt, 0.255, 0.610, 0.255, 0.556, "#c05621")

    _draw_arch_box(
        ax_tt, 0.745, 0.505, 0.44, 0.100,
        f"MLP Destino — Capa 1 ({D + Fi} → {H})",
        f"nn.Linear({D + Fi}, {H}) + ReLU + Dropout(p={drop_tt:.2f})\nSalida: h_i [B, {H}]",
        f"{p_i_l1:,} params ({D + Fi}×{H} + {H})",
        "#d8f3dc", "#157347",
    )
    _draw_arrow(ax_tt, 0.745, 0.610, 0.745, 0.556, "#157347")

    # Fila 4: Proyecciones al espacio latente compartido R^d
    _draw_arch_box(
        ax_tt, 0.255, 0.350, 0.44, 0.100,
        f"Proyección Latente Usuario ({H} → {D})",
        f"nn.Linear({H}, {D}) (activación lineal / identidad)\nVector usuario e_u ∈ R^{D} | Dim: [B, {D}]",
        f"{p_u_l2:,} params ({H}×{D} + {D})",
        "#fde8d7", "#c05621",
    )
    _draw_arrow(ax_tt, 0.255, 0.455, 0.255, 0.401, "#c05621")

    _draw_arch_box(
        ax_tt, 0.745, 0.350, 0.44, 0.100,
        f"Proyección Latente Destino ({H} → {D})",
        f"nn.Linear({H}, {D}) (lineal; cacheado en item_embeddings.npy)\nVector destino e_i ∈ R^{D} | Dim: [B, {D}]",
        f"{p_i_l2:,} params ({H}×{D} + {D})",
        "#d8f3dc", "#157347",
    )
    _draw_arrow(ax_tt, 0.745, 0.455, 0.745, 0.401, "#157347")

    # Fila 5: Producto punto
    _draw_arch_box(
        ax_tt, 0.50, 0.200, 0.76, 0.092,
        "Cabeza de Interacción — Producto Interno en Espacio Compartido",
        f"ẑ_u,i = <e_u, e_i> = Σ_k e_u,k · e_i,k   ([B, {D}] × [B, {D}] → Logit escalar [B])",
        "Operación bilineal sin pesos adicionales (0 params)",
        "#edf2f7", "#2b6cb0",
    )
    _draw_arrow(ax_tt, 0.255, 0.300, 0.41, 0.247, "#2b6cb0")
    _draw_arrow(ax_tt, 0.745, 0.300, 0.59, 0.247, "#2b6cb0")

    # Fila 6: Probabilidad y Ranking Top-K
    _draw_arch_box(
        ax_tt, 0.50, 0.065, 0.86, 0.098,
        "Activación Sigmoide (BCEWithLogitsLoss) y Ranking Top-K Anti-Fuga",
        f"p̂_u,i = σ(ẑ_u,i) = 1/(1+e^-ẑ) ∈ (0, 1) | Inferencia: máscara -∞ en ítems vistos en train → Top-K",
        f"Total parámetros entrenables Two-Tower: {total_tt:,} ({p_u_tot:,} Usuario + {p_i_tot:,} Destino)",
        "#fff3cd", "#b7791f",
    )
    _draw_arrow(ax_tt, 0.50, 0.154, 0.50, 0.115, "#b7791f")

    # ======================================================= Panel B: MF
    ax_mf.set_xlim(0.0, 1.0)
    ax_mf.set_ylim(0.0, 1.0)
    ax_mf.axis("off")

    hp_mf = mf_ckpt["hparams"]
    Dm = int(mf_model.embedding_dim)
    drop_mf = float(mf_model.dropout)
    total_mf = int(mf_ckpt["n_parameters"])
    p_gb = int(mf_model.global_bias.numel())
    p_ub = _module_trainable_params(mf_model.user_bias)
    p_ib = _module_trainable_params(mf_model.item_bias)
    p_uf = _module_trainable_params(mf_model.user_factors)
    p_if = _module_trainable_params(mf_model.item_factors)

    ax_mf.text(
        0.50,
        0.965,
        f"B. Baseline Colaborativo — MF ({total_mf:,} params)",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color="#1e4e8c",
    )
    ax_mf.text(
        0.50,
        0.932,
        f"Config #11 HPO: d={Dm}, dropout={drop_mf:.2f}, lr={hp_mf['learning_rate']}",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#4a5568",
    )

    _draw_arch_box(
        ax_mf, 0.50, 0.810, 0.88, 0.105,
        "Entradas Exclusivamente Colaborativas (IDs)",
        f"UserID [B] ∈ {{0..{U - 1}}} y DestinationID [B] ∈ {{0..{I - 1}}}\n(Ignora las {Fu + Fi} variables de contenido)",
        "Entradas discretas (0 params)",
        "#ebf8ff", "#2b8cbe", title_fontsize=8.5, sub_fontsize=7.4,
    )

    _draw_arch_box(
        ax_mf, 0.50, 0.640, 0.88, 0.110,
        f"Tablas de Factores Latentes (d = {Dm})",
        f"P_u: Emb({U}, {Dm}) [{p_uf:,}] + Q_i: Emb({I}, {Dm}) [{p_if:,}]\nMáscara m_u en usuarios sin train + Dropout(p={drop_mf:.2f})",
        f"{p_uf + p_if:,} params entrenables",
        "#d0ebff", "#1e4e8c", title_fontsize=8.6, sub_fontsize=7.4,
    )
    _draw_arrow(ax_mf, 0.50, 0.757, 0.50, 0.696, "#1e4e8c")

    _draw_arch_box(
        ax_mf, 0.50, 0.470, 0.88, 0.105,
        "Sesgos Escalares Explícitos (μ, b_u, b_i)",
        f"global_bias μ [1] + user_bias Emb({U}, 1) [{p_ub:,}]\n+ item_bias Emb({I}, 1) [{p_ib:,}] (Cold-Start cae a μ + b_i)",
        f"{p_gb + p_ub + p_ib:,} params entrenables",
        "#d0ebff", "#1e4e8c", title_fontsize=8.6, sub_fontsize=7.4,
    )
    _draw_arrow(ax_mf, 0.50, 0.584, 0.50, 0.523, "#1e4e8c")

    _draw_arch_box(
        ax_mf, 0.50, 0.255, 0.88, 0.110,
        "Combinación Bilineal Canónica",
        "ẑ_u,i = μ + m_u·b_u + b_i + <Dropout(m_u·p_u), Dropout(q_i)>\nDimensión de salida: Logit escalar [B]",
        "Operación algebraica (0 params)",
        "#edf2f7", "#2b6cb0", title_fontsize=8.6, sub_fontsize=7.4,
    )
    _draw_arrow(ax_mf, 0.50, 0.417, 0.50, 0.311, "#2b6cb0")

    _draw_arch_box(
        ax_mf, 0.50, 0.065, 0.88, 0.098,
        "Sigmoide + BCEWithLogitsLoss",
        "p̂_u,i = σ(ẑ_u,i) ∈ (0, 1) | Mismo protocolo neg 1:4\ny máscara -∞ en ítems vistos de train",
        f"Total MF: {total_mf:,} params (Pop. Baseline: 0 params)",
        "#fff3cd", "#b7791f", title_fontsize=8.6, sub_fontsize=7.3,
    )
    _draw_arrow(ax_mf, 0.50, 0.200, 0.50, 0.115, "#b7791f")

    fig.suptitle(
        "Módulo 3 — Diagrama de Arquitectura Neuronal Two-Tower y Referencia Colaborativa: Capas, Dimensiones, Activaciones y Parámetros",
        fontsize=12.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(config["eda"].get("dpi", 300)), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def run_evaluate(config: Dict[str, Any]) -> Dict[str, Any]:
    """Carga los artefactos entrenados de ``models/m3/`` sin reentrenar y evalúa el protocolo completo."""
    from src.modulo3_recsys.baselines import PopularityBaseline, load_mf_checkpoint

    paths_cfg = config["paths"]
    eval_cfg = config["evaluation"]
    k_values = [int(k) for k in eval_cfg["k_values"]]
    default_k = int(eval_cfg["default_k"])
    mask_seen = bool(eval_cfg.get("exclude_seen_train_items", True))

    ctx = prepare_recsys_context(config)

    pop_path = resolve_path(paths_cfg["popularity_model_file"])
    mf_path = resolve_path(paths_cfg["mf_model_file"])
    tt_path = resolve_path(paths_cfg["two_tower_model_file"])

    missing = [p for p in (pop_path, mf_path, tt_path) if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Faltan artefactos entrenados en models/m3/: {missing_str}. "
            "Ejecuta primero: python run.py train --module m3 --mode single (o --mode eval30)."
        )

    pop_model = PopularityBaseline.load(pop_path)
    mf_model, mf_ckpt = load_mf_checkpoint(mf_path)
    tt_model, tt_ckpt = load_two_tower_checkpoint(tt_path)

    pop_scores = pop_model.score_all_items(ctx.num_users)
    mf_scores = mf_model.score_all_items()
    tt_scores = tt_model.score_all_items(ctx.user_features, ctx.item_features)

    pop_eval = evaluate_score_matrix_full(pop_scores, ctx, k_values=k_values, mask_seen_train=mask_seen)
    mf_eval = evaluate_score_matrix_full(mf_scores, ctx, k_values=k_values, mask_seen_train=mask_seen)
    tt_eval = evaluate_score_matrix_full(tt_scores, ctx, k_values=k_values, mask_seen_train=mask_seen)

    models_payload: Dict[str, Any] = {
        "popularity": {
            "label": MODEL_LABELS["popularity"],
            "n_parameters": 0,
            "artifact_path": str(paths_cfg["popularity_model_file"]),
            "evaluation": pop_eval,
        },
        "mf": {
            "label": MODEL_LABELS["mf"],
            "n_parameters": int(mf_ckpt["n_parameters"]),
            "hparams": mf_ckpt["hparams"],
            "checkpoint_meta": mf_ckpt.get("meta", {}),
            "artifact_path": str(paths_cfg["mf_model_file"]),
            "evaluation": mf_eval,
        },
        "two_tower": {
            "label": MODEL_LABELS["two_tower"],
            "n_parameters": int(tt_ckpt["n_parameters"]),
            "hparams": tt_ckpt["hparams"],
            "checkpoint_meta": tt_ckpt.get("meta", {}),
            "artifact_path": str(paths_cfg["two_tower_model_file"]),
            "evaluation": tt_eval,
        },
    }

    made_arch = False
    if "fig_architecture" in paths_cfg:
        made_arch = _plot_architecture_diagram(
            config=config,
            tt_model=tt_model,
            tt_ckpt=tt_ckpt,
            mf_model=mf_model,
            mf_ckpt=mf_ckpt,
            out_path=resolve_path(paths_cfg["fig_architecture"]),
        )

    made_fig30 = _plot_eval30_comparison(
        config=config,
        popularity_test_flat=pop_eval["test"]["overall"]["flat"],
        out_path=resolve_path(paths_cfg["fig_eval30"]),
    )

    full_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module": "m3",
        "protocol": {
            "catalog_size": ctx.num_items,
            "mask_seen_train_items": mask_seen,
            "k_values": k_values,
            "default_k": default_k,
            "n_val_users": int(len(ctx.val_eval_users)),
            "n_test_users_overall": int(len(ctx.test_eval_users)),
            "n_test_users_low_train_eq_1": int(len(ctx.test_low_users)),
            "n_test_users_high_train_ge_2": int(len(ctx.test_high_users)),
            "n_cold_start_test_users": int(len(ctx.cold_eval_users)),
        },
        "models": models_payload,
    }

    # Guardar métricas unificadas y archivos específicos de baselines / red neuronal
    for key_file, sub_payload in (
        ("metrics_file", full_payload),
        (
            "baselines_metrics_file",
            {
                "generated_at_utc": full_payload["generated_at_utc"],
                "protocol": full_payload["protocol"],
                "models": {
                    "popularity": models_payload["popularity"],
                    "mf": models_payload["mf"],
                },
            },
        ),
        (
            "nn_metrics_file",
            {
                "generated_at_utc": full_payload["generated_at_utc"],
                "protocol": full_payload["protocol"],
                "models": {"two_tower": models_payload["two_tower"]},
            },
        ),
    ):
        out_p = resolve_path(paths_cfg[key_file])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(sub_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    k_key = str(default_k)
    print(f"\n=== EVALUACIÓN OFFLINE MÓDULO 3 (Catálogo={ctx.num_items}, Mask Train={mask_seen}, K={default_k}) ===")
    for m_key in ("popularity", "mf", "two_tower"):
        m_info = models_payload[m_key]
        ov = m_info["evaluation"]["test"]["overall"]["by_k"][k_key]
        lo = m_info["evaluation"]["test"]["by_train_activity"]["low_train_interactions_eq_1"]["by_k"][k_key]
        hi = m_info["evaluation"]["test"]["by_train_activity"]["high_train_interactions_ge_2"]["by_k"][k_key]
        cs = m_info["evaluation"]["cold_start_test"]["by_k"][k_key]
        print(
            f"  [{m_info['label']:13s} | params={m_info['n_parameters']:6,d}] "
            f"TEST@{default_k}: P={ov['precision']:.4f} R={ov['recall']:.4f} NDCG={ov['ndcg']:.4f} "
            f"Cov={ov['coverage']:.4f} Gini={ov['gini']:.4f} | "
            f"NDCG@{default_k} (train=1: {lo['ndcg']:.4f} | train>=2: {hi['ndcg']:.4f} | cold: {cs['ndcg']:.4f})"
        )
    if made_arch:
        print(f"[OK] Diagrama de arquitectura guardado en: {paths_cfg['fig_architecture']}")
    if made_fig30:
        print(f"[OK] Figura 30 semillas guardada en: {paths_cfg['fig_eval30']}")
    print(f"[OK] Métricas guardadas en: {paths_cfg['metrics_file']}")
    return full_payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluación offline Top-K, cobertura, Gini y estratificación del Módulo 3."
    )
    add_config_override_args(parser)
    args = parser.parse_args(argv)

    config = load_module_config("m3", overrides=args.override, seed_override=args.seed)
    set_seed(
        config["reproducibility"]["seed"],
        config["reproducibility"].get("deterministic_torch", True),
    )
    run_evaluate(config=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
