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
