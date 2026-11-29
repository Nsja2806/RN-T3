"""Evaluación offline a nivel de Macro-Destino (``BaseDestination`` / ``Type``) para el Módulo 3.

Evalúa los modelos ya entrenados en ``models/m3/`` (**sin reentrenar ni modificar ningún peso**)
mapeando tanto el ``DestinationID`` real como cada ``DestinationID`` recomendado en el Top-$K$
a su macro-destino canónico (las 5 plantillas base del catálogo, 200 clones cada una, $p=0.20$):
    - ``0``: Leh Ladakh / Adventure
    - ``1``: Taj Mahal / Historical
    - ``2``: Goa Beaches / Beach
    - ``3``: Jaipur City / City
    - ``4``: Kerala Backwaters / Nature

Métricas calculadas para $K \in [1, 3, 5, 10, 20]$ con enmascaramiento ``-inf`` de ítems en ``train``:
    1. ``Macro_HitRate@K``: fracción de usuarios cuyo macro-destino real aparece al menos una vez en Top-$K$.
    2. ``Macro_Precision@K``: fracción promedio de los $K$ ítems recomendados que coinciden con el macro-destino real.
    3. ``Macro_MRR@K``: *Mean Reciprocal Rank* de la primera aparición del macro-destino real dentro del Top-$K$.

Uso desde CLI:
    python -m src.modulo3_recsys.eval_macro_destination --config config/m3_recsys.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.baselines import PopularityBaseline, load_mf_checkpoint
from src.modulo3_recsys.business_campaign import (
    _pure_content_score_matrix,
    _two_tower_pure_cold_score_matrix,
)
from src.modulo3_recsys.evaluate import MODEL_COLORS, MODEL_LABELS
from src.modulo3_recsys.models import load_two_tower_checkpoint, prepare_recsys_context
from src.modulo3_recsys.predict import _sigmoid_np
from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.seed import set_seed


def compute_theoretical_random_macro_metrics(
    k_values: Sequence[int],
    n_macro_classes: int = 5,
) -> Dict[str, Any]:
    """Calcula la expectativa analítica exacta al azar para $M_{\\text{macro}}$ clases equiprobables.

    Para $p = 1 / M_{\\text{macro}} = 0.20$:
        - ``Macro_Precision@K`` $= p = 0.20$
        - ``Macro_HitRate@K`` $= 1 - (1 - p)^K$
        - ``Macro_MRR@K`` $= \\sum_{r=1}^{K} \\frac{p (1 - p)^{r-1}}{r}$
    """
    p = 1.0 / float(n_macro_classes)
    q = 1.0 - p
    by_k: Dict[str, Dict[str, float]] = {}
    flat: Dict[str, float] = {}

    for k in sorted(int(v) for v in k_values):
        hit_rate = 1.0 - (q ** k)
        precision = p
        mrr = sum((p * (q ** (r - 1))) / float(r) for r in range(1, k + 1))

        by_k[str(k)] = {
            "macro_hit_rate": round(float(hit_rate), 6),
            "macro_precision": round(float(precision), 6),
            "macro_mrr": round(float(mrr), 6),
        }
        flat[f"macro_hit_rate@{k}"] = round(float(hit_rate), 6)
        flat[f"macro_precision@{k}"] = round(float(precision), 6)
        flat[f"macro_mrr@{k}"] = round(float(mrr), 6)

    return {
        "p_single_draw": round(p, 6),
        "n_macro_classes": int(n_macro_classes),
        "by_k": by_k,
        "flat": flat,
    }


def compute_macro_metrics_from_scores(
    score_matrix: np.ndarray,
    eval_users: np.ndarray,
    ground_truth_items: Mapping[int, Set[int]],
    train_seen_matrix: np.ndarray,
    item_macro_ids: np.ndarray,
    k_values: Sequence[int],
    mask_seen_train: bool = True,
) -> Dict[str, Any]:
    """Evalúa Macro_HitRate@K, Macro_Precision@K y Macro_MRR@K enmascarando con ``-inf`` lo visto en ``train``."""
    eval_users_arr = np.asarray(eval_users, dtype=np.int64)
    n_eval = int(len(eval_users_arr))
    sorted_ks = sorted(int(k) for k in k_values)
    max_k = max(sorted_ks)

    sub_scores = np.asarray(score_matrix[eval_users_arr], dtype=np.float64).copy()
    if mask_seen_train:
        sub_scores[train_seen_matrix[eval_users_arr]] = -np.inf

    ranked_items = np.argsort(-sub_scores, axis=1, kind="mergesort")[:, :max_k]
    if mask_seen_train:
        if bool(train_seen_matrix[eval_users_arr[:, None], ranked_items].any()):
            raise AssertionError("Fuga detectada: se recomendó un DestinationID ya visto en train.")

    rec_macros = item_macro_ids[ranked_items]  # [n_eval, max_k]
    macro_hits = np.zeros((n_eval, max_k), dtype=np.float64)

    for row_idx, u_idx in enumerate(eval_users_arr):
        gt_item_set = ground_truth_items[int(u_idx)]
        gt_macro_set = {int(item_macro_ids[i]) for i in gt_item_set}
        for col_idx in range(max_k):
            if int(rec_macros[row_idx, col_idx]) in gt_macro_set:
                macro_hits[row_idx, col_idx] = 1.0

    by_k: Dict[str, Dict[str, float]] = {}
    flat: Dict[str, float] = {}

    for k in sorted_ks:
        sub_hits = macro_hits[:, :k]
        any_hit = sub_hits.max(axis=1) > 0.0
        macro_hit_rate = float(np.mean(any_hit))
        macro_precision = float(np.mean(sub_hits.mean(axis=1)))

        rr_vals = np.zeros(n_eval, dtype=np.float64)
        hit_rows = np.where(any_hit)[0]
        if len(hit_rows) > 0:
            first_ranks = np.argmax(sub_hits[hit_rows], axis=1) + 1  # 1-indexed
            rr_vals[hit_rows] = 1.0 / first_ranks.astype(np.float64)
        macro_mrr = float(np.mean(rr_vals))

        # Cobertura de macro-destinos distintos recomendados en Top-K
        unique_macros = int(len(np.unique(rec_macros[:, :k])))

        by_k[str(k)] = {
            "macro_hit_rate": round(macro_hit_rate, 6),
            "macro_precision": round(macro_precision, 6),
            "macro_mrr": round(macro_mrr, 6),
            "unique_macro_destinations_recommended": unique_macros,
        }
        flat[f"macro_hit_rate@{k}"] = round(macro_hit_rate, 6)
        flat[f"macro_precision@{k}"] = round(macro_precision, 6)
        flat[f"macro_mrr@{k}"] = round(macro_mrr, 6)

    return {
        "n_users": n_eval,
        "by_k": by_k,
        "flat": flat,
    }


def _export_macro_csv(
    subsets_payload: Mapping[str, Any],
    random_ref: Mapping[str, Any],
    k_values: Sequence[int],
    out_csv: Path,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    sorted_ks = sorted(int(k) for k in k_values)

    for subset_key, sub_obj in subsets_payload.items():
        n_u = int(sub_obj["n_users"])
        # Primero la fila de referencia aleatoria para ese estrato
        for k in sorted_ks:
            rk = random_ref["by_k"][str(k)]
            rows.append(
                {
                    "subset_id": subset_key,
                    "subset_label": sub_obj["subset_label"],
                    "n_users": n_u,
                    "model_id": "random_theoretical",
                    "model_label": "Azar Teórico (p=0.20)",
                    "k": k,
                    "macro_hit_rate": rk["macro_hit_rate"],
                    "macro_precision": rk["macro_precision"],
                    "macro_mrr": rk["macro_mrr"],
                    "delta_hit_rate_vs_random": 0.0,
                    "delta_precision_vs_random": 0.0,
                    "delta_mrr_vs_random": 0.0,
                }
            )
        for m_id, m_obj in sub_obj["models"].items():
            for k in sorted_ks:
                mk = m_obj["metrics"]["by_k"][str(k)]
                rk = random_ref["by_k"][str(k)]
                rows.append(
                    {
                        "subset_id": subset_key,
                        "subset_label": sub_obj["subset_label"],
                        "n_users": n_u,
                        "model_id": m_id,
                        "model_label": m_obj["label"],
                        "k": k,
                        "macro_hit_rate": mk["macro_hit_rate"],
                        "macro_precision": mk["macro_precision"],
                        "macro_mrr": mk["macro_mrr"],
                        "delta_hit_rate_vs_random": round(
                            mk["macro_hit_rate"] - rk["macro_hit_rate"], 6
                        ),
                        "delta_precision_vs_random": round(
                            mk["macro_precision"] - rk["macro_precision"], 6
                        ),
                        "delta_mrr_vs_random": round(mk["macro_mrr"] - rk["macro_mrr"], 6),
                    }
                )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return rows


def plot_fig09_macro_destination(
    subsets_payload: Mapping[str, Any],
    random_ref: Mapping[str, Any],
    k_values: Sequence[int],
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Genera ``fig_m3_09_macro_destino.png`` (Panel A: Macro_HitRate@K vs K; Panel B: Precision@5 y HitRate@5)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig = plt.figure(figsize=(16.2, 5.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.28, 1.0, 1.0], wspace=0.28)

    ax_a = fig.add_subplot(gs[0])
    ax_b1 = fig.add_subplot(gs[1])
    ax_b2 = fig.add_subplot(gs[2])

    ks = sorted(int(k) for k in k_values)

    # ----------------------------------------------------------------- Panel A
    rand_hr_pct = [100.0 * float(random_ref["by_k"][str(k)]["macro_hit_rate"]) for k in ks]
    ax_a.plot(
        ks,
        rand_hr_pct,
        color="#222222",
        linestyle="--",
        linewidth=2.0,
        marker="x",
        markersize=6,
        label="Referencia Aleatoria ($1 - 0.8^K$)",
    )

    markers = {"popularity": "^", "mf": "s", "two_tower": "o"}
    test_models = subsets_payload["test_overall"]["models"]
    for m_key in ("popularity", "mf", "two_tower"):
        ys_pct = [
            100.0 * float(test_models[m_key]["metrics"]["by_k"][str(k)]["macro_hit_rate"])
            for k in ks
        ]
        ax_a.plot(
            ks,
            ys_pct,
            color=MODEL_COLORS[m_key],
            marker=markers[m_key],
            markersize=6.5,
            linewidth=2.1,
            label=MODEL_LABELS[m_key],
        )

    ax_a.set_xticks(ks)
    ax_a.set_ylim(0.0, 105.0)
    ax_a.set_xlabel("Corte de recomendación K")
    ax_a.set_ylabel("Macro_HitRate@K (%)")
    ax_a.set_title("A. Macro_HitRate@K en Test Global (N = 606)", fontweight="bold", fontsize=11)
    ax_a.legend(loc="lower right", fontsize=8.5, frameon=True)

    # ----------------------------------------------------------------- Panel B (B1: Macro_Precision@5, B2: Macro_HitRate@5)
    # Estratos: Test Global (N=606), Train >= 2 (N=131), Cold-Start (N=60)
    group_labels = [
        "Test Global\n(N=606)",
        "Train >= 2\n(N=131)",
        "Cold-Start\n(N=60)",
    ]
    x = np.arange(len(group_labels), dtype=np.float64)
    w = 0.24

    # Para Cold-Start mostramos Popularidad, Contenido Puro y Two-Tower Cold-Start
    bar_series_specs = [
        (
            "Popularidad",
            MODEL_COLORS["popularity"],
            -w,
            [
                subsets_payload["test_overall"]["models"]["popularity"]["metrics"]["by_k"]["5"],
                subsets_payload["test_high_train_ge_2"]["models"]["popularity"]["metrics"]["by_k"]["5"],
                subsets_payload["cold_start_test"]["models"]["popularity_global"]["metrics"]["by_k"]["5"],
            ],
        ),
        (
            "MF (Warm) / Cont. Puro (Cold)",
            MODEL_COLORS["mf"],
            0.0,
            [
                subsets_payload["test_overall"]["models"]["mf"]["metrics"]["by_k"]["5"],
                subsets_payload["test_high_train_ge_2"]["models"]["mf"]["metrics"]["by_k"]["5"],
                subsets_payload["cold_start_test"]["models"]["pure_content_matching"]["metrics"]["by_k"]["5"],
            ],
        ),
        (
            "Two-Tower (Warm / Cold)",
            MODEL_COLORS["two_tower"],
            w,
            [
                subsets_payload["test_overall"]["models"]["two_tower"]["metrics"]["by_k"]["5"],
                subsets_payload["test_high_train_ge_2"]["models"]["two_tower"]["metrics"]["by_k"]["5"],
                subsets_payload["cold_start_test"]["models"]["two_tower_cold_start"]["metrics"]["by_k"]["5"],
            ],
        ),
    ]

    rand_p5_pct = 100.0 * float(random_ref["by_k"]["5"]["macro_precision"])
    rand_hr5_pct = 100.0 * float(random_ref["by_k"]["5"]["macro_hit_rate"])

    for label, col_hex, offset, k5_list in bar_series_specs:
        p5_vals = [100.0 * float(d["macro_precision"]) for d in k5_list]
        hr5_vals = [100.0 * float(d["macro_hit_rate"]) for d in k5_list]

        b_p = ax_b1.bar(
            x + offset,
            p5_vals,
            width=w,
            color=col_hex,
            edgecolor="#10375c",
            alpha=0.88,
            label=label,
        )
        for rect, val in zip(b_p, p5_vals):
            ax_b1.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.65,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#10375c",
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            )

        b_h = ax_b2.bar(
            x + offset,
            hr5_vals,
            width=w,
            color=col_hex,
            edgecolor="#10375c",
            alpha=0.88,
            label=label,
        )
        for rect, val in zip(b_h, hr5_vals):
            ax_b2.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 1.3,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#10375c",
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            )

    ax_b1.axhline(
        rand_p5_pct,
        color="#222222",
        linestyle="--",
        linewidth=1.7,
        label=f"Azar ({rand_p5_pct:.1f}%)",
    )
    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels(group_labels)
    ax_b1.set_ylim(0.0, 32.0)
    ax_b1.set_ylabel("Macro_Precision@5 (%)")
    ax_b1.set_title("B1. Macro_Precision@5 por Estrato", fontweight="bold", fontsize=11)
    ax_b1.legend(loc="upper right", fontsize=7.6, frameon=True)

    ax_b2.axhline(
        rand_hr5_pct,
        color="#222222",
        linestyle="--",
        linewidth=1.7,
        label=f"Azar ({rand_hr5_pct:.2f}%)",
    )
    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels(group_labels)
    ax_b2.set_ylim(0.0, 92.0)
    ax_b2.set_ylabel("Macro_HitRate@5 (%)")
    ax_b2.set_title("B2. Macro_HitRate@5 por Estrato", fontweight="bold", fontsize=11)
    ax_b2.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Módulo 3 — Evaluación a Nivel de Macro-Destino (5 Categorías / Plantillas Base) frente a Azar Teórico",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.subplots_adjust(top=0.88, bottom=0.14, left=0.05, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_macro_evaluation(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ejecuta la evaluación completa a nivel de Macro-Destino sin reentrenar modelos."""
    paths_cfg = config["paths"]
    eval_cfg = config["evaluation"]
    k_values = [int(k) for k in eval_cfg["k_values"]]
    n_macro = int(config["data"]["base_destination_modulo"])

    ctx = prepare_recsys_context(config)

    # Verificar biyección exacta entre BaseDestination (0..4) y (Name, Type)
    dest_df = ctx.destinations_df
    macro_groups = (
        dest_df.groupby(["BaseDestination", "Name", "Type", "State"], as_index=False)
        .size()
        .sort_values("BaseDestination")
    )
    assert len(macro_groups) == n_macro and (macro_groups["size"] == 200).all(), (
        "Los 1,000 destinos deben corresponder exactamente a 5 macro-destinos balanceados (200 c/u)."
    )
    item_macro_ids = dest_df["BaseDestination"].to_numpy(dtype=np.int32)

    macro_catalog = [
        {
            "macro_id": int(r["BaseDestination"]),
            "name": str(r["Name"]),
            "type": str(r["Type"]),
            "state": str(r["State"]),
            "clone_count": int(r["size"]),
        }
        for _, r in macro_groups.iterrows()
    ]

    # Cargar modelos guardados (solo lectura)
    pop_model = PopularityBaseline.load(resolve_path(paths_cfg["popularity_model_file"]))
    mf_model, _ = load_mf_checkpoint(resolve_path(paths_cfg["mf_model_file"]))
    tt_model, _ = load_two_tower_checkpoint(resolve_path(paths_cfg["two_tower_model_file"]))

    pop_scores = pop_model.score_all_items(ctx.num_users)
    mf_scores = mf_model.score_all_items()
    tt_warm_scores = tt_model.score_all_items(ctx.user_features, ctx.item_features)

    # Puntajes específicos para estrategias de Cold-Start
    tiebreak_scale = float(config["campaign_business"].get("content_matching_tiebreak_scale", 0.01))
    content_scores = _pure_content_score_matrix(
        ctx.users_df, ctx.destinations_df, tiebreak_scale=tiebreak_scale
    )
    artifacts_light = {
        "ctx": ctx,
        "models": {"two_tower": tt_model},
        "item_embeddings_tensor": tt_model.encode_items(
            ctx.item_features,
            item_idx=torch.arange(ctx.num_items, dtype=torch.long),
        ).detach(),
    }
    tt_cold_scores = _two_tower_pure_cold_score_matrix(artifacts_light)
    hybrid_cold_scores = (content_scores >= 1.0).astype(np.float64) + _sigmoid_np(tt_cold_scores)

    random_ref = compute_theoretical_random_macro_metrics(k_values=k_values, n_macro_classes=n_macro)

    warm_models_scores = [
        ("popularity", MODEL_LABELS["popularity"], pop_scores),
        ("mf", MODEL_LABELS["mf"], mf_scores),
        ("two_tower", MODEL_LABELS["two_tower"], tt_warm_scores),
    ]
    warm_subsets = [
        ("test_overall", "Test Global (N=606)", ctx.test_eval_users, ctx.test_ground_truth),
        (
            "test_low_train_eq_1",
            "Test Poca Historia (train == 1, N=475)",
            ctx.test_low_users,
            ctx.test_ground_truth,
        ),
        (
            "test_high_train_ge_2",
            "Test Mayor Historia (train >= 2, N=131)",
            ctx.test_high_users,
            ctx.test_ground_truth,
        ),
    ]

    subsets_payload: Dict[str, Any] = {}
    for sub_id, sub_label, u_arr, gt_map in warm_subsets:
        m_dict: Dict[str, Any] = {}
        for m_id, m_label, s_mat in warm_models_scores:
            m_dict[m_id] = {
                "label": m_label,
                "metrics": compute_macro_metrics_from_scores(
                    score_matrix=s_mat,
                    eval_users=u_arr,
                    ground_truth_items=gt_map,
                    train_seen_matrix=ctx.train_seen_matrix,
                    item_macro_ids=item_macro_ids,
                    k_values=k_values,
                    mask_seen_train=True,
                ),
            }
        subsets_payload[sub_id] = {
            "subset_label": sub_label,
            "n_users": int(len(u_arr)),
            "models": m_dict,
        }

    # Evaluación en cold_start_test (N=60)
    cold_models_scores = [
        ("popularity_global", "Popularidad Global", pop_scores),
        ("pure_content_matching", "Contenido Puro (Preferences=Type + Pop.)", content_scores),
        ("two_tower_cold_start", "Two-Tower Cold-Start (UserID Emb = 0)", tt_cold_scores),
        ("hybrid_content_two_tower", "Híbrido (Filtro Contenido + Two-Tower)", hybrid_cold_scores),
    ]
    cold_dict: Dict[str, Any] = {}
    for m_id, m_label, s_mat in cold_models_scores:
        cold_dict[m_id] = {
            "label": m_label,
            "metrics": compute_macro_metrics_from_scores(
                score_matrix=s_mat,
                eval_users=ctx.cold_eval_users,
                ground_truth_items=ctx.cold_ground_truth,
                train_seen_matrix=ctx.train_seen_matrix,
                item_macro_ids=item_macro_ids,
                k_values=k_values,
                mask_seen_train=True,
            ),
        }
    subsets_payload["cold_start_test"] = {
        "subset_label": "Cold-Start Test (train == 0, N=60)",
        "n_users": int(len(ctx.cold_eval_users)),
        "models": cold_dict,
    }

    out_json = resolve_path(paths_cfg["macro_eval_json"])
    out_csv = resolve_path(paths_cfg["macro_eval_csv"])
    out_fig = resolve_path(paths_cfg["fig_macro_destination"])

    csv_rows = _export_macro_csv(
        subsets_payload=subsets_payload,
        random_ref=random_ref,
        k_values=k_values,
        out_csv=out_csv,
    )
    plot_fig09_macro_destination(
        subsets_payload=subsets_payload,
        random_ref=random_ref,
        k_values=k_values,
        out_path=out_fig,
        dpi=int(config["eda"].get("dpi", 300)),
    )

    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module": "m3",
        "experiment": "macro_destination_evaluation",
        "protocol": {
            "catalog_items": ctx.num_items,
            "n_macro_destinations": n_macro,
            "clones_per_macro_destination": 200,
            "mask_seen_train_items": True,
            "k_values": k_values,
        },
        "macro_destinations_catalog": macro_catalog,
        "theoretical_random_baseline": random_ref,
        "subsets": subsets_payload,
        "flat_rows_count": len(csv_rows),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== EVALUACIÓN A NIVEL DE MACRO-DESTINO (5 CLASES, p_azar = 0.20) ===")
    r5 = random_ref["by_k"]["5"]
    print(
        f"  [Referencia Aleatoria K=5] HitRate@5={100*r5['macro_hit_rate']:.2f}% | "
        f"Precision@5={100*r5['macro_precision']:.2f}% | MRR@5={r5['macro_mrr']:.4f}"
    )
    for sub_id, sub_obj in subsets_payload.items():
        print(f"  -- {sub_obj['subset_label']} --")
        for m_id, m_obj in sub_obj["models"].items():
            k5 = m_obj["metrics"]["by_k"]["5"]
            print(
                f"     {m_obj['label']:40s}: "
                f"HitRate@5={100*k5['macro_hit_rate']:5.2f}% | "
                f"Precision@5={100*k5['macro_precision']:5.2f}% | "
                f"MRR@5={k5['macro_mrr']:.4f} | "
                f"MacrosRec@5={k5['unique_macro_destinations_recommended']}/5"
            )
    print(f"[OK] JSON guardado en:   {out_json}")
    print(f"[OK] CSV guardado en:    {out_csv}")
    print(f"[OK] Figura guardada en: {out_fig}")
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluación complementaria a nivel de Macro-Destino (BaseDestination / Type) para M3."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Ruta opcional al YAML del módulo (ej. config/m3_recsys.yaml).",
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
    run_macro_evaluation(config=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
