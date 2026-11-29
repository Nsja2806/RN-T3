"""Entrenamiento reproducible del Módulo 3: modos demo, hpo, single y eval30 (PyTorch, CPU).

Responsabilidad (100% offline sobre ``data/processed/m3/``):
    - ``--mode demo``: ejecución rápida de extremo a extremo (< 60 s) entrenando Popularidad,
      MF y Two-Tower sobre muestra acotada y guardando artefactos en ``models/m3/demo/``.
    - ``--mode hpo``: búsqueda justa y explícita de hiperparámetros en CPU (12 configuraciones
      para Two-Tower y 12 configuraciones para MF) evaluada **únicamente en ``val``**; guarda
      resultados y tiempo total en ``reports/metrics/m3_hpo_results.json``, mejores configuraciones
      en ``models/m3/best_hparams.json`` y figura ``reports/figures/m3/fig_m3_02_hpo.png``.
    - ``--mode single``: entrena Popularidad, MF y Two-Tower con 1 semilla usando los mejores
      hiperparámetros de ``val`` y persiste pesos, historiales y ``item_embeddings.npy``.
    - ``--mode eval30``: entrena MF y Two-Tower con **30 semillas independientes**, reportando
      media, desviación estándar, mejor y peor valor de ``Precision@5``, ``Recall@5``,
      ``NDCG@5`` y ``Coverage@5`` en ``reports/metrics/m3_eval30.json`` y
      ``reports/metrics/m3_eval30.csv``, y persiste el mejor modelo según ``val`` en
      ``models/m3/two_tower_best.pt``, ``models/m3/mf_best.pt``,
      ``reports/metrics/m3_two_tower_history.json`` y ``models/m3/item_embeddings.npy``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.baselines import (
    MatrixFactorization,
    PopularityBaseline,
    build_mf_model,
    save_mf_checkpoint,
)
from src.modulo3_recsys.evaluate import (
    MODEL_COLORS,
    MODEL_LABELS,
    compute_ranking_metrics_from_scores,
    evaluate_score_matrix_full,
)
from src.modulo3_recsys.models import (
    RecSysDataContext,
    TwoTowerModel,
    build_two_tower_model,
    count_trainable_parameters,
    prepare_recsys_context,
    save_two_tower_checkpoint,
)
from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.metrics_logger import save_eval30_results_grouped, save_single_run_metrics
from src.utils.seed import get_seed_list, set_seed

ARCHS_ALL: Tuple[str, ...] = ("mf", "two_tower")


def _configure_torch_threads(config: Mapping[str, Any]) -> None:
    n_threads = int(config["training"].get("torch_num_threads", 4))
    try:
        torch.set_num_threads(n_threads)
    except Exception:
        pass


def _resolve_archs(arch: str) -> List[str]:
    if arch == "all":
        return list(ARCHS_ALL)
    if arch in ARCHS_ALL:
        return [arch]
    raise ValueError(f"--arch inválido '{arch}'. Opciones válidas: mf, two_tower, all.")


def default_hparams(arch: str, config: Mapping[str, Any]) -> Dict[str, Any]:
    """Devuelve los hiperparámetros por defecto de ``mf`` o ``two_tower`` desde el YAML."""
    t_cfg = config["training"]
    if arch == "mf":
        m_cfg = config["baselines"]["mf"]
        return {
            "embedding_dim": int(m_cfg["embedding_dim"]),
            "dropout": float(m_cfg["dropout"]),
            "learning_rate": float(m_cfg["learning_rate"]),
            "weight_decay": float(m_cfg["weight_decay"]),
            "negative_sampling_ratio": int(m_cfg["negative_sampling_ratio"]),
        }
    if arch == "two_tower":
        m_cfg = config["model"]
        return {
            "embedding_dim": int(m_cfg["embedding_dim"]),
            "hidden_dim": int(m_cfg["hidden_dim"]),
            "dropout": float(m_cfg["dropout"]),
            "user_id_dropout": float(m_cfg["user_id_dropout"]),
            "learning_rate": float(t_cfg["learning_rate"]),
            "weight_decay": float(t_cfg["weight_decay"]),
            "negative_sampling_ratio": int(t_cfg["negative_sampling_ratio"]),
        }
    raise ValueError(f"Arquitectura desconocida: '{arch}'")


def resolve_hparams(arch: str, config: Mapping[str, Any]) -> Dict[str, Any]:
    """Carga defaults del YAML y los sobreescribe con ``models/m3/best_hparams.json`` si existe."""
    hp = default_hparams(arch, config)
    best_path = resolve_path(config["paths"]["best_hparams_file"])
    if best_path.exists():
        stored = json.loads(best_path.read_text(encoding="utf-8"))
        if arch in stored and "hparams" in stored[arch]:
            hp.update(stored[arch]["hparams"])
    return hp


def sample_epoch_triples(
    pos_u: np.ndarray,
    pos_i: np.ndarray,
    forbidden_matrix: np.ndarray,
    neg_ratio: int,
    rng: np.random.RandomState,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Genera pares positivos y ``neg_ratio`` negativos por positivo libres de colisión en ``train``."""
    n_pos = int(len(pos_u))
    num_items = int(forbidden_matrix.shape[1])
    k_neg = int(neg_ratio)

    neg_items = rng.randint(0, num_items, size=(n_pos, k_neg))
    collisions = forbidden_matrix[pos_u[:, None], neg_items]
    while bool(collisions.any()):
        neg_items[collisions] = rng.randint(0, num_items, size=int(collisions.sum()))
        collisions = forbidden_matrix[pos_u[:, None], neg_items]

    u_all = np.concatenate([pos_u, np.repeat(pos_u, k_neg)]).astype(np.int64)
    i_all = np.concatenate([pos_i, neg_items.ravel()]).astype(np.int64)
    y_all = np.concatenate(
        [
            np.ones(n_pos, dtype=np.float32),
            np.zeros(n_pos * k_neg, dtype=np.float32),
        ]
    )

    perm = rng.permutation(len(y_all))
    return (
        torch.from_numpy(u_all[perm]),
        torch.from_numpy(i_all[perm]),
        torch.from_numpy(y_all[perm]),
    )


def _build_fixed_val_triples(
    ctx: RecSysDataContext,
    val_neg_ratio: int,
    base_seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construye un conjunto determinista fijo en ``val`` para monitorear ``val_loss`` sin ruido."""
    forbidden = ctx.train_seen_matrix.copy()
    forbidden[ctx.val_pos_u, ctx.val_pos_i] = True
    rng = np.random.RandomState(int(base_seed) + 99991)
    return sample_epoch_triples(
        pos_u=ctx.val_pos_u,
        pos_i=ctx.val_pos_i,
        forbidden_matrix=forbidden,
        neg_ratio=int(val_neg_ratio),
        rng=rng,
    )


def fit_recsys_model(
    arch: str,
    hparams: Mapping[str, Any],
    ctx: RecSysDataContext,
    config: Mapping[str, Any],
    seed: int,
    epochs: int,
    patience: int,
    val_triples: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    max_samples: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Entrena ``mf`` o ``two_tower`` con ``BCEWithLogitsLoss``, ``AdamW`` y early stopping en ``val``."""
    t_cfg = config["training"]
    deterministic = bool(config["reproducibility"].get("deterministic_torch", True))
    set_seed(int(seed), deterministic_torch=deterministic)

    if arch == "mf":
        init_std = float(config["baselines"]["mf"].get("init_std", 0.05))
        model: nn.Module = build_mf_model(hparams, ctx, init_std=init_std)
    elif arch == "two_tower":
        init_std = float(config["model"].get("init_std", 0.05))
        model = build_two_tower_model(hparams, ctx, init_std=init_std)
    else:
        raise ValueError(f"Arquitectura desconocida '{arch}'.")

    batch_size = int(t_cfg["batch_size"])
    grad_clip = float(t_cfg.get("gradient_clip_norm", 1.0))
    lr = float(hparams["learning_rate"])
    wd = float(hparams["weight_decay"])
    neg_ratio = int(hparams["negative_sampling_ratio"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.BCEWithLogitsLoss()

    pos_u = ctx.train_pos_u
    pos_i = ctx.train_pos_i
    if max_samples is not None and int(max_samples) < len(pos_u):
        sub_rng = np.random.RandomState(int(seed) + 17)
        chosen = np.sort(sub_rng.choice(len(pos_u), size=int(max_samples), replace=False))
        pos_u = pos_u[chosen]
        pos_i = pos_i[chosen]

    val_u, val_i, val_y = val_triples
    user_feats = ctx.user_features
    item_feats = ctx.item_features
    mask_seen = bool(config["evaluation"].get("exclude_seen_train_items", True))

    train_losses: List[float] = []
    val_losses: List[float] = []
    val_ndcg5_hist: List[float] = []
    val_ndcg20_hist: List[float] = []

    best_selection_tuple = (-1.0, -1.0, -1e9)
    best_ndcg5_seen = -1.0
    best_val_loss_seen = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    t_start = time.perf_counter()

    for epoch in range(1, int(epochs) + 1):
        model.train()
        ep_rng = np.random.RandomState(int(seed) * 10007 + epoch)
        ep_u, ep_i, ep_y = sample_epoch_triples(
            pos_u=pos_u,
            pos_i=pos_i,
            forbidden_matrix=ctx.train_seen_matrix,
            neg_ratio=neg_ratio,
            rng=ep_rng,
        )

        n_triples = int(len(ep_y))
        epoch_loss_sum = 0.0
        for start in range(0, n_triples, batch_size):
            end = min(start + batch_size, n_triples)
            b_u = ep_u[start:end]
            b_i = ep_i[start:end]
            b_y = ep_y[start:end]

            optimizer.zero_grad(set_to_none=True)
            if isinstance(model, TwoTowerModel):
                logits = model(b_u, b_i, user_feats[b_u], item_feats[b_i])
            else:
                logits = model(b_u, b_i)
            loss = criterion(logits, b_y)
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            epoch_loss_sum += float(loss.item()) * (end - start)

        train_loss_ep = epoch_loss_sum / max(1, n_triples)

        # Evaluación determinista en validación: BCE loss + ranking completo NDCG@5 y NDCG@20
        model.eval()
        with torch.no_grad():
            if isinstance(model, TwoTowerModel):
                val_logits = model(val_u, val_i, user_feats[val_u], item_feats[val_i])
                score_mat = model.score_all_items(user_feats, item_feats)
            else:
                assert isinstance(model, MatrixFactorization)
                val_logits = model(val_u, val_i)
                score_mat = model.score_all_items()
            val_loss_ep = float(criterion(val_logits, val_y).item())

        val_rank = compute_ranking_metrics_from_scores(
            score_matrix=score_mat,
            eval_users=ctx.val_eval_users,
            ground_truth=ctx.val_ground_truth,
            train_seen_matrix=ctx.train_seen_matrix,
            k_values=(5, 20),
            mask_seen_train=mask_seen,
        )["flat"]
        ndcg5_ep = float(val_rank["ndcg@5"])
        ndcg20_ep = float(val_rank["ndcg@20"])

        train_losses.append(round(train_loss_ep, 6))
        val_losses.append(round(val_loss_ep, 6))
        val_ndcg5_hist.append(round(ndcg5_ep, 6))
        val_ndcg20_hist.append(round(ndcg20_ep, 6))

        cand_tuple = (round(ndcg5_ep, 6), round(ndcg20_ep, 6), -round(val_loss_ep, 5))
        if cand_tuple > best_selection_tuple:
            best_selection_tuple = cand_tuple
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        progressed = False
        if ndcg5_ep > best_ndcg5_seen + 1e-6:
            best_ndcg5_seen = ndcg5_ep
            progressed = True
        if val_loss_ep < best_val_loss_seen - 1e-4:
            best_val_loss_seen = val_loss_ep
            progressed = True

        if progressed:
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= int(patience):
                break

    train_seconds = round(time.perf_counter() - t_start, 4)
    model.load_state_dict(best_state)
    model.eval()

    history: Dict[str, Any] = {
        "arch": arch,
        "seed": int(seed),
        "n_parameters": count_trainable_parameters(model),
        "epochs_configured": int(epochs),
        "epochs_run": int(len(train_losses)),
        "best_epoch": int(best_epoch),
        "best_val_ndcg5": float(val_ndcg5_hist[best_epoch - 1]),
        "best_val_ndcg20": float(val_ndcg20_hist[best_epoch - 1]),
        "best_val_loss": float(val_losses[best_epoch - 1]),
        "train_seconds": train_seconds,
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_ndcg5": val_ndcg5_hist,
        "val_ndcg20": val_ndcg20_hist,
    }
    return model, history


def _score_model(model: nn.Module, ctx: RecSysDataContext) -> np.ndarray:
    if isinstance(model, TwoTowerModel):
        return model.score_all_items(ctx.user_features, ctx.item_features)
    assert isinstance(model, MatrixFactorization)
    return model.score_all_items()


def _plot_hpo_results(
    results: Mapping[str, Any],
    pop_val_ndcg5: float,
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Genera ``fig_m3_02_hpo.png`` comparando las 12 configuraciones de MF y Two-Tower en ``val``."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    archs = [a for a in ARCHS_ALL if a in results]
    fig, axes = plt.subplots(1, len(archs), figsize=(7.6 * len(archs), 5.0), squeeze=False)

    for ax, arch in zip(axes[0], archs):
        trials = results[arch]["trials"]
        scores = [float(t["val"]["flat"]["ndcg@5"]) for t in trials]
        best_id = int(results[arch]["best_config_id"])
        colors = [
            "#d95f02" if int(t["config_id"]) == best_id else "#5c88b5" for t in trials
        ]
        xs = np.arange(1, len(trials) + 1)
        bars = ax.bar(xs, scores, color=colors, edgecolor="#10375c", alpha=0.90, width=0.72)
        ax.axhline(
            pop_val_ndcg5,
            color=MODEL_COLORS["popularity"],
            linestyle="--",
            linewidth=1.5,
            label=f"Popularidad val NDCG@5 ({pop_val_ndcg5:.4f})",
        )
        top_max = max(scores + [pop_val_ndcg5, 1e-4])
        for rect, t, sc in zip(bars, trials, scores):
            hp = t["hparams"]
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                sc + top_max * 0.02,
                f"d={hp['embedding_dim']}\nlr={hp['learning_rate']:g}\nneg={hp['negative_sampling_ratio']}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
        ax.set_xticks(xs)
        ax.set_ylim(0.0, top_max * 1.28)
        ax.set_xlabel("ID de configuración HPO (1..12)")
        ax.set_ylabel("NDCG@5 en validación")
        ax.set_title(
            f"{MODEL_LABELS[arch]} — Mejor: Config #{best_id} (NDCG@5={scores[best_id - 1]:.4f})",
            fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Búsqueda Justa de Hiperparámetros M3 (12 configuraciones por modelo evaluadas solo en Val)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_learning_curves(config: Mapping[str, Any]) -> None:
    """Genera ``fig_m3_03_learning_curves.png`` con pérdida BCE y NDCG@5 de validación."""
    paths_cfg = config["paths"]
    specs = [
        ("mf", resolve_path(paths_cfg["mf_history_file"])),
        ("two_tower", resolve_path(paths_cfg["two_tower_history_file"])),
    ]
    available = [(a, p) for a, p in specs if p.exists()]
    if not available:
        return

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, axes = plt.subplots(len(available), 2, figsize=(13.5, 4.4 * len(available)), squeeze=False)

    for row_idx, (arch, h_path) in enumerate(available):
        h = json.loads(h_path.read_text(encoding="utf-8"))
        ep = np.arange(1, len(h["train_loss"]) + 1)
        best_ep = int(h["best_epoch"])

        ax_loss = axes[row_idx, 0]
        ax_loss.plot(ep, h["train_loss"], color="#1f4e78", linewidth=1.8, label="Train BCE")
        ax_loss.plot(ep, h["val_loss"], color="#d95f02", linewidth=1.8, label="Val BCE")
        ax_loss.axvline(
            best_ep,
            color="#c0392b",
            linestyle="--",
            linewidth=1.2,
            label=f"Mejor época ({best_ep})",
        )
        ax_loss.set_title(
            f"{MODEL_LABELS[arch]} (semilla {h['seed']}) — Pérdida BCEWithLogits",
            fontweight="bold",
        )
        ax_loss.set_xlabel("Época")
        ax_loss.set_ylabel("BCE Loss")
        ax_loss.legend(fontsize=8.5)

        ax_ndcg = axes[row_idx, 1]
        ax_ndcg.plot(
            ep,
            h["val_ndcg5"],
            color="#1b9e77",
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            label="Val NDCG@5",
        )
        ax_ndcg.axvline(
            best_ep,
            color="#c0392b",
            linestyle="--",
            linewidth=1.2,
            label=f"Seleccionada: ép. {best_ep} ({h['best_val_ndcg5']:.4f})",
        )
        ax_ndcg.set_title(
            f"{MODEL_LABELS[arch]} — Evolución de NDCG@5 en Validación",
            fontweight="bold",
        )
        ax_ndcg.set_xlabel("Época")
        ax_ndcg.set_ylabel("NDCG@5 (Val)")
        ax_ndcg.legend(fontsize=8.5)

    fig.suptitle("Curvas de Aprendizaje del Módulo 3 (Entrenamiento vs. Validación)", fontweight="bold")
    fig.tight_layout()
    out_path = resolve_path(paths_cfg["fig_learning_curves"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(config["eda"].get("dpi", 300)), bbox_inches="tight")
    plt.close(fig)


def _run_demo(
    config: Dict[str, Any],
    archs: Sequence[str],
    ctx: RecSysDataContext,
) -> Dict[str, Any]:
    """Ejecución rápida de extremo a extremo guardando todo bajo ``models/m3/demo/``."""
    t0 = time.perf_counter()
    demo_cfg = config["training"]["modes"]["demo"]
    seed = int(config["reproducibility"]["seed"])
    demo_dir = resolve_path(config["paths"]["demo_model_dir"])
    demo_dir.mkdir(parents=True, exist_ok=True)

    k_values = [int(k) for k in config["evaluation"]["k_values"]]
    mask_seen = bool(config["evaluation"].get("exclude_seen_train_items", True))
    val_triples = _build_fixed_val_triples(
        ctx=ctx,
        val_neg_ratio=int(config["training"].get("val_negative_sampling_ratio", 4)),
        base_seed=seed,
    )

    pop = PopularityBaseline.fit(
        ctx, tiebreak_scale=float(config["baselines"]["popularity"]["tiebreak_scale"])
    )
    pop.save(demo_dir / "popularity_baseline.json", destinations_df=ctx.destinations_df)
    pop_val = compute_ranking_metrics_from_scores(
        pop.score_all_items(ctx.num_users),
        ctx.val_eval_users,
        ctx.val_ground_truth,
        ctx.train_seen_matrix,
        k_values=k_values,
        mask_seen_train=mask_seen,
    )

    demo_models: Dict[str, Any] = {
        "popularity": {"n_parameters": 0, "val_ndcg@5": pop_val["flat"]["ndcg@5"]}
    }
    for arch in archs:
        hp = resolve_hparams(arch, config)
        model, hist = fit_recsys_model(
            arch=arch,
            hparams=hp,
            ctx=ctx,
            config=config,
            seed=seed,
            epochs=int(demo_cfg["epochs"]),
            patience=int(config["training"]["early_stopping_patience"]),
            val_triples=val_triples,
            max_samples=demo_cfg.get("max_samples"),
        )
        if arch == "mf":
            assert isinstance(model, MatrixFactorization)
            save_mf_checkpoint(demo_dir / "mf_demo.pt", model, hp, {"mode": "demo", "seed": seed})
        else:
            assert isinstance(model, TwoTowerModel)
            save_two_tower_checkpoint(
                demo_dir / "two_tower_demo.pt", model, hp, ctx, {"mode": "demo", "seed": seed}
            )
            emb_demo = model.compute_all_item_embeddings(ctx.item_features)
            np.save(demo_dir / "item_embeddings_demo.npy", emb_demo)

        demo_models[arch] = {
            "n_parameters": hist["n_parameters"],
            "epochs_run": hist["epochs_run"],
            "best_epoch": hist["best_epoch"],
            "train_seconds": hist["train_seconds"],
            "val_ndcg@5": hist["best_val_ndcg5"],
        }
        print(
            f"[demo:{arch:9s}] params={hist['n_parameters']:6,d} | "
            f"épocas={hist['best_epoch']}/{hist['epochs_run']} ({hist['train_seconds']:.3f}s) | "
            f"VAL NDCG@5={hist['best_val_ndcg5']:.4f}"
        )

    elapsed = round(time.perf_counter() - t0, 4)
    limit_s = float(config["runtime"].get("demo_max_seconds", 60))
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "demo",
        "seed": seed,
        "elapsed_seconds": elapsed,
        "within_demo_budget": bool(elapsed < limit_s),
        "models": demo_models,
    }
    (demo_dir / "demo_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[demo] Artefactos en {demo_dir} | Tiempo total: {elapsed:.3f}s "
        f"(presupuesto < {limit_s:.0f}s) -> {'OK' if elapsed < limit_s else 'EXCEDIDO'}"
    )
    return summary


def _run_hpo(
    config: Dict[str, Any],
    archs: Sequence[str],
    ctx: RecSysDataContext,
) -> Dict[str, Any]:
    """Ejecuta HPO con presupuesto simétrico (12 configs MF + 12 configs Two-Tower) solo sobre ``val``."""
    t_all = time.perf_counter()
    hpo_cfg = config["hpo"]
    seed = int(config["reproducibility"]["seed"])
    epochs = int(hpo_cfg["epochs"])
    patience = int(hpo_cfg["early_stopping_patience"])
    sel_metric = str(hpo_cfg.get("selection_metric", "ndcg@5"))
    tie_metric = str(hpo_cfg.get("tiebreak_metric", "ndcg@20"))
    k_values = [int(k) for k in config["evaluation"]["k_values"]]
    mask_seen = bool(config["evaluation"].get("exclude_seen_train_items", True))

    val_triples = _build_fixed_val_triples(
        ctx=ctx,
        val_neg_ratio=int(config["training"].get("val_negative_sampling_ratio", 4)),
        base_seed=seed,
    )

    pop = PopularityBaseline.fit(
        ctx, tiebreak_scale=float(config["baselines"]["popularity"]["tiebreak_scale"])
    )
    pop_val = compute_ranking_metrics_from_scores(
        pop.score_all_items(ctx.num_users),
        ctx.val_eval_users,
        ctx.val_ground_truth,
        ctx.train_seen_matrix,
        k_values=k_values,
        mask_seen_train=mask_seen,
    )
    pop_val_ndcg5 = float(pop_val["flat"]["ndcg@5"])

    results_by_arch: Dict[str, Any] = {}
    for arch in archs:
        grid = list(hpo_cfg["configs"][arch])
        trials: List[Dict[str, Any]] = []
        best_idx = 0
        best_key = (-1.0, -1.0, -1e9)

        for cfg_id, cand in enumerate(grid, start=1):
            hp = default_hparams(arch, config)
            hp.update({str(k): v for k, v in cand.items()})
            model, hist = fit_recsys_model(
                arch=arch,
                hparams=hp,
                ctx=ctx,
                config=config,
                seed=seed,
                epochs=epochs,
                patience=patience,
                val_triples=val_triples,
            )
            val_metrics = compute_ranking_metrics_from_scores(
                score_matrix=_score_model(model, ctx),
                eval_users=ctx.val_eval_users,
                ground_truth=ctx.val_ground_truth,
                train_seen_matrix=ctx.train_seen_matrix,
                k_values=k_values,
                mask_seen_train=mask_seen,
            )
            cand_key = (
                float(val_metrics["flat"][sel_metric]),
                float(val_metrics["flat"][tie_metric]),
                -float(hist["best_val_loss"]),
            )
            if cand_key > best_key:
                best_key = cand_key
                best_idx = cfg_id - 1

            compact_hist = {
                k: v
                for k, v in hist.items()
                if k not in ("train_loss", "val_loss", "val_ndcg5", "val_ndcg20")
            }
            trials.append(
                {
                    "config_id": cfg_id,
                    "hparams": hp,
                    "n_parameters": int(hist["n_parameters"]),
                    "history": compact_hist,
                    "val": val_metrics,
                }
            )
            print(
                f"[hpo:{arch:9s}] cfg {cfg_id:2d}/{len(grid)} | params={hist['n_parameters']:6,d} | "
                f"d={hp['embedding_dim']:2d} lr={hp['learning_rate']:g} drop={hp['dropout']:.2f} "
                f"neg={hp['negative_sampling_ratio']} | ép={hist['best_epoch']:2d}/{hist['epochs_run']:2d} "
                f"({hist['train_seconds']:.2f}s) | VAL NDCG@5={val_metrics['flat']['ndcg@5']:.4f} "
                f"NDCG@20={val_metrics['flat']['ndcg@20']:.4f}"
            )

        winner = trials[best_idx]
        results_by_arch[arch] = {
            "n_configs_evaluated": len(trials),
            "selection_metric": sel_metric,
            "tiebreak_metric": tie_metric,
            "best_config_id": int(winner["config_id"]),
            "best_hparams": winner["hparams"],
            "best_n_parameters": int(winner["n_parameters"]),
            "best_val_metrics_flat": winner["val"]["flat"],
            "arch_train_seconds": round(
                sum(float(t["history"]["train_seconds"]) for t in trials), 4
            ),
            "trials": trials,
        }
        print(
            f"[hpo:{arch:9s}] MEJOR config #{winner['config_id']}: "
            f"{winner['hparams']} -> VAL NDCG@5={winner['val']['flat']['ndcg@5']:.4f}"
        )

    total_wall_s = round(time.perf_counter() - t_all, 4)
    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module": "m3",
        "protocol": {
            "seed": seed,
            "epochs_max": epochs,
            "early_stopping_patience": patience,
            "loss": "BCEWithLogitsLoss",
            "optimizer": "AdamW",
            "selection_split": "val_only (zero test access)",
            "selection_metric": sel_metric,
            "tiebreak_metric": tie_metric,
            "popularity_baseline_val_ndcg5": pop_val_ndcg5,
            "total_wall_seconds": total_wall_s,
        },
        "results": results_by_arch,
    }

    out_json = resolve_path(config["paths"]["hpo_results_file"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    best_store_path = resolve_path(config["paths"]["best_hparams_file"])
    stored_best = (
        json.loads(best_store_path.read_text(encoding="utf-8"))
        if best_store_path.exists()
        else {}
    )
    for arch, res_a in results_by_arch.items():
        stored_best[arch] = {
            "config_id": res_a["best_config_id"],
            "n_parameters": res_a["best_n_parameters"],
            "val_ndcg@5": res_a["best_val_metrics_flat"]["ndcg@5"],
            "val_ndcg@20": res_a["best_val_metrics_flat"]["ndcg@20"],
            "hparams": res_a["best_hparams"],
        }
    best_store_path.parent.mkdir(parents=True, exist_ok=True)
    best_store_path.write_text(
        json.dumps(stored_best, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_hpo_results(
        results=results_by_arch,
        pop_val_ndcg5=pop_val_ndcg5,
        out_path=resolve_path(config["paths"]["fig_hpo"]),
        dpi=int(config["eda"].get("dpi", 300)),
    )
    print(
        f"[OK] HPO completado en {total_wall_s:.2f}s | "
        f"Resultados: {out_json} | Best hparams: {best_store_path}"
    )
    return payload


def _persist_production_artifacts(
    config: Mapping[str, Any],
    ctx: RecSysDataContext,
    pop_model: PopularityBaseline,
    best_models: Mapping[str, Tuple[nn.Module, Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
) -> None:
    """Persiste Popularidad, MF, Two-Tower, historiales y ``item_embeddings.npy`` en ``models/m3/``."""
    paths_cfg = config["paths"]
    pop_model.save(resolve_path(paths_cfg["popularity_model_file"]), destinations_df=ctx.destinations_df)

    if "mf" in best_models:
        mf_model, mf_hp, mf_hist, mf_meta = best_models["mf"]
        assert isinstance(mf_model, MatrixFactorization)
        save_mf_checkpoint(resolve_path(paths_cfg["mf_model_file"]), mf_model, mf_hp, mf_meta)
        mf_hist_path = resolve_path(paths_cfg["mf_history_file"])
        mf_hist_path.parent.mkdir(parents=True, exist_ok=True)
        mf_hist_path.write_text(
            json.dumps({**mf_hist, "hparams": mf_hp}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if "two_tower" in best_models:
        tt_model, tt_hp, tt_hist, tt_meta = best_models["two_tower"]
        assert isinstance(tt_model, TwoTowerModel)
        save_two_tower_checkpoint(
            resolve_path(paths_cfg["two_tower_model_file"]), tt_model, tt_hp, ctx, tt_meta
        )
        tt_hist_path = resolve_path(paths_cfg["two_tower_history_file"])
        tt_hist_path.parent.mkdir(parents=True, exist_ok=True)
        tt_hist_path.write_text(
            json.dumps({**tt_hist, "hparams": tt_hp}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        item_embs = tt_model.compute_all_item_embeddings(ctx.item_features)
        emb_path = resolve_path(paths_cfg["item_embeddings_file"])
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, item_embs)

    _plot_learning_curves(config)


def _run_single(
    config: Dict[str, Any],
    archs: Sequence[str],
    ctx: RecSysDataContext,
) -> Dict[str, Any]:
    """Entrena con 1 semilla (``reproducibility.seed``) y guarda los artefactos finales en ``models/m3/``."""
    mode_cfg = config["training"]["modes"]["single"]
    seed = int(config["reproducibility"]["seed"])
    epochs = int(mode_cfg["epochs"])
    patience = int(config["training"]["early_stopping_patience"])
    k_values = [int(k) for k in config["evaluation"]["k_values"]]
    mask_seen = bool(config["evaluation"].get("exclude_seen_train_items", True))

    val_triples = _build_fixed_val_triples(
        ctx=ctx,
        val_neg_ratio=int(config["training"].get("val_negative_sampling_ratio", 4)),
        base_seed=seed,
    )
    pop_model = PopularityBaseline.fit(
        ctx, tiebreak_scale=float(config["baselines"]["popularity"]["tiebreak_scale"])
    )

    best_models: Dict[str, Tuple[nn.Module, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {}
    summary_results: Dict[str, Any] = {}

    for arch in archs:
        hp = resolve_hparams(arch, config)
        model, hist = fit_recsys_model(
            arch=arch,
            hparams=hp,
            ctx=ctx,
            config=config,
            seed=seed,
            epochs=epochs,
            patience=patience,
            val_triples=val_triples,
            max_samples=mode_cfg.get("max_samples"),
        )
        val_metrics = compute_ranking_metrics_from_scores(
            score_matrix=_score_model(model, ctx),
            eval_users=ctx.val_eval_users,
            ground_truth=ctx.val_ground_truth,
            train_seen_matrix=ctx.train_seen_matrix,
            k_values=k_values,
            mask_seen_train=mask_seen,
        )
        meta = {
            "mode": "single",
            "seed": seed,
            "best_epoch": hist["best_epoch"],
            "val_ndcg@5": val_metrics["flat"]["ndcg@5"],
        }
        best_models[arch] = (model, hp, hist, meta)
        summary_results[arch] = {
            "n_parameters": hist["n_parameters"],
            "hparams": hp,
            "best_epoch": hist["best_epoch"],
            "epochs_run": hist["epochs_run"],
            "train_seconds": hist["train_seconds"],
            "val": val_metrics["flat"],
        }
        print(
            f"[single:{arch:9s}] params={hist['n_parameters']:6,d} | "
            f"mejor época={hist['best_epoch']}/{hist['epochs_run']} ({hist['train_seconds']:.2f}s) | "
            f"VAL NDCG@5={val_metrics['flat']['ndcg@5']:.4f}"
        )

    _persist_production_artifacts(config, ctx, pop_model, best_models)
    save_single_run_metrics(
        summary_results,
        resolve_path(config["paths"]["metrics_file"]),
        metadata={"module": "m3", "mode": "single", "seed": seed},
    )
    print(f"[OK] Pesos, historiales y embeddings guardados en {config['paths']['models_dir']}")
    return summary_results


def _enrich_eval30_best_worst(payload: Dict[str, Any], output_json: Path) -> Dict[str, Any]:
    """Añade alias explícitos ``best`` y ``worst`` según el sentido de cada métrica en ``m3_eval30.json``."""
    lower_is_better = {"gini@5", "val_loss", "train_seconds"}
    for _arch, metrics_map in payload["summary"].items():
        for metric_name, stats_dict in metrics_map.items():
            if metric_name in lower_is_better:
                stats_dict["best"] = stats_dict["min"]
                stats_dict["worst"] = stats_dict["max"]
            else:
                stats_dict["best"] = stats_dict["max"]
                stats_dict["worst"] = stats_dict["min"]
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _run_eval30(
    config: Dict[str, Any],
    archs: Sequence[str],
    ctx: RecSysDataContext,
) -> Dict[str, Any]:
    """Entrena 30 semillas independientes, exporta estadísticas y guarda el mejor modelo según ``val``."""
    t0 = time.perf_counter()
    mode_cfg = config["training"]["modes"]["eval30"]
    n_seeds = int(mode_cfg["n_seeds"])
    seeds = get_seed_list(int(config["reproducibility"]["seed_list_start"]), n_seeds)
    epochs = int(mode_cfg["epochs"])
    patience = int(config["training"]["early_stopping_patience"])
    k_values = [int(k) for k in config["evaluation"]["k_values"]]
    mask_seen = bool(config["evaluation"].get("exclude_seen_train_items", True))

    val_triples = _build_fixed_val_triples(
        ctx=ctx,
        val_neg_ratio=int(config["training"].get("val_negative_sampling_ratio", 4)),
        base_seed=seeds[0],
    )
    pop_model = PopularityBaseline.fit(
        ctx, tiebreak_scale=float(config["baselines"]["popularity"]["tiebreak_scale"])
    )
    pop_eval = evaluate_score_matrix_full(
        pop_model.score_all_items(ctx.num_users), ctx, k_values=k_values, mask_seen_train=mask_seen
    )

    hps = {a: resolve_hparams(a, config) for a in archs}
    per_seed_records: List[Dict[str, Any]] = []

    # Selección libre de fuga del checkpoint persistido: estrictamente por mejor desempeño en VAL
    best_val_key_by_arch: Dict[str, Tuple[float, float, float]] = {
        a: (-1.0, -1.0, -1e9) for a in archs
    }
    best_artifacts_by_arch: Dict[
        str, Tuple[nn.Module, Dict[str, Any], Dict[str, Any], Dict[str, Any]]
    ] = {}

    for run_idx, seed in enumerate(seeds, start=1):
        line_parts: List[str] = []
        for arch in archs:
            model, hist = fit_recsys_model(
                arch=arch,
                hparams=hps[arch],
                ctx=ctx,
                config=config,
                seed=seed,
                epochs=epochs,
                patience=patience,
                val_triples=val_triples,
            )
            full_eval = evaluate_score_matrix_full(
                _score_model(model, ctx), ctx, k_values=k_values, mask_seen_train=mask_seen
            )
            val_flat = full_eval["val"]["flat"]
            test_flat = full_eval["test"]["overall"]["flat"]
            low_flat = full_eval["test"]["by_train_activity"]["low_train_interactions_eq_1"]["flat"]
            high_flat = full_eval["test"]["by_train_activity"]["high_train_interactions_ge_2"]["flat"]
            cold_flat = full_eval["cold_start_test"]["flat"]

            val_key = (
                float(val_flat["ndcg@5"]),
                float(val_flat["ndcg@20"]),
                -float(hist["best_val_loss"]),
            )
            if val_key > best_val_key_by_arch[arch]:
                best_val_key_by_arch[arch] = val_key
                meta = {
                    "mode": "eval30",
                    "selected_by": "max_val_ndcg@5_zero_test_leakage",
                    "seed": int(seed),
                    "best_epoch": int(hist["best_epoch"]),
                    "val_ndcg@5": float(val_flat["ndcg@5"]),
                    "val_ndcg@20": float(val_flat["ndcg@20"]),
                }
                best_artifacts_by_arch[arch] = (copy.deepcopy(model), hps[arch], hist, meta)

            rec: Dict[str, Any] = {
                "arch": arch,
                "seed": int(seed),
                "run_index": int(run_idx),
                "n_parameters": int(hist["n_parameters"]),
                "precision@5": test_flat["precision@5"],
                "recall@5": test_flat["recall@5"],
                "ndcg@5": test_flat["ndcg@5"],
                "coverage@5": test_flat["coverage@5"],
                "gini@5": test_flat["gini@5"],
                "ndcg@1": test_flat["ndcg@1"],
                "ndcg@3": test_flat["ndcg@3"],
                "ndcg@10": test_flat["ndcg@10"],
                "ndcg@20": test_flat["ndcg@20"],
                "recall@10": test_flat["recall@10"],
                "recall@20": test_flat["recall@20"],
                "ndcg@5_train_eq_1": low_flat["ndcg@5"],
                "ndcg@5_train_ge_2": high_flat["ndcg@5"],
                "ndcg@5_cold_start": cold_flat["ndcg@5"],
                "val_ndcg@5": val_flat["ndcg@5"],
                "val_loss": round(float(hist["best_val_loss"]), 6),
                "best_epoch": int(hist["best_epoch"]),
                "train_seconds": float(hist["train_seconds"]),
            }
            per_seed_records.append(rec)
            line_parts.append(f"{arch}: NDCG@5={test_flat['ndcg@5']:.4f} Cov@5={test_flat['coverage@5']:.3f}")

        if run_idx in (1, 5, 10, 15, 20, 25, 30) or run_idx == len(seeds):
            print(
                f"[eval30] semilla {seed} ({run_idx:2d}/{len(seeds)}) | "
                + " | ".join(line_parts)
                + f" | {time.perf_counter() - t0:.1f}s"
            )

    _persist_production_artifacts(config, ctx, pop_model, best_artifacts_by_arch)

    eval30_csv_path = resolve_path(config["paths"]["eval30_csv"])
    eval30_json_path = resolve_path(config["paths"]["eval30_json"])
    total_wall_s = round(time.perf_counter() - t0, 4)

    payload = save_eval30_results_grouped(
        per_seed_records=per_seed_records,
        group_key="arch",
        output_csv=eval30_csv_path,
        output_json=eval30_json_path,
        metadata={
            "module": "m3",
            "protocol": "full_catalog_1000_mask_seen_train",
            "seeds_range": [seeds[0], seeds[-1]],
            "n_seeds": len(seeds),
            "hparams_used": hps,
            "checkpoint_selection_criterion": "max val_ndcg@5 (tiebreak val_ndcg@20, -val_loss)",
            "selected_checkpoint_seed_by_arch": {
                a: int(best_artifacts_by_arch[a][3]["seed"]) for a in best_artifacts_by_arch
            },
            "popularity_test_reference": pop_eval["test"]["overall"]["flat"],
            "total_wall_seconds": total_wall_s,
        },
    )
    payload = _enrich_eval30_best_worst(payload, eval30_json_path)

    print(f"\n=== RESUMEN ESTADÍSTICO 30 SEMILLAS EN TEST (M3, {total_wall_s:.2f}s) ===")
    for arch in archs:
        s = payload["summary"][arch]
        print(
            f"  [{MODEL_LABELS[arch]:13s}] "
            f"P@5={s['precision@5']['mean']:.4f}±{s['precision@5']['std']:.4f} "
            f"(mejor={s['precision@5']['best']:.4f}, peor={s['precision@5']['worst']:.4f}) | "
            f"R@5={s['recall@5']['mean']:.4f}±{s['recall@5']['std']:.4f} | "
            f"NDCG@5={s['ndcg@5']['mean']:.4f}±{s['ndcg@5']['std']:.4f} "
            f"(mejor={s['ndcg@5']['best']:.4f}, peor={s['ndcg@5']['worst']:.4f}) | "
            f"Cov@5={s['coverage@5']['mean']:.4f}±{s['coverage@5']['std']:.4f}"
        )
    print(f"[OK] Resultados 30 semillas: {eval30_csv_path} y {eval30_json_path}")
    print(
        f"[OK] Mejor modelo guardado en: {config['paths']['two_tower_model_file']} | "
        f"Historial: {config['paths']['two_tower_history_file']} | "
        f"Embeddings: {config['paths']['item_embeddings_file']}"
    )
    return payload


def run_train(
    config: Dict[str, Any],
    mode: str = "demo",
    arch: str = "all",
) -> Dict[str, Any]:
    """Punto de entrada unificado para entrenamiento de M3 en modos demo, hpo, single y eval30."""
    if mode not in ("demo", "hpo", "single", "eval30"):
        raise ValueError(f"Modo inválido '{mode}'. Opciones: demo, hpo, single, eval30.")
    _configure_torch_threads(config)
    archs = _resolve_archs(arch)
    ctx = prepare_recsys_context(config)

    print(
        f"[m3] modo={mode} archs={archs} | train={len(ctx.train_pos_u):,} pos "
        f"({ctx.num_users} usuarios x {ctx.num_items} destinos) | "
        f"val={len(ctx.val_eval_users)} | test={len(ctx.test_eval_users)} "
        f"(train=1: {len(ctx.test_low_users)}, train>=2: {len(ctx.test_high_users)}) | "
        f"cold={len(ctx.cold_eval_users)} | hilos_torch={torch.get_num_threads()}"
    )

    runners = {
        "demo": _run_demo,
        "hpo": _run_hpo,
        "single": _run_single,
        "eval30": _run_eval30,
    }
    return runners[mode](config, archs, ctx)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Entrenamiento reproducible del Módulo 3 (MF y Two-Tower)."
    )
    parser.add_argument("--mode", choices=["demo", "hpo", "single", "eval30"], default="demo")
    parser.add_argument("--arch", choices=["mf", "two_tower", "all"], default="all")
    add_config_override_args(parser)
    args = parser.parse_args(argv)

    config = load_module_config("m3", overrides=args.override, seed_override=args.seed)
    set_seed(
        config["reproducibility"]["seed"],
        config["reproducibility"].get("deterministic_torch", True),
    )
    run_train(config=config, mode=args.mode, arch=args.arch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
