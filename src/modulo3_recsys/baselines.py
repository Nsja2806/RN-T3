"""Modelos de referencia (Baselines) para el Módulo 3: Popularidad y Factorización de Matrices.

Responsabilidad (100% offline sobre ``data/processed/m3/``):
    1. **Baseline 1 — Popularidad (``PopularityBaseline``)**:
         - Ordena los 1,000 destinos por frecuencia de interacción observada en ``train``,
           desempatando lexicográficamente con la columna ``Popularity`` del catálogo.
         - 0 parámetros entrenables; persiste en ``models/m3/popularity_baseline.json``.
    2. **Baseline 2 — Factorización de Matrices (``MatrixFactorization`` en PyTorch)**:
         - $\hat{y}_{u,i} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$ entrenada con
           ``BCEWithLogitsLoss`` y muestreo de negativos usando únicamente pares
           ``(UserID, DestinationID)`` (sin variables de contenido).
         - Para usuarios sin historial en ``train`` (cold-start), anula $b_u = 0$ y
           $\mathbf{p}_u = \mathbf{0}$ (cayendo limpiamente a $\mu + b_i$).
         - Reporta conteo exacto de parámetros entrenables y persiste en ``models/m3/mf_best.pt``.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from src.modulo3_recsys.models import RecSysDataContext, count_trainable_parameters


class PopularityBaseline:
    """Ranking no personalizado por frecuencia en ``train`` con desempate por ``Popularity``."""

    def __init__(
        self,
        item_scores: np.ndarray,
        train_counts: np.ndarray,
        catalog_popularity: np.ndarray,
        tiebreak_scale: float = 0.01,
    ) -> None:
        self.item_scores = np.asarray(item_scores, dtype=np.float64)
        self.train_counts = np.asarray(train_counts, dtype=np.int32)
        self.catalog_popularity = np.asarray(catalog_popularity, dtype=np.float64)
        self.tiebreak_scale = float(tiebreak_scale)
        self.n_parameters: int = 0

    @classmethod
    def fit(
        cls,
        ctx: RecSysDataContext,
        tiebreak_scale: float = 0.01,
    ) -> "PopularityBaseline":
        """Ajusta el puntaje de popularidad estrictamente sobre ``train`` + desempate de catálogo."""
        scale = float(tiebreak_scale)
        if not (0.0 < scale < 1.0):
            raise ValueError(
                f"tiebreak_scale debe estar en (0, 1) para garantizar orden lexicográfico; recibido={scale}"
            )
        train_counts = ctx.train_item_counts.astype(np.int32, copy=True)
        pop_raw = ctx.destinations_df["Popularity"].to_numpy(dtype=np.float64, copy=True)
        pop_minmax = ctx.destinations_df["PopularityMinMax"].to_numpy(dtype=np.float64, copy=True)
        scores = train_counts.astype(np.float64) + scale * pop_minmax
        return cls(
            item_scores=scores,
            train_counts=train_counts,
            catalog_popularity=pop_raw,
            tiebreak_scale=scale,
        )

    def score_all_items(self, num_users: int) -> np.ndarray:
        """Devuelve la matriz ``[num_users, num_items]`` replicando el vector global de puntajes."""
        return np.broadcast_to(
            self.item_scores.reshape(1, -1), (int(num_users), len(self.item_scores))
        ).copy()

    def save(self, path: str | Path, destinations_df: Optional[Any] = None) -> Path:
        """Guarda el artefacto determinista en ``models/m3/popularity_baseline.json``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        order = np.argsort(-self.item_scores, kind="mergesort")

        top_preview: List[Dict[str, Any]] = []
        for rank_idx, i_idx in enumerate(order[:20], start=1):
            entry: Dict[str, Any] = {
                "rank": int(rank_idx),
                "item_idx": int(i_idx),
                "train_interactions": int(self.train_counts[i_idx]),
                "catalog_popularity": round(float(self.catalog_popularity[i_idx]), 6),
                "composite_score": round(float(self.item_scores[i_idx]), 6),
            }
            if destinations_df is not None:
                row = destinations_df.iloc[int(i_idx)]
                entry["DestinationID"] = int(row["DestinationID"])
                entry["Name"] = str(row["Name"])
                entry["Type"] = str(row["Type"])
            top_preview.append(entry)

        payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": "popularity_baseline",
            "n_parameters": 0,
            "num_items": int(len(self.item_scores)),
            "tiebreak_scale": self.tiebreak_scale,
            "top20_preview": top_preview,
            "item_scores": [round(float(x), 8) for x in self.item_scores.tolist()],
            "train_counts": [int(x) for x in self.train_counts.tolist()],
            "catalog_popularity": [round(float(x), 8) for x in self.catalog_popularity.tolist()],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "PopularityBaseline":
        """Carga ``models/m3/popularity_baseline.json`` sin reentrenar."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"No se encontró el artefacto de Popularidad: {in_path}")
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        return cls(
            item_scores=np.asarray(payload["item_scores"], dtype=np.float64),
            train_counts=np.asarray(payload["train_counts"], dtype=np.int32),
            catalog_popularity=np.asarray(payload["catalog_popularity"], dtype=np.float64),
            tiebreak_scale=float(payload.get("tiebreak_scale", 0.01)),
        )


class MatrixFactorization(nn.Module):
    """Factorización de Matrices clásica en PyTorch: $\hat{y}_{u,i} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 32,
        dropout: float = 0.10,
        init_std: float = 0.05,
        neg_ratio_prior: int = 4,
        known_user_mask: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        self.dropout = float(dropout)

        prior_bias = -math.log(float(max(1, int(neg_ratio_prior))))
        self.global_bias = nn.Parameter(torch.tensor([prior_bias], dtype=torch.float32))
        self.user_bias = nn.Embedding(self.num_users, 1)
        self.item_bias = nn.Embedding(self.num_items, 1)
        self.user_factors = nn.Embedding(self.num_users, self.embedding_dim)
        self.item_factors = nn.Embedding(self.num_items, self.embedding_dim)
        self.factor_dropout = nn.Dropout(self.dropout)

        if known_user_mask is None:
            mask_buf = torch.ones(self.num_users, dtype=torch.bool)
        else:
            mask_buf = known_user_mask.detach().clone().to(dtype=torch.bool)
        self.register_buffer("known_user_mask", mask_buf)

        self._reset_parameters(float(init_std))

    def _reset_parameters(self, init_std: float) -> None:
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        nn.init.normal_(self.user_factors.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.item_factors.weight, mean=0.0, std=init_std)

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        user_features: Optional[torch.Tensor] = None,
        item_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Calcula el logit $\mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$ usando solo IDs."""
        del user_features, item_features  # MF ignora deliberadamente todas las variables de contenido
        known = self.known_user_mask[user_idx].unsqueeze(-1).to(dtype=torch.float32)

        b_u = (self.user_bias(user_idx) * known).squeeze(-1)
        b_i = self.item_bias(item_idx).squeeze(-1)
        p_u = self.factor_dropout(self.user_factors(user_idx) * known)
        q_i = self.factor_dropout(self.item_factors(item_idx))

        dot = torch.sum(p_u * q_i, dim=-1)
        return self.global_bias + b_u + b_i + dot

    @torch.no_grad()
    def score_all_items(
        self,
        all_user_features: Optional[torch.Tensor] = None,
        all_item_features: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Calcula la matriz completa de puntajes ``[num_users, num_items]`` en modo evaluación."""
        del all_user_features, all_item_features
        was_training = self.training
        self.eval()
        try:
            known = self.known_user_mask.unsqueeze(-1).to(dtype=torch.float32)
            b_u = self.user_bias.weight * known  # [U, 1]
            b_i = self.item_bias.weight.t()  # [1, I]
            p_u = self.user_factors.weight * known  # [U, d]
            q_i = self.item_factors.weight  # [I, d]
            scores = self.global_bias + b_u + b_i + torch.matmul(p_u, q_i.t())
            return scores.detach().cpu().numpy().astype(np.float64)
        finally:
            if was_training:
                self.train()


def build_mf_model(
    hparams: Mapping[str, Any],
    ctx: RecSysDataContext,
    init_std: float = 0.05,
) -> MatrixFactorization:
    """Instancia ``MatrixFactorization`` a partir de ``hparams`` y el contexto de datos."""
    return MatrixFactorization(
        num_users=ctx.num_users,
        num_items=ctx.num_items,
        embedding_dim=int(hparams["embedding_dim"]),
        dropout=float(hparams.get("dropout", 0.0)),
        init_std=float(init_std),
        neg_ratio_prior=int(hparams.get("negative_sampling_ratio", 4)),
        known_user_mask=ctx.known_user_mask,
    )


def save_mf_checkpoint(
    path: str | Path,
    model: MatrixFactorization,
    hparams: Mapping[str, Any],
    meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Persiste el mejor modelo MF en ``models/m3/mf_best.pt``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "mf",
        "num_users": model.num_users,
        "num_items": model.num_items,
        "hparams": dict(hparams),
        "n_parameters": count_trainable_parameters(model),
        "meta": dict(meta or {}),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, out_path)
    return out_path


def load_mf_checkpoint(path: str | Path) -> Tuple[MatrixFactorization, Dict[str, Any]]:
    """Carga ``models/m3/mf_best.pt`` en modo evaluación sin reentrenar."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint MF: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt["hparams"]
    model = MatrixFactorization(
        num_users=int(ckpt["num_users"]),
        num_items=int(ckpt["num_items"]),
        embedding_dim=int(hp["embedding_dim"]),
        dropout=float(hp.get("dropout", 0.0)),
        neg_ratio_prior=int(hp.get("negative_sampling_ratio", 4)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
