"""Contexto de datos offline y arquitectura neuronal Two-Tower para el Módulo 3 (PyTorch, CPU).

Responsabilidad:
    1. ``prepare_recsys_context``: carga únicamente artefactos procesados desde ``data/processed/m3/``
       y construye tensores de atributos de usuario/destino, máscara de usuarios vistos en ``train``,
       matriz booleana de ítems vistos en ``train`` y conjuntos de verdad-terreno para ``val``,
       ``test`` (desglosado en usuarios con ``1`` vs ``>= 2`` interacciones en ``train``) y
       ``cold_start_test``.
    2. ``TwoTowerModel``:
         - **Torre de Usuario**: ``Embedding(UserID)`` + variables de contenido del usuario
           (``Preferences`` multi-hot, ``TravelGroup`` one-hot, ``Gender`` one-hot,
           ``NumberOfAdults`` y ``NumberOfChildren`` normalizados) -> MLP (Linear + ReLU +
           Dropout + Linear) -> $\mathbf{e}_u \in \mathbb{R}^d$.
           Incluye ``user_id_dropout`` durante entrenamiento (anulando el vector completo de
           ``Embedding(UserID)``) y anulación determinista para usuarios nuevos / cold-start.
         - **Torre de Destino**: ``Embedding(DestinationID)`` + variables de contenido del destino
           (``Type`` one-hot, ``State`` one-hot, ``BestTimeToVisit`` one-hot, ``PopularityNorm``)
           -> MLP (Linear + ReLU + Dropout + Linear) -> $\mathbf{e}_i \in \mathbb{R}^d$.
         - **Salida**: producto punto $\hat{y}_{u,i} = \mathbf{e}_u^\top \mathbf{e}_i$ compatible
           con ``BCEWithLogitsLoss``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.utils.config import resolve_path


@dataclass
class RecSysDataContext:
    """Estructura inmutable en memoria con todos los tensores e índices de M3 (100% offline)."""

    users_df: pd.DataFrame
    destinations_df: pd.DataFrame
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    cold_start_df: pd.DataFrame

    num_users: int
    num_items: int
    user_content_cols: List[str]
    item_content_cols: List[str]

    user_features: torch.Tensor  # [num_users, n_user_features] float32
    item_features: torch.Tensor  # [num_items, n_item_features] float32
    known_user_mask: torch.Tensor  # [num_users] bool (True si aparece en train)

    train_user_counts: np.ndarray  # [num_users] int32
    train_item_counts: np.ndarray  # [num_items] int32
    train_seen_matrix: np.ndarray  # [num_users, num_items] bool
    seen_train_items: Dict[int, Set[int]]

    train_pos_u: np.ndarray  # [N_train] int64
    train_pos_i: np.ndarray  # [N_train] int64
    val_pos_u: np.ndarray  # [N_val] int64
    val_pos_i: np.ndarray  # [N_val] int64

    val_ground_truth: Dict[int, Set[int]]
    val_eval_users: np.ndarray

    test_ground_truth: Dict[int, Set[int]]
    test_eval_users: np.ndarray
    test_low_users: np.ndarray  # Usuarios en test con exactamente 1 interacción en train
    test_high_users: np.ndarray  # Usuarios en test con >= 2 interacciones en train

    cold_ground_truth: Dict[int, Set[int]]
    cold_eval_users: np.ndarray


def _build_ground_truth_map(df_split: pd.DataFrame) -> Tuple[Dict[int, Set[int]], np.ndarray]:
    gt: Dict[int, Set[int]] = {}
    for u_idx, i_idx in zip(
        df_split["user_idx"].to_numpy(dtype=np.int64),
        df_split["item_idx"].to_numpy(dtype=np.int64),
    ):
        gt.setdefault(int(u_idx), set()).add(int(i_idx))
    eval_users = np.array(sorted(gt.keys()), dtype=np.int64)
    return gt, eval_users


def prepare_recsys_context(config: Mapping[str, Any]) -> RecSysDataContext:
    """Carga los artefactos procesados de ``data/processed/m3/`` y prepara tensores de evaluación."""
    paths_cfg = config["paths"]
    data_cfg = config["data"]
    eval_cfg = config["evaluation"]

    required_keys = (
        "users_processed_file",
        "destinations_processed_file",
        "train_file",
        "val_file",
        "test_file",
        "cold_start_test_file",
    )
    resolved: Dict[str, Path] = {}
    for key in required_keys:
        p = resolve_path(paths_cfg[key])
        if not p.exists():
            raise FileNotFoundError(
                f"No existe el archivo procesado requerido: {p}. "
                "Ejecuta primero: python run.py preprocess --module m3"
            )
        resolved[key] = p

    users_df = (
        pd.read_parquet(resolved["users_processed_file"])
        .sort_values("user_idx", kind="mergesort")
        .reset_index(drop=True)
    )
    destinations_df = (
        pd.read_parquet(resolved["destinations_processed_file"])
        .sort_values("item_idx", kind="mergesort")
        .reset_index(drop=True)
    )
    train_df = pd.read_parquet(resolved["train_file"])
    val_df = pd.read_parquet(resolved["val_file"])
    test_df = pd.read_parquet(resolved["test_file"])
    cold_start_df = pd.read_parquet(resolved["cold_start_test_file"])

    num_users = int(len(users_df))
    num_items = int(len(destinations_df))
    assert np.array_equal(users_df["user_idx"].to_numpy(), np.arange(num_users)), (
        "user_idx debe ser contiguo 0..num_users-1."
    )
    assert np.array_equal(destinations_df["item_idx"].to_numpy(), np.arange(num_items)), (
        "item_idx debe ser contiguo 0..num_items-1."
    )

    user_content_cols = [str(c) for c in data_cfg["user_content_columns"]]
    item_content_cols = [str(c) for c in data_cfg["item_content_columns"]]

    user_feat_np = users_df[user_content_cols].to_numpy(dtype=np.float32, copy=True)
    item_feat_np = destinations_df[item_content_cols].to_numpy(dtype=np.float32, copy=True)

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
    cold_gt, cold_eval_users = _build_ground_truth_map(cold_start_df)

    low_max = int(eval_cfg.get("low_train_interactions_max", 1))
    test_low_users = np.array(
        [u for u in test_eval_users if int(train_user_counts[u]) == low_max], dtype=np.int64
    )
    test_high_users = np.array(
        [u for u in test_eval_users if int(train_user_counts[u]) > low_max], dtype=np.int64
    )
    assert len(test_low_users) + len(test_high_users) == len(test_eval_users), (
        "Los estratos de actividad en train deben particionar exactamente a los usuarios de test."
    )

    return RecSysDataContext(
        users_df=users_df,
        destinations_df=destinations_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        cold_start_df=cold_start_df,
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


def count_trainable_parameters(model: nn.Module) -> int:
    """Retorna el conteo exacto de parámetros entrenables del modelo."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class TwoTowerModel(nn.Module):
    """Arquitectura neuronal Two-Tower con soporte explícito de Cold-Start vía user_id_dropout."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        n_user_features: int,
        n_item_features: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.20,
        user_id_dropout: float = 0.20,
        init_std: float = 0.05,
        known_user_mask: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.n_user_features = int(n_user_features)
        self.n_item_features = int(n_item_features)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.user_id_dropout = float(user_id_dropout)

        self.user_embedding = nn.Embedding(self.num_users, self.embedding_dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(self.embedding_dim + self.n_user_features, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.embedding_dim),
        )

        self.item_embedding = nn.Embedding(self.num_items, self.embedding_dim)
        self.item_mlp = nn.Sequential(
            nn.Linear(self.embedding_dim + self.n_item_features, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.embedding_dim),
        )

        if known_user_mask is None:
            mask_buf = torch.ones(self.num_users, dtype=torch.bool)
        else:
            mask_buf = known_user_mask.detach().clone().to(dtype=torch.bool)
        self.register_buffer("known_user_mask", mask_buf)

        self._reset_parameters(float(init_std))

    def _reset_parameters(self, init_std: float) -> None:
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=init_std)
        for module in (self.user_mlp, self.item_mlp):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def encode_users(
        self,
        user_features: torch.Tensor,
        user_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Codifica usuarios en $\mathbf{e}_u \in \mathbb{R}^d$.

        - Si ``user_idx is None`` (usuario nuevo fuera de catálogo) o ``~known_user_mask[user_idx]``
          (usuario sin historial en ``train``), el embedding de ``UserID`` se fija exactamente en 0.
        - En ``self.training``, anula aleatoriamente el vector de ``UserID`` con probabilidad
          ``self.user_id_dropout`` para forzar el aprendizaje sobre las variables de contenido.
        """
        batch_size = user_features.size(0)
        if user_idx is None:
            u_emb = torch.zeros(
                (batch_size, self.embedding_dim),
                dtype=user_features.dtype,
                device=user_features.device,
            )
        else:
            u_emb = self.user_embedding(user_idx)
            known = self.known_user_mask[user_idx].unsqueeze(-1).to(dtype=u_emb.dtype)
            u_emb = u_emb * known
            if self.training and self.user_id_dropout > 0.0:
                keep_mask = (
                    torch.rand((batch_size, 1), device=u_emb.device) >= self.user_id_dropout
                ).to(dtype=u_emb.dtype)
                u_emb = u_emb * keep_mask

        x_u = torch.cat([u_emb, user_features], dim=-1)
        return self.user_mlp(x_u)

    def encode_items(
        self,
        item_features: torch.Tensor,
        item_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Codifica destinos en $\mathbf{e}_i \in \mathbb{R}^d$."""
        i_emb = self.item_embedding(item_idx)
        x_i = torch.cat([i_emb, item_features], dim=-1)
        return self.item_mlp(x_i)

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
    ) -> torch.Tensor:
        """Calcula el logit por producto punto $\mathbf{e}_u^\top \mathbf{e}_i$ para pares ``(u, i)``."""
        e_u = self.encode_users(user_features=user_features, user_idx=user_idx)
        e_i = self.encode_items(item_features=item_features, item_idx=item_idx)
        return torch.sum(e_u * e_i, dim=-1)

    @torch.no_grad()
    def score_all_items(
        self,
        all_user_features: torch.Tensor,
        all_item_features: torch.Tensor,
    ) -> np.ndarray:
        """Calcula la matriz completa de puntajes ``[num_users, num_items]`` en modo evaluación."""
        was_training = self.training
        self.eval()
        try:
            u_ids = torch.arange(self.num_users, dtype=torch.long, device=all_user_features.device)
            i_ids = torch.arange(self.num_items, dtype=torch.long, device=all_item_features.device)
            e_u = self.encode_users(user_features=all_user_features, user_idx=u_ids)
            e_i = self.encode_items(item_features=all_item_features, item_idx=i_ids)
            scores = torch.matmul(e_u, e_i.t())
            return scores.detach().cpu().numpy().astype(np.float64)
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def compute_all_item_embeddings(self, all_item_features: torch.Tensor) -> np.ndarray:
        """Extrae los embeddings finales ``[num_items, embedding_dim]`` de los 1,000 destinos."""
        was_training = self.training
        self.eval()
        try:
            i_ids = torch.arange(self.num_items, dtype=torch.long, device=all_item_features.device)
            e_i = self.encode_items(item_features=all_item_features, item_idx=i_ids)
            return e_i.detach().cpu().numpy().astype(np.float32)
        finally:
            if was_training:
                self.train()


def build_two_tower_model(
    hparams: Mapping[str, Any],
    ctx: RecSysDataContext,
    init_std: float = 0.05,
) -> TwoTowerModel:
    """Instancia ``TwoTowerModel`` a partir de un diccionario de hiperparámetros y el contexto."""
    return TwoTowerModel(
        num_users=ctx.num_users,
        num_items=ctx.num_items,
        n_user_features=len(ctx.user_content_cols),
        n_item_features=len(ctx.item_content_cols),
        embedding_dim=int(hparams["embedding_dim"]),
        hidden_dim=int(hparams["hidden_dim"]),
        dropout=float(hparams["dropout"]),
        user_id_dropout=float(hparams["user_id_dropout"]),
        init_std=float(init_std),
        known_user_mask=ctx.known_user_mask,
    )


def save_two_tower_checkpoint(
    path: str | Path,
    model: TwoTowerModel,
    hparams: Mapping[str, Any],
    ctx: RecSysDataContext,
    meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Persiste el checkpoint completo de Two-Tower en disco (100% autocontenido para inferencia)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "two_tower",
        "num_users": model.num_users,
        "num_items": model.num_items,
        "n_user_features": model.n_user_features,
        "n_item_features": model.n_item_features,
        "user_content_cols": list(ctx.user_content_cols),
        "item_content_cols": list(ctx.item_content_cols),
        "hparams": dict(hparams),
        "n_parameters": count_trainable_parameters(model),
        "meta": dict(meta or {}),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, out_path)
    return out_path


def load_two_tower_checkpoint(path: str | Path) -> Tuple[TwoTowerModel, Dict[str, Any]]:
    """Carga un checkpoint de ``TwoTowerModel`` desde disco en modo evaluación."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint Two-Tower: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt["hparams"]
    model = TwoTowerModel(
        num_users=int(ckpt["num_users"]),
        num_items=int(ckpt["num_items"]),
        n_user_features=int(ckpt["n_user_features"]),
        n_item_features=int(ckpt["n_item_features"]),
        embedding_dim=int(hp["embedding_dim"]),
        hidden_dim=int(hp["hidden_dim"]),
        dropout=float(hp["dropout"]),
        user_id_dropout=float(hp["user_id_dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
