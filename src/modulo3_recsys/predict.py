"""Contrato de inferencia pura offline para el Módulo 3 (consumido por Streamlit y tests).

Responsabilidad (AGENTS.md — Reglas 4 y 5):
    - Cargar exclusivamente artefactos preentrenados desde ``models/m3/``
      (``two_tower_best.pt``, ``mf_best.pt``, ``popularity_baseline.json``,
      ``item_embeddings.npy``) y tablas procesadas desde ``data/processed/m3/``.
    - **Cero reentrenamiento y cero acceso a Internet** durante la importación o llamada.
    - Exponer funciones limpias y deterministas:
        * ``recommend_for_existing_user(user_id, k=5, model_name="two_tower")``
        * ``recommend_for_new_user(preferences, gender, num_adults, num_children, k=5)``
        * ``load_artifacts`` y ``load_precomputed_reports`` para caché en Streamlit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.baselines import PopularityBaseline, load_mf_checkpoint
from src.modulo3_recsys.models import load_two_tower_checkpoint, prepare_recsys_context
from src.utils.config import load_module_config, resolve_path


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def infer_travel_group(num_adults: int, num_children: int) -> str:
    """Infiere el grupo de viaje (``Familia``, ``Solo``, ``Pareja``) con la misma regla del preprocesamiento."""
    adults = int(num_adults)
    children = int(num_children)
    if adults < 1:
        raise ValueError(f"num_adults debe ser >= 1; recibido={adults}")
    if children < 0:
        raise ValueError(f"num_children debe ser >= 0; recibido={children}")
    if children > 0:
        return "Familia"
    if adults == 1:
        return "Solo"
    return "Pareja"


def normalize_preferences_list(
    preferences: Sequence[str],
    config: Mapping[str, Any],
) -> Set[str]:
    """Normaliza una lista de preferencias de usuario a categorías canónicas del catálogo."""
    raw_aliases = config["data"]["preference_token_aliases"]
    alias_ci = {str(k).strip().lower(): str(v) for k, v in raw_aliases.items()}
    valid_cats = {str(c) for c in config["data"]["destination_categories"]}

    normalized: Set[str] = set()
    for token in preferences:
        for sub in str(token).split(","):
            clean = sub.strip().lower()
            if not clean:
                continue
            if clean not in alias_ci:
                raise ValueError(
                    f"Preferencia desconocida '{sub.strip()}'. "
                    f"Categorías válidas: {sorted(valid_cats)}"
                )
            normalized.add(alias_ci[clean])
    return normalized


def build_new_user_feature_vector(
    preferences: Sequence[str],
    gender: str,
    num_adults: int,
    num_children: int,
    config: Mapping[str, Any],
    max_adults: float = 2.0,
    max_children: float = 2.0,
) -> np.ndarray:
    """Construye el vector ``float32`` de variables de contenido de usuario en el orden exacto de entrenamiento."""
    pref_set = normalize_preferences_list(preferences, config=config)
    travel_group = infer_travel_group(num_adults=num_adults, num_children=num_children)

    gender_clean = str(gender).strip().lower()
    if gender_clean in ("female", "femenino", "f"):
        is_female, is_male = 1.0, 0.0
    elif gender_clean in ("male", "masculino", "m"):
        is_female, is_male = 0.0, 1.0
    else:
        raise ValueError(f"Género inválido '{gender}'. Usa 'Female' o 'Male'.")

    adults_norm = float(num_adults) / max(1.0, float(max_adults))
    children_norm = float(num_children) / max(1.0, float(max_children))

    feature_lookup: Dict[str, float] = {
        "pref_adventure": 1.0 if "Adventure" in pref_set else 0.0,
        "pref_beach": 1.0 if "Beach" in pref_set else 0.0,
        "pref_city": 1.0 if "City" in pref_set else 0.0,
        "pref_historical": 1.0 if "Historical" in pref_set else 0.0,
        "pref_nature": 1.0 if "Nature" in pref_set else 0.0,
        "travel_group_familia": 1.0 if travel_group == "Familia" else 0.0,
        "travel_group_pareja": 1.0 if travel_group == "Pareja" else 0.0,
        "travel_group_solo": 1.0 if travel_group == "Solo" else 0.0,
        "gender_female": is_female,
        "gender_male": is_male,
        "adults_norm": adults_norm,
        "children_norm": children_norm,
    }

    ordered_cols = [str(c) for c in config["data"]["user_content_columns"]]
    vec = np.array([feature_lookup[col] for col in ordered_cols], dtype=np.float32)
    return vec


def load_artifacts(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Carga modelos entrenados de ``models/m3/`` y datos procesados de ``data/processed/m3/``."""
    cfg = config if config is not None else load_module_config("m3")
    paths_cfg = cfg["paths"]

    ctx = prepare_recsys_context(cfg)
    inter_all_path = resolve_path(paths_cfg["interactions_all_file"])
    interactions_all_df = pd.read_parquet(inter_all_path)

    pop_path = resolve_path(paths_cfg["popularity_model_file"])
    mf_path = resolve_path(paths_cfg["mf_model_file"])
    tt_path = resolve_path(paths_cfg["two_tower_model_file"])
    emb_path = resolve_path(paths_cfg["item_embeddings_file"])

    pop_model = PopularityBaseline.load(pop_path)
    mf_model, mf_ckpt = load_mf_checkpoint(mf_path)
    tt_model, tt_ckpt = load_two_tower_checkpoint(tt_path)

    if emb_path.exists():
        item_embeddings = np.load(emb_path).astype(np.float32)
    else:
        item_embeddings = tt_model.compute_all_item_embeddings(ctx.item_features)

    user_id_to_idx = {
        int(uid): int(idx)
        for uid, idx in zip(
            ctx.users_df["UserID"].to_numpy(dtype=np.int64),
            ctx.users_df["user_idx"].to_numpy(dtype=np.int64),
        )
    }

    max_adults = float(max(1, int(ctx.users_df["NumberOfAdults"].max())))
    max_children = float(max(1, int(ctx.users_df["NumberOfChildren"].max())))

    return {
        "config": cfg,
        "ctx": ctx,
        "interactions_all_df": interactions_all_df,
        "models": {
            "popularity": pop_model,
            "mf": mf_model,
            "two_tower": tt_model,
        },
        "checkpoints": {
            "mf": mf_ckpt,
            "two_tower": tt_ckpt,
        },
        "item_embeddings": item_embeddings,
        "item_embeddings_tensor": torch.from_numpy(item_embeddings),
        "user_id_to_idx": user_id_to_idx,
        "max_adults": max_adults,
        "max_children": max_children,
    }


def load_precomputed_reports(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Carga los JSONs precalculados (EDA, HPO, eval30, métricas, ablación y negocio) para UI."""
    cfg = config if config is not None else load_module_config("m3")
    paths_cfg = cfg["paths"]

    report_keys = {
        "preprocess": "preprocess_summary_file",
        "eda": "eda_summary_file",
        "hpo": "hpo_results_file",
        "eval30": "eval30_json",
        "metrics": "metrics_file",
        "ablation": "ablation_unification_json",
        "macro": "macro_eval_json",
        "business": "business_summary_file",
    }
    loaded: Dict[str, Any] = {}
    for alias, cfg_key in report_keys.items():
        if cfg_key in paths_cfg:
            f_path = resolve_path(paths_cfg[cfg_key])
            loaded[alias] = (
                json.loads(f_path.read_text(encoding="utf-8")) if f_path.exists() else None
            )
    return loaded


def _normalize_model_name(model_name: str) -> str:
    clean = str(model_name).strip().lower().replace("-", "_")
    aliases = {
        "two_tower": "two_tower",
        "two_towers": "two_tower",
        "twotower": "two_tower",
        "mf": "mf",
        "matrix_factorization": "mf",
        "popularity": "popularity",
        "popularidad": "popularity",
    }
    if clean not in aliases:
        raise ValueError(
            f"model_name desconocido '{model_name}'. Opciones: 'two_tower', 'mf', 'popularity'."
        )
    return aliases[clean]


@torch.no_grad()
def recommend_for_existing_user(
    user_id: int,
    k: int = 5,
    model_name: str = "two_tower",
    config: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Genera el Top-$K$ de destinos para un ``UserID`` existente enmascarando lo visto en ``train``."""
    art = artifacts if artifacts is not None else load_artifacts(config=config)
    cfg = config if config is not None else art["config"]
    ctx = art["ctx"]

    uid = int(user_id)
    if uid not in art["user_id_to_idx"]:
        valid_min = int(ctx.users_df["UserID"].min())
        valid_max = int(ctx.users_df["UserID"].max())
        raise ValueError(f"UserID={uid} no existe en el catálogo ({valid_min}..{valid_max}).")

    u_idx = int(art["user_id_to_idx"][uid])
    seen_mask = ctx.train_seen_matrix[u_idx]
    available_items = int((~seen_mask).sum())
    k_int = int(k)
    if k_int < 1 or k_int > available_items:
        raise ValueError(f"k debe estar entre 1 y {available_items}; recibido={k_int}.")

    canonical_model = _normalize_model_name(model_name)
    if canonical_model == "two_tower":
        tt_model = art["models"]["two_tower"]
        u_tensor = torch.tensor([u_idx], dtype=torch.long)
        e_u = tt_model.encode_users(ctx.user_features[u_tensor], user_idx=u_tensor)
        raw_scores = torch.matmul(e_u, art["item_embeddings_tensor"].t()).squeeze(0).numpy().astype(np.float64)
        pred_probs = _sigmoid_np(raw_scores)
    elif canonical_model == "mf":
        mf_model = art["models"]["mf"]
        raw_scores = mf_model.score_all_items()[u_idx].astype(np.float64)
        pred_probs = _sigmoid_np(raw_scores)
    else:
        pop_model: PopularityBaseline = art["models"]["popularity"]
        raw_scores = pop_model.item_scores.astype(np.float64, copy=True)
        max_sc = max(1e-8, float(np.max(raw_scores)))
        pred_probs = np.clip(raw_scores / max_sc, 0.0, 1.0)

    masked_scores = raw_scores.copy()
    masked_scores[seen_mask] = -np.inf

    top_item_indices = np.argsort(-masked_scores, kind="mergesort")[:k_int]

    user_row = ctx.users_df.iloc[u_idx]
    user_prefs_set = normalize_preferences_list([str(user_row["Preferences"])], config=cfg)

    profile: Dict[str, Any] = {
        "UserID": int(user_row["UserID"]),
        "user_idx": u_idx,
        "Name": str(user_row["Name"]),
        "Email": str(user_row["Email"]),
        "Gender": str(user_row["Gender"]),
        "NumberOfAdults": int(user_row["NumberOfAdults"]),
        "NumberOfChildren": int(user_row["NumberOfChildren"]),
        "TravelGroup": str(user_row["TravelGroup"]),
        "HasChildren": bool(user_row["HasChildren"]),
        "Preferences": str(user_row["Preferences"]),
        "ParsedPreferences": sorted(user_prefs_set),
        "user_split_role": str(user_row["user_split_role"]),
        "train_interactions_count": int(ctx.train_user_counts[u_idx]),
    }

    # Historial observado del usuario (cruzado con catálogo de destinos)
    inter_all: pd.DataFrame = art["interactions_all_df"]
    user_hist_raw = inter_all[inter_all["user_idx"] == u_idx].copy()
    if not user_hist_raw.empty:
        dest_meta = ctx.destinations_df[
            ["item_idx", "Name", "State", "Type", "BestTimeToVisit", "Popularity"]
        ]
        history_df = (
            user_hist_raw.merge(dest_meta, on="item_idx", how="left")
            .sort_values(["split", "DestinationID"], kind="mergesort")
            .reset_index(drop=True)
        )
        keep_hist_cols = [
            "DestinationID",
            "Name",
            "State",
            "Type",
            "BestTimeToVisit",
            "Popularity",
            "Rating",
            "VisitDate",
            "Source",
            "split",
        ]
        history_df = history_df[keep_hist_cols]
    else:
        history_df = pd.DataFrame(
            columns=[
                "DestinationID",
                "Name",
                "State",
                "Type",
                "BestTimeToVisit",
                "Popularity",
                "Rating",
                "VisitDate",
                "Source",
                "split",
            ]
        )

    rec_rows: List[Dict[str, Any]] = []
    for rank_pos, item_idx in enumerate(top_item_indices, start=1):
        d_row = ctx.destinations_df.iloc[int(item_idx)]
        d_type = str(d_row["Type"])
        rec_rows.append(
            {
                "Rank": int(rank_pos),
                "DestinationID": int(d_row["DestinationID"]),
                "Name": str(d_row["Name"]),
                "State": str(d_row["State"]),
                "Type": d_type,
                "BestTimeToVisit": str(d_row["BestTimeToVisit"]),
                "Popularity": round(float(d_row["Popularity"]), 4),
                "Score": round(float(raw_scores[item_idx]), 6),
                "PredictedProb": round(float(pred_probs[item_idx]), 6),
                "MatchesPreference": bool(d_type in user_prefs_set),
            }
        )
    recommendations_df = pd.DataFrame(rec_rows)

    return {
        "model_name": canonical_model,
        "k": k_int,
        "profile": profile,
        "history_df": history_df,
        "recommendations_df": recommendations_df,
    }


@torch.no_grad()
def recommend_for_new_user(
    preferences: List[str],
    gender: str,
    num_adults: int,
    num_children: int,
    k: int = 5,
    config: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Recomienda Top-$K$ destinos para un usuario nuevo (Cold-Start: ``UserID`` embedding = 0)."""
    art = artifacts if artifacts is not None else load_artifacts(config=config)
    cfg = config if config is not None else art["config"]
    ctx = art["ctx"]

    k_int = int(k)
    if k_int < 1 or k_int > ctx.num_items:
        raise ValueError(f"k debe estar entre 1 y {ctx.num_items}; recibido={k_int}.")

    feat_vec = build_new_user_feature_vector(
        preferences=preferences,
        gender=gender,
        num_adults=num_adults,
        num_children=num_children,
        config=cfg,
        max_adults=float(art["max_adults"]),
        max_children=float(art["max_children"]),
    )
    user_tensor = torch.from_numpy(feat_vec).unsqueeze(0)  # [1, n_user_features]

    tt_model = art["models"]["two_tower"]
    # user_idx=None fija exactamente en cero el vector Embedding(UserID) en la Torre de Usuario
    e_u = tt_model.encode_users(user_features=user_tensor, user_idx=None)
    raw_scores = (
        torch.matmul(e_u, art["item_embeddings_tensor"].t()).squeeze(0).numpy().astype(np.float64)
    )
    pred_probs = _sigmoid_np(raw_scores)

    top_item_indices = np.argsort(-raw_scores, kind="mergesort")[:k_int]
    pref_set = normalize_preferences_list(preferences, config=cfg)
    travel_group = infer_travel_group(num_adults=num_adults, num_children=num_children)

    rows: List[Dict[str, Any]] = []
    for rank_pos, item_idx in enumerate(top_item_indices, start=1):
        d_row = ctx.destinations_df.iloc[int(item_idx)]
        d_type = str(d_row["Type"])
        rows.append(
            {
                "Rank": int(rank_pos),
                "DestinationID": int(d_row["DestinationID"]),
                "Name": str(d_row["Name"]),
                "State": str(d_row["State"]),
                "Type": d_type,
                "BestTimeToVisit": str(d_row["BestTimeToVisit"]),
                "Popularity": round(float(d_row["Popularity"]), 4),
                "Score": round(float(raw_scores[item_idx]), 6),
                "PredictedProb": round(float(pred_probs[item_idx]), 6),
                "MatchesPreference": bool(d_type in pref_set),
                "InferredTravelGroup": travel_group,
            }
        )
    return pd.DataFrame(rows)


def recommend_destinations(
    user_id: Any,
    top_k: Optional[int] = None,
    config: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
    model_name: str = "two_tower",
) -> List[Dict[str, Any]]:
    """Alias compatible que devuelve la lista de diccionarios Top-K para un usuario existente."""
    art = artifacts if artifacts is not None else load_artifacts(config=config)
    cfg = config if config is not None else art["config"]
    k_val = int(top_k) if top_k is not None else int(cfg["recommendation"]["default_k"])
    res = recommend_for_existing_user(
        user_id=int(user_id),
        k=k_val,
        model_name=model_name,
        config=cfg,
        artifacts=art,
    )
    return res["recommendations_df"].to_dict(orient="records")
