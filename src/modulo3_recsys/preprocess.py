"""Preprocesamiento reproducible de interacciones usuario-destino para el Módulo 3 (RecSys).

Responsabilidad:
    1. Cargar los 4 CSVs crudos desde ``data/raw/m3/`` (`Expanded_Destinations.csv`,
       `Final_Updated_Expanded_Users.csv`, `Final_Updated_Expanded_UserHistory.csv`,
       `Final_Updated_Expanded_Reviews.csv`).
    2. Verificar con ``assert`` que ``UserHistory`` (999 filas) y ``Reviews`` (999 filas) tienen
       0 pares ``(UserID, DestinationID)`` duplicados internos y 0 pares solapados entre sí,
       uniéndolos en ``interactions`` (1,998 filas: ``UserID``, ``DestinationID``, ``Rating``,
       ``VisitDate``, ``Source``).
    3. Ingeniería de características libre de fuga:
         - ``users_processed``: ``TravelGroup`` (`Familia`, `Solo`, `Pareja`), ``HasChildren``,
           multi-hot de ``Preferences`` sobre las 5 categorías de destino y variables demográficas
           codificadas/escaladas.
         - ``destinations_processed``: normalización de ``Popularity`` y codificación de ``Type``,
           ``State``, ``BestTimeToVisit`` y ``BaseDestination`` (``DestinationID % 5``).
         - ``interactions``: ``InBestTime`` comparando el mes de ``VisitDate`` contra
           ``BestTimeToVisit`` para los registros de ``UserHistory``.
    4. Partición estratificada por usuario sin fuga de información:
         - 60 usuarios con exactamente 1 interacción -> ``cold_start_test`` (0 en ``train``).
         - Usuarios con ``>= 3`` interacciones -> 1 a ``test``, 1 a ``val``, resto a ``train``.
         - Usuarios con ``2`` interacciones -> 1 a ``train``, 1 a ``test``.
         - Resto de usuarios con ``1`` interacción -> ``train``.
    5. Exportar los 7 archivos Parquet en ``data/processed/m3/`` y el resumen auditable en
       ``reports/m3_preprocess_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.seed import set_seed


def _slugify(label: str) -> str:
    """Convierte etiquetas categóricas en nombres de columna snake_case limpios."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower())
    return cleaned.strip("_")


def parse_best_time_months(best_time_str: str, month_abbr_map: Mapping[str, int]) -> Set[int]:
    """Convierte un rango tipo ``'Nov-Feb'`` o ``'Apr-Jun'`` en el conjunto de meses ``1..12``.

    Soporta rangos dentro del mismo año calendario (``Apr-Jun`` -> ``{4, 5, 6}``) y rangos que
    cruzan fin de año (``Nov-Feb`` -> ``{11, 12, 1, 2}``).
    """
    raw = str(best_time_str).strip()
    parts = [p.strip()[:3].title() for p in raw.split("-") if p.strip()]
    if len(parts) == 1:
        if parts[0] not in month_abbr_map:
            raise ValueError(f"Mes desconocido en BestTimeToVisit: '{best_time_str}'")
        return {int(month_abbr_map[parts[0]])}
    if len(parts) != 2:
        raise ValueError(f"Formato inválido en BestTimeToVisit: '{best_time_str}'")

    start_abbr, end_abbr = parts
    if start_abbr not in month_abbr_map or end_abbr not in month_abbr_map:
        raise ValueError(f"Abreviatura de mes desconocida en BestTimeToVisit: '{best_time_str}'")

    start_m = int(month_abbr_map[start_abbr])
    end_m = int(month_abbr_map[end_abbr])
    if start_m <= end_m:
        return set(range(start_m, end_m + 1))
    return set(range(start_m, 13)) | set(range(1, end_m + 1))


def load_and_unify_interactions(
    history_path: Path,
    reviews_path: Path,
    data_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Carga ``UserHistory`` y ``Reviews``, audita 0 duplicados/solapamientos y los unifica."""
    if not history_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo crudo UserHistory: {history_path}")
    if not reviews_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo crudo Reviews: {reviews_path}")

    df_hist = pd.read_csv(history_path)
    df_rev = pd.read_csv(reviews_path)

    user_col = str(data_cfg["user_col"])
    item_col = str(data_cfg["item_col"])
    rating_col = str(data_cfg["rating_col"])
    hist_rating_col = str(data_cfg["history_rating_col"])
    visit_date_col = str(data_cfg["visit_date_col"])
    source_col = str(data_cfg["source_col"])

    expected_hist = int(data_cfg["expected_history_rows"])
    expected_rev = int(data_cfg["expected_reviews_rows"])
    expected_total = int(data_cfg["expected_total_interactions"])

    assert len(df_hist) == expected_hist, (
        f"UserHistory esperado={expected_hist} filas, obtenido={len(df_hist)}"
    )
    assert len(df_rev) == expected_rev, (
        f"Reviews esperado={expected_rev} filas, obtenido={len(df_rev)}"
    )

    hist_pairs = set(zip(df_hist[user_col].astype(int), df_hist[item_col].astype(int)))
    rev_pairs = set(zip(df_rev[user_col].astype(int), df_rev[item_col].astype(int)))

    assert len(hist_pairs) == len(df_hist), (
        f"UserHistory contiene pares (UserID, DestinationID) duplicados internos: "
        f"{len(df_hist) - len(hist_pairs)}"
    )
    assert len(rev_pairs) == len(df_rev), (
        f"Reviews contiene pares (UserID, DestinationID) duplicados internos: "
        f"{len(df_rev) - len(rev_pairs)}"
    )

    overlap_pairs = hist_pairs & rev_pairs
    assert len(overlap_pairs) == 0, (
        f"Se encontraron {len(overlap_pairs)} pares (UserID, DestinationID) solapados "
        f"entre UserHistory y Reviews."
    )

    hist_std = pd.DataFrame(
        {
            user_col: df_hist[user_col].astype("int32"),
            item_col: df_hist[item_col].astype("int32"),
            rating_col: pd.to_numeric(df_hist[hist_rating_col], errors="raise").astype("float32"),
            visit_date_col: df_hist[visit_date_col].astype("string"),
            source_col: pd.Series("UserHistory", index=df_hist.index, dtype="string"),
            "ReviewText": pd.Series(pd.NA, index=df_hist.index, dtype="string"),
        }
    )

    rev_std = pd.DataFrame(
        {
            user_col: df_rev[user_col].astype("int32"),
            item_col: df_rev[item_col].astype("int32"),
            rating_col: pd.to_numeric(df_rev[rating_col], errors="raise").astype("float32"),
            visit_date_col: pd.Series(pd.NA, index=df_rev.index, dtype="string"),
            source_col: pd.Series("Reviews", index=df_rev.index, dtype="string"),
            "ReviewText": df_rev["ReviewText"].astype("string"),
        }
    )

    interactions = pd.concat([hist_std, rev_std], ignore_index=True)
    # Orden determinista por (UserID, DestinationID, Source)
    interactions = interactions.sort_values(
        [user_col, item_col, source_col], kind="mergesort"
    ).reset_index(drop=True)

    assert len(interactions) == expected_total, (
        f"Total unificado esperado={expected_total}, obtenido={len(interactions)}"
    )
    assert len(interactions.drop_duplicates([user_col, item_col])) == expected_total, (
        "La tabla unificada interactions contiene pares (UserID, DestinationID) duplicados."
    )
    return interactions


def process_users(
    users_path: Path,
    data_cfg: Mapping[str, Any],
) -> Tuple[pd.DataFrame, List[str]]:
    """Construye ``users_processed`` con ``TravelGroup``, ``HasChildren``, multi-hot y demografía."""
    if not users_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo crudo Users: {users_path}")

    user_col = str(data_cfg["user_col"])
    expected_users = int(data_cfg["expected_users"])
    categories = sorted(str(c) for c in data_cfg["destination_categories"])
    pref_aliases = {str(k): str(v) for k, v in data_cfg["preference_token_aliases"].items()}

    df_users = pd.read_csv(users_path)
    assert len(df_users) == expected_users, (
        f"Users esperado={expected_users} filas, obtenido={len(df_users)}"
    )
    assert df_users[user_col].nunique() == expected_users, "Existen UserID duplicados en Users."

    out = df_users.sort_values(user_col, kind="mergesort").reset_index(drop=True).copy()
    out[user_col] = out[user_col].astype("int32")
    out["user_idx"] = np.arange(len(out), dtype=np.int32)

    adults = out["NumberOfAdults"].astype("int32")
    children = out["NumberOfChildren"].astype("int32")
    out["NumberOfAdults"] = adults.astype("int16")
    out["NumberOfChildren"] = children.astype("int16")
    out["PartySize"] = (adults + children).astype("int16")

    out["HasChildren"] = (children > 0).astype(bool)
    out["has_children_int"] = out["HasChildren"].astype("int8")

    # Regla exacta de negocio para TravelGroup
    travel_group = np.full(len(out), fill_value="", dtype=object)
    mask_family = children > 0
    mask_solo = (adults == 1) & (children == 0)
    mask_couple = (adults == 2) & (children == 0)
    travel_group[mask_family] = "Familia"
    travel_group[mask_solo] = "Solo"
    travel_group[mask_couple] = "Pareja"

    if (travel_group == "").any():
        unassigned = int((travel_group == "").sum())
        raise AssertionError(
            f"{unassigned} usuarios no cumplieron las reglas de TravelGroup (Solo/Pareja/Familia)."
        )
    out["TravelGroup"] = pd.Series(travel_group, dtype="string")

    # Multi-hot de Preferences sobre las categorías de destino
    parsed_prefs: List[Set[str]] = []
    for raw_pref in out["Preferences"].astype(str):
        tokens = [tok.strip() for tok in raw_pref.split(",") if tok.strip()]
        mapped_set: Set[str] = set()
        for tok in tokens:
            if tok not in pref_aliases:
                raise ValueError(f"Preferencia desconocida '{tok}' en '{raw_pref}'.")
            mapped_set.add(pref_aliases[tok])
        parsed_prefs.append(mapped_set)

    pref_cols: List[str] = []
    for cat in categories:
        col_name = f"pref_{_slugify(cat)}"
        out[col_name] = np.array([1 if cat in s else 0 for s in parsed_prefs], dtype=np.int8)
        pref_cols.append(col_name)

    assert (out[pref_cols].sum(axis=1) > 0).all(), "Algún usuario quedó con vector multi-hot nulo."

    # Codificación determinista de variables demográficas (Gender, TravelGroup y conteos escalados)
    gender_categories = sorted(out["Gender"].astype(str).unique().tolist())
    gender_map = {g: idx for idx, g in enumerate(gender_categories)}
    out["gender_code"] = out["Gender"].astype(str).map(gender_map).astype("int8")
    gender_ohe_cols: List[str] = []
    for g in gender_categories:
        g_col = f"gender_{_slugify(g)}"
        out[g_col] = (out["Gender"].astype(str) == g).astype("int8")
        gender_ohe_cols.append(g_col)

    tg_categories = sorted(out["TravelGroup"].astype(str).unique().tolist())
    tg_map = {tg: idx for idx, tg in enumerate(tg_categories)}
    out["travel_group_code"] = out["TravelGroup"].astype(str).map(tg_map).astype("int8")
    tg_ohe_cols: List[str] = []
    for tg in tg_categories:
        tg_col = f"travel_group_{_slugify(tg)}"
        out[tg_col] = (out["TravelGroup"].astype(str) == tg).astype("int8")
        tg_ohe_cols.append(tg_col)

    max_adults = max(1.0, float(adults.max()))
    max_children = max(1.0, float(children.max()))
    max_party = max(1.0, float(out["PartySize"].max()))
    out["adults_norm"] = (adults.astype("float32") / np.float32(max_adults)).astype("float32")
    out["children_norm"] = (children.astype("float32") / np.float32(max_children)).astype("float32")
    out["party_size_norm"] = (
        out["PartySize"].astype("float32") / np.float32(max_party)
    ).astype("float32")

    user_feature_cols = (
        pref_cols
        + gender_ohe_cols
        + tg_ohe_cols
        + ["has_children_int", "adults_norm", "children_norm", "party_size_norm"]
    )
    return out, user_feature_cols


def process_destinations(
    destinations_path: Path,
    data_cfg: Mapping[str, Any],
) -> Tuple[pd.DataFrame, List[str], Dict[str, Set[int]], Dict[str, float]]:
    """Construye ``destinations_processed`` con ``Popularity`` normalizada y atributos codificados."""
    if not destinations_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo crudo Destinations: {destinations_path}"
        )

    item_col = str(data_cfg["item_col"])
    expected_dests = int(data_cfg["expected_destinations"])
    base_mod = int(data_cfg["base_destination_modulo"])
    scaler_mode = str(data_cfg.get("popularity_scaler", "standard")).lower().strip()
    month_abbr_map = {str(k): int(v) for k, v in data_cfg["month_abbr_map"].items()}
    categories = sorted(str(c) for c in data_cfg["destination_categories"])

    df_dest = pd.read_csv(destinations_path)
    assert len(df_dest) == expected_dests, (
        f"Destinations esperado={expected_dests} filas, obtenido={len(df_dest)}"
    )
    assert df_dest[item_col].nunique() == expected_dests, (
        "Existen DestinationID duplicados en Destinations."
    )

    out = df_dest.sort_values(item_col, kind="mergesort").reset_index(drop=True).copy()
    out[item_col] = out[item_col].astype("int32")
    out["item_idx"] = np.arange(len(out), dtype=np.int32)

    # BaseDestination = DestinationID % 5
    out["BaseDestination"] = (out[item_col] % base_mod).astype("int8")

    # Normalización del catálogo de Popularity
    pop = pd.to_numeric(out["Popularity"], errors="raise").astype("float64")
    pop_mean = float(pop.mean())
    pop_std = float(pop.std(ddof=0))
    pop_min = float(pop.min())
    pop_max = float(pop.max())
    pop_span = max(1e-8, pop_max - pop_min)
    pop_std_safe = max(1e-8, pop_std)

    out["Popularity"] = pop.astype("float32")
    out["PopularityZScore"] = ((pop - pop_mean) / pop_std_safe).astype("float32")
    out["PopularityMinMax"] = ((pop - pop_min) / pop_span).astype("float32")
    if scaler_mode == "minmax":
        out["PopularityNorm"] = out["PopularityMinMax"].astype("float32")
    elif scaler_mode == "standard":
        out["PopularityNorm"] = out["PopularityZScore"].astype("float32")
    else:
        raise ValueError(f"popularity_scaler no soportado: '{scaler_mode}'")

    popularity_stats = {
        "scaler_selected": scaler_mode,
        "mean": round(pop_mean, 6),
        "std": round(pop_std, 6),
        "min": round(pop_min, 6),
        "max": round(pop_max, 6),
    }

    # Codificación determinista de Type, State, BestTimeToVisit y BaseDestination
    type_map = {t: idx for idx, t in enumerate(categories)}
    if not set(out["Type"].astype(str).unique()).issubset(set(categories)):
        unknown_types = sorted(set(out["Type"].astype(str).unique()) - set(categories))
        raise ValueError(f"Categorías Type fuera de config: {unknown_types}")
    out["type_code"] = out["Type"].astype(str).map(type_map).astype("int8")
    type_ohe_cols: List[str] = []
    for cat in categories:
        col_name = f"type_{_slugify(cat)}"
        out[col_name] = (out["Type"].astype(str) == cat).astype("int8")
        type_ohe_cols.append(col_name)

    states = sorted(out["State"].astype(str).unique().tolist())
    state_map = {st: idx for idx, st in enumerate(states)}
    out["state_code"] = out["State"].astype(str).map(state_map).astype("int8")
    state_ohe_cols: List[str] = []
    for st in states:
        col_name = f"state_{_slugify(st)}"
        out[col_name] = (out["State"].astype(str) == st).astype("int8")
        state_ohe_cols.append(col_name)

    best_times = sorted(out["BestTimeToVisit"].astype(str).unique().tolist())
    bt_map = {bt: idx for idx, bt in enumerate(best_times)}
    out["best_time_code"] = out["BestTimeToVisit"].astype(str).map(bt_map).astype("int8")
    bt_ohe_cols: List[str] = []
    best_time_months_by_str: Dict[str, Set[int]] = {}
    for bt in best_times:
        best_time_months_by_str[bt] = parse_best_time_months(bt, month_abbr_map)
        col_name = f"best_time_{_slugify(bt)}"
        out[col_name] = (out["BestTimeToVisit"].astype(str) == bt).astype("int8")
        bt_ohe_cols.append(col_name)

    # Indicadores mensuales binarios (1..12) derivados de BestTimeToVisit
    month_cols: List[str] = []
    item_month_sets = [
        best_time_months_by_str[bt] for bt in out["BestTimeToVisit"].astype(str).tolist()
    ]
    for m_num in range(1, 13):
        m_col = f"best_month_{m_num:02d}"
        out[m_col] = np.array([1 if m_num in mset else 0 for mset in item_month_sets], dtype=np.int8)
        month_cols.append(m_col)

    base_ohe_cols: List[str] = []
    for b_idx in range(base_mod):
        b_col = f"base_dest_{b_idx}"
        out[b_col] = (out["BaseDestination"] == b_idx).astype("int8")
        base_ohe_cols.append(b_col)

    item_feature_cols = (
        ["PopularityNorm"]
        + type_ohe_cols
        + state_ohe_cols
        + bt_ohe_cols
        + month_cols
        + base_ohe_cols
    )
    return out, item_feature_cols, best_time_months_by_str, popularity_stats


def enrich_interactions(
    interactions: pd.DataFrame,
    users_df: pd.DataFrame,
    destinations_df: pd.DataFrame,
    best_time_months_by_str: Mapping[str, Set[int]],
    data_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Agrega ``InBestTime`` (para registros ``UserHistory``) e índices ``user_idx``/``item_idx``."""
    user_col = str(data_cfg["user_col"])
    item_col = str(data_cfg["item_col"])
    visit_date_col = str(data_cfg["visit_date_col"])
    source_col = str(data_cfg["source_col"])

    out = interactions.copy()

    user_idx_map = dict(zip(users_df[user_col].astype(int), users_df["user_idx"].astype(int)))
    item_idx_map = dict(
        zip(destinations_df[item_col].astype(int), destinations_df["item_idx"].astype(int))
    )
    dest_bt_map = dict(
        zip(
            destinations_df[item_col].astype(int),
            destinations_df["BestTimeToVisit"].astype(str),
        )
    )

    if not set(out[user_col].astype(int)).issubset(set(user_idx_map.keys())):
        raise AssertionError("Existen UserID en interactions ausentes en Users.")
    if not set(out[item_col].astype(int)).issubset(set(item_idx_map.keys())):
        raise AssertionError("Existen DestinationID en interactions ausentes en Destinations.")

    in_best_time_vals: List[Optional[bool]] = []
    visit_dates = pd.to_datetime(out[visit_date_col], errors="coerce")

    for src, dt_val, dest_id in zip(
        out[source_col].astype(str), visit_dates, out[item_col].astype(int)
    ):
        if src == "UserHistory":
            if pd.isna(dt_val):
                raise AssertionError("Registro de UserHistory con VisitDate nulo o inválido.")
            bt_str = dest_bt_map[dest_id]
            in_best_time_vals.append(bool(int(dt_val.month) in best_time_months_by_str[bt_str]))
        else:
            in_best_time_vals.append(None)

    out["InBestTime"] = pd.Series(in_best_time_vals, index=out.index, dtype="boolean")
    out["user_idx"] = out[user_col].astype(int).map(user_idx_map).astype("int32")
    out["item_idx"] = out[item_col].astype(int).map(item_idx_map).astype("int32")

    hist_mask = out[source_col] == "UserHistory"
    assert int(out.loc[hist_mask, "InBestTime"].isna().sum()) == 0, (
        "InBestTime no puede tener nulos en registros de UserHistory."
    )
    return out


def partition_interactions_by_user(
    interactions: pd.DataFrame,
    partition_cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Realiza la partición estratificada por usuario sin fuga de información y ejecuta asserts."""
    user_col = str(data_cfg["user_col"])
    item_col = str(data_cfg["item_col"])
    cold_start_n = int(partition_cfg["cold_start_users"])
    min_3 = int(partition_cfg.get("min_interactions_for_val_and_test", 3))
    exact_2 = int(partition_cfg.get("exact_interactions_for_train_and_test", 2))
    exact_1 = int(partition_cfg.get("exact_interactions_for_cold_or_train", 1))

    # Orden determinista previo a cualquier muestreo
    base_df = interactions.sort_values(
        [user_col, item_col], kind="mergesort"
    ).reset_index(drop=True)

    rng = np.random.RandomState(int(seed))

    user_counts = base_df.groupby(user_col, sort=True).size()
    users_1 = np.array(sorted(user_counts[user_counts == exact_1].index.astype(int).tolist()))
    users_2 = np.array(sorted(user_counts[user_counts == exact_2].index.astype(int).tolist()))
    users_3plus = np.array(sorted(user_counts[user_counts >= min_3].index.astype(int).tolist()))

    if len(users_1) < cold_start_n:
        raise ValueError(
            f"No hay suficientes usuarios con 1 interacción ({len(users_1)}) "
            f"para apartar cold_start_users={cold_start_n}."
        )

    cold_start_user_ids = set(
        rng.choice(users_1, size=cold_start_n, replace=False).astype(int).tolist()
    )

    split_labels = np.empty(len(base_df), dtype=object)

    # Iteración determinista por UserID ascendente
    for uid, idx_arr in base_df.groupby(user_col, sort=True).groups.items():
        positions = np.asarray(idx_arr, dtype=np.int64)
        n_u = len(positions)
        uid_int = int(uid)

        if n_u == exact_1:
            if uid_int in cold_start_user_ids:
                split_labels[positions[0]] = "cold_start_test"
            else:
                split_labels[positions[0]] = "train"
        elif n_u == exact_2:
            perm = rng.permutation(n_u)
            split_labels[positions[perm[0]]] = "test"
            split_labels[positions[perm[1]]] = "train"
        elif n_u >= min_3:
            perm = rng.permutation(n_u)
            split_labels[positions[perm[0]]] = "test"
            split_labels[positions[perm[1]]] = "val"
            for p_idx in perm[2:]:
                split_labels[positions[p_idx]] = "train"
        else:
            raise AssertionError(f"Conteo inesperado de interacciones n_u={n_u} para UserID={uid}")

    annotated = base_df.copy()
    annotated["split"] = pd.Series(split_labels, index=annotated.index, dtype="string")

    split_names = ("train", "val", "test", "cold_start_test")
    split_cols = [c for c in base_df.columns if c != "ReviewText"]
    splits: Dict[str, pd.DataFrame] = {
        sp: annotated.loc[annotated["split"] == sp, split_cols].reset_index(drop=True)
        for sp in split_names
    }

    # =========================================================================
    # Verificaciones estrictas de ausencia de fuga de información (Assertions)
    # =========================================================================
    pair_sets: Dict[str, Set[Tuple[int, int]]] = {
        sp: set(zip(df_sp[user_col].astype(int), df_sp[item_col].astype(int)))
        for sp, df_sp in splits.items()
    }
    for i, sp_a in enumerate(split_names):
        assert len(pair_sets[sp_a]) == len(splits[sp_a]), (
            f"Pares duplicados internos detectados en el split '{sp_a}'."
        )
        for sp_b in split_names[i + 1 :]:
            inter_ab = pair_sets[sp_a] & pair_sets[sp_b]
            assert len(inter_ab) == 0, (
                f"Fuga detectada: {len(inter_ab)} pares (UserID, DestinationID) compartidos "
                f"entre '{sp_a}' y '{sp_b}'."
            )

    union_pairs = set().union(*pair_sets.values())
    all_pairs = set(zip(annotated[user_col].astype(int), annotated[item_col].astype(int)))
    assert union_pairs == all_pairs and len(union_pairs) == len(annotated), (
        "La unión de train, val, test y cold_start_test no reconstruye exactamente interactions_all."
    )

    train_users = set(splits["train"][user_col].astype(int))
    val_users = set(splits["val"][user_col].astype(int))
    test_users = set(splits["test"][user_col].astype(int))
    cold_users = set(splits["cold_start_test"][user_col].astype(int))

    assert len(cold_users) == cold_start_n and len(splits["cold_start_test"]) == cold_start_n, (
        f"cold_start_test debe tener exactamente {cold_start_n} usuarios/interacciones."
    )
    assert len(cold_users & train_users) == 0, (
        "Fuga detectada: usuarios de cold_start_test aparecen en train."
    )
    assert len(cold_users & val_users) == 0, (
        "Fuga detectada: usuarios de cold_start_test aparecen en val."
    )
    assert len(cold_users & test_users) == 0, (
        "Fuga detectada: usuarios de cold_start_test aparecen en test."
    )
    assert val_users.issubset(train_users), (
        "Existen usuarios en val sin historial de entrenamiento en train."
    )
    assert test_users.issubset(train_users), (
        "Existen usuarios en test (warm) sin historial de entrenamiento en train."
    )

    partition_audit = {
        "seed_used": int(seed),
        "strategy": str(partition_cfg.get("strategy", "user_stratified_leave_out")),
        "active_users_by_degree_stratum": {
            "users_with_1_interaction": int(len(users_1)),
            "users_with_1_to_cold_start_test": int(cold_start_n),
            "users_with_1_to_train": int(len(users_1) - cold_start_n),
            "users_with_2_interactions": int(len(users_2)),
            "users_with_3plus_interactions": int(len(users_3plus)),
            "total_active_users": int(len(user_counts)),
        },
        "splits": {
            sp: {
                "rows": int(len(df_sp)),
                "pct_of_total": round(100.0 * len(df_sp) / len(annotated), 2),
                "unique_users": int(df_sp[user_col].nunique()),
                "unique_destinations": int(df_sp[item_col].nunique()),
                "rating_mean": round(float(df_sp[str(data_cfg["rating_col"])].mean()), 4),
                "source_counts": {
                    str(k): int(v)
                    for k, v in df_sp[str(data_cfg["source_col"])].value_counts().items()
                },
            }
            for sp, df_sp in splits.items()
        },
        "leakage_checks": {
            "pairwise_user_item_overlap_across_all_splits": 0,
            "cold_start_users_in_train": int(len(cold_users & train_users)),
            "cold_start_users_in_val": int(len(cold_users & val_users)),
            "cold_start_users_in_test": int(len(cold_users & test_users)),
            "all_val_users_present_in_train": bool(val_users.issubset(train_users)),
            "all_warm_test_users_present_in_train": bool(test_users.issubset(train_users)),
        },
    }
    return annotated, splits, partition_audit


def run_preprocess(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ejecuta el pipeline completo de preprocesamiento de M3 y exporta artefactos offline."""
    paths_cfg = config["paths"]
    data_cfg = config["data"]
    partition_cfg = config["partition"]
    seed = int(config["reproducibility"]["seed"])
    deterministic = bool(config["reproducibility"].get("deterministic_torch", True))
    set_seed(seed, deterministic_torch=deterministic)

    users_raw_path = resolve_path(paths_cfg["users_raw_file"])
    dests_raw_path = resolve_path(paths_cfg["destinations_raw_file"])
    hist_raw_path = resolve_path(paths_cfg["history_raw_file"])
    rev_raw_path = resolve_path(paths_cfg["reviews_raw_file"])

    # 1. Unificar UserHistory + Reviews validando 0 solapamientos
    interactions_raw = load_and_unify_interactions(
        history_path=hist_raw_path,
        reviews_path=rev_raw_path,
        data_cfg=data_cfg,
    )

    # 2. Procesar catálogo de usuarios y destinos
    users_df, user_feature_cols = process_users(users_path=users_raw_path, data_cfg=data_cfg)
    destinations_df, item_feature_cols, best_time_months_by_str, pop_stats = process_destinations(
        destinations_path=dests_raw_path,
        data_cfg=data_cfg,
    )

    # 3. Enriquecer interacciones con InBestTime e índices contiguos
    interactions_enriched = enrich_interactions(
        interactions=interactions_raw,
        users_df=users_df,
        destinations_df=destinations_df,
        best_time_months_by_str=best_time_months_by_str,
        data_cfg=data_cfg,
    )

    # 4. Partición por usuario sin fuga
    interactions_all, splits, partition_audit = partition_interactions_by_user(
        interactions=interactions_enriched,
        partition_cfg=partition_cfg,
        data_cfg=data_cfg,
        seed=seed,
    )

    # Etiquetar el rol de cada usuario en el catálogo (sin usar ningún destino objetivo)
    user_col = str(data_cfg["user_col"])
    train_uids = set(splits["train"][user_col].astype(int))
    cold_uids = set(splits["cold_start_test"][user_col].astype(int))
    user_roles: List[str] = []
    for uid in users_df[user_col].astype(int):
        if uid in train_uids:
            user_roles.append("warm_train")
        elif uid in cold_uids:
            user_roles.append("cold_start_eval")
        else:
            user_roles.append("catalog_zero_interactions")
    users_df["user_split_role"] = pd.Series(user_roles, index=users_df.index, dtype="string")

    # 5. Guardar todos los artefactos Parquet en data/processed/m3/
    output_tables: Dict[str, Tuple[Path, pd.DataFrame]] = {
        "interactions_all": (resolve_path(paths_cfg["interactions_all_file"]), interactions_all),
        "train": (resolve_path(paths_cfg["train_file"]), splits["train"]),
        "val": (resolve_path(paths_cfg["val_file"]), splits["val"]),
        "test": (resolve_path(paths_cfg["test_file"]), splits["test"]),
        "cold_start_test": (
            resolve_path(paths_cfg["cold_start_test_file"]),
            splits["cold_start_test"],
        ),
        "users_processed": (resolve_path(paths_cfg["users_processed_file"]), users_df),
        "destinations_processed": (
            resolve_path(paths_cfg["destinations_processed_file"]),
            destinations_df,
        ),
    }

    file_sizes_bytes: Dict[str, int] = {}
    for name, (out_path, table_df) in output_tables.items():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table_df.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
        file_sizes_bytes[name] = int(out_path.stat().st_size)

    total_mb = sum(file_sizes_bytes.values()) / (1024.0 * 1024.0)
    assert total_mb < 5.0, f"Artefactos procesados exceden tamaño liviano esperado ({total_mb:.3f} MB)."

    hist_only = interactions_all[interactions_all[str(data_cfg["source_col"])] == "UserHistory"]
    in_bt_true = int((hist_only["InBestTime"] == True).sum())  # noqa: E712
    in_bt_false = int((hist_only["InBestTime"] == False).sum())  # noqa: E712

    summary_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module": "m3",
        "raw_files": {
            "users": str(paths_cfg["users_raw_file"]),
            "destinations": str(paths_cfg["destinations_raw_file"]),
            "history": str(paths_cfg["history_raw_file"]),
            "reviews": str(paths_cfg["reviews_raw_file"]),
        },
        "processed_files": {
            name: {
                "path": str(paths_cfg[f"{name}_file"]),
                "rows": int(len(df_obj)),
                "size_bytes": file_sizes_bytes[name],
            }
            for name, (_, df_obj) in output_tables.items()
        },
        "total_processed_size_mb": round(total_mb, 4),
        "unification_audit": {
            "history_rows": int(data_cfg["expected_history_rows"]),
            "reviews_rows": int(data_cfg["expected_reviews_rows"]),
            "overlapping_user_destination_pairs": 0,
            "unified_interactions_rows": int(len(interactions_all)),
        },
        "feature_engineering": {
            "users_total": int(len(users_df)),
            "travel_group_counts": {
                str(k): int(v) for k, v in users_df["TravelGroup"].value_counts().items()
            },
            "has_children_counts": {
                str(k): int(v) for k, v in users_df["HasChildren"].value_counts().items()
            },
            "user_split_role_counts": {
                str(k): int(v) for k, v in users_df["user_split_role"].value_counts().items()
            },
            "user_feature_columns": user_feature_cols,
            "destinations_total": int(len(destinations_df)),
            "popularity_scaling": pop_stats,
            "base_destination_counts": {
                str(int(k)): int(v)
                for k, v in destinations_df["BaseDestination"].value_counts().sort_index().items()
            },
            "destination_feature_columns": item_feature_cols,
            "in_best_time_history_counts": {
                "True": in_bt_true,
                "False": in_bt_false,
                "Reviews_NA": int(interactions_all["InBestTime"].isna().sum()),
            },
        },
        "partition_audit": partition_audit,
    }

    summary_path = resolve_path(paths_cfg["preprocess_summary_file"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"[OK] Unificación M3 verificada: {len(interactions_all):,} interacciones "
        f"(0 pares solapados entre UserHistory y Reviews)."
    )
    for sp_name, sp_info in partition_audit["splits"].items():
        print(
            f"  - {sp_name:16s}: {sp_info['rows']:4d} filas | "
            f"{sp_info['unique_users']:3d} usuarios | "
            f"{sp_info['unique_destinations']:3d} destinos"
        )
    print(f"[OK] Artefactos Parquet guardados en: {resolve_path(paths_cfg['processed_dir'])} ({total_mb:.3f} MB)")
    print(f"[OK] Resumen de preprocesamiento guardado en: {summary_path}")
    return summary_payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preprocesamiento y partición sin fuga del Módulo 3 (Recomendador de Destinos)."
    )
    add_config_override_args(parser)
    args = parser.parse_args(argv)

    config = load_module_config("m3", overrides=args.override, seed_override=args.seed)
    set_seed(
        config["reproducibility"]["seed"],
        config["reproducibility"].get("deterministic_torch", True),
    )
    run_preprocess(config=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
