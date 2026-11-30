"""Suite automática de pruebas unitarias y de integridad MLOps para el Módulo 3 (RecSys).

Verifica 100% offline:
    1. Ausencia absoluta de fuga de datos entre ``train``, ``val``, ``test`` y ``cold_start_test``
       (intersección vacía de pares ``(UserID, DestinationID)`` y 0 apariciones de usuarios
       ``cold_start_test`` en ``train``).
    2. Enmascaramiento estricto de ítems vistos en ``train`` durante la inferencia para usuarios
       existentes (``recommend_for_existing_user``) en los 3 modelos (``two_tower``, ``mf``,
       ``popularity``).
    3. Inferencia Cold-Start para perfiles nuevos (``recommend_for_new_user``): longitud exacta
       ``K``, destinos válidos del catálogo ``1..1000``, 0 NaNs y grupo de viaje inferido exacto.
    4. Existencia e integridad de todos los artefactos procesados, checkpoints, resúmenes JSON/CSV,
       las 8 figuras de alta resolución y carga limpia de ``app/pages/3_Recomendador_Viajes.py``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulo3_recsys.predict import (
    infer_travel_group,
    load_artifacts,
    load_precomputed_reports,
    recommend_for_existing_user,
    recommend_for_new_user,
)
from src.utils.config import load_module_config, resolve_path


@pytest.fixture(scope="module")
def m3_config():
    return load_module_config("m3")


@pytest.fixture(scope="module")
def m3_artifacts(m3_config):
    return load_artifacts(config=m3_config)


def test_zero_data_leakage_across_splits(m3_config):
    """Verifica 0 solapamiento de pares (UserID, DestinationID) y aislamiento de cold_start_test."""
    paths_cfg = m3_config["paths"]
    splits = {
        sp: pd.read_parquet(resolve_path(paths_cfg[f"{sp}_file"]))
        for sp in ("train", "val", "test", "cold_start_test")
    }
    inter_all = pd.read_parquet(resolve_path(paths_cfg["interactions_all_file"]))

    assert len(inter_all) == 1998
    assert sum(len(df) for df in splits.values()) == 1998

    pair_sets = {
        sp: set(zip(df["UserID"].astype(int), df["DestinationID"].astype(int)))
        for sp, df in splits.items()
    }
    split_names = list(pair_sets.keys())
    for i, sp_a in enumerate(split_names):
        assert len(pair_sets[sp_a]) == len(splits[sp_a]), f"Duplicados internos en {sp_a}"
        for sp_b in split_names[i + 1 :]:
            assert len(pair_sets[sp_a] & pair_sets[sp_b]) == 0, (
                f"Fuga detectada entre {sp_a} y {sp_b}"
            )

    train_users = set(splits["train"]["UserID"].astype(int))
    val_users = set(splits["val"]["UserID"].astype(int))
    test_users = set(splits["test"]["UserID"].astype(int))
    cold_users = set(splits["cold_start_test"]["UserID"].astype(int))

    assert len(cold_users) == int(m3_config["partition"]["cold_start_users"]) == 60
    assert len(cold_users & train_users) == 0, "Usuarios cold_start_test aparecen en train"
    assert len(cold_users & val_users) == 0, "Usuarios cold_start_test aparecen en val"
    assert len(cold_users & test_users) == 0, "Usuarios cold_start_test aparecen en test"
    assert val_users.issubset(train_users)
    assert test_users.issubset(train_users)


def test_existing_user_inference_masks_train_items(m3_config, m3_artifacts):
    """Verifica que recommend_for_existing_user jamás recomiende destinos vistos en train."""
    ctx = m3_artifacts["ctx"]
    # Elegir usuarios con alto número de visitas en train (>= 3) para prueba exigente
    heavy_user_indices = np.where(ctx.train_user_counts >= 3)[0][:8]
    assert len(heavy_user_indices) > 0

    for u_idx in heavy_user_indices:
        uid = int(ctx.users_df.iloc[int(u_idx)]["UserID"])
        seen_dest_ids = set(
            ctx.train_df.loc[ctx.train_df["user_idx"] == int(u_idx), "DestinationID"]
            .astype(int)
            .tolist()
        )
        assert len(seen_dest_ids) >= 3

        for model_name in ("two_tower", "mf", "popularity"):
            out = recommend_for_existing_user(
                user_id=uid,
                k=25,
                model_name=model_name,
                config=m3_config,
                artifacts=m3_artifacts,
            )
            rec_df = out["recommendations_df"]
            assert len(rec_df) == 25
            assert not rec_df.isna().any().any(), f"NaNs detectados en {model_name}"
            rec_ids = set(rec_df["DestinationID"].astype(int).tolist())
            assert len(rec_ids) == 25, "DestinationIDs repetidos en Top-K"
            assert len(rec_ids & seen_dest_ids) == 0, (
                f"Fuga en {model_name}: recomendó destinos ya visitados en train para UserID={uid}"
            )


def test_new_user_cold_start_inference(m3_config, m3_artifacts):
    """Verifica que recommend_for_new_user retorne exactamente K destinos válidos sin NaNs."""
    catalog_ids = set(m3_artifacts["ctx"].destinations_df["DestinationID"].astype(int).tolist())

    scenarios = [
        (["Beach", "Historical"], "Female", 1, 0, "Solo", 5),
        (["City", "Historical"], "Male", 2, 0, "Pareja", 10),
        (["Nature", "Adventure"], "Female", 2, 2, "Familia", 20),
    ]
    for prefs, gender, adults, children, expected_tg, k_val in scenarios:
        assert infer_travel_group(adults, children) == expected_tg
        df_rec = recommend_for_new_user(
            preferences=prefs,
            gender=gender,
            num_adults=adults,
            num_children=children,
            k=k_val,
            config=m3_config,
            artifacts=m3_artifacts,
        )
        assert isinstance(df_rec, pd.DataFrame)
        assert len(df_rec) == k_val
        assert not df_rec.isna().any().any()
        assert np.isfinite(df_rec["Score"].to_numpy(dtype=np.float64)).all()
        assert ((df_rec["PredictedProb"] > 0.0) & (df_rec["PredictedProb"] < 1.0)).all()
        assert set(df_rec["DestinationID"].astype(int).tolist()).issubset(catalog_ids)
        assert len(df_rec["DestinationID"].unique()) == k_val
        assert (df_rec["InferredTravelGroup"] == expected_tg).all()


def test_all_artifacts_figures_and_streamlit_page_exist(m3_config):
    """Verifica que todos los artefactos, métricas JSON/CSV, 8 figuras y página UI existan e importen."""
    paths_cfg = m3_config["paths"]

    required_path_keys = [
        "interactions_all_file",
        "train_file",
        "val_file",
        "test_file",
        "cold_start_test_file",
        "users_processed_file",
        "destinations_processed_file",
        "best_hparams_file",
        "popularity_model_file",
        "mf_model_file",
        "two_tower_model_file",
        "item_embeddings_file",
        "preprocess_summary_file",
        "eda_summary_file",
        "hpo_results_file",
        "two_tower_history_file",
        "mf_history_file",
        "metrics_file",
        "eval30_csv",
        "eval30_json",
        "ablation_unification_json",
        "ablation_unification_csv",
        "macro_eval_json",
        "macro_eval_csv",
        "business_summary_file",
        "fig_architecture",
        "fig_long_tail",
        "fig_hpo",
        "fig_learning_curves",
        "fig_eval30",
        "fig_metrics_vs_k",
        "fig_coverage_concentration",
        "fig_embeddings_2d",
        "fig_ablation_unification",
        "fig_macro_destination",
    ]
    for key in required_path_keys:
        p = resolve_path(paths_cfg[key])
        assert p.exists() and p.stat().st_size > 0, f"Artefacto faltante o vacío ({key}): {p}"

    emb = np.load(resolve_path(paths_cfg["item_embeddings_file"]))
    assert emb.shape[0] == 1000 and emb.ndim == 2 and not np.isnan(emb).any()

    reports = load_precomputed_reports(config=m3_config)
    assert reports["business"] is not None
    assert len(reports["business"]["qualitative_test_cases"]) == 5
    assert "q1_cold_start_new_users" in reports["business"]
    assert "q2_demand_concentration_and_operations" in reports["business"]
    assert "q3_single_destination_campaign" in reports["business"]

    # Verificar que la página de Streamlit importa sin disparar errores ni entrenamientos
    page_path = PROJECT_ROOT / "app" / "pages" / "3_Recomendador_Viajes.py"
    assert page_path.exists()
    spec = importlib.util.spec_from_file_location("m3_streamlit_page", page_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "render_page")
