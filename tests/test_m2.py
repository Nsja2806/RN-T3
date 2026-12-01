"""Pruebas automáticas del Módulo 2 (conducción distractiva). Corren sin internet y sin reentrenar.

Qué verifican:
    1. Datos: cada imagen está en UNA sola partición y ningún grupo de casi-duplicados se reparte entre particiones
       (cero fuga por construcción); los .npy coinciden con el manifiesto.
    2. Modelos: forma de las salidas y número de parámetros de las cuatro arquitecturas (sin pesos de ImageNet).
    3. Grad-CAM: mapa del tamaño de la imagen, en [0, 1].
    4. Reproducibilidad: misma semilla -> mismos pesos tras un paso de entrenamiento; otra semilla -> distintos.
    5. Métricas, bootstrap por grupos y lógica de alertas (umbral óptimo, monotonía, calibración).
    6. Contrato de inferencia (``predict``) y coherencia de la configuración.
Las pruebas que necesitan datos procesados o pesos entrenados se saltan (con aviso) si esos archivos no existen.

Uso:  python -m pytest tests/test_m2.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_module_config, resolve_path


@pytest.fixture(scope="module")
def cfg():
    return load_module_config("m2")


@pytest.fixture(scope="module")
def proc(cfg):
    return resolve_path(cfg["paths"]["processed_dir"])


@pytest.fixture(scope="module")
def manifest(proc):
    path = proc / "manifest.csv"
    if not path.exists():
        pytest.skip("Falta data/processed/m2/manifest.csv (corre `python -m src.modulo2_vision.preprocess_dedup`).")
    return pd.read_csv(path)


# ------------------------------------------------------------------ 1. datos y fuga
def test_each_image_in_exactly_one_split_and_groups_do_not_cross(manifest):
    assert set(manifest["split"].unique()) == {"train", "val", "test"}
    assert manifest["relpath"].is_unique
    where = manifest.groupby("group")["split"].nunique()
    assert (where == 1).all(), f"{int((where > 1).sum())} grupos de casi-duplicados cruzan particiones"


def test_split_sizes_and_all_classes_present(manifest, cfg):
    share = manifest["split"].value_counts(normalize=True)
    assert 0.60 < share["train"] < 0.80 and 0.08 < share["val"] < 0.25 and 0.08 < share["test"] < 0.25
    for split, rows in manifest.groupby("split"):
        assert rows["label"].nunique() == cfg["data"]["num_classes"], f"{split} no tiene todas las clases"


def test_npy_files_match_manifest(manifest, proc):
    for split in ("train", "val", "test"):
        if not (proc / f"images_{split}.npy").exists():
            pytest.skip("Faltan los .npy procesados.")
        images = np.load(proc / f"images_{split}.npy", mmap_mode="r")
        labels = np.load(proc / f"labels_{split}.npy")
        rows = manifest[manifest["split"] == split]
        assert images.shape[0] == len(rows) == len(labels)
        assert images.dtype == np.uint8 and images.shape[1:] == (224, 224, 3)
        assert np.array_equal(labels, rows["label"].to_numpy())


def test_leakage_report_is_valid_json(proc):
    path = proc / "leakage_report.json"
    if not path.exists():
        pytest.skip("Falta leakage_report.json.")
    assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict)


# ------------------------------------------------------------------ 2. modelos
@pytest.mark.parametrize("arch,stride,params", [("custom_cnn", 2, 1_174_501), ("custom_cnn", 1, None),
                                                ("resnet18", 1, 11_179_077), ("mobilenet_v3_small", 1, None),
                                                ("efficientnet_b0", 1, None)])
def test_model_output_shape_and_params(arch, stride, params):
    torch = pytest.importorskip("torch")
    from src.modulo2_vision.models import build_model, count_parameters

    model = build_model(arch, 5, 0.3, pretrained=False, stem_stride=stride).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 5)
    if params is not None:
        assert count_parameters(model) == params


# ------------------------------------------------------------------ 3. Grad-CAM
def test_gradcam_map_shape_and_range():
    pytest.importorskip("torch")
    from src.modulo2_vision.gradcam import explain
    from src.modulo2_vision.models import build_model
    import torch

    model = build_model("resnet18", 5, 0.2, pretrained=False)
    images = np.random.default_rng(0).integers(0, 255, (3, 224, 224, 3), dtype=np.uint8)
    cams, probs = explain(model, "resnet18", images, [0.5] * 3, [0.25] * 3, torch.device("cpu"))
    assert cams.shape == (3, 224, 224) and cams.min() >= 0 and cams.max() <= 1.0 + 1e-6
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5)


# ------------------------------------------------------------------ 4. reproducibilidad
def _one_step(seed):
    import torch
    from src.modulo2_vision.models import build_model
    from src.utils.seed import set_seed

    set_seed(seed, True)
    model = build_model("custom_cnn", 5, 0.3, pretrained=False, stem_stride=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randn(8, 3, 64, 64), torch.randint(0, 5, (8,))
    loss = torch.nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_same_seed_same_weights_different_seed_different():
    pytest.importorskip("torch")
    import torch

    assert torch.equal(_one_step(7), _one_step(7))
    assert not torch.equal(_one_step(7), _one_step(8))


# ------------------------------------------------------------------ 5. métricas y alertas
def test_metrics_from_confusion_match_sklearn():
    from sklearn.metrics import f1_score, precision_score, recall_score
    from src.modulo2_vision.evaluate import metrics_from_conf

    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 5, 500), rng.integers(0, 5, 500)
    c = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    m = metrics_from_conf(c, [1, 2])
    assert np.isclose(m["macro_f1"], f1_score(y, p, average="macro"))
    assert np.allclose(m["recall"], recall_score(y, p, average=None))
    assert np.allclose(m["precision"], precision_score(y, p, average=None))
    assert np.isclose(m["accuracy"], (y == p).mean())


def test_group_bootstrap_weights_are_reproducible_and_valid():
    from src.modulo2_vision.evaluate import group_weights

    w = group_weights(30, 100, 5)
    assert w.shape == (100, 30) and (w.sum(1) == 30).all()
    assert np.array_equal(w, group_weights(30, 100, 5))


def test_temperature_recovers_known_scaling():
    from scipy.special import softmax
    from src.modulo2_vision.alerts import calibrate, fit_temperature

    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (20000, 5))
    y = np.array([rng.choice(5, p=p) for p in softmax(z, axis=1)])  # etiquetas del modelo "verdadero"
    observed = softmax(z / 2.0, axis=1)                              # el modelo reporta probabilidades demasiado planas
    t = fit_temperature(observed, y)
    assert abs(t - 0.5) < 0.05
    assert np.allclose(calibrate(observed, t).sum(1), 1.0)


def test_theoretical_threshold_minimises_cost_when_calibrated():
    rng = np.random.default_rng(3)
    q = rng.beta(0.6, 0.9, 200_000)           # probabilidades calibradas de "distracción"
    pos = rng.random(q.size) < q
    for r in (1, 3, 5, 10):
        def cost(tau):
            alert = q >= tau
            return (alert & ~pos).sum() + r * (~alert & pos).sum()
        grid = np.linspace(0.02, 0.98, 97)
        assert cost(1 / (1 + r)) <= min(cost(t) for t in grid) * 1.01


def test_alert_threshold_monotonicity():
    rng = np.random.default_rng(4)
    p = rng.random(5000)
    pos = rng.random(5000) < p
    om, fa = [], []
    for tau in np.linspace(0.05, 0.95, 19):
        alert = p >= tau
        om.append((~alert & pos).sum())
        fa.append((alert & ~pos).sum())
    assert all(b >= a for a, b in zip(om, om[1:])) and all(b <= a for a, b in zip(fa, fa[1:]))


def test_counts_by_group_add_up():
    from src.modulo2_vision.alerts import counts_by_group

    rng = np.random.default_rng(5)
    alert, pos, inv = rng.random(200) < .5, rng.random(200) < .4, rng.integers(0, 7, 200)
    c = counts_by_group(alert, pos, inv, 7)
    assert c.sum() == 200 and c[:, 0].sum() == (alert & pos).sum() and c[:, 2].sum() == (~alert & pos).sum()


# ------------------------------------------------------------------ 6. contrato de inferencia y configuración
def test_config_is_consistent(cfg):
    a = cfg["alerting"]
    assert len(cfg["data"]["class_names"]) == cfg["data"]["num_classes"] == 5
    for ids in a["alert_groupings"].values():
        assert set(ids) <= set(range(5)) and {1, 2} <= set(ids)
    optimal = a["cost_false_positive"] / (a["cost_false_positive"] + a["cost_false_negative"])
    assert abs(a["distraction_prob_threshold"] - optimal) < 0.01, "el umbral por defecto no coincide con C_FP/(C_FP+C_FN)"


@pytest.fixture(scope="module")
def deployed(cfg):
    pytest.importorskip("torch")
    if not (resolve_path(cfg["paths"]["model_dir"]) / "resnet18_best.pt").exists():
        pytest.skip("Falta models/m2/resnet18_best.pt.")
    from src.modulo2_vision.predict import load_artifacts

    return load_artifacts(cfg)


def test_predict_contract_and_threshold_logic(cfg, deployed):
    from src.modulo2_vision.predict import predict_driver_state

    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    out = predict_driver_state(img, include_gradcam=True, config=cfg, artifacts=deployed)
    assert deployed["class_names"] == list(cfg["data"]["class_names"])
    assert np.isclose(sum(out["probabilities"].values()), 1.0, atol=1e-5)
    assert out["gradcam_overlay"].shape == (224, 224, 3)
    assert predict_driver_state(img, False, 0.0, cfg, deployed)["alert"] is True
    assert predict_driver_state(img, False, 1.01, cfg, deployed)["alert"] is False
    again = predict_driver_state(img, include_gradcam=False, config=cfg, artifacts=deployed)
    assert again["probabilities"] == pytest.approx(out["probabilities"], abs=1e-5)  # sin azar en inferencia
