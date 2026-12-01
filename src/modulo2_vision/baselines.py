"""Baselines clásicos del Módulo 2 sobre la MISMA partición por grupos que usarán las redes.

Responsabilidad:
    - B0 "clase mayoritaria": piso absoluto; si un modelo no lo supera, no aprendió nada.
    - B1 "solo metadatos": predice la clase usando únicamente la FUENTE de la foto (patrón de nombre),
      el tamaño, la proporción de aspecto y el peso del archivo, sin mirar el contenido. Si B1 rinde bien,
      hay un atajo: la red podría aprender la fuente en vez del comportamiento.
    - B2 "histograma de color + regresión logística": características de color hechas a mano.
    - B3 "embeddings ResNet18 congelados + regresión logística": transfer learning mínimo (sin entrenar la red).
    - Ajusta hiperparámetros SOLO con validación y evalúa en prueba una sola vez por modelo.
    - Guarda reports/metrics/m2_baselines.json y la matriz de confusión de cada baseline.

Requiere haber ejecutado antes ``python -m src.modulo2_vision.preprocess_dedup``.

Uso:
    python -m src.modulo2_vision.baselines
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from src.modulo2_vision.similarity_probe import centered_normalized
from src.utils.config import add_config_override_args, load_module_config, resolve_path
from src.utils.seed import set_seed

SPLITS = ("train", "val", "test")


def metadata_features(manifest: pd.DataFrame) -> np.ndarray:
    """Fuente (one-hot), ancho, alto, proporción de aspecto y peso del archivo: nada del contenido de la imagen."""
    sources = pd.get_dummies(manifest["name_pattern"]).astype(float)
    num = pd.DataFrame({
        "w": manifest["width"], "h": manifest["height"],
        "aspect": manifest["width"] / manifest["height"], "log_bytes": np.log1p(manifest["bytes"]),
    })
    return pd.concat([sources, num], axis=1).to_numpy(dtype=np.float64)


def color_histogram(images: np.ndarray, bins: int = 8) -> np.ndarray:
    """Histograma de cada canal RGB (bins por canal), normalizado: vector de 3*bins números por imagen."""
    out = np.empty((len(images), 3 * bins), dtype=np.float32)
    for k, img in enumerate(images):
        for c in range(3):
            hist, _ = np.histogram(img[..., c], bins=bins, range=(0, 256))
            out[k, c * bins:(c + 1) * bins] = hist / hist.sum()
    return out


def metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int, high_risk: list[int]) -> Dict[str, Any]:
    recalls = recall_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_por_clase": [float(r) for r in recalls],
        "recall_clases_riesgo": float(np.mean([recalls[c] for c in high_risk])),
        "matriz_confusion": confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist(),
    }


def fit_select_evaluate(name: str, make_model, grid: list, X: Dict[str, np.ndarray], y: Dict[str, np.ndarray],
                        n_classes: int, high_risk: list[int], scale: bool = True) -> Dict[str, Any]:
    """Para cada valor del hiperparámetro entrena en train, mide Macro-F1 en val, y evalúa en test el mejor."""
    scaler = StandardScaler().fit(X["train"]) if scale else None
    prep = (lambda a: scaler.transform(a)) if scale else (lambda a: a)
    best = None
    for value in grid:
        model = make_model(value).fit(prep(X["train"]), y["train"])
        f1_val = f1_score(y["val"], model.predict(prep(X["val"])), average="macro", zero_division=0)
        if best is None or f1_val > best[0]:
            best = (f1_val, value, model)
    f1_val, value, model = best
    result = {"hiperparametro": value, "val": metrics(y["val"], model.predict(prep(X["val"])), n_classes, high_risk),
              "test": metrics(y["test"], model.predict(prep(X["test"])), n_classes, high_risk)}
    print(f"{name:<34} val macro-F1={result['val']['macro_f1']:.3f}  test acc={result['test']['accuracy']:.3f}  "
          f"test macro-F1={result['test']['macro_f1']:.3f}  (hiperparámetro={value})")
    return result


def evaluate_baselines(config: Dict[str, Any]) -> Dict[str, Any]:
    """Entrena y evalúa los baselines sobre data/processed/m2 y guarda el JSON de métricas."""
    seed = int(config["reproducibility"]["seed"])
    n_classes = int(config["data"]["num_classes"])
    high_risk = list(config["alerting"]["alert_groupings"]["A_turning_sin_alerta"])
    proc = resolve_path(config["paths"]["processed_dir"])

    manifest = pd.read_csv(proc / "manifest.csv")
    emb = centered_normalized(np.load(proc / "embeddings_resnet18.npy"))
    if len(emb) != len(manifest):
        raise ValueError("Embeddings y manifest no coinciden; vuelve a correr preprocess_dedup con --force.")
    masks = {s: (manifest["split"] == s).to_numpy() for s in SPLITS}
    y = {s: np.load(proc / f"labels_{s}.npy") for s in SPLITS}
    for s in SPLITS:
        if not (manifest.loc[masks[s], "label"].to_numpy() == y[s]).all():
            raise ValueError(f"Las etiquetas de images_{s}.npy no coinciden con el manifest.")
    counts = {s: int(masks[s].sum()) for s in SPLITS}
    print(f"Particiones: {counts}\n")

    meta = metadata_features(manifest)
    hist = np.concatenate([color_histogram(np.load(proc / f"images_{s}.npy")) for s in SPLITS])
    order = np.concatenate([np.flatnonzero(masks[s]) for s in SPLITS])  # histogramas salen en orden train,val,test
    hist_full = np.empty_like(hist)
    hist_full[order] = hist

    def split_of(a: np.ndarray) -> Dict[str, np.ndarray]:
        return {s: a[masks[s]] for s in SPLITS}

    results: Dict[str, Any] = {"particiones": counts, "semilla": seed}
    results["B0_mayoritaria"] = fit_select_evaluate(
        "B0 clase mayoritaria", lambda _: DummyClassifier(strategy="most_frequent"), [0],
        split_of(meta), y, n_classes, high_risk, scale=False)
    results["B1_solo_metadatos"] = fit_select_evaluate(
        "B1 solo metadatos (fuente/tamaño)",
        lambda d: RandomForestClassifier(n_estimators=200, max_depth=d, random_state=seed, n_jobs=1),
        [3, 6, 12], split_of(meta), y, n_classes, high_risk, scale=False)
    results["B2_histograma_color_LR"] = fit_select_evaluate(
        "B2 histograma color + LR",
        lambda c: LogisticRegression(C=c, max_iter=2000, random_state=seed),
        [0.01, 0.1, 1.0, 10.0], split_of(hist_full), y, n_classes, high_risk)
    results["B3_embeddings_ResNet18_LR"] = fit_select_evaluate(
        "B3 embeddings ResNet18 + LR",
        lambda c: LogisticRegression(C=c, max_iter=2000, random_state=seed),
        [0.001, 0.01, 0.1, 1.0], split_of(emb), y, n_classes, high_risk)

    out = resolve_path(config["paths"]["metrics_file"]).with_name("m2_baselines.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Resultados guardados en {out}")
    return results


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Baselines del Módulo 2 (Seguridad Vial).")
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    config = load_module_config("m2", overrides=args.override, seed_override=args.seed)
    set_seed(config["reproducibility"]["seed"], config["reproducibility"].get("deterministic_torch", True))
    evaluate_baselines(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
