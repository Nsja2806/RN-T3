"""Evaluación final del Módulo 2: incertidumbre real, matrices de confusión y comparación entre modelos.

Responsabilidad:
    - Lee las probabilidades guardadas por cada semilla (reports/metrics/m2_preds/<etiqueta>_seed<N>.npz)
      y la tabla manifest.csv (grupo y fuente de cada imagen de prueba).
    - Intervalos de confianza por BOOTSTRAP DE GRUPOS: se remuestrean los grupos (≈ conductores) de la prueba
      con reemplazo, porque las 30 semillas solo varían el azar del entrenamiento, no qué conductores hay en la prueba.
    - Matriz de confusión media (30 semillas) y recall por clase, con la media y la desviación entre semillas.
    - Comparación entre modelos: Mann-Whitney sobre las semillas, probabilidad de superioridad y diferencia
      de Macro-F1 con IC por bootstrap de grupos (los mismos grupos remuestreados para ambos modelos).
    - Resultados por fuente de la foto, y figuras (cajas de las semillas, matrices de confusión).

Uso (desde la raíz del repo, con el entorno activado):
    python -m src.modulo2_vision.evaluate
    python -m src.modulo2_vision.evaluate --tags resnet18 custom_cnn_stem2 --reference resnet18
    python run.py evaluate --module m2
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from src.utils.config import add_config_override_args, load_module_config, resolve_path  # noqa: E402

N_BOOT = 2000
BOOT_SEED = 2026
MIN_SEEDS = 10  # una etiqueta con menos semillas se considera exploración y no se evalúa


# ---------------------------------------------------------------- métricas a partir de matrices de confusión
def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """Matriz k×k (filas = clase real, columnas = predicha)."""
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def metrics_from_conf(c: np.ndarray, risk: List[int]) -> Dict[str, np.ndarray]:
    """Métricas de matrices de forma (..., k, k). Los resultados tienen forma (...)."""
    c = c.astype(np.float64)
    diag = np.einsum("...ii->...i", c)
    tp_row, tp_col = c.sum(-1), c.sum(-2)
    recall = np.divide(diag, tp_row, out=np.zeros_like(diag), where=tp_row > 0)
    precision = np.divide(diag, tp_col, out=np.zeros_like(diag), where=tp_col > 0)
    den = precision + recall
    f1 = np.divide(2 * precision * recall, den, out=np.zeros_like(den), where=den > 0)
    present = tp_row > 0  # una clase ausente del remuestreo no cuenta en el promedio
    macro = (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)
    return {"accuracy": diag.sum(-1) / np.maximum(c.sum((-1, -2)), 1), "macro_f1": macro,
            "recall_riesgo": recall[..., risk].mean(-1), "recall": recall, "precision": precision}


# ---------------------------------------------------------------- carga
def find_tags(preds_dir: Path) -> Dict[str, List[int]]:
    tags: Dict[str, List[int]] = {}
    for p in preds_dir.glob("*_seed*.npz"):
        m = re.match(r"^(.*)_seed(\d+)\.npz$", p.name)
        if m:
            tags.setdefault(m.group(1), []).append(int(m.group(2)))
    return {t: sorted(s) for t, s in tags.items()}


def load_tag(preds_dir: Path, tag: str, seeds: List[int], test: pd.DataFrame, k: int) -> Dict[str, Any]:
    """Confusión por semilla y por grupo de prueba: array (S, G, k, k). Comprueba que las filas coincidan."""
    groups = test["group"].to_numpy()
    uniq, inv = np.unique(groups, return_inverse=True)
    conf = np.zeros((len(seeds), len(uniq), k, k), dtype=np.int64)
    for i, s in enumerate(seeds):
        z = np.load(preds_dir / f"{tag}_seed{s}.npz")
        y, probs = z["y_test"], z["probs_test"]
        if len(y) != len(test) or not np.array_equal(y, test["label"].to_numpy()):
            raise ValueError(f"{tag} semilla {s}: las etiquetas de prueba no coinciden con manifest.csv "
                             "(¿se regeneró la partición después de entrenar?).")
        pred = probs.argmax(1)
        flat = (inv * k + y) * k + pred
        conf[i] = np.bincount(flat, minlength=len(uniq) * k * k).reshape(len(uniq), k, k)
    return {"tag": tag, "seeds": seeds, "conf": conf}


# ---------------------------------------------------------------- bootstrap por grupos
def group_weights(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """Pesos (n_boot, G): cuántas veces entra cada grupo en cada remuestreo (los mismos para todos los modelos)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
    return np.stack([np.bincount(d, minlength=n_groups) for d in draws]).astype(np.float64)


def boot_metrics(conf: np.ndarray, weights: np.ndarray, risk: List[int]) -> Dict[str, np.ndarray]:
    """Cada remuestreo promedia sobre las semillas: devuelve (n_boot,) por métrica y (n_boot, k) de recall."""
    c = np.einsum("rg,sgij->rsij", weights, conf.astype(np.float64))
    m = metrics_from_conf(c, risk)
    return {k_: v.mean(1) for k_, v in m.items()}


def ci(x: np.ndarray) -> List[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


# ---------------------------------------------------------------- evaluación
def evaluate(config: Dict[str, Any], tags: Optional[List[str]] = None, reference: str = "resnet18",
             n_boot: int = N_BOOT) -> Dict[str, Any]:
    proc = resolve_path(config["paths"]["processed_dir"])
    metrics_dir = resolve_path(config["paths"]["metrics_file"]).parent
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    preds_dir = metrics_dir / "m2_preds"
    fig_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(config["data"]["class_names"])
    k = len(class_names)
    risk = list(config["alerting"]["alert_groupings"]["A_turning_sin_alerta"])

    manifest = pd.read_csv(proc / "manifest.csv")
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    found = find_tags(preds_dir)
    chosen = tags or [t for t, s in found.items() if len(s) >= MIN_SEEDS]
    if not chosen:
        raise FileNotFoundError(f"No hay predicciones con ≥{MIN_SEEDS} semillas en {preds_dir}. ¿Corriste eval30?")
    data = {t: load_tag(preds_dir, t, found[t], test, k) for t in chosen}
    n_groups = data[chosen[0]]["conf"].shape[1]
    weights = group_weights(n_groups, n_boot, BOOT_SEED)
    print(f"Prueba: {len(test)} imágenes en {n_groups} grupos | remuestreos: {n_boot} | modelos: {chosen}")

    result: Dict[str, Any] = {"n_test": len(test), "n_groups_test": int(n_groups), "n_boot": n_boot, "models": {}}
    per_seed: Dict[str, np.ndarray] = {}
    boots: Dict[str, Dict[str, np.ndarray]] = {}
    rows = []
    for t, d in data.items():
        full = d["conf"].sum(1)  # (S, k, k)
        m = metrics_from_conf(full, risk)
        per_seed[t] = m["macro_f1"]
        b = boots[t] = boot_metrics(d["conf"], weights, risk)
        mean_conf = full.mean(0)
        recall_pct = m["recall"].mean(0)
        precision_pct = m["precision"].mean(0)
        info = {"n_seeds": len(d["seeds"]),
                "macro_f1_seeds_mean": float(m["macro_f1"].mean()), "macro_f1_seeds_std": float(m["macro_f1"].std(ddof=1)),
                "macro_f1_ci95_groups": ci(b["macro_f1"]),
                "accuracy_seeds_mean": float(m["accuracy"].mean()), "accuracy_ci95_groups": ci(b["accuracy"]),
                "recall_riesgo_seeds_mean": float(m["recall_riesgo"].mean()),
                "recall_riesgo_ci95_groups": ci(b["recall_riesgo"]),
                "recall_por_clase": {c: float(r) for c, r in zip(class_names, recall_pct)},
                "precision_por_clase": {c: float(r) for c, r in zip(class_names, precision_pct)},
                "recall_por_clase_ci95_groups": {c: ci(b["recall"][:, j]) for j, c in enumerate(class_names)},
                "confusion_media": mean_conf.round(2).tolist()}
        result["models"][t] = info
        rows.append({"modelo": t, "semillas": info["n_seeds"],
                     "macro_f1": round(info["macro_f1_seeds_mean"], 3),
                     "sd_semillas": round(info["macro_f1_seeds_std"], 3),
                     "IC95_grupos": f"[{info['macro_f1_ci95_groups'][0]:.3f}, {info['macro_f1_ci95_groups'][1]:.3f}]",
                     "accuracy": round(info["accuracy_seeds_mean"], 3),
                     "recall_riesgo": round(info["recall_riesgo_seeds_mean"], 3),
                     **{f"recall_{c}": round(r, 3) for c, r in info["recall_por_clase"].items()},
                     **{f"precision_{c}": round(r, 3) for c, r in info["precision_por_clase"].items()}})
    table = pd.DataFrame(rows)
    print("\n== Resumen (IC95 por bootstrap de grupos; sd entre semillas aparte) ==")
    print(table.to_string(index=False))
    table.to_csv(metrics_dir / "m2_eval_resumen.csv", index=False, encoding="utf-8")

    # comparación con el modelo de referencia
    comp = []
    if reference in data:
        for t in chosen:
            if t == reference:
                continue
            u = mannwhitneyu(per_seed[reference], per_seed[t], alternative="two-sided")
            ps = float(u.statistic / (len(per_seed[reference]) * len(per_seed[t])))  # P(ref > otro)
            diff = boots[reference]["macro_f1"] - boots[t]["macro_f1"]
            comp.append({"referencia": reference, "contra": t,
                         "dif_macro_f1": round(float(diff.mean()), 3),
                         "IC95_dif_grupos": f"[{ci(diff)[0]:.3f}, {ci(diff)[1]:.3f}]",
                         "mannwhitney_p": float(f"{u.pvalue:.2g}"), "prob_superioridad": round(ps, 3)})
        comp_df = pd.DataFrame(comp)
        print("\n== Comparación con la referencia ==")
        print("(dif>0: la referencia es mejor; IC que incluye 0: diferencia no distinguible del azar de los conductores)")
        print(comp_df.to_string(index=False))
        comp_df.to_csv(metrics_dir / "m2_eval_comparacion.csv", index=False, encoding="utf-8")
        result["comparacion"] = comp
    else:
        print(f"\n(No se comparó: la referencia '{reference}' no está entre los modelos evaluados.)")

    # por fuente de la foto (estimación puntual; hay pocos grupos en 'otro' y 'timestamp')
    src_rows = []
    for t, d in data.items():
        for src, idx in test.groupby("name_pattern").groups.items():
            sub = test.loc[idx]
            g_ids = np.unique(test["group"].to_numpy(), return_inverse=True)[1][idx]
            sel = np.unique(g_ids)
            m = metrics_from_conf(d["conf"][:, sel].sum(1), risk)
            src_rows.append({"modelo": t, "fuente": src, "imagenes": len(sub), "grupos": len(sel),
                             "macro_f1": round(float(m["macro_f1"].mean()), 3),
                             "accuracy": round(float(m["accuracy"].mean()), 3)})
    src_df = pd.DataFrame(src_rows)
    print("\n== Por fuente (solo descriptivo: pocos grupos en 'otro' y 'timestamp') ==")
    print(src_df.to_string(index=False))
    src_df.to_csv(metrics_dir / "m2_eval_por_fuente.csv", index=False, encoding="utf-8")

    (metrics_dir / "m2_eval_final.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # figuras
    fig, ax = plt.subplots(figsize=(1.6 * len(chosen) + 2, 4))
    ax.boxplot([per_seed[t] for t in chosen], tick_labels=chosen, showmeans=True)
    for i, t in enumerate(chosen, 1):
        ax.scatter(np.full(len(per_seed[t]), i) + np.random.default_rng(0).uniform(-.12, .12, len(per_seed[t])),
                   per_seed[t], s=10, alpha=.5, color="k")
    ax.set(ylabel="Macro-F1 en prueba", title="Una semilla = un punto (varía solo el azar del entrenamiento)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / "eval_cajas_semillas.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(chosen), figsize=(4.6 * len(chosen), 4.2), squeeze=False)
    for ax, t in zip(axes[0], chosen):
        c = np.array(result["models"][t]["confusion_media"])
        norm = c / np.maximum(c.sum(1, keepdims=True), 1)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if norm[i, j] > .5 else "black", fontsize=8)
        ax.set_xticks(range(k), class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(k), class_names, fontsize=8)
        ax.set(title=f"{t}\n(fila = clase real, media de semillas)", xlabel="predicha")
    fig.tight_layout()
    fig.savefig(fig_dir / "eval_confusion_media.png", dpi=130)
    plt.close(fig)
    print(f"\n[OK] Tablas en {metrics_dir} (m2_eval_*.csv/json) y figuras en {fig_dir} (eval_*.png)")
    return result


def run_evaluate(config: Dict[str, Any]) -> None:
    """Punto de entrada de ``python run.py evaluate --module m2``."""
    evaluate(config)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluación final del Módulo 2 (bootstrap por grupos).")
    parser.add_argument("--tags", nargs="*", default=None, help="Etiquetas a evaluar (por defecto, las de ≥10 semillas).")
    parser.add_argument("--reference", default="resnet18", help="Modelo contra el que se compara.")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    evaluate(load_module_config("m2", overrides=args.override, seed_override=args.seed), args.tags, args.reference,
             args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
