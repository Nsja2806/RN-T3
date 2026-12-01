"""Figura de resultados de la búsqueda de hiperparámetros del Módulo 2.

Lee reports/metrics/m2_hpo_resnet18.json y m2_hpo_custom_cnn_stem2.json (ya generados por hpo.py)
y dibuja, para cada modelo, el Macro-F1 de VALIDACIÓN de cada configuración probada.
No entrena nada y no lee la partición de prueba.

Salida: reports/figures/m2/hpo_resultados.png

Uso (desde la raíz del repositorio):
    python -m src.modulo2_vision.hpo_figure
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = Path("reports/metrics")
OUT = Path("reports/figures/m2/hpo_resultados.png")
MODELS = [
    ("resnet18", "ResNet18 (ajuste fino)", "#7fb2e5"),
    ("custom_cnn_stem2", "CNN propia (stem stride 2)", "#f2b077"),
]


def load(tag: str) -> dict:
    with open(METRICS / f"m2_hpo_{tag}.json", encoding="utf-8") as fh:
        return json.load(fh)


def draw(ax, data: dict, title: str, color: str) -> None:
    trials = data["trials"]
    best_id = trials[data["best_trial"]]["id"] if isinstance(data["best_trial"], int) else data["best_trial"]
    ids, means = [], []
    for t in trials:
        vals = [r["val_macro_f1"] for r in t["runs"]]
        mean = sum(vals) / len(vals)
        ids.append(t["id"])
        means.append(mean)
        is_best = t["id"] == best_id
        ax.bar(t["id"], mean, width=0.7, color=color, edgecolor="#222222" if is_best else "#666666",
               linewidth=2.2 if is_best else 0.8, alpha=1.0 if is_best else 0.75, zorder=2)
        if len(vals) > 1:  # solo las repetidas con 3 semillas: se muestran las corridas individuales
            ax.scatter([t["id"]] * len(vals), vals, color="#222222", s=14, zorder=3)
        ax.text(t["id"], mean + 0.008, f"{mean:.3f}", ha="center", va="bottom", fontsize=8,
                fontweight="bold" if is_best else "normal")
    default = next((m for i, m in zip(ids, means) if i == 0), None)
    if default is not None:
        ax.axhline(default, color="#aa3333", linestyle="--", linewidth=1.2, zorder=1,
                   label=f"Valores por defecto (prueba 0): {default:.3f}")
    ax.set_xticks(ids)
    ax.set_xticklabels([f"{i}\n(defecto)" if i == 0 else str(i) for i in ids], fontsize=9)
    ax.set_xlabel("Configuración probada")
    ax.set_ylim(0.5, 0.96)
    ax.set_title(f"{title}\nmejor: prueba {best_id}", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (tag, title, color) in zip(axes, MODELS):
        draw(ax, load(tag), title, color)
    axes[0].set_ylabel("Macro-F1 en validación (media de las corridas)")
    d = load(MODELS[0][0])
    fig.suptitle(
        f"Búsqueda de hiperparámetros: {len(d['trials'])} configuraciones por modelo, {d['epochs']} épocas, "
        f"semilla {d['hpo_seed']}. Puntos negros = corridas individuales (3 semillas) de las dos mejores configuraciones.",
        fontsize=9.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"Figura guardada en {OUT}")


if __name__ == "__main__":
    main()
