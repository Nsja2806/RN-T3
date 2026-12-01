"""Curvas de aprendizaje del Módulo 2 (pérdida y Macro-F1 por época) a partir del historial guardado por ``train.py``.

Responsabilidad:
    - Leer el historial de UNA semilla por modelo desde reports/metrics/m2_preds/<etiqueta>_seed<N>.npz
      (columna ``history``: época, pérdida de entrenamiento, NLL de validación, accuracy, Macro-F1, cuerpo congelado).
    - Dibujar, por modelo: pérdida (entrenamiento y validación) y Macro-F1 de validación, con la mejor época y las
      épocas de cuerpo congelado marcadas.
    - Aviso de lectura: la pérdida de entrenamiento incluye label smoothing y aumentos de datos, la de validación no;
      por eso no se pueden comparar en valor absoluto, solo la forma de la curva.

Uso (después de ``train --mode single`` de cada modelo con el historial activado):
    python -m src.modulo2_vision.curves --tags resnet18 custom_cnn_stem2   # usa la semilla de la configuración (42)
"""

from __future__ import annotations

import argparse
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.utils.config import add_config_override_args, load_module_config, resolve_path  # noqa: E402


def load_history(preds_dir, tag: str, seed: int) -> np.ndarray:
    path = preds_dir / f"{tag}_seed{seed}.npz"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Corre `train --mode single` de ese modelo.")
    z = np.load(path)
    if "history" not in z.files:
        raise KeyError(f"{path.name} no tiene historial (se guardó con un train.py anterior). "
                       "Vuelve a correr `train --mode single` de ese modelo con el train.py actualizado.")
    return z["history"]


def run_curves(config, tags, seed: int) -> None:
    preds_dir = resolve_path(config["paths"]["metrics_file"]).parent / "m2_preds"
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(tags), 2, figsize=(11, 3.6 * len(tags)), squeeze=False)
    for row, tag in zip(axes, tags):
        h = load_history(preds_dir, tag, seed)
        ep, tr, vl, f1, frozen = h[:, 0], h[:, 1], h[:, 2], h[:, 4], h[:, 5]
        best = int(np.argmax(f1))
        for ax in row:
            if frozen.any():
                ax.axvspan(ep[frozen > 0].min() - .5, ep[frozen > 0].max() + .5, color="0.9", label="cuerpo congelado")
            ax.axvline(ep[best], color="k", ls=":", label=f"mejor época ({int(ep[best])})")
            ax.set_xlabel("época")
            ax.grid(alpha=.3)
        row[0].plot(ep, tr, label="entrenamiento (con smoothing y aumentos)")
        row[0].plot(ep, vl, label="validación (NLL)")
        row[0].set(title=f"{tag}: pérdida", ylabel="pérdida")
        row[1].plot(ep, f1, color="C2", label="Macro-F1 de validación")
        row[1].set(title=f"{tag}: Macro-F1 de validación (semilla {seed})", ylabel="Macro-F1", ylim=(0, 1))
        row[0].legend(fontsize=7)
        row[1].legend(fontsize=7)
    fig.tight_layout()
    out = fig_dir / "curvas_aprendizaje.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[OK] {out}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Curvas de aprendizaje del Módulo 2.")
    parser.add_argument("--tags", nargs="+", default=["resnet18", "custom_cnn_stem2"])
    add_config_override_args(parser)
    args = parser.parse_args(argv)
    config = load_module_config("m2", overrides=args.override, seed_override=args.seed)
    run_curves(config, args.tags, int(config["reproducibility"]["seed"]))  # --seed (de config) elige la semilla del historial
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
