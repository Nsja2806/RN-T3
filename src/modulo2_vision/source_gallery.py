"""Hojas de muestra por FUENTE de la foto (img_numerado / otro / timestamp), una columna por clase.

Responsabilidad:
    - Mostrar a ojo qué tipo de imagen aporta cada fuente a cada clase, para detectar imágenes fuera de dominio
      (p. ej. fotos que no son dentro de un coche) o capturas de video que delatarían la clase.
    - Guarda reports/figures/m2/fuente_<nombre>.png con 4 imágenes aleatorias por clase.

Uso:
    python -m src.modulo2_vision.source_gallery
"""

from __future__ import annotations

import pandas as pd

from src.modulo2_vision.eda import sample_sheet
from src.utils.config import load_module_config, resolve_path


def main() -> int:
    config = load_module_config("m2")
    proc = resolve_path(config["paths"]["processed_dir"])
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    root = resolve_path(config["paths"]["raw_dir"]) / config["data"]["dataset_dir"]
    class_names = list(config["data"]["class_names"])
    manifest = pd.read_csv(proc / "manifest.csv")
    for source, rows in manifest.groupby("name_pattern"):
        out = fig_dir / f"fuente_{source}.png"
        sample_sheet(rows, root, class_names, 4, 0, f"Fuente '{source}' ({len(rows)} imágenes)", out)
        print(f"{source}: {len(rows)} imágenes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
